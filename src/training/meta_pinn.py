"""Meta-PINN (Reptile First-Order Meta-Learning) for Few-Shot Adaptation Across MGT Power Scales.

Meta-trains a scale-agnostic trunk+head initialization across source turbine power classes:
  - MTT EnerTwin (3 kWe)
  - Capstone C30 (30 kWe)
  - Capstone C65 (65 kWe)
  - Turbec T100 (100 kWe)

Then evaluates zero-shot and K-shot (e.g., 16 / 32 samples) few-shot adaptation on an unseen
target power scale (Capstone C200, 200 kWe) using profile-parameterized DAE physics residuals.
"""
import argparse
import copy
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.models.pinn_dae import DualHeadMGT_PINN
from src.physics.engine_profile import EngineProfile
from src.physics.residuals import AerothermalResidualEngine
from src.training.dataset import MGTPINNDataset


DEFAULT_TASK_SPECS = {
    "mtt_enertwin": (
        "data/synthetic/MGT_PINN_Unified_Train.csv",
        "data/synthetic/MGT_PINN_Unified_Test.csv",
    ),
    "capstone_c30": (
        "data/synthetic/capstone_c30/CAPSTONE_C30_Train.csv",
        "data/synthetic/capstone_c30/CAPSTONE_C30_Test.csv",
    ),
    "capstone_c65": (
        "data/synthetic/capstone_c65/CAPSTONE_C65_Train.csv",
        "data/synthetic/capstone_c65/CAPSTONE_C65_Test.csv",
    ),
    "turbec_t100": (
        "data/synthetic/turbec_t100/Turbec_T100_Train.csv",
        "data/synthetic/turbec_t100/Turbec_T100_Test.csv",
    ),
    "capstone_c200": (
        "data/synthetic/capstone_c200/CAPSTONE_C200_Train.csv",
        "data/synthetic/capstone_c200/CAPSTONE_C200_Test.csv",
    ),
}


def _load_task_tensors(
    profile_name: str,
    csv_path: str,
    device: torch.device,
    use_clean_physics: bool = True
) -> Dict[str, object]:
    """Loads pre-normalized GPU/CPU tensors and parameterized physics engine for a turbine class."""
    profile = EngineProfile.get_profile(profile_name)
    ds = MGTPINNDataset(csv_path, engine_profile=profile, is_train=True, use_clean_physics=use_clean_physics)
    return {
        "profile_name": profile_name,
        "profile": profile,
        "physics": AerothermalResidualEngine(engine_profile=profile).to(device),
        "lat_scale": profile.get_latent_scale_tensor(device=device),
        "hlth_scale": profile.get_health_scale_tensor(device=device),
        "z_norm": torch.from_numpy(ds.norm_z).to(device),
        "z_phys": torch.from_numpy(ds.phys_z).to(device),
        "latent_true": torch.from_numpy(ds.raw_latent).to(device),
        "health_true": torch.from_numpy(ds.raw_health).to(device),
    }


def _clone_shared_weights(model: DualHeadMGT_PINN) -> Dict[str, torch.Tensor]:
    """Clones trainable parameters while excluding EngineProfile-specific anchor buffers."""
    return {k: v.detach().clone() for k, v in model.named_parameters()}


def _load_shared_weights(model: DualHeadMGT_PINN, weights: Dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, v in model.named_parameters():
            v.copy_(weights[k])


def evaluate_task(
    model: DualHeadMGT_PINN,
    task: Dict[str, object],
    batch_indices: Optional[torch.Tensor] = None
) -> Tuple[float, float]:
    """Evaluates Latent MAPE (%) and Health MAE on a turbine task."""
    model.apply_engine_profile(task["profile"])
    model.eval()
    zn = task["z_norm"] if batch_indices is None else task["z_norm"][batch_indices]
    lt = task["latent_true"] if batch_indices is None else task["latent_true"][batch_indices]
    ht = task["health_true"] if batch_indices is None else task["health_true"][batch_indices]
    with torch.no_grad():
        lp, hp = model(zn)
        lat_mape = float(torch.mean(torch.abs((lp - lt) / (lt + 1e-6))) * 100.0)
        hlth_mae = float(torch.mean(torch.abs(hp - ht)))
    return lat_mape, hlth_mae


def select_stratified_indices(
    task: Dict[str, object],
    k: int,
    seed: int = 123,
    prefer_healthy: bool = False,
) -> torch.Tensor:
    """Selects K quantile-stratified support indices across electrical power P_elec."""
    z_phys = task["z_phys"]
    pelec = z_phys[:, 8].detach().cpu().numpy()
    if prefer_healthy and "health_true" in task:
        h_norm = torch.abs(task["health_true"]).sum(dim=1).detach().cpu().numpy()
        healthy_mask = np.where(h_norm < 1e-5)[0]
        if len(healthy_mask) >= k:
            order = healthy_mask[np.argsort(pelec[healthy_mask])]
        else:
            order = np.argsort(pelec)
    else:
        order = np.argsort(pelec)
    k_eff = min(k, len(order))
    bins = np.array_split(order, k_eff)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.choice(b)) for b in bins if len(b) > 0]
    return torch.tensor(chosen, dtype=torch.long, device=z_phys.device)


def inner_adapt(
    meta_model: DualHeadMGT_PINN,
    task: Dict[str, object],
    support_idx: torch.Tensor,
    inner_steps: int = 12,
    inner_lr: float = 3e-3,
    phys_weight: float = 0.05
) -> Tuple[DualHeadMGT_PINN, float]:
    """Performs K-shot inner-loop task adaptation using profile-specific DAE physics."""
    adapted = copy.deepcopy(meta_model)
    adapted.apply_engine_profile(task["profile"])
    adapted.train()

    opt = torch.optim.AdamW(adapted.parameters(), lr=inner_lr, weight_decay=1e-5)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=inner_steps, eta_min=inner_lr * 0.05)
        if inner_steps >= 30 else None
    )
    huber = nn.SmoothL1Loss(beta=0.05)

    zn = task["z_norm"][support_idx]
    zp = task["z_phys"][support_idx]
    lt = task["latent_true"][support_idx]
    ht = task["health_true"][support_idx]
    physics = task["physics"]
    lat_scale = task["lat_scale"]
    hlth_scale = task["hlth_scale"]

    last_loss = 0.0
    for _ in range(inner_steps):
        opt.zero_grad()
        lp, hp = adapted(zn)
        # Relative + scale-balanced latent loss aligned with MAPE across part-load & full-load
        rel_err = (lp - lt) / (lt.abs() + 1e-4)
        scale_err = (lp - lt) / lat_scale
        loss_lat = 0.7 * huber(rel_err, torch.zeros_like(rel_err)) + 0.3 * torch.mean(scale_err ** 2)
        loss_hlth = torch.mean(((hp - ht) / hlth_scale) ** 2) + 0.5 * torch.mean(torch.abs(hp - ht) / hlth_scale)
        res = physics(zp, lp, hp)
        loss_phys = sum(torch.mean(v ** 2) for v in res.values())
        loss = 2.0 * loss_lat + 2.0 * loss_hlth + phys_weight * loss_phys
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapted.parameters(), 1.0)
        opt.step()
        if scheduler is not None:
            scheduler.step()
        last_loss = float(loss.item())

    return adapted, last_loss


def train_meta_pinn(
    source_engines: List[str],
    meta_epochs: int = 120,
    shots: int = 32,
    inner_steps: int = 10,
    inner_lr: float = 3e-3,
    meta_lr: float = 0.15,
    phys_weight: float = 0.05,
    checkpoint_path: str = "artifacts/checkpoints/meta_pinn_init.pt",
    init_checkpoint: Optional[str] = "auto",
    device_str: Optional[str] = None
) -> Dict[str, object]:
    """Trains Meta-PINN initialization via Reptile across multiple MGT power scales."""
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[*] Initializing Meta-PINN Reptile Trainer on {device} across: {source_engines}", flush=True)

    tasks = {
        eng: _load_task_tensors(eng, DEFAULT_TASK_SPECS[eng][0], device=device)
        for eng in source_engines
    }

    meta_model = DualHeadMGT_PINN(in_features=9).to(device)
    resolved_init = None
    if init_checkpoint == "auto":
        default_init = "artifacts/checkpoints/best_mgt_pinn.pt"
        if os.path.exists(default_init):
            resolved_init = default_init
    elif init_checkpoint and os.path.exists(init_checkpoint):
        resolved_init = init_checkpoint

    if resolved_init is not None:
        meta_model.load_state_dict(torch.load(resolved_init, map_location=device, weights_only=True), strict=False)
        print(f"[+] Warm-started Meta-PINN trunk from pretrained manifold: {resolved_init}", flush=True)

    meta_weights = _clone_shared_weights(meta_model)

    rng = np.random.default_rng(42)
    t0 = time.time()
    history = []

    for ep in range(1, meta_epochs + 1):
        # Reptile step over all source power-scale tasks per meta-epoch
        delta_accum = {k: torch.zeros_like(v) for k, v in meta_weights.items()}
        ep_losses = []

        for eng in source_engines:
            task = tasks[eng]
            n_avail = task["z_norm"].size(0)
            k_shot = min(shots, n_avail)
            idx_np = rng.choice(n_avail, size=k_shot, replace=False)
            idx = torch.tensor(idx_np, dtype=torch.long, device=device)

            _load_shared_weights(meta_model, meta_weights)
            adapted, loss_val = inner_adapt(
                meta_model,
                task,
                support_idx=idx,
                inner_steps=inner_steps,
                inner_lr=inner_lr,
                phys_weight=phys_weight,
            )
            ep_losses.append(loss_val)

            with torch.no_grad():
                for k, p in adapted.named_parameters():
                    delta_accum[k] += (p.detach() - meta_weights[k])

        # Reptile outer update with linear decay on meta_lr
        cur_meta_lr = meta_lr * max(0.1, 1.0 - (ep - 1) / max(1, meta_epochs))
        n_tasks = float(len(source_engines))
        with torch.no_grad():
            for k in meta_weights:
                meta_weights[k] = meta_weights[k] + cur_meta_lr * (delta_accum[k] / n_tasks)

        _load_shared_weights(meta_model, meta_weights)

        if ep % max(1, meta_epochs // 6) == 0 or ep == meta_epochs:
            row = {"meta_epoch": ep, "mean_inner_loss": float(np.mean(ep_losses))}
            eval_str = []
            for eng in source_engines:
                mape, mae = evaluate_task(meta_model, tasks[eng])
                row[f"{eng}_zero_mape"] = mape
                eval_str.append(f"{eng}:{mape:.1f}%")
            history.append(row)
            print(
                f"Meta-Epoch {ep:03d}/{meta_epochs:03d} ({time.time()-t0:.1f}s) | "
                f"InnerLoss={row['mean_inner_loss']:.4f} | Zero-Shot MAPE: {' | '.join(eval_str)}",
                flush=True
            )

    os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
    torch.save(meta_model.state_dict(), checkpoint_path)
    print(f"[+] Saved Meta-PINN initialization checkpoint to: {checkpoint_path}", flush=True)
    return {"checkpoint_path": checkpoint_path, "history": history, "elapsed_sec": time.time() - t0}


def eval_few_shot_unseen(
    target_engine: str = "capstone_c200",
    checkpoint_path: str = "artifacts/checkpoints/meta_pinn_init.pt",
    shots_list: Tuple[int, ...] = (16, 32),
    adapt_steps: int = 80,
    adapt_lr: float = 3e-3,
    phys_weight: float = 0.05,
    report_path: str = "artifacts/meta_pinn_report.json",
    device_str: Optional[str] = None,
    compare_baselines: bool = False,
    transfer_checkpoint: str = "artifacts/checkpoints/best_mgt_pinn.pt"
) -> Dict[str, object]:
    """Evaluates zero-shot and K-shot adaptation on an unseen target engine power class."""
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_csv, test_csv = DEFAULT_TASK_SPECS[target_engine]

    support_pool = _load_task_tensors(target_engine, train_csv, device=device)
    query_task = _load_task_tensors(target_engine, test_csv, device=device)

    meta_model = DualHeadMGT_PINN(in_features=9).to(device)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Meta-PINN checkpoint not found: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    meta_model.load_state_dict(state_dict, strict=False)

    base_models: Dict[str, DualHeadMGT_PINN] = {"meta_pinn": meta_model}
    if compare_baselines:
        if os.path.exists(transfer_checkpoint):
            tr_model = DualHeadMGT_PINN(in_features=9).to(device)
            tr_model.load_state_dict(torch.load(transfer_checkpoint, map_location=device, weights_only=True), strict=False)
            base_models["direct_3kw_transfer"] = tr_model
        torch.manual_seed(42)
        base_models["from_scratch"] = DualHeadMGT_PINN(in_features=9).to(device)

    zero_mape, zero_mae = evaluate_task(meta_model, query_task)
    results = {
        "target_engine": target_engine,
        "checkpoint": checkpoint_path,
        "zero_shot": {"latent_mape_pct": zero_mape, "health_mae": zero_mae},
        "few_shot": {},
        "baseline_comparison": {} if compare_baselines else None,
    }

    print(f"\n=== FEW-SHOT ADAPTATION EVALUATION ON UNSEEN TARGET: {target_engine.upper()} ===")
    print(f"  Zero-Shot (Meta-PINN) -> Latent MAPE: {zero_mape:.2f}% | Health MAE: {zero_mae:.4f}")

    n_pool = support_pool["z_norm"].size(0)
    for k in shots_list:
        k_eff = min(k, n_pool)
        idx = select_stratified_indices(support_pool, k_eff, seed=123)
        adapted, _ = inner_adapt(
            meta_model,
            support_pool,
            support_idx=idx,
            inner_steps=adapt_steps,
            inner_lr=adapt_lr,
            phys_weight=phys_weight,
        )
        mape, mae = evaluate_task(adapted, query_task)
        results["few_shot"][f"{k_eff}_shot"] = {"latent_mape_pct": mape, "health_mae": mae, "adapt_steps": adapt_steps}
        print(f"  {k_eff:2d}-Shot [Meta-PINN]     -> Latent MAPE: {mape:.2f}% | Health MAE: {mae:.4f} ({adapt_steps} steps)")

        if compare_baselines:
            row_cmp = {"meta_pinn": {"latent_mape_pct": mape, "health_mae": mae}}
            for b_name, b_mdl in base_models.items():
                if b_name == "meta_pinn":
                    continue
                b_adp, _ = inner_adapt(
                    b_mdl,
                    support_pool,
                    support_idx=idx,
                    inner_steps=adapt_steps,
                    inner_lr=adapt_lr,
                    phys_weight=phys_weight,
                )
                b_mape, b_mae = evaluate_task(b_adp, query_task)
                row_cmp[b_name] = {"latent_mape_pct": b_mape, "health_mae": b_mae}
                print(f"  {k_eff:2d}-Shot [{b_name:19s}] -> Latent MAPE: {b_mape:.2f}% | Health MAE: {b_mae:.4f}")
            results["baseline_comparison"][f"{k_eff}_shot"] = row_cmp

    if results["baseline_comparison"] is None:
        results.pop("baseline_comparison")

    os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[+] Saved Meta-PINN evaluation report to: {report_path}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Scale Meta-PINN (Reptile) Training & Few-Shot Testing")
    parser.add_argument("--mode", choices=("train", "eval", "both"), default="both")
    parser.add_argument("--source-engines", nargs="+",
                        default=["mtt_enertwin", "capstone_c30", "capstone_c65", "turbec_t100"])
    parser.add_argument("--target-engine", type=str, default="capstone_c200")
    parser.add_argument("--meta-epochs", type=int, default=120)
    parser.add_argument("--shots", type=int, default=32)
    parser.add_argument("--shots-list", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--inner-steps", type=int, default=10)
    parser.add_argument("--adapt-steps", type=int, default=80)
    parser.add_argument("--inner-lr", type=float, default=3e-3)
    parser.add_argument("--meta-lr", type=float, default=0.15)
    parser.add_argument("--phys-weight", type=float, default=0.05)
    parser.add_argument("--checkpoint", type=str, default="artifacts/checkpoints/meta_pinn_init.pt")
    parser.add_argument("--init-checkpoint", type=str, default="auto",
                        help="Optional warm-start checkpoint ('auto' uses best_mgt_pinn.pt if present; '' for random init)")
    parser.add_argument("--compare-baselines", action="store_true",
                        help="Compare Meta-PINN vs 3 kWe Direct Transfer and From-Scratch at each K-shot")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.mode in ("train", "both"):
        train_meta_pinn(
            source_engines=args.source_engines,
            meta_epochs=args.meta_epochs,
            shots=args.shots,
            inner_steps=args.inner_steps,
            inner_lr=args.inner_lr,
            meta_lr=args.meta_lr,
            phys_weight=args.phys_weight,
            checkpoint_path=args.checkpoint,
            init_checkpoint=args.init_checkpoint if args.init_checkpoint else None,
            device_str=args.device,
        )
    if args.mode in ("eval", "both"):
        eval_few_shot_unseen(
            target_engine=args.target_engine,
            checkpoint_path=args.checkpoint,
            shots_list=tuple(args.shots_list),
            adapt_steps=args.adapt_steps,
            adapt_lr=args.inner_lr,
            phys_weight=args.phys_weight,
            device_str=args.device,
            compare_baselines=args.compare_baselines,
        )
