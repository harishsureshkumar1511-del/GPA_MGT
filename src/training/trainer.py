"""Two-Stage Optimization Training Harness (AdamW Pretraining + L-BFGS Fine-Tuning).

Orchestrates multi-objective PINN training on local NVIDIA RTX 3060 CUDA GPU:
  Phase 1: AdamW pre-training with dynamic Gradient-Normalized Learning Rate Annealing.
  Phase 2: L-BFGS second-order optimization for fine aerothermal physics closure.
"""
from typing import Any, Dict, List, Optional, Tuple, Union
import os
import sys
import time
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.models.pinn_dae import DualHeadMGT_PINN
from src.physics.residuals import AerothermalResidualEngine
from src.physics.annealing import GradientAnnealer
from src.data_generator.lhs_sampler import ResidualAdaptiveSampler
from .dataset import MGTPINNDataset


class PINNTrainer:
    """Orchestrates two-phase PINN-DAE training on NVIDIA RTX 3060 CUDA hardware."""

    def __init__(
        self,
        config_path: str = "config/model_config.yaml",
        train_csv: str = "data/synthetic/MGT_PINN_Train.csv",
        test_csv: str = "data/synthetic/MGT_PINN_Test.csv",
        checkpoint_dir: str = "artifacts/checkpoints",
        engine_profile: Optional[Union[Any, str]] = None,
        device: Optional[str] = None,
        anneal_interval: int = 5,
        batch_size: Optional[int] = None,
        lr: Optional[float] = None,
        rad_interval: int = 0,
        rad_k: float = 1.0,
        rad_c: float = 1.0,
        clean_physics: bool = False,
        latent_weight: float = 0.5,
        health_weight: float = 0.5,
        zero_channel_weight: float = 0.0,
        physics_scale: float = 1.0,
        warmup_epochs: int = 0
    ):
        self.config_path = config_path
        self.checkpoint_dir = checkpoint_dir
        self.anneal_interval = max(1, anneal_interval)
        self.rad_interval = max(0, int(rad_interval))
        self.rad_sampler = ResidualAdaptiveSampler(k=rad_k, c=rad_c) if self.rad_interval > 0 else None
        self.clean_physics = clean_physics
        self.latent_weight = float(latent_weight)
        self.health_weight = float(health_weight)
        self.zero_channel_weight = float(zero_channel_weight)
        self.physics_scale = float(physics_scale)
        self.warmup_epochs = max(0, int(warmup_epochs))
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        # 1. Device selection
        if device is not None:
            dev_str = str(device).lower()
            if "cuda" in dev_str and not torch.cuda.is_available():
                print(f"[!] WARNING: Device '{device}' requested, but PyTorch in '{sys.executable}' does not have CUDA enabled.")
                print(f"[*] TIP: To train on your NVIDIA RTX 3060, run using the CUDA virtual environment:")
                print(f"[*]      .\\.venv_cuda\\Scripts\\python.exe -m src.training.trainer ...")
                print(f"[*] Automatically falling back to CPU for execution.\n")
                self.device = torch.device("cpu")
            else:
                self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 2. Load Configuration
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)

        train_cfg = self.config.get("training", {})
        self.batch_size = batch_size if batch_size is not None else train_cfg.get("batch_size", 256)
        self.lr_adamw = float(lr) if lr is not None else float(train_cfg.get("learning_rate_adamw", 1e-3))
        self.weight_decay = float(train_cfg.get("weight_decay", 1e-5))
        self.epochs_phase1 = train_cfg.get("epochs_phase1_adamw", 150)
        self.epochs_phase2 = train_cfg.get("epochs_phase2_lbfgs", 50)
        self.lbfgs_lr = float(train_cfg.get("lbfgs_lr", 1.0))
        self.lbfgs_max_iter = train_cfg.get("lbfgs_max_iter", 20)

        # 3. Datasets and DataLoaders
        self.train_dataset = MGTPINNDataset(
            train_csv,
            engine_profile=engine_profile,
            is_train=True,
            use_clean_physics=self.clean_physics
        )
        stats = self.train_dataset.get_normalization_stats()
        self.engine_profile = self.train_dataset.engine_profile
        self.test_dataset = MGTPINNDataset(test_csv, engine_profile=self.engine_profile, is_train=False, stats=stats)

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=min(self.batch_size, len(self.train_dataset)),
            shuffle=True,
            drop_last=False
        )
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=min(self.batch_size, len(self.test_dataset)),
            shuffle=False
        )

        # 4. Neural Architecture and Physics Engines
        in_dim = 9 # Extended 9-channel observable vector
        self.model = DualHeadMGT_PINN(in_features=in_dim, engine_profile=self.engine_profile).to(self.device)
        self.physics = AerothermalResidualEngine(engine_profile=self.engine_profile).to(self.device)
        self.annealer = GradientAnnealer(
            beta=train_cfg.get("annealing", {}).get("beta", 0.9),
            epsilon=float(train_cfg.get("annealing", {}).get("epsilon", 1e-6)),
            lambda_min=0.05,
            lambda_max=10.0
        )

        # 5. Non-Dimensional Normalization Scales
        self.latent_scale = self.engine_profile.get_latent_scale_tensor(device=self.device)
        self.health_scale = self.engine_profile.get_health_scale_tensor(device=self.device)

    def compute_losses(
        self,
        batch: Dict[str, torch.Tensor],
        fixed_physics_weights: Optional[Dict[str, float]] = None,
        compute_physics: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Computes supervised data loss, physics residual losses, and weighted total loss.
        
        Strict Non-Dimensionalization:
          - Both latent states and component health vectors are scaled to relative dimensionless errors.
          - Eliminates the (1330 / 0.05)^2 = 7 x 10^8 loss disparity.
        """
        z_norm = batch["z_norm"].to(self.device)
        z_phys = batch["z_phys"].to(self.device)
        latent_true = batch["latent_true"].to(self.device)
        health_true = batch["health_true"].to(self.device)

        # Forward pass through dual-head PINN
        latent_pred, health_pred = self.model(z_norm)

        # 1. Supervised Data Regression Losses (Strictly Dimensionless Unit Scaling)
        # Fractional relative error on latent states: (y_hat - y) / y_ref
        lat_norm_err = (latent_pred - latent_true) / self.latent_scale
        loss_lat = torch.mean(lat_norm_err ** 2)

        # Fractional relative error on component degradation: (x_hat - x) / x_envelope
        health_norm_err = (health_pred - health_true) / self.health_scale
        if self.zero_channel_weight > 0.0:
            is_zero = (torch.abs(health_true) < 1e-6).float()
            loss_health = torch.mean((1.0 + self.zero_channel_weight * is_zero) * (health_norm_err ** 2))
        else:
            loss_health = torch.mean(health_norm_err ** 2)

        loss_data = self.latent_weight * loss_lat + self.health_weight * loss_health

        if not compute_physics:
            return loss_data, loss_data, {}

        # 2. Unsupervised Aerothermal DAE Physics Residuals
        res_dict = self.physics(z_phys, latent_pred, health_pred)
        res_losses = {k: torch.mean(v ** 2) for k, v in res_dict.items()}

        # 3. Dynamic Bounded Annealed or Fixed Physics Weighting
        if fixed_physics_weights is not None:
            phys_loss = sum(w * res_losses[k] for k, w in fixed_physics_weights.items() if k in res_losses)
            total_loss = loss_data + self.physics_scale * phys_loss
        else:
            total_loss = loss_data + self.physics_scale * self.annealer.get_weighted_physics_loss(res_losses)

        return total_loss, loss_data, res_losses

    def train_epoch_adamw(
        self,
        optimizer: torch.optim.Optimizer,
        compute_physics: bool = True,
        loader: Optional[DataLoader] = None,
        fixed_physics_weights: Optional[Dict[str, float]] = None
    ) -> Tuple[float, float, float]:
        """Runs one AdamW training epoch with optional gradient-annealed physics closure."""
        self.model.train()
        total_loss_accum = 0.0
        data_loss_accum = 0.0
        phys_loss_accum = 0.0
        active_loader = loader if loader is not None else self.train_loader

        for batch_idx, batch in enumerate(active_loader):
            optimizer.zero_grad()
            total_loss, loss_data, res_losses = self.compute_losses(
                batch,
                fixed_physics_weights=fixed_physics_weights,
                compute_physics=compute_physics
            )

            total_loss.backward(retain_graph=(compute_physics and fixed_physics_weights is None and batch_idx % self.anneal_interval == 0))

            if compute_physics and fixed_physics_weights is None and batch_idx % self.anneal_interval == 0:
                shared_params = list(self.model.trunk.parameters())
                self.annealer.update_weights(loss_data, res_losses, shared_params)

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss_accum += total_loss.item()
            data_loss_accum += loss_data.item()
            phys_loss_accum += sum(v.item() for v in res_losses.values()) if res_losses else 0.0

        n_batches = max(1, len(active_loader))
        return total_loss_accum / n_batches, data_loss_accum / n_batches, phys_loss_accum / n_batches

    def evaluate(self) -> Dict[str, float]:
        """Evaluates model performance on test set."""
        self.model.eval()
        lat_mape_accum = 0.0
        health_mae_accum = 0.0
        n_samples = 0

        with torch.no_grad():
            for batch in self.test_loader:
                z_norm = batch["z_norm"].to(self.device)
                latent_true = batch["latent_true"].to(self.device)
                health_true = batch["health_true"].to(self.device)

                latent_pred, health_pred = self.model(z_norm)
                
                # MAPE on latent states
                lat_mape = torch.mean(torch.abs((latent_pred - latent_true) / (latent_true + 1e-6))) * 100.0
                health_mae = torch.mean(torch.abs(health_pred - health_true))

                b_sz = z_norm.size(0)
                lat_mape_accum += lat_mape.item() * b_sz
                health_mae_accum += health_mae.item() * b_sz
                n_samples += b_sz

        total = max(1, n_samples)
        return {
            "latent_mape_pct": lat_mape_accum / total,
            "health_mae": health_mae_accum / total,
        }

    def update_rad_sampler(self) -> None:
        """Evaluates per-sample physics residuals and updates train_loader with RAD weights (Wu et al., 2023)."""
        if self.rad_sampler is None:
            return
        self.model.eval()
        eval_loader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=False)
        all_res = []
        with torch.no_grad():
            for batch in eval_loader:
                z_norm = batch["z_norm"].to(self.device)
                z_phys = batch["z_phys"].to(self.device)
                latent_pred, health_pred = self.model(z_norm)
                res_dict = self.physics(z_phys, latent_pred, health_pred)
                # Aggregate per-sample L2 physics residual magnitude
                sample_res = torch.zeros(z_norm.size(0), device=self.device)
                for v in res_dict.values():
                    sample_res = sample_res + torch.sum(v ** 2, dim=-1)
                all_res.append(torch.sqrt(sample_res + 1e-12).cpu())

        residuals_np = torch.cat(all_res, dim=0).numpy()
        probs = self.rad_sampler.compute_sampling_weights(residuals_np)
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(probs).double(),
            num_samples=len(self.train_dataset),
            replacement=True
        )
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=min(self.batch_size, len(self.train_dataset)),
            sampler=sampler,
            drop_last=False
        )

    def train(
        self,
        max_epochs: Optional[int] = None,
        max_epochs_lbfgs: Optional[int] = None
    ) -> Dict[str, list]:
        """Executes complete training routine (Phase 1 AdamW + Phase 2 L-BFGS)."""
        epochs = max_epochs if max_epochs is not None else self.epochs_phase1
        epochs_lbfgs = max_epochs_lbfgs if max_epochs_lbfgs is not None else self.epochs_phase2
        
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr_adamw,
            weight_decay=self.weight_decay
        )

        history = {"total_loss": [], "data_loss": [], "physics_loss": [], "eval_mape": []}
        best_score = float("inf")
        best_mape = float("inf")

        log_rows = []
        log_csv_path = os.path.join(os.path.dirname(self.checkpoint_dir), "training_log.csv")

        total_adamw_steps = self.warmup_epochs + epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_adamw_steps))

        # --- Optional Fast Supervised Warmup (no NASA Newton inversion loop) ---
        if self.warmup_epochs > 0:
            warmup_loader = DataLoader(
                self.train_dataset,
                batch_size=min(512, len(self.train_dataset)),
                shuffle=True,
                drop_last=False
            )
            print(f"[*] Starting Supervised Warmup ({self.warmup_epochs} epochs) on {self.device}...", flush=True)
            for ep in range(1, self.warmup_epochs + 1):
                t_loss, d_loss, p_loss = self.train_epoch_adamw(optimizer, compute_physics=False, loader=warmup_loader)
                scheduler.step()
                history["total_loss"].append(t_loss)
                history["data_loss"].append(d_loss)
                history["physics_loss"].append(p_loss)
                eval_mape, eval_mae = None, None
                if ep % 20 == 0 or ep == self.warmup_epochs:
                    metrics = self.evaluate()
                    eval_mape = metrics["latent_mape_pct"]
                    eval_mae = metrics["health_mae"]
                    composite_score = eval_mape * 0.1 + eval_mae * 10.0
                    history["eval_mape"].append(eval_mape)
                    print(f"Warmup {ep:03d}/{self.warmup_epochs:03d} | Loss: {t_loss:.4f} | Latent MAPE: {eval_mape:.2f}% | Health MAE: {eval_mae:.4f}", flush=True)
                    if composite_score < best_score:
                        best_score = composite_score
                        best_mape = eval_mape
                        torch.save(self.model.state_dict(), os.path.join(self.checkpoint_dir, "best_mgt_pinn.pt"))
                log_rows.append({
                    "phase": "Warmup",
                    "epoch": ep,
                    "total_loss": t_loss,
                    "data_loss": d_loss,
                    "physics_loss": p_loss,
                    "eval_mape_pct": eval_mape,
                    "eval_health_mae": eval_mae
                })

        # --- Phase 1: AdamW Physics-Guided PINN Training ---
        print(f"[*] Starting Phase 1 AdamW PINN Closure ({epochs} epochs) on {self.device}...", flush=True)
        fixed_unit_weights = {k: 1.0 for k in ["R_comp", "R_recup", "R_comb_turb", "R_shaft", "L_bounds"]} if self.physics_scale < 0.5 else None
        for ep in range(1, epochs + 1):
            if self.rad_interval > 0 and ep > 1 and (ep - 1) % self.rad_interval == 0:
                self.update_rad_sampler()
            t_loss, d_loss, p_loss = self.train_epoch_adamw(
                optimizer,
                compute_physics=True,
                fixed_physics_weights=fixed_unit_weights
            )
            scheduler.step()
            history["total_loss"].append(t_loss)
            history["data_loss"].append(d_loss)
            history["physics_loss"].append(p_loss)

            eval_mape, eval_mae = None, None
            if ep % 5 == 0 or ep == 1 or ep == epochs:
                metrics = self.evaluate()
                eval_mape = metrics["latent_mape_pct"]
                eval_mae = metrics["health_mae"]
                composite_score = eval_mape * 0.1 + eval_mae * 10.0
                history["eval_mape"].append(eval_mape)
                print(f"Epoch {ep:03d}/{epochs:03d} | Loss: {t_loss:.4f} (Data: {d_loss:.6f}, Phys: {p_loss:.4f}) | Latent MAPE: {eval_mape:.2f}% | Health MAE: {eval_mae:.4f}", flush=True)
                
                if composite_score < best_score:
                    best_score = composite_score
                    best_mape = eval_mape
                    ckpt_path = os.path.join(self.checkpoint_dir, "best_mgt_pinn.pt")
                    torch.save(self.model.state_dict(), ckpt_path)

            log_rows.append({
                "phase": "AdamW",
                "epoch": ep,
                "total_loss": t_loss,
                "data_loss": d_loss,
                "physics_loss": p_loss,
                "eval_mape_pct": eval_mape,
                "eval_health_mae": eval_mae
            })

        # --- Phase 2: L-BFGS Second-Order Fine-Tuning ---
        if epochs_lbfgs > 0 and len(self.train_dataset) > 0:
            print(f"[*] Starting Phase 2 L-BFGS Fine-Tuning ({epochs_lbfgs} iterations) on {self.device}...")
            # Freeze adaptive weights so the objective landscape remains completely stationary for quasi-Newton Hessian convergence
            frozen_physics_weights = {k: float(v) for k, v in self.annealer.weights.items()}
            print(f"[*] Frozen Physics Loss Multipliers for L-BFGS: {frozen_physics_weights}")

            lbfgs_optimizer = torch.optim.LBFGS(
                self.model.parameters(),
                lr=self.lbfgs_lr,
                max_iter=self.lbfgs_max_iter,
                line_search_fn="strong_wolfe"
            )

            # Fixed representative batch for L-BFGS (deterministic objective across line search evaluations)
            lbfgs_batch_size = min(2048, len(self.train_dataset))
            lbfgs_loader = DataLoader(self.train_dataset, batch_size=lbfgs_batch_size, shuffle=False)
            lbfgs_batch = next(iter(lbfgs_loader))

            for ep in range(1, epochs_lbfgs + 1):
                def closure():
                    lbfgs_optimizer.zero_grad()
                    total_loss, _, _ = self.compute_losses(lbfgs_batch, fixed_physics_weights=frozen_physics_weights)
                    total_loss.backward()
                    return total_loss

                loss_val = lbfgs_optimizer.step(closure)
                loss_item = loss_val.item() if isinstance(loss_val, torch.Tensor) else float(loss_val)
                history["total_loss"].append(loss_item)

                eval_mape, eval_mae = None, None
                if ep % 5 == 0 or ep == 1 or ep == epochs_lbfgs:
                    metrics = self.evaluate()
                    eval_mape = metrics["latent_mape_pct"]
                    eval_mae = metrics["health_mae"]
                    composite_score = eval_mape * 0.1 + eval_mae * 10.0
                    history["eval_mape"].append(eval_mape)
                    print(f"L-BFGS Iter {ep:02d}/{epochs_lbfgs:02d} | Loss: {loss_item:.6f} | Latent MAPE: {eval_mape:.2f}% | Health MAE: {eval_mae:.4f}")
                    if composite_score < best_score:
                        best_score = composite_score
                        best_mape = eval_mape
                        ckpt_path = os.path.join(self.checkpoint_dir, "best_mgt_pinn.pt")
                        torch.save(self.model.state_dict(), ckpt_path)

                log_rows.append({
                    "phase": "L-BFGS",
                    "epoch": ep,
                    "total_loss": loss_item,
                    "data_loss": None,
                    "physics_loss": None,
                    "eval_mape_pct": eval_mape,
                    "eval_health_mae": eval_mae
                })

        # Save training log to CSV
        try:
            import pandas as pd
            pd.DataFrame(log_rows).to_csv(log_csv_path, index=False)
            print(f"[+] Training log saved to {log_csv_path}")
        except Exception as e:
            print(f"[!] Warning: failed to save training log: {e}")

        final_ckpt = os.path.join(self.checkpoint_dir, "final_mgt_pinn.pt")
        torch.save(self.model.state_dict(), final_ckpt)
        print(f"[+] Training completed. Best Latent MAPE: {best_mape:.2f}%. Model saved to {self.checkpoint_dir}/best_mgt_pinn.pt")
        return history


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MGT PINN Production Training Harness")
    parser.add_argument("--train-csv", type=str, default="data/synthetic/MGT_PINN_Train.csv")
    parser.add_argument("--test-csv", type=str, default="data/synthetic/MGT_PINN_Test.csv")
    parser.add_argument("--config", type=str, default="config/model_config.yaml")
    parser.add_argument("--checkpoint-dir", type=str, default="artifacts/checkpoints")
    parser.add_argument("--engine-profile", type=str, default=None, help="Engine profile name ('mtt_enertwin', 'turbec_t100') or YAML path")
    parser.add_argument("--epochs", "--epochs-adamw", dest="epochs_adamw", type=int, default=50, help="Epochs for Phase 1 AdamW pretraining")
    parser.add_argument("--lbfgs-epochs", "--epochs-lbfgs", dest="epochs_lbfgs", type=int, default=20, help="Iterations for Phase 2 L-BFGS fine-tuning")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size for training DataLoader")
    parser.add_argument("--lr", type=float, default=None, help="Initial learning rate for AdamW optimizer")
    parser.add_argument("--anneal-interval", type=int, default=5, help="Epoch interval between gradient annealing updates")
    parser.add_argument("--rad-interval", type=int, default=0, help="Epoch interval for Residual-Based Adaptive Sampling (0 = disabled)")
    parser.add_argument("--device", type=str, default=None, help="Device to execute training on (cpu, cuda, cuda:0)")
    parser.add_argument("--warmup-epochs", type=int, default=0, help="Fast supervised warmup epochs prior to physics closure")
    parser.add_argument("--clean-physics", action="store_true", help="Evaluate physics residuals against noise-free Truth_* targets when present")
    parser.add_argument("--latent-weight", type=float, default=0.5, help="Weight on normalized latent regression loss")
    parser.add_argument("--health-weight", type=float, default=0.5, help="Weight on normalized health regression loss")
    parser.add_argument("--zero-channel-weight", type=float, default=0.0, help="Extra penalty weight on zero degradation channels")
    parser.add_argument("--physics-scale", type=float, default=1.0, help="Global scale factor on unsupervised DAE physics loss")
    args = parser.parse_args()

    trainer = PINNTrainer(
        config_path=args.config,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        checkpoint_dir=args.checkpoint_dir,
        engine_profile=args.engine_profile,
        device=args.device,
        anneal_interval=args.anneal_interval,
        batch_size=args.batch_size,
        lr=args.lr,
        rad_interval=args.rad_interval,
        clean_physics=args.clean_physics,
        latent_weight=args.latent_weight,
        health_weight=args.health_weight,
        zero_channel_weight=args.zero_channel_weight,
        physics_scale=args.physics_scale,
        warmup_epochs=args.warmup_epochs
    )
    trainer.train(max_epochs=args.epochs_adamw, max_epochs_lbfgs=args.epochs_lbfgs)
