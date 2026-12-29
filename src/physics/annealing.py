"""Gradient-Normalized Learning Rate Annealing for Multi-Objective PINN Loss.

Implementation of the Wang et al. (2021) / Maddu et al. adaptive gradient balancing algorithm
with strict non-dimensional stability clamping:
  lambda_k = (1 - beta) * lambda_k + beta * clip(g_data / (g_k + epsilon), lambda_min, lambda_max)
"""
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn


class GradientAnnealer:
    """Dynamically balances data regression gradients against 5 aerothermal DAE loss gradients
    with strict Wang et al. (2021) bounded stability constraints."""
    
    def __init__(
        self,
        beta: float = 0.9,
        epsilon: float = 1e-6,
        lambda_min: float = 0.05,
        lambda_max: float = 10.0,
        keys: Optional[List[str]] = None
    ):
        self.beta = beta
        self.epsilon = epsilon
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        if keys is None:
            self.keys = ["R_comp", "R_recup", "R_comb_turb", "R_shaft", "L_bounds"]
        else:
            self.keys = keys
            
        # Initial weights initialized to unity
        self.weights: Dict[str, float] = {k: 1.0 for k in self.keys}

    def compute_gradient_norm(self, loss: torch.Tensor, params: List[torch.Tensor]) -> float:
        """Computes Euclidean L2 norm of gradient with respect to parameter list."""
        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True
        )
        total_sq = 0.0
        for g in grads:
            if g is not None:
                total_sq += torch.sum(g ** 2).item()
        return total_sq ** 0.5

    def update_weights(
        self,
        loss_data: torch.Tensor,
        residual_losses: Dict[str, torch.Tensor],
        shared_parameters: List[torch.Tensor]
    ) -> Dict[str, float]:
        """Calculates gradient norms and updates adaptive loss weights via exponential moving average.
        
        Args:
            loss_data: Supervised data loss scalar
            residual_losses: Dict of physics residual scalar losses
            shared_parameters: Network parameters (e.g. shared trunk weights)
            
        Returns:
            Dict of updated float weights for each physics residual bounded within [lambda_min, lambda_max]
        """
        if not shared_parameters:
            return self.weights

        # 1. Compute L2 norm of data loss gradient
        g_data = self.compute_gradient_norm(loss_data, shared_parameters)

        # 2. Compute L2 norm of each physics loss gradient
        g_norms = {}
        for k in self.keys:
            if k in residual_losses:
                g_k = self.compute_gradient_norm(residual_losses[k], shared_parameters)
                g_norms[k] = g_k
            else:
                g_norms[k] = 1.0

        # 3. Update weights using exponential moving average with strict physical clamping
        for k in self.keys:
            if k in g_norms:
                target_lambda = g_data / (g_norms[k] + self.epsilon)
                # Strict clamping prevents vanishing denominator blowups when residuals approach machine precision
                target_lambda = float(np.clip(target_lambda, self.lambda_min, self.lambda_max))
                self.weights[k] = float((1.0 - self.beta) * self.weights[k] + self.beta * target_lambda)

        return self.weights

    def get_weighted_physics_loss(self, residual_losses: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Computes scalar weighted physics loss with bounded multipliers."""
        total_phys = torch.tensor(0.0, device=next(iter(residual_losses.values())).device)
        for k, loss_val in residual_losses.items():
            w = self.weights.get(k, 1.0)
            total_phys = total_phys + w * loss_val
        return total_phys
