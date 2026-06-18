import torch
import numpy as np
from typing import Tuple

from ..core.base_sde import BaseSDE


class VariancePreservingSDE(BaseSDE):
    """
    Variance Preserving SDE with linear beta schedule.
    Forward SDE: dx = -0.5 * beta(t) * x * dt + sqrt(beta(t)) * dW
    """

    def __init__(self, beta_min: float, beta_max: float) -> None:
        """
        Args:
            beta_min: Minimum beta value at t=0
            beta_max: Maximum beta value at t=1
        """
        self.beta_min = beta_min
        self.beta_max = beta_max

    def beta(self, t: torch.Tensor) -> torch.Tensor:
        """Linear beta schedule from beta_min to beta_max."""
        return self.beta_min + t * (self.beta_max - self.beta_min)
    
    def variance(self, t: torch.Tensor) -> torch.Tensor:
        """Marginal variance at time t."""
        return 1 - torch.exp(-1/2 * t**2 * (self.beta_max - self.beta_min) - t * self.beta_min)

    def drift(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Drift: f(x,t) = -0.5 * beta(t) * x"""
        beta_t = self.beta(t)
        return -1/2 * beta_t * x

    def diffusion(self, t: torch.Tensor) -> torch.Tensor:
        """Diffusion: g(t) = sqrt(beta(t))"""
        beta_t = self.beta(t)
        return torch.sqrt(beta_t)

    def lambda_t(self, t: torch.Tensor) -> torch.Tensor:
        """Weighting function for loss: variance at time t."""
        return self.variance(t)

    def marginal_prob(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mean and std of p_t(x_t|x_0) for VP-SDE."""
        log_mean_coeff = -1/4 * t**2 * (self.beta_max - self.beta_min) - 1/2 * t * self.beta_min
        mean_coef = torch.exp(log_mean_coeff).unsqueeze(-1)
        std = torch.sqrt(self.variance(t)).unsqueeze(-1)
        return mean_coef, std

    def log_prior(self, x: torch.Tensor, data_dim: int) -> torch.Tensor:
        """Log probability of standard Gaussian prior N(0, I)."""
        log_p = -0.5 * data_dim * np.log(2 * np.pi) - 0.5 * (x ** 2).sum(dim=1)
        return log_p
    