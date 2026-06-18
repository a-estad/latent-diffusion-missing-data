import torch
import torch.nn as nn
import logging
from typing import Optional, Tuple

from ..core.base_ddpm import BaseDDPM
from ..core.base_sde import BaseSDE

logger = logging.getLogger(__name__)


class ScoreBasedDDPM(BaseDDPM):
    """Continuous-time DDPM using SDE formulation. Supports both SDE and ODE sampling."""

    def __init__(self, network: nn.Module, T: int, sde: BaseSDE, tau: float, **kwargs) -> None:
        """
        Args:
            network: Neural network for score prediction
            T: Number of discretization steps for sampling
            sde: SDE instance (VP-SDE or VE-SDE)
            tau: Minimum time value to avoid singularities (e.g., 1e-3 or 1e-5)
        """
        super().__init__(network, T=T, **kwargs)
        self.sde = sde
        self.tau = tau

    def loss(self, x: torch.Tensor, mask: torch.Tensor, 
             latent_shape: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        """Compute weighted score matching loss on observed dimensions only."""
        batch_size = x.shape[0]

        if latent_shape is None: # Latent shape is not none in the case of latent diffusion
            latent_shape = x.shape

        t = self.tau + (1 - self.tau) * torch.rand(batch_size, device=x.device) # Sample random time from [tau, 1]
        eps = torch.randn_like(x) 
        mean_coef, std = self.sde.marginal_prob(t)
        x_t = (mean_coef * x + std * eps) * mask # Add noise according to SDE at time t, only on observed dimensions
        
        s_theta = self.network(x_t.view(latent_shape), t.unsqueeze(-1)).view(x.shape)
        lambda_t = self.sde.lambda_t(t)
        loss = lambda_t * ((s_theta + eps/std)**2 * mask).sum(dim=1) / mask.sum(dim=1)

        return loss

    def sample(self, strategy: str, shape: Tuple[int, ...], 
               latent_shape: Optional[Tuple[int, ...]] = None, 
               device: Optional[torch.device] = None) -> torch.Tensor:
        """Generate samples using specified strategy ('sde' or 'ode')."""
        if strategy == "sde":
            return self.sde_sample(shape, latent_shape=latent_shape, device=device)
        elif strategy == "ode":
            return self.ode_sample(shape, latent_shape=latent_shape, device=device)
        else:
            raise ValueError(f"Unknown sampling strategy: {strategy}")

    def sde_sample(self, shape: Tuple[int, ...], 
                   latent_shape: Optional[Tuple[int, ...]] = None, 
                   device: Optional[torch.device] = None) -> torch.Tensor:
        """Generate samples using Euler-Maruyama discretization of reverse SDE."""
        batch_size = shape[0]

        if latent_shape is None:
            latent_shape = shape
        
        if device is None:
            device = next(self.parameters()).device
        
        dt = (1 - self.tau) / self.T # Time discretization
        x_t = torch.randn(shape, device=device) # Start from noise

        # Reverse SDE using Euler-Maruyama
        for i in range(self.T - 1, -1, -1): # T steps to reach t=tau
            t_tensor = torch.full((batch_size, 1), self.tau + (i + 1) * dt, device=device)
            s_theta = self.network(x_t.view(latent_shape), t_tensor).view(x_t.shape)

            # If i == 0, no noise is added, as we reach t=tau
            dW = torch.sqrt(torch.tensor(dt, device=device)) * torch.randn_like(x_t) if i > 0 else torch.zeros_like(x_t)
            drift, diffusion = self.sde.reverse_sde(x_t, t_tensor, s_theta, dW)
            x_t = x_t - drift * dt + diffusion

        return x_t
    
    def ode_sample(self, shape: Tuple[int, ...], 
                   latent_shape: Optional[Tuple[int, ...]] = None, 
                   device: Optional[torch.device] = None) -> torch.Tensor:
        """Generate samples by solving probability flow ODE."""
        batch_size = shape[0]

        if latent_shape is None:
            latent_shape = shape

        if device is None:
            device = next(self.parameters()).device

        dt = (1 - self.tau) / self.T # Time discretization
        x_t = torch.randn(shape, device=device) # Start from noise

        # Probability flow ODE integration
        for i in range(self.T - 1, -1, -1): # T steps to reach t=tau
            t_tensor = torch.full((batch_size, 1), self.tau + (i + 1) * dt, device=device)
            s_theta = self.network(x_t.view(latent_shape), t_tensor).view(x_t.shape)
            drift = self.sde.probability_flow_ode(x_t, t_tensor, s_theta)

            x_t = x_t - drift * dt 

        return x_t
    
    def impute(self, x: torch.Tensor, mask: torch.Tensor, method: str,
               guidance_weight: float = 1.0, latent_shape: Optional[Tuple[int, ...]] = None, 
               device: Optional[torch.device] = None) -> torch.Tensor:
        if method == "guidance":
            return self.impute_guidance(x, mask, guidance_weight, device=device)
        elif method == "replacement":
            return self.impute_replacement(x, mask, latent_shape=latent_shape, device=device)
        else:
            raise ValueError(f"Unknown imputation method: {method}")

    def impute_replacement(self, x: torch.Tensor, mask: torch.Tensor, 
                           latent_shape: Optional[Tuple[int, ...]] = None, 
                           device: Optional[torch.device] = None) -> torch.Tensor:
        """Impute missing data using conditional sampling."""
        batch_size = x.shape[0]

        if latent_shape is None:
            latent_shape = x.shape

        if device is None:
            device = next(self.parameters()).device

        dt = (1 - self.tau) / self.T # Time discretization
        x_t = torch.randn_like(x, device=device) # Start from noise

        for i in range(self.T - 1, -1, -1): # T+1 steps to reach t=tau
            t_tensor = torch.full((batch_size, 1), self.tau + (i + 1) * dt, device=device)

            # Sample noisy observations from forward process
            eps = torch.randn_like(x) # Sample noise
            mean_coef, std = self.sde.marginal_prob(t_tensor) # SDE transition kernel parameters
            x_obs = mean_coef.squeeze(1) * x + std.squeeze(1) * eps

            x_t = mask * x_obs + (1 - mask) * x_t # Replace observed dimensions

            s_theta = self.network(x_t.view(latent_shape), t_tensor).view(x_t.shape)

            dW = torch.sqrt(torch.tensor(dt, device=device)) * torch.randn_like(x_t) if i >= 0 else torch.zeros_like(x_t)
            drift, diffusion = self.sde.reverse_sde(x_t, t_tensor, s_theta, dW)
            x_t = x_t - drift * dt + diffusion

        return x_t
    
    def impute_guidance(self, x: torch.Tensor, mask: torch.Tensor, guidance_weight: float, 
               device: Optional[torch.device] = None) -> torch.Tensor:
        """Impute missing data in x given mask using classifier guidance."""
        batch_size = x.shape[0]

        if device is None:
            device = next(self.parameters()).device

        x_img = x.view(batch_size, 1, 28, 28)
        x_t = torch.randn((batch_size, 1, 28, 28), device=device)

        dt = (1 - self.tau) / self.T

        for i in range(self.T - 1, -1, -1):
            t_tensor = torch.full((batch_size, 1), self.tau + (i + 1) * dt, device=device)
            s_theta = self.network(x_t, t_tensor)
            mean_coef, std = self.sde.marginal_prob(t_tensor)
            mean_coef = mean_coef.view(batch_size, 1, 1, 1)
            std = std.view(batch_size, 1, 1, 1)

            with torch.enable_grad():
                x_t = x_t.detach().requires_grad_(True)
                x_denoised = (x_t + std**2 * s_theta) / mean_coef # Tweedie estimate of x_0

                loss = ((x_img - x_denoised) ** 2 * mask.reshape_as(x_denoised)).mean()
                grad = torch.autograd.grad(loss, x_t)[0]

            grad_norm = grad.norm() + 1e-8
            score_norm = s_theta.norm()
            normalized_grad = grad * (score_norm / grad_norm)
            if i % 100 == 0:
                logger.debug(f"Step {i}, guidance loss: {loss.item():.4f}")
                logger.debug(f"grad scale: {normalized_grad.norm().item()/grad.norm().item():.4f}")
            s_theta_guided = s_theta - guidance_weight * normalized_grad

            # Flatten for SDE operations
            x_t_flat = x_t.view(batch_size, -1)
            s_theta_flat = s_theta_guided.view(batch_size, -1)
            dW_flat = torch.sqrt(torch.tensor(dt, device=device)) * torch.randn_like(x_t_flat) if i > 0 else torch.zeros_like(x_t_flat)

            drift, diffusion = self.sde.reverse_sde(x_t_flat, t_tensor, s_theta_flat, dW_flat)
            x_t_flat = x_t_flat - drift * dt + diffusion

            x_t = x_t_flat.view(batch_size, 1, 28, 28)

        return x_t.view(batch_size, -1).detach()
