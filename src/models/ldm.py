import logging
import torch
from typing import Tuple, Optional
import os
from omegaconf import OmegaConf
from hydra.utils import instantiate

from ..core.base_ddpm import BaseDDPM

logger = logging.getLogger(__name__)

class LatentDiffusionModel(BaseDDPM):
    """
    Latent Diffusion Model: trains diffusion in compressed latent space.
    Wraps a diffusion model and frozen autoencoder for efficiency.
    """

    def __init__(self, diffusion_model: BaseDDPM, autoencoder_path: str, image_size: int = 28) -> None:
        """
        Args:
            diffusion_model: Underlying diffusion model (operates in latent space)
            autoencoder_path: Path to trained autoencoder experiment directory
            image_size: Input image size for reshaping
        """
        super().__init__(network=diffusion_model.network, T=diffusion_model.T)

        self.diffusion_model = diffusion_model
        self.image_size = image_size

        # Load frozen autoencoder
        self.autoencoder, ae_config = self.load_autoencoder(autoencoder_path)
        self.autoencoder.eval()
        for param in self.autoencoder.parameters():
            param.requires_grad = False

        self.in_channels = ae_config.ddconfig["in_channels"]
        self.latent_channels = self.autoencoder.embed_dim
        self.latent_size = self.autoencoder.latent_size
        self.latent_dim = self.latent_channels * self.latent_size * self.latent_size

        # Normalization buffers (computed from first batch)
        self.register_buffer('latent_mean', torch.zeros(1))
        self.register_buffer('latent_std', torch.ones(1))
        self.stats_initialized = False

    def load_autoencoder(self, path: str) -> Tuple:
        """Load autoencoder model and config from experiment directory."""
        if not os.path.isdir(path):
            raise ValueError(f"autoencoder_path must be a directory, got: {path}")

        model_path = os.path.join(path, "model.pt")
        config_path = os.path.join(path, "config.yaml")

        cfg = OmegaConf.load(config_path)
        model = instantiate(cfg.model)
        model.load_state_dict(torch.load(model_path, map_location='cpu'))

        return model, cfg.model

    def normalize_z(self, z: torch.Tensor) -> torch.Tensor:
        """Normalize z using stored statistics."""
        return (z - self.latent_mean) / self.latent_std
    
    def denormalize_z(self, z_norm: torch.Tensor) -> torch.Tensor:
        """Denormalize z using stored statistics."""
        return z_norm * self.latent_std + self.latent_mean
    
    def loss(self, x: torch.Tensor, mask: torch.Tensor, 
             latent_shape: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        """Encode to latent space and compute diffusion loss."""
        batch_size = x.shape[0]
        
        if latent_shape is None:
            latent_shape = (batch_size, self.latent_channels, self.latent_size, self.latent_size)

        x_img = x.view(batch_size, self.in_channels, self.image_size, self.image_size)

        with torch.no_grad():
            z = self.autoencoder.encode(x_img).sample()

        if not self.stats_initialized:
            self.latent_mean.copy_(z.mean())
            self.latent_std.copy_(z.std() + 1e-6) # Add small epsilon for numerical stability
            self.stats_initialized = True

        z_norm_flat = self.normalize_z(z).view(batch_size, -1)
        latent_mask_flat = torch.ones_like(z_norm_flat)
        return self.diffusion_model.loss(z_norm_flat, latent_mask_flat, latent_shape=latent_shape)

    def sample(self, strategy: str, shape: Tuple[int, ...], 
               latent_shape: Optional[Tuple[int, ...]] = None, 
               device: Optional[torch.device] = None) -> torch.Tensor:
        """Generate samples in latent space and decode to pixel space."""
        batch_size = shape[0]

        if latent_shape is None:
            latent_shape = (batch_size, self.latent_channels, self.latent_size, self.latent_size)
            latent_shape_flat = (batch_size, self.latent_dim)

        if device is None:
            device = next(self.parameters()).device
        
        z_flat_norm = self.diffusion_model.sample(strategy, latent_shape_flat, latent_shape=latent_shape, device=device)

        z_flat = self.denormalize_z(z_flat_norm)
        z = z_flat.view(batch_size, self.latent_channels, self.latent_size, self.latent_size)

        with torch.no_grad():
            x_img = self.autoencoder.decode(z)

        x = x_img.view(batch_size, -1)

        return x
    
    def impute(self, x: torch.Tensor, mask: torch.Tensor, method: str, 
               guidance_weight: float = 1.0, latent_shape: Optional[Tuple[int, ...]] = None,
               device: Optional[torch.device] = None) -> torch.Tensor:
        if method == "guidance":
            return self.impute_guidance(x, mask, from_noise=False, guidance_weight=guidance_weight, latent_shape=latent_shape, device=device)
        elif method == "guidance_from_noise":
            return self.impute_guidance(x, mask, from_noise=True, guidance_weight=guidance_weight, latent_shape=latent_shape, device=device)
        elif method == "autoencoder":
            return self.impute_autoencoder(x, mask)
        else:
            raise ValueError(f"Unknown imputation method: {method}")

    def impute_autoencoder(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Simple imputation using autoencoder reconstruction (no diffusion)."""
        batch_size = x.shape[0]
        x_img = x.view(batch_size, self.in_channels, self.image_size, self.image_size)
        with torch.no_grad():
            z = self.autoencoder.encode(x_img).sample()
            x_recon = self.autoencoder.decode(z)
        x_recon_flat = x_recon.view(batch_size, -1)
        imputed = mask * x + (1 - mask) * x_recon_flat
        return imputed

    def impute_guidance(self, x: torch.Tensor, mask: torch.Tensor, from_noise: bool,
                        guidance_weight: float, latent_shape: Optional[Tuple[int, ...]] = None, 
                        device: Optional[torch.device] = None) -> torch.Tensor:
        """Impute missing data in x given mask using self guidance."""
        batch_size = x.shape[0]

        if latent_shape is None:
            latent_shape = (batch_size, self.latent_channels, self.latent_size, self.latent_size)

        if device is None:
            device = next(self.parameters()).device

        x_img = x.view(batch_size, self.in_channels, self.image_size, self.image_size)
        if from_noise:
            z = torch.randn(latent_shape, device=device)
        else:
            with torch.no_grad():
                z = self.autoencoder.encode(x_img).sample()
        z_t = self.normalize_z(z)

        dt = (1 - self.diffusion_model.tau) / self.diffusion_model.T

        for i in range(self.diffusion_model.T - 1, -1, -1):
            t_tensor = torch.full((batch_size, 1), self.diffusion_model.tau + (i + 1) * dt, device=device)
            s_theta = self.diffusion_model.network(z_t, t_tensor)

            mean_coef, std = self.diffusion_model.sde.marginal_prob(t_tensor)
            # Reshape for broadcasting with 4D latent tensors
            mean_coef = mean_coef.view(batch_size, 1, 1, 1)
            std = std.view(batch_size, 1, 1, 1)

            with torch.enable_grad():
                z_t = z_t.detach().requires_grad_(True)
                z_denoised = (z_t + std**2 * s_theta) / mean_coef # Tweedie estimate of z_0
                z_denoised_denorm = self.denormalize_z(z_denoised)
                x_denoised = self.autoencoder.decode(z_denoised_denorm)

                loss = ((x_img - x_denoised) ** 2 * mask.reshape_as(x_denoised)).mean()
                grad = torch.autograd.grad(loss, z_t)[0]

            grad_norm = grad.norm() + 1e-8
            score_norm = s_theta.norm()
            normalized_grad = grad * (score_norm / grad_norm)
            if i % 100 == 0:
                logger.debug(f"Step {i}, guidance loss: {loss.item():.4f}")
                logger.debug(f"grad scale: {normalized_grad.norm().item()/grad.norm().item():.4f}")
            s_theta_guided = (s_theta - guidance_weight * normalized_grad).view(batch_size, -1)

            # Flatten for SDE operations
            z_t_flat = z_t.view(batch_size, -1)
            dW = torch.sqrt(torch.tensor(dt, device=device)) * torch.randn_like(z_t_flat) if i > 0 else torch.zeros_like(z_t_flat)
            drift, diffusion = self.diffusion_model.sde.reverse_sde(z_t_flat, t_tensor, s_theta_guided, dW)
            z_t_flat = z_t_flat - drift * dt + diffusion
            z_t = z_t_flat.view(latent_shape)

        z_final_flat = self.denormalize_z(z_t.view(batch_size, -1))
        z_final = z_final_flat.view(latent_shape)

        with torch.no_grad():
            x_imputed = self.autoencoder.decode(z_final)

        return x_imputed.view(batch_size, -1)