import torch
import torch.nn as nn
from typing import Tuple

from ..core.base_unsupervised_model import BaseUnsupervisedModel

from ..networks.encoder import Encoder
from ..networks.decoder import Decoder
from ..networks.components import DiagonalGaussianDistribution


class BetaVAE(BaseUnsupervisedModel):
    """Beta Variational Autoencoder with KL divergence regularization."""

    def __init__(self, ddconfig: dict, embed_dim: int, kl_weight: float = 1e-6) -> None:
        """
        Args:
            ddconfig: Encoder/decoder architecture config
            embed_dim: Latent embedding dimension
            kl_weight: Weight for KL divergence term in loss (beta)
        """
        super().__init__()

        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        self.kl_weight = kl_weight
        assert ddconfig["double_z"]
        self.quant_conv = nn.Conv2d(2*ddconfig["z_channels"], 2*embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)

        self.embed_dim = embed_dim
        num_downsamples = len(ddconfig["ch_mult"]) - 1
        self.latent_size = ddconfig["resolution"] // (2 ** num_downsamples)

    def encode(self, x: torch.Tensor):
        """Encode input to latent distribution."""
        h = self.encoder(x)
        moments = self.quant_conv(h)
        posterior = DiagonalGaussianDistribution(moments)
        return posterior

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent to reconstruction."""
        z = self.post_quant_conv(z)
        dec = self.decoder(z)
        return dec

    def forward(self, input: torch.Tensor, sample_posterior: bool = True) -> Tuple:
        """Forward pass: encode, sample/mode, decode."""
        posterior = self.encode(input)
        z = posterior.sample() if sample_posterior else posterior.mode()
        dec = self.decode(z)
        return dec, posterior

    def loss(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute VAE loss"""
        reconstructions, posterior = self(x)
        reconstructions = reconstructions.view(x.shape[0], -1)

        rec_loss_per_dim = (x - reconstructions) ** 2
        masked_rec_loss = rec_loss_per_dim * mask
        rec_loss = masked_rec_loss.sum(dim=1) / mask.sum(dim=1)
        kl_loss = posterior.kl()

        loss = rec_loss + self.kl_weight * kl_loss
        return loss

    def batch_loss(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Average loss over batch."""
        loss_per_sample = self.loss(x, mask)
        return loss_per_sample.mean()
    
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input."""
        reconstructions, _ = self(x, sample_posterior=False)
        return reconstructions