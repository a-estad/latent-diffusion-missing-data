from abc import ABC, abstractmethod
from typing import Tuple, Optional

import torch
import torch.nn as nn

from .base_unsupervised_model import BaseUnsupervisedModel


class BaseDDPM(BaseUnsupervisedModel, ABC):
    """Abstract base class for diffusion models with common training and sampling interface."""

    def __init__(self, network: nn.Module, T: int, **kwargs) -> None:
        """
        Args:
            network: Neural network for noise/score prediction
            T: Number of diffusion timesteps
        """
        super().__init__()
        self.network = network
        self.T = T

    @abstractmethod
    def loss(self, x: torch.Tensor, mask: torch.Tensor, latent_shape: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        """
        Compute per-sample training loss.

        Args:
            x: Input data (batch_size, data_dim)
            mask: Binary mask for observed dimensions (1=observed, 0=missing)
            latent_shape: Optional spatial reshape

        Returns:
            Per-sample loss (batch_size,)
        """
        pass

    @abstractmethod
    def sample(self, strategy: str, shape: Tuple[int, ...], latent_shape: Optional[Tuple[int, ...]] = None, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Generate samples.

        Args:
            strategy: Sampling strategy ('sde', 'ode', etc.)
            shape: Output shape (batch_size, data_dim)
            latent_shape: Optional spatial shape
            device: Target device

        Returns:
            Generated samples
        """
        pass

    def batch_loss(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Average loss over batch."""
        raw_loss = self.loss(x, mask)
        return raw_loss.mean()
