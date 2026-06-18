import torch
from abc import ABC, abstractmethod
from typing import Tuple


class BaseSDE(ABC):
    """
    Abstract base class for Stochastic Differential Equations.

    Defines the forward SDE: dx = f(x,t)dt + g(t)dW
    where f is drift, g is diffusion coefficient, and dW is Brownian motion.
    """

    @abstractmethod
    def drift(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute drift coefficient f(x,t).

        Args:
            x: State tensor
            t: Time tensor

        Returns:
            Drift term of same shape as x
        """
        pass

    @abstractmethod
    def diffusion(self, t: torch.Tensor) -> torch.Tensor:
        """
        Compute diffusion coefficient g(t).

        Args:
            t: Time tensor

        Returns:
            Scalar diffusion coefficient
        """
        pass

    @abstractmethod
    def lambda_t(self, t: torch.Tensor) -> torch.Tensor:
        """
        Weighting function lambda(t) for loss computation.

        Args:
            t: Time tensor

        Returns:
            Weighting values
        """
        pass

    @abstractmethod
    def marginal_prob(self, x: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute mean and std of transition kernel p_t(x_t|x_0).

        Args:
            x: Initial state x_0
            t: Time tensor

        Returns:
            Tuple of (mean, std) for the marginal distribution
        """
        pass

    @abstractmethod
    def log_prior(self, x: torch.Tensor, data_dim: int) -> torch.Tensor:
        """
        Compute log prior probability log p_T(x_T).

        Args:
            x: Terminal state x_T
            data_dim: Dimensionality of data

        Returns:
            Log probability values
        """
        pass

    def reverse_sde(self, x: torch.Tensor, t: torch.Tensor, score: torch.Tensor, dW: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute reverse SDE increment for sampling.
        Reverse SDE: dx = [f(x,t) - g(t)^2 * score]dt + g(t)dW

        Args:
            x: Current state
            t: Time
            score: Score function (gradient of log density)
            dW: Brownian increment

        Returns:
            Tuple of (drift, diffusion) increments
        """
        drift = self.drift(x, t) - self.diffusion(t)**2 * score
        diffusion = self.diffusion(t) * dW
        return drift, diffusion

    def probability_flow_ode(self, x: torch.Tensor, t: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        """
        Compute probability flow ODE for deterministic sampling.
        ODE: dx = [f(x,t) - 0.5 * g(t)^2 * score]dt

        Args:
            x: Current state
            t: Time
            score: Score function

        Returns:
            ODE drift term
        """
        drift = self.drift(x, t) - 0.5 * self.diffusion(t)**2 * score
        return drift