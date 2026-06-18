# Adapted from DiffPuter (Zhang et al., 2025, https://github.com/hengruizhang98/DiffPuter).

import os
import time
import logging
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from ..core.base_ddpm import BaseDDPM
from ..utils.data_utils import apply_missing_mechanism, load_train_data
from ..utils.logging_utils import get_config_param


class Precond(nn.Module):
    def __init__(
        self,
        denoise_fn: nn.Module,
        hid_dim: int,
        sigma_min: float = 0.0,
        sigma_max: float = float('inf'),
        sigma_data: float = 0.5,
    ) -> None:
        super().__init__()
        self.hid_dim = hid_dim
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.denoise_fn_F = denoise_fn

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32).view(-1, *([1] * (x.ndim - 1)))

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma.log() / 4

        x_in = c_in * x
        f_x = self.denoise_fn_F(x_in, c_noise.flatten())
        return c_skip * x + c_out * f_x

    def round_sigma(self, sigma: torch.Tensor | float) -> torch.Tensor:
        return torch.as_tensor(sigma)


class EDMLoss:
    def __init__(self, P_mean: float = -1.2, P_std: float = 1.2, sigma_data: float = 0.5) -> None:
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, denoise_fn: Precond, data: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        rnd_normal = torch.randn(data.shape[0], device=data.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        weight = (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

        noise = torch.randn_like(data) * sigma.view(-1, *([1] * (data.ndim - 1)))
        denoised = denoise_fn(data + noise, sigma)

        per_dim_loss = weight.view(-1, *([1] * (data.ndim - 1))) * ((denoised - data) ** 2)
        per_dim_loss = per_dim_loss.view(per_dim_loss.shape[0], -1)

        if mask is not None:
            flat_mask = mask.view(mask.shape[0], -1)
            denom = flat_mask.sum(dim=1).clamp_min(1e-8)
            return (per_dim_loss * flat_mask).sum(dim=1) / denom

        return per_dim_loss.mean(dim=1)


class DiffPuter(BaseDDPM):
    def __init__(
        self,
        network: nn.Module,
        hid_dim: int,
        T: int = 50,
        P_mean: float = -1.2,
        P_std: float = 1.2,
        sigma_data: float = 0.5,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,
        s_churn: float = 1.0,
        s_min: float = 0.0,
        s_max: float = float('inf'),
        s_noise: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(network=network, T=T, **kwargs)
        self.hid_dim = hid_dim
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho
        self.s_churn = s_churn
        self.s_min = s_min
        self.s_max = s_max
        self.s_noise = s_noise

        self.denoise_fn_D = Precond(
            denoise_fn=self.network,
            hid_dim=hid_dim,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            sigma_data=sigma_data,
        )
        self.loss_fn = EDMLoss(P_mean=P_mean, P_std=P_std, sigma_data=sigma_data)

    def loss(self, x: torch.Tensor, mask: torch.Tensor, latent_shape: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        del latent_shape
        x = x / 2
        return self.loss_fn(self.denoise_fn_D, x, mask=mask)

    def sample(
        self,
        strategy: str,
        shape: Tuple[int, ...],
        latent_shape: Optional[Tuple[int, ...]] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        del strategy, latent_shape
        if device is None:
            device = next(self.parameters()).device
        x = torch.zeros(shape, device=device)
        observed = torch.zeros_like(x, dtype=torch.bool)
        return self.impute(x, observed, num_steps=self.T, nsamples=1, N=1, return_mean=True)

    def impute(
        self,
        x: torch.Tensor,
        observed: torch.Tensor,
        num_steps: Optional[int] = None,
        nsamples: int = 5,
        N: int = 1,
        return_mean: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        if num_steps is None:
            num_steps = self.T

        device = next(self.parameters()).device
        x = (x / 2).to(device)
        observed = observed.to(torch.int).to(device)

        step_indices = torch.arange(num_steps, dtype=torch.float32, device=device)
        sigma_min = max(self.sigma_min, self.denoise_fn_D.sigma_min)
        sigma_max = min(self.sigma_max, self.denoise_fn_D.sigma_max)

        t_steps = (sigma_max ** (1 / self.rho) + step_indices / (num_steps - 1) * (
            sigma_min ** (1 / self.rho) - sigma_max ** (1 / self.rho))) ** self.rho
        t_steps = torch.cat([self.denoise_fn_D.round_sigma(t_steps), torch.zeros_like(t_steps[:1])])

        missing = 1 - observed
        x_rep = x.repeat((nsamples,) + (1,) * (x.ndim - 1))
        observed_rep = observed.repeat((nsamples,) + (1,) * (observed.ndim - 1))
        missing_rep = missing.repeat((nsamples,) + (1,) * (missing.ndim - 1))

        x_t = torch.randn_like(x_rep).to(torch.float32) * t_steps[0]

        with torch.no_grad():
            for i, (t_cur, t_next) in tqdm(
                enumerate(zip(t_steps[:-1], t_steps[1:])),
                desc="Imputing",
                total=len(t_steps) - 1,
                leave=False,
            ):
                if i < num_steps - 1:
                    for j in range(N):
                        n_prev = torch.randn_like(x_t) * t_next
                        x_known_t_prev = x_rep + n_prev
                        x_unknown_t_prev = self.sample_step(num_steps, i, t_cur, t_next, x_t)
                        x_t_prev = x_known_t_prev * observed_rep + x_unknown_t_prev * missing_rep
                        n = torch.randn_like(x_t) * (t_cur.pow(2) - t_next.pow(2)).sqrt()
                        x_t = x_t_prev if j == N - 1 else x_t_prev + n
                else:
                    n_prev = torch.randn_like(x_t) * t_next
                    x_known_t_prev = x_rep + n_prev
                    x_unknown_t_prev = self.sample_step(num_steps, i, t_cur, t_next, x_t)
                    x_t = x_known_t_prev * observed_rep + x_unknown_t_prev * missing_rep

        x_t = x_t.view(nsamples, x.shape[0], -1).permute(1, 0, 2)
        if return_mean:
            x_t = x_t.mean(dim=1)
        return x_t * 2

    def sample_step(self, num_steps: int, i: int, t_cur: torch.Tensor, t_next: torch.Tensor, x_next: torch.Tensor) -> torch.Tensor:
        gamma = min(self.s_churn / num_steps, np.sqrt(2) - 1) if self.s_min <= t_cur <= self.s_max else 0
        t_hat = self.denoise_fn_D.round_sigma(t_cur + gamma * t_cur)
        x_hat = x_next + (t_hat ** 2 - t_cur ** 2).sqrt() * self.s_noise * torch.randn_like(x_next)

        denoised = self.denoise_fn_D(x_hat, t_hat).to(torch.float32)
        d_cur = (x_hat - denoised) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur

        if i < num_steps - 1:
            denoised = self.denoise_fn_D(x_next, t_next).to(torch.float32)
            d_prime = (x_next - denoised) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

        return x_next


class EMDiffPuter(DiffPuter):
    def __init__(
        self,
        EM_steps: int = 5,
        epochs_per_step: int = 100,
        impute_args: Optional[dict] = None,
        m_patience: int = 0,
        reset_between_steps: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.EM_steps = EM_steps
        self.epochs_per_step = epochs_per_step
        self.impute_args = impute_args or {}
        self.m_patience = m_patience
        self.reset_between_steps = reset_between_steps

    @staticmethod
    def _dataset_to_tensor(dataset: torch.utils.data.Dataset) -> torch.Tensor:
        data = []
        for i in range(len(dataset)):
            sample = dataset[i]
            x = sample[0] if isinstance(sample, (tuple, list)) else sample
            data.append(x.view(-1).float())
        return torch.stack(data, dim=0)

    def _missing_metrics(self, reference: torch.Tensor, imputed: torch.Tensor, mask: torch.Tensor) -> tuple[float, float]:
        missing = 1.0 - mask
        denom = missing.sum().clamp_min(1.0)
        err = (imputed - reference) * missing
        mae = err.abs().sum() / denom
        rmse = torch.sqrt((err.pow(2).sum()) / denom)
        return float(mae.item()), float(rmse.item())

    def reset_parameters(self) -> None:
        for module in self.modules():
            if module is not self and hasattr(module, 'reset_parameters'):
                module.reset_parameters()

    def _run_m_step(
        self,
        data: torch.Tensor,
        mask: torch.Tensor,
        batch_size: int,
        lr: float,
        device: torch.device,
        logger: logging.Logger,
        m_step_idx: int,
        log_batch_freq: int = 100,
        checkpoint_freq: int = 0,
        folder: Optional[str] = None,
    ) -> None:
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        train_loader = DataLoader(TensorDataset(data, mask), batch_size=batch_size, shuffle=True)

        best_epoch_loss = float('inf')
        patience_count = 0

        if checkpoint_freq and self.epochs_per_step > 1 and folder is not None:
            os.makedirs(os.path.join(folder, "checkpoints"), exist_ok=True)

        progress_bar = tqdm(range(len(train_loader) * self.epochs_per_step), desc=f"M-step {m_step_idx+1}")

        for epoch in range(self.epochs_per_step):
            super().train()
            epoch_losses = []

            for batch_idx, (x_batch, mask_batch) in enumerate(train_loader):
                x_batch = x_batch.to(device)
                mask_batch = mask_batch.to(device)

                optimizer.zero_grad()
                loss = self.batch_loss(x_batch, mask_batch)
                loss.backward()
                optimizer.step()

                loss_value = loss.item()
                epoch_losses.append(loss_value)

                if log_batch_freq != 0 and batch_idx % log_batch_freq == 0:
                    logger.info(
                        f"M-step {m_step_idx + 1}/{self.EM_steps}, Epoch {epoch + 1}/{self.epochs_per_step}, "
                        f"Batch {batch_idx}, Loss: {loss_value:.4f}"
                    )
                progress_bar.set_postfix(loss=f"{loss_value:12.4f}", epoch=f"{epoch+1}/{self.epochs_per_step}")
                progress_bar.update()

            avg_loss = sum(epoch_losses) / len(epoch_losses) if len(epoch_losses) > 0 else float('nan')
            logger.info(f"M-step {m_step_idx + 1}/{self.EM_steps}, Epoch {epoch + 1}/{self.epochs_per_step} completed - Avg loss: {avg_loss:.4f}")

            if checkpoint_freq and self.epochs_per_step > 1 and (epoch + 1) % checkpoint_freq == 0 and folder is not None:
                path = os.path.join(folder, "checkpoints", f"checkpoint_m{m_step_idx+1}_epoch_{epoch+1}.pt")
                torch.save({'model_state_dict': self.state_dict(), 'm_step': m_step_idx + 1, 'epoch': epoch + 1, 'loss': loss_value}, path)
                logger.info(f"Checkpoint saved: {path}")

            if self.m_patience > 0:
                if avg_loss < best_epoch_loss:
                    best_epoch_loss = avg_loss
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= self.m_patience:
                        logger.info(
                            f"Early stopping M-step {m_step_idx + 1} after {epoch + 1} epochs "
                            f"(best loss: {best_epoch_loss:.4f})."
                        )
                        break
        progress_bar.close()

    def _run_e_step(
        self,
        current_data: torch.Tensor,
        full_data: torch.Tensor,
        mask: torch.Tensor,
        batch_size: int,
        device: torch.device,
        logger: logging.Logger,
        e_step_idx: int,
        log_batch_freq: int = 1,
    ) -> torch.Tensor:
        self.eval()
        loader = DataLoader(TensorDataset(current_data, mask), batch_size=batch_size, shuffle=False)
        preds = []

        with torch.no_grad():
            for batch_idx, (x_batch, mask_batch) in enumerate(loader):
                x_batch = x_batch.to(device)
                mask_batch = mask_batch.to(device)

                if mask_batch.bool().all().item():
                    preds.append(x_batch)
                    if log_batch_freq != 0 and batch_idx % log_batch_freq == 0:
                        logger.info(f"E-step {e_step_idx + 1}/{self.EM_steps}, Batch {batch_idx + 1}/{len(loader)} - fully observed (skipped imputation)")
                    continue

                pred = self.impute(x_batch, mask_batch.bool(), **self.impute_args)
                pred = pred if not isinstance(pred, tuple) else pred[0]
                preds.append(pred)

                if log_batch_freq != 0 and batch_idx % log_batch_freq == 0:
                    logger.info(f"E-step {e_step_idx + 1}/{self.EM_steps}, Batch {batch_idx + 1}/{len(loader)}")

        preds = torch.cat(preds, dim=0).cpu()
        updated_data = mask * full_data + (1.0 - mask) * preds
        mae, rmse = self._missing_metrics(full_data, updated_data, mask)
        logger.info(f"E-step {e_step_idx + 1}: missing MAE={mae:.4f}, missing RMSE={rmse:.4f}")
        return updated_data

    def train_model(self, cfg: DictConfig, folder: str, device: torch.device, logger: logging.Logger) -> None:
        subset_size = get_config_param(cfg.training, 'subset_size', None)
        batch_size = get_config_param(cfg.training, 'batch_size', 64)
        lr = get_config_param(cfg.training, 'lr', 1e-3)
        log_batch_freq = get_config_param(cfg.training, 'log_batch_freq', 100)
        checkpoint_freq = get_config_param(cfg.training, 'checkpoint_freq', 0)

        data_path = get_config_param(cfg.dataset, 'data_path', '')
        missing_mechanism = get_config_param(cfg.dataset, 'missing_mechanism', 'none')
        missing_rate = get_config_param(cfg.dataset, 'missing_rate', 0.0)

        train_data = load_train_data(data_path, subset_size=subset_size)
        full_data = self._dataset_to_tensor(train_data)
        masked_data, mask = apply_missing_mechanism(full_data, missing_mechanism, missing_rate)
        current_data = masked_data.clone()

        if missing_rate > 0:
            zero_mae, zero_rmse = self._missing_metrics(full_data, current_data, mask)
            logger.info(f"Zero-imputation baseline: missing MAE={zero_mae:.4f}, missing RMSE={zero_rmse:.4f}")

        start_time = time.time()
        self.to(device)

        for em_step in range(self.EM_steps):
            if em_step > 0 and self.reset_between_steps:
                logger.info(f"Resetting parameters before M-step {em_step + 1}.")
                self.reset_parameters()

            logger.info(f"Starting M-step {em_step + 1}/{self.EM_steps}.")
            self._run_m_step(current_data, mask, batch_size, lr, device, logger, em_step, log_batch_freq=log_batch_freq, checkpoint_freq=checkpoint_freq, folder=folder)

            if em_step < self.EM_steps - 1:
                logger.info(f"Starting E-step {em_step + 1}/{self.EM_steps - 1}.")
                current_data = self._run_e_step(
                    current_data,
                    full_data,
                    mask,
                    batch_size,
                    device,
                    logger,
                    em_step,
                    log_batch_freq=log_batch_freq,
                )

        logger.info(f"EM training completed - Time: {time.time() - start_time:.2f}s")
        if cfg.training.get('save_model', True):
            os.makedirs(folder, exist_ok=True)
            torch.save(self.state_dict(), os.path.join(folder, "model.pt"))
            logger.info(f"Model saved: {folder}/model.pt")
