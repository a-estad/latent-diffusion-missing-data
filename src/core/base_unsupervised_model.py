import os
import logging
import time
from tqdm import tqdm
from abc import ABC

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from ..utils.data_utils import load_train_data, apply_missing_mechanism
from ..utils.logging_utils import get_config_param


class BaseUnsupervisedModel(nn.Module, ABC):
    """Abstract base class for unsupervised models with common training interface."""

    def train_model(self, cfg: DictConfig, folder: str, device: torch.device, logger: logging.Logger) -> None:
        """Train an unsupervised model."""
        subset_size = get_config_param(cfg.training, 'subset_size', None)
        batch_size = get_config_param(cfg.training, 'batch_size', 64)
        lr = get_config_param(cfg.training, 'lr', 1e-3)
        num_epochs = get_config_param(cfg.training, 'epochs', 1)
        log_batch_freq = get_config_param(cfg.training, 'log_batch_freq', 100)
        checkpoint_freq = get_config_param(cfg.training, 'checkpoint_freq', 0)
        
        data_path = get_config_param(cfg.dataset, 'data_path', '')
        missing_mechanism = get_config_param(cfg.dataset, 'missing_mechanism', 'none')
        missing_rate = get_config_param(cfg.dataset, 'missing_rate', 0.0)

        train_data = load_train_data(data_path, subset_size=subset_size)
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        
        if checkpoint_freq and num_epochs > 1:
            os.makedirs(os.path.join(folder, "checkpoints"), exist_ok=True)

        progress_bar = tqdm(range(len(train_loader) * num_epochs), desc="Training")
        start_time = time.time()

        for epoch in range(num_epochs):
            super().train()
            epoch_losses = []
            for batch_idx, x in enumerate(train_loader):
                if isinstance(x, (list, tuple)):
                    x = x[0]
                x, mask = apply_missing_mechanism(x, missing_mechanism, missing_rate)
                x, mask = x.to(device), mask.to(device)

                optimizer.zero_grad()
                loss = self.batch_loss(x, mask)
                loss.backward()
                optimizer.step()

                loss_value = loss.item()
                epoch_losses.append(loss_value)

                if log_batch_freq != 0 and batch_idx % log_batch_freq == 0:
                    logger.info(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss_value:.4f}")
                progress_bar.set_postfix(loss=f"{loss_value:12.4f}", epoch=f"{epoch+1}/{num_epochs}")
                progress_bar.update()

            avg_loss = sum(epoch_losses) / len(epoch_losses)
            logger.info(f"Epoch {epoch+1}/{num_epochs} completed - Avg loss: {avg_loss:.4f}")

            if checkpoint_freq and num_epochs > 1 and (epoch + 1) % checkpoint_freq == 0 and epoch + 1 < num_epochs:
                path = os.path.join(folder, "checkpoints", f"checkpoint_epoch_{epoch+1}.pt")
                torch.save({'model_state_dict': self.state_dict(), 'epoch': epoch + 1, 'loss': loss_value}, path)
                logger.info(f"Checkpoint saved: {path}")

        logger.info(f"Training completed - Time: {time.time() - start_time:.2f}s")
        if cfg.training.get('save_model', True):
            torch.save(self.state_dict(), os.path.join(folder, "model.pt"))
        logger.info(f"Model saved: {folder}/model.pt")