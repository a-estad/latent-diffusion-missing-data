import os
import logging
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from ..utils.data_utils import load_train_data, load_test_data


class CNN(nn.Module):
    """Configurable CNN for MNIST classification."""

    def __init__(self, conv1_channels: int = 32, conv2_channels: int = 64, fc_dim: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(1, conv1_channels, kernel_size=3)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(conv1_channels, conv2_channels, kernel_size=3)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(conv2_channels * 5 * 5, fc_dim)
        self.fc2 = nn.Linear(fc_dim, 10)
        self.relu = nn.ReLU()
        self.fc_dim = fc_dim

    def extract_features(self, x):
        """Extract features before final classification layer."""
        if x.dim() == 2:
            x = x.view(x.shape[0], 1, 28, 28)
        x = self.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return x

    def forward(self, x):
        x = self.extract_features(x)
        x = self.fc2(x)
        return x


class MNISTClassifier(torch.nn.Module):
    """Configurable CNN for MNIST classification."""

    def __init__(self, conv1_channels: int = 32, conv2_channels: int = 64, fc_dim: int = 64) -> None:
        super().__init__()
        self.network = CNN(conv1_channels, conv2_channels, fc_dim)

    def loss(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute classification loss."""
        logits = self.network(x)
        return nn.CrossEntropyLoss()(logits, target)
    
    def train_model(self, cfg: DictConfig, folder: str, device: torch.device, logger: logging.Logger) -> float:
        """Train classifier and return validation accuracy."""
        train_data = load_train_data(cfg.dataset.data_path, subset_size=cfg.dataset.get('subset_size', None))
        test_data = load_test_data(cfg.dataset.data_path)
        train_loader = DataLoader(train_data, batch_size=cfg.training.batch_size, shuffle=True)
        test_loader = DataLoader(test_data, batch_size=cfg.training.batch_size, shuffle=False)

        optimizer = torch.optim.Adam(self.parameters(), weight_decay=cfg.training.weight_decay, lr=cfg.training.lr)

        patience = cfg.training.get('patience', None)
        num_epochs = cfg.training.epochs
        log_batch_freq = cfg.training.get('log_batch_freq', 100)
        best_val_loss, patience_counter, best_state = float('inf'), 0, None

        for epoch in range(num_epochs):
            super().train()
            for batch_idx, (x, target) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False)):
                x, target = x.to(device), target.to(device)
                optimizer.zero_grad()
                loss = self.loss(x, target)
                loss.backward()
                optimizer.step()

                if batch_idx % log_batch_freq == 0:
                    logger.info(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")

            # Validation
            self.eval()
            val_losses = []
            with torch.no_grad():
                for x, target in test_loader:
                    x, target = x.to(device), target.to(device)
                    val_losses.append(self.loss(x, target).item())
            avg_val_loss = sum(val_losses) / len(val_losses)
            logger.info(f"Epoch {epoch+1}/{num_epochs} - Val loss: {avg_val_loss:.4f}")

            if patience:
                if avg_val_loss < best_val_loss:
                    best_val_loss, patience_counter = avg_val_loss, 0
                    best_state = {k: v.cpu().clone() for k, v in self.state_dict().items()}
                else:
                    patience_counter += 1
                    logger.info(f"No improvement (patience: {patience_counter}/{patience})")
                    if patience_counter >= patience:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                        break

        if best_state:
            self.load_state_dict(best_state)
            self = self.to(device)
            logger.info(f"Restored best model with val loss: {best_val_loss:.4f}")

        # Compute accuracy
        self.eval()
        correct = 0
        with torch.no_grad():
            for x, target in test_loader:
                x, target = x.to(device), target.to(device)
                pred = self.network(x).argmax(dim=1)
                correct += (pred == target).sum().item()
        accuracy = correct / len(test_data)
        logger.info(f"Training completed. Test accuracy: {accuracy:.4f}")

        torch.save(self.state_dict(), os.path.join(folder, "model.pt"))
        logger.info(f"Model saved: {folder}/model.pt")
        return accuracy
