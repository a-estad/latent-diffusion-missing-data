import logging

import random as rnd
import sys
import os
import numpy as np

import torch
from omegaconf import DictConfig


logger = logging.getLogger(__name__)


def get_config_param(cfg: DictConfig, key: str, default):
    if key in cfg:
        return cfg[key]
    else:
        if default is None:
            logger.warning(f"Config key '{key}' not found and no default provided")
        else:
            logger.warning(f"Config key '{key}' not found, using default: {default}")
            return default


def get_device(cfg: DictConfig) -> torch.device:
    """Get torch device from config with CUDA fallback."""
    device_name = get_config_param(cfg.training, 'device', 'cpu')
    if device_name == 'cuda' and not torch.cuda.is_available():
        logging.getLogger(__name__).warning("CUDA not available, falling back to CPU")
        device_name = 'cpu'
    return torch.device(device_name)


def set_seed(seed: int, device: torch.device) -> None:
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rnd.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def setup_root_logger(log_file: str|None = None, level: str = os.environ.get('LOG_LEVEL', "INFO"), console: bool = True) -> None:
    """Configure the root logger so all child loggers inherit handlers."""
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    root_logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)


def get_logger(name: str) -> logging.Logger:
    """Get an existing logger by name."""
    return logging.getLogger(name)
