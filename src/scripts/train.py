#!/usr/bin/env python3
"""Training script for models using Hydra configuration."""

import os
import logging
from datetime import datetime

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
import torch

from ..utils.logging_utils import get_config_param, setup_root_logger, get_device, set_seed


def train(cfg: DictConfig, folder: str, device, logger: logging.Logger) -> str:
    model = instantiate(cfg.model).to(device)
    model.train_model(cfg, folder, device, logger)

    return folder

@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    config_key = list(cfg.keys())[0]
    cfg = cfg[config_key]

    name = cfg.get('name', 'unnamed_experiment')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    folder = f"{cfg.folder}/{timestamp}_{name}"
    os.makedirs(folder, exist_ok=True)

    setup_root_logger(log_file=os.path.join(folder, "training.log"))
    logger = logging.getLogger(__name__)

    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"CUDA version: {torch.version.cuda}")
    logger.info(f"cuDNN version: {torch.backends.cudnn.version()}")

    # hardware info
    if torch.cuda.is_available():
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        logger.info("Using CPU")

    OmegaConf.save(cfg, os.path.join(folder, "config.yaml"))
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")
    logger.info(f"Configuration saved: {folder}/config.yaml")

    device = get_device(cfg)
    seed = get_config_param(cfg.training, 'seed', 42)
    set_seed(seed, device)
    
    logger.info(f"Training started - Experiment: {name}, Device: {device}")
    
    train(cfg, folder, device, logger)

    print(f"EXPERIMENT_PATH={folder}")


if __name__ == "__main__":
    main()
