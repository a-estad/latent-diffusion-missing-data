#!/usr/bin/env python3
"""Evaluation script for computing Inception Score and FID on generated samples."""

import argparse
import logging
import os

import torch
import numpy as np
from omegaconf import OmegaConf
from hydra.utils import instantiate

from ..utils.logging_utils import get_config_param, setup_root_logger, set_seed
from ..utils.metrics_utils import extract_features, compute_inception_score, compute_fid, load_fid_stats


def evaluate_samples(samples: torch.Tensor, classifier_path: str,
                     device: torch.device, logger: logging.Logger) -> dict:
    """Evaluate samples using IS and FID metrics. Samples should be in [0, 1] range."""
    classifier_cfg = OmegaConf.load(os.path.join(classifier_path, "config.yaml"))
    model_cfg = get_config_param(classifier_cfg, 'model', None)
    classifier = instantiate(model_cfg).to(device)
    classifier.load_state_dict(torch.load(os.path.join(classifier_path, "model.pt"), map_location=device))
    classifier.eval()

    # Normalize samples to [-1, 1] range expected by classifier
    samples_normalized = (samples - 0.5) * 2.0

    batch_size = min(64, len(samples_normalized))
    is_mean, is_std = compute_inception_score(classifier, samples_normalized, batch_size, device)
    logger.info(f"Inception Score: {is_mean:.4f} ± {is_std:.4f}")

    mu_real, sigma_real = load_fid_stats(os.path.join(classifier_path, "fid_stats.pt"), classifier_path, classifier, device)
    gen_features = extract_features(classifier, samples_normalized, device)
    mu_gen = np.mean(gen_features.numpy(), axis=0)
    sigma_gen = np.cov(gen_features.numpy(), rowvar=False)
    fid = compute_fid(mu_real, sigma_real, mu_gen, sigma_gen)
    logger.info(f"FID Score: {fid:.4f}")

    return {'is_mean': is_mean, 'is_std': is_std, 'fid': fid}


def main() -> None:
    parser = argparse.ArgumentParser("Evaluate samples from a trained diffusion model.")
    parser.add_argument('experiment_path', type=str, help='Path to experiment folder with samples')
    parser.add_argument('classifier_path', type=str, help='Path to trained classifier folder')
    args = parser.parse_args()

    samples_path = os.path.join(args.experiment_path, "samples", "samples.pt")
    if not os.path.exists(samples_path):
        raise FileNotFoundError(f"Samples not found at {samples_path}")

    setup_root_logger(log_file=os.path.join(args.experiment_path, "evaluation.log"))
    logger = logging.getLogger(__name__)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(42, device)
    logger.info(f"Evaluation - Experiment: {args.experiment_path}, Device: {device}")

    samples = torch.load(samples_path, map_location='cpu')
    logger.info(f"Loaded {len(samples)} samples")

    _ = evaluate_samples(samples, args.classifier_path, device, logger)

    logger.info("Evaluation completed.")


if __name__ == "__main__":
    main()
