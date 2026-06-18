#!/usr/bin/env python3
"""Sampling script for trained models."""

import argparse
import os
import logging
import io
import cProfile
import pstats
from typing import cast

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from ..utils.logging_utils import get_config_param, setup_root_logger, get_device, set_seed
from ..utils.plotting_utils import plot_grid


def generate_samples(cfg: DictConfig, folder: str, device: torch.device, num_samples: int,
                     sampling_strategy: str, logger: logging.Logger) -> torch.Tensor:
    """Generate samples from a trained diffusion model."""
    model_cfg = get_config_param(cfg, 'model', None)
    model = instantiate(model_cfg).to(device)
    model.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location=device), strict=False)
    model.eval()

    logger.info(f"Generating {num_samples} samples with strategy: {sampling_strategy}")

    batch_size = min(500, num_samples)
    num_batches = (num_samples + batch_size - 1) // batch_size

    all_samples = []
    with torch.no_grad():
        for i in range(num_batches):
            current_batch_size = min(batch_size, num_samples - i * batch_size)
            if logger and num_batches > 1:
                logger.info(f"Generating batch {i+1}/{num_batches} ({current_batch_size} samples)")

            batch_samples = model.sample(sampling_strategy, (current_batch_size, 28*28)).cpu()
            all_samples.append(batch_samples)

            if device.type == 'cuda':
                torch.cuda.empty_cache()

    samples = torch.cat(all_samples, dim=0)
    samples = samples / 2.0 + 0.5  # Denormalize to [0, 1]

    logger.info("Sample generation completed")

    return samples


def main() -> None:
    parser = argparse.ArgumentParser("Sample from a trained diffusion model.")
    parser.add_argument('experiment_path', type=str, nargs='?', default=None, help='Path to experiment folder')
    parser.add_argument('--num-samples', type=int, default=10, help='Number of samples to generate')
    parser.add_argument('--num-runs', type=int, default=1, help='Number of sampling runs for metric aggregation')
    parser.add_argument('--classifier-path', type=str, default=None, help='Path to trained classifier (required for evaluation with multiple runs)')
    parser.add_argument('--num-plot', type=int, default=0, help='Number of samples to plot (0 = no plot)')
    parser.add_argument('--save-samples', action='store_true', help='Save samples to file')
    parser.add_argument('--sampling-strategy', type=str, default="sde", choices=["ode", "sde"])
    parser.add_argument('--name', type=str, default="samples.png", help='Output image filename')
    parser.add_argument('--debug', action='store_true', help='Enable debug logging')
    args = parser.parse_args()

    if args.num_runs > 1 and args.classifier_path is None:
        parser.error("--classifier-path is required when --num-runs > 1")

    folder = args.experiment_path
    cfg = cast(DictConfig, OmegaConf.load(os.path.join(folder, "config.yaml")))

    setup_root_logger(log_file=os.path.join(folder, "sampling.log"))
    logger = logging.getLogger(__name__)

    device = get_device(cfg)
    set_seed(get_config_param(cfg.training, 'seed', 42), device)
    logger.info(f"Sampling - Experiment: {folder}, Samples: {args.num_samples}, "
                f"Runs: {args.num_runs}, Device: {device}")

    if args.num_runs > 1:
        from .evaluate_samples import evaluate_samples

        fid_scores = []
        is_scores = []

        for run in range(args.num_runs):
            logger.info(f"--- Run {run + 1}/{args.num_runs} ---")
            samples = generate_samples(cfg, folder, device, args.num_samples, args.sampling_strategy, logger)

            metrics = evaluate_samples(samples, args.classifier_path, device, logger)
            fid_scores.append(metrics['fid'])
            is_scores.append(metrics['is_mean'])
            logger.info(f"Run {run + 1} - FID: {metrics['fid']:.4f}, "
                        f"IS: {metrics['is_mean']:.4f} ± {metrics['is_std']:.4f}")

            if args.save_samples:
                samples_folder = os.path.join(folder, "samples")
                os.makedirs(samples_folder, exist_ok=True)
                torch.save(samples, os.path.join(samples_folder, f"samples_run{run + 1}.pt"))

            if args.num_plot > 0 and run == 0:
                output_path = os.path.join(folder, args.name)
                plot_grid(samples[:args.num_plot], (4, 4), output_path, save=True)
                logger.info(f"Plot of samples saved: {output_path}")

        fid_mean, fid_std = float(np.mean(fid_scores)), float(np.std(fid_scores))
        is_mean, is_std = float(np.mean(is_scores)), float(np.std(is_scores))

        logger.info("=" * 60)
        logger.info(f"RESULTS OVER {args.num_runs} RUNS")
        logger.info(f"FID: {fid_mean:.4f} ± {fid_std:.4f}")
        logger.info(f"IS:  {is_mean:.4f} ± {is_std:.4f}")
        logger.info("=" * 60)
    else:
        samples = generate_samples(cfg, folder, device, args.num_samples, args.sampling_strategy, logger)

        if args.save_samples:
            samples_folder = os.path.join(folder, "samples")
            os.makedirs(samples_folder, exist_ok=True)
            torch.save(samples, os.path.join(samples_folder, "samples.pt"))
            logger.info(f"Samples saved: {samples_folder}/samples.pt")

        if args.num_plot > 0:
            output_path = os.path.join(folder, args.name)
            plot_grid(samples[:args.num_plot], (4, 4), output_path, save=True)
            logger.info(f"Plot of samples saved: {output_path}")


if __name__ == "__main__":
    main()
