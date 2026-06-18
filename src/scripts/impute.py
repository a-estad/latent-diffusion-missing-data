#!/usr/bin/env python3
"""Imputation script for trained models."""

import os
import torch
import logging
from typing import Tuple, cast
from hydra.utils import instantiate
import argparse

from ..utils.logging_utils import setup_root_logger, get_device, set_seed
from ..utils.data_utils import load_test_data, apply_missing_mechanism
from ..utils.plotting_utils import plot_imputations
from omegaconf import DictConfig, OmegaConf


def impute_samples(model, samples: torch.Tensor, missing_mechanism: str, missing_rate: float, method: str, device: torch.device, logger: logging.Logger, guidance_weight: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, float]:
    num_imputations = len(samples)
    batch_size = min(500, num_imputations)
    num_batches = (num_imputations + batch_size - 1) // batch_size

    logger.info(f"Starting imputation with method: {method}")
    logger.info(f"Imputing {num_imputations} samples with missing mechanism: {missing_mechanism} and missing rate: {missing_rate}")
    if method == "guidance" or method == "guidance_from_noise":
        logger.info(f"Using guidance weight: {guidance_weight}")
    
    all_imputed_samples = []
    all_masked_samples = []
    all_masks = []
    with torch.no_grad():
        samples = samples.to(device)
        for i in range(num_batches):
            current_batch_size = min(batch_size, num_imputations - i * batch_size)
            if logger and num_batches > 1:
                logger.info(f"Imputing batch {i+1}/{num_batches} ({current_batch_size} samples)")

            batch_masked_samples, mask = apply_missing_mechanism(samples[i*batch_size : i*batch_size + current_batch_size], missing_mechanism, missing_rate)
            all_masked_samples.append(batch_masked_samples.cpu())
            all_masks.append(mask.cpu())
            batch_imputed_samples = model.impute(batch_masked_samples.to(device), mask.to(device), method=method, guidance_weight=guidance_weight).cpu()
            all_imputed_samples.append(batch_imputed_samples)

            if device.type == 'cuda':
                torch.cuda.empty_cache()

    imputed_samples = torch.cat(all_imputed_samples, dim=0)
    masked_samples = torch.cat(all_masked_samples, dim=0)
    masks = torch.cat(all_masks, dim=0)

    # MSE is computed over the missing (imputed) entries only.
    missing_mask = 1.0 - masks
    squared_error = (imputed_samples - samples.cpu()) ** 2
    avg_mse = (squared_error * missing_mask).sum().item() / missing_mask.sum().clamp(min=1).item()

    return masked_samples.cpu(), imputed_samples, avg_mse


def main() -> None:
    parser = argparse.ArgumentParser("Impute with a trained diffusion model.")
    parser.add_argument('experiment_path', type=str, help='Path to experiment folder')
    parser.add_argument('--num-imputations', type=int, default=1000, help='Number of imputations for MSE computation')
    parser.add_argument('--missing-mechanism', type=str, default='none', help='Missing mechanism')
    parser.add_argument('--missing-rate', type=float, default=0.0, help='Missing rate')
    parser.add_argument('--method', type=str, default="guidance", help='Imputation method: guidance, guidance_from_noise, or autoencoder for LDM and guidance or replacement for DDPM')
    parser.add_argument('--plot', action='store_true', help='Generate visualization of digit imputations')
    parser.add_argument('--name', type=str, default="imputations", help='Output image filename')
    parser.add_argument('--save-imputations', action='store_true', help='Whether to save imputations')
    args = parser.parse_args()

    folder = args.experiment_path
    cfg = cast(DictConfig, OmegaConf.load(os.path.join(folder, "config.yaml")))

    setup_root_logger(log_file=os.path.join(folder, "imputations.log"), level="INFO", console=True)
    logger = logging.getLogger(__name__)

    device = get_device(cfg)
    set_seed(cfg.training.get('seed', 42), device)

    test_data = load_test_data(cfg.dataset.get('data_path', 'data/'))
    missing_mechanism = args.missing_mechanism
    missing_rate = args.missing_rate
    method = args.method

    model = instantiate(cfg.model).to(device)
    model.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location=device), strict=False)
    model.eval()

    logger.info(f"Generating {args.num_imputations} imputations for MSE computation...")

    samples_list = []
    labels_list = []
    for i in range(min(args.num_imputations, len(test_data))):
        sample, label = test_data[i]
        samples_list.append(sample)
        labels_list.append(label)

    samples = torch.stack(samples_list)
    masked, imputed, avg_mse = impute_samples(model, samples, missing_mechanism, missing_rate, method, device, logger)

    logger.info(f"Average MSE over {len(samples)} imputations: {avg_mse:.6f}")

    if args.save_imputations:
        imputations_folder = os.path.join(folder, "imputations")
        os.makedirs(imputations_folder, exist_ok=True)
        imputations_path = os.path.join(imputations_folder, args.name + ".pt")
        torch.save({
            'original': samples,
            'masked': masked,
            'imputed': imputed,
            'labels': torch.tensor(labels_list)
        }, imputations_path)
        logger.info(f"Imputations saved: {imputations_path}")

    if args.plot:
        digit_indices = {}
        for i, label in enumerate(labels_list):
            if label not in digit_indices and label < 10:
                digit_indices[label] = i

        sorted_digits = sorted(digit_indices.keys())
        indices = [digit_indices[d] for d in sorted_digits]

        plot_original = torch.stack([samples[i] for i in indices])
        plot_masked = torch.stack([masked[i] for i in indices])
        plot_imputed = torch.stack([imputed[i] for i in indices])

        plot_imputations(plot_original, plot_masked, plot_imputed, missing_mechanism, missing_rate, os.path.join(folder, args.name + '.png'), save=True)
        logger.info(f"Imputation plots saved to: {os.path.join(folder, args.name + '.png')}")


if __name__ == "__main__":
    main()