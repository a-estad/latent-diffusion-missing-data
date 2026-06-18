#!/usr/bin/env python3
"""
Hyperparameter sweep script using Optuna.

Supports both classifier and diffusion models with a unified interface.
For classifiers, optimizes validation accuracy. For diffusion models,
runs train -> sample -> evaluate pipeline and optimizes FID.

Usage:
    # Classifier sweep
    python -m src.scripts.sweep +sweep=mnist_classifier

    # Diffusion sweep
    python -m src.scripts.sweep +sweep=ddpm
"""

import os
import logging
from datetime import datetime

import hydra
from omegaconf import DictConfig, OmegaConf
import optuna

from ..utils.logging_utils import setup_root_logger, get_device, set_seed
from ..utils.plotting_utils import plot_grid
from .train import train
from .sample import generate_samples
from .evaluate_samples import evaluate_samples


def suggest_hyperparameters(trial: optuna.Trial, sweep_cfg: DictConfig) -> dict:
    """Suggest hyperparameters based on sweep configuration."""
    params = {}
    for name, spec in sweep_cfg.parameters.items():
        if spec.type == 'float':
            params[name] = trial.suggest_float(name, spec.low, spec.high, log=spec.get('log', False))
        elif spec.type == 'int':
            params[name] = trial.suggest_int(name, spec.low, spec.high)
        elif spec.type == 'categorical':
            # Convert OmegaConf types to native Python types for Optuna
            choices = OmegaConf.to_container(spec.choices, resolve=True)
            params[name] = trial.suggest_categorical(name, choices)
    return params


def apply_hyperparameters(cfg: DictConfig, params: dict) -> DictConfig:
    """Apply suggested hyperparameters to config."""
    cfg = OmegaConf.to_container(cfg, resolve=True)
    for key, value in params.items():
        keys = key.split('.')
        target = cfg
        for k in keys[:-1]:
            target = target[k]
        target[keys[-1]] = value
    return OmegaConf.create(cfg)


def create_objective(cfg: DictConfig, sweep_folder: str, device, logger: logging.Logger):
    """Create Optuna objective function for the given model type."""
    model_type = cfg.sweep.model_type

    def objective(trial: optuna.Trial):
        params = suggest_hyperparameters(trial, cfg.sweep)
        trial_cfg = apply_hyperparameters(cfg, params)

        trial_folder = os.path.join(sweep_folder, f"trial_{trial.number:04d}")
        os.makedirs(trial_folder, exist_ok=True)
        OmegaConf.save(trial_cfg, os.path.join(trial_folder, "config.yaml"))

        # seed = trial_cfg.training.get('seed', 42)
        seed = trial.number
        set_seed(seed, device)

        logger.info(f"Trial {trial.number}: {params}")

        if model_type == 'classifier':
            accuracy = train(trial_cfg, trial_folder, device, logger)
            logger.info(f"Trial {trial.number} complete: accuracy={accuracy:.4f}")
            return accuracy
        else:
            train(trial_cfg, trial_folder, device, logger)
            num_samples = trial_cfg.sweep.get('num_samples', 1000)
            sampling_strategy = trial_cfg.sweep.get('sampling_strategy', 'sde')
            samples = generate_samples(trial_cfg, trial_folder, device, num_samples, sampling_strategy, logger)
            metrics = evaluate_samples(samples, trial_cfg.sweep.classifier_path, device, logger)
            plot_grid(samples[:min(16, len(samples))], (4, 4), os.path.join(trial_folder, "samples.png"), save=True)

            is_target = trial_cfg.sweep.get('is_target', 10.0)
            is_error = abs(metrics['is_mean'] - is_target)
            fid = metrics['fid']

            logger.info(f"Trial {trial.number} complete: IS={metrics['is_mean']:.4f}, FID={fid:.4f}, IS_error={is_error:.4f}")
            return is_error, fid  # Multi-objective: minimize both

    return objective


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run Optuna hyperparameter sweep."""
    config_key = list(cfg.keys())[0]
    cfg = cfg[config_key]

    name = cfg.get('name', 'sweep')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    study_name = f"{timestamp}_{name}"
    sweep_folder = f"{cfg.folder}/{study_name}"
    os.makedirs(sweep_folder, exist_ok=True)

    # Single database for all sweeps in the output folder
    db_path = os.path.join(cfg.folder, f"{name}_optuna.db")
    storage = f"sqlite:///{db_path}"

    setup_root_logger(log_file=os.path.join(sweep_folder, "sweep.log"), level="INFO", console=True)
    logger = logging.getLogger(__name__)

    OmegaConf.save(cfg, os.path.join(sweep_folder, "sweep_config.yaml"))

    device = get_device(cfg)
    set_seed(cfg.training.get('seed', 42), device)

    model_type = cfg.sweep.model_type
    n_trials = cfg.sweep.get('n_trials', 10)

    logger.info(f"Starting sweep: {study_name}, model_type={model_type}, n_trials={n_trials}")
    logger.info(f"Optuna database: {db_path}")

    if model_type == 'classifier':
        study = optuna.create_study(
            direction='maximize',
            study_name=study_name,
            storage=storage,
            load_if_exists=True
        )
    else:
        # Multi-objective: minimize IS error and FID
        study = optuna.create_study(
            directions=['minimize', 'minimize'],
            study_name=study_name,
            storage=storage,
            load_if_exists=True
        )

    study.optimize(create_objective(cfg, sweep_folder, device, logger), n_trials=n_trials)

    logger.info("=" * 60)
    logger.info("SWEEP COMPLETE")
    logger.info("=" * 60)

    if model_type == 'classifier':
        logger.info(f"Best trial: {study.best_trial.number}")
        logger.info(f"Best value: {study.best_value:.4f}")
        logger.info(f"Best params: {study.best_params}")
        summary = {
            'best_trial': study.best_trial.number,
            'best_value': study.best_value,
            'best_params': study.best_params,
            'all_trials': [{'number': t.number, 'value': t.value, 'params': t.params}
                           for t in study.trials]
        }
    else:
        logger.info(f"Pareto front trials: {[t.number for t in study.best_trials]}")
        for t in study.best_trials:
            logger.info(f"  Trial {t.number}: IS_error={t.values[0]:.4f}, FID={t.values[1]:.4f}, params={t.params}")
        summary = {
            'pareto_trials': [{'number': t.number, 'is_error': t.values[0], 'fid': t.values[1], 'params': t.params}
                              for t in study.best_trials],
            'all_trials': [{'number': t.number, 'values': t.values, 'params': t.params}
                           for t in study.trials]
        }

    logger.info(f"Results saved to: {sweep_folder}")
    OmegaConf.save(OmegaConf.create(summary), os.path.join(sweep_folder, "results.yaml"))


if __name__ == "__main__":
    main()
