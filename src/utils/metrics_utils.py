import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from scipy import linalg
import os
from omegaconf import OmegaConf
import logging

from ..utils.logging_utils import get_config_param
from ..utils.data_utils import load_test_data
from ..models.mnist_classifier import MNISTClassifier


logger = logging.getLogger(__name__)


def extract_features(classifier: MNISTClassifier, samples: torch.Tensor,
                     device: torch.device, batch_size: int = 64) -> torch.Tensor:
    """Extract feature representations from classifier in batches."""
    classifier.eval()
    features = []
    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size].to(device)
            features.append(classifier.network.extract_features(batch).cpu())
    return torch.cat(features, dim=0)


def compute_inception_score(classifier: MNISTClassifier, samples: torch.Tensor,
                            batch_size: int, device: torch.device) -> tuple[float, float]:
    """Compute Inception Score for generated samples."""
    classifier.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i+batch_size].to(device)
            if batch.dim() == 2:
                batch = batch.view(-1, 1, 28, 28)
            probs = F.softmax(classifier.network(batch), dim=1)
            preds.append(probs.cpu().numpy())

    preds = np.concatenate(preds, axis=0)
    py = preds.mean(axis=0)
    kl_divs = np.sum(preds * np.log((preds + 1e-10) / (py + 1e-10)), axis=1)
    return float(np.exp(kl_divs.mean())), float(kl_divs.std())


def compute_fid(mu1: np.ndarray, sigma1: np.ndarray,
                mu2: np.ndarray, sigma2: np.ndarray) -> float:
    """Compute Fréchet Inception Distance between two distributions."""
    diff = mu1 - mu2
    eps = 1e-6
    sigma1_eps = sigma1 + np.eye(sigma1.shape[0]) * eps
    sigma2_eps = sigma2 + np.eye(sigma2.shape[0]) * eps
    covmean, _ = linalg.sqrtm(sigma1_eps.dot(sigma2_eps), disp=False)
    if not np.isfinite(covmean).all():
        # Increase jitter if the product is still ill-conditioned
        offset = np.eye(sigma1.shape[0]) * (eps * 10)
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1 + sigma2 - 2 * covmean))


def load_fid_stats(stats_path: str, classifier_path: str, classifier: MNISTClassifier, 
                   device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Load precomputed FID statistics from file."""
    if os.path.exists(stats_path):
        stats = torch.load(stats_path, map_location='cpu', weights_only=False)
        mu_real, sigma_real = stats['mu'], stats['sigma']
    else:
        classifier_cfg = OmegaConf.load(os.path.join(classifier_path, "config.yaml"))
        data_path = get_config_param(classifier_cfg.dataset.mnist, 'data_path', None)
        test_data = load_test_data(data_path)
        real_samples = torch.cat([x for x, _ in DataLoader(test_data, batch_size=64)], dim=0)
        mu_real, sigma_real = compute_fid_stats(classifier, real_samples, device)
        torch.save({'mu': mu_real, 'sigma': sigma_real}, stats_path)
        logger.info(f"FID statistics saved to: {stats_path}")

    return mu_real, sigma_real


def compute_fid_stats(classifier: MNISTClassifier, samples: torch.Tensor, 
                      device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Compute FID statistics for real and generated samples."""
    real_features = extract_features(classifier, samples, device)

    mu_real = np.mean(real_features.numpy(), axis=0)
    sigma_real = np.cov(real_features.numpy(), rowvar=False)

    return mu_real, sigma_real