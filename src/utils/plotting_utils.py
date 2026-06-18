import torch
import matplotlib.pyplot as plt


def plot_grid(samples: torch.Tensor, grid_dim: tuple, output_path: str, save: bool) -> None:
    """Plot and save a grid of generated samples."""
    num_to_plot = min(grid_dim[0] * grid_dim[1], len(samples))
    fig, axes = plt.subplots(grid_dim[0], grid_dim[1], figsize=(3 * grid_dim[1], 3 * grid_dim[0]))
    for i, ax in enumerate(axes.flatten()[:num_to_plot]):
        ax.imshow(samples[i].reshape(28, 28), cmap="gray")
        ax.axis("off")
    plt.tight_layout()
    if save:
        plt.savefig(output_path)
    plt.close()


def plot_imputations(original_images, masked_images, imputed_images, missing_mechanism: str, missing_rate: float, output_path: str, save: bool):
    """Plot original, masked, and imputed images in a 3x10 grid."""
    fig, axes = plt.subplots(3, len(original_images), figsize=(20, 6))

    for i in range(len(original_images)):
        orig = original_images[i].reshape(28, 28).numpy()
        axes[0, i].imshow(orig, cmap='gray', vmin=-1, vmax=1)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_ylabel('Original', rotation=0, labelpad=50, fontsize=14, va='center')

        masked = masked_images[i].reshape(28, 28).numpy()
        axes[1, i].imshow(masked, cmap='gray', vmin=-1, vmax=1)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_ylabel('Masked', rotation=0, labelpad=50, fontsize=14, va='center')

        imputed = imputed_images[i].reshape(28, 28).numpy()
        axes[2, i].imshow(imputed, cmap='gray', vmin=-1, vmax=1)
        axes[2, i].axis('off')
        axes[2, i].set_xlabel(str(i), fontsize=14)
        if i == 0:
            axes[2, i].set_ylabel('Imputed', rotation=0, labelpad=50, fontsize=14, va='center')
    
    fig.suptitle(f'{missing_mechanism.upper()}: {missing_rate}', fontsize=16)
    plt.tight_layout()
    if save:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()