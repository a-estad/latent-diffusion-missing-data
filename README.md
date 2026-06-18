# Latent Diffusion for Missing Data

Code for the paper [**"Latent Diffusion for Missing Data"**](https://arxiv.org/abs/2605.28427), Alberte Heering Estad, Ignacio Peis, Jes Frellsen.

## Setup

```bash
conda env create -f environment.yml
conda activate ldmiss
```

The environment targets the CUDA 11.8 build of PyTorch; see `environment.yml`
for a CPU-only install. MNIST is downloaded automatically on first run into
`data/`. Training assumes a GPU; without one it falls back to CPU (slow).

## Training

```bash
# Pixel-space DDPM
python -m src.scripts.train +experiment=diffusion/ddpm

# β-VAE, then latent diffusion (LDM needs a trained β-VAE first)
python -m src.scripts.train +experiment=other/beta_vae
# set the LDM's autoencoder_path to the β-VAE folder printed above, then:
python -m src.scripts.train +experiment=diffusion/ldm

# DiffPuter baseline and the MNIST classifier (needed for FID/IS)
python -m src.scripts.train +experiment=diffusion/diffputer
python -m src.scripts.train +experiment=other/mnist_classifier
```

Each run prints `EXPERIMENT_PATH=<folder>` and writes the model and resolved
config under `output/experiments/...`. Override any config value on the command
line, e.g. the training missing rate and seed (paper uses rates
`{0.0, 0.1, 0.3, 0.5, 0.6, 0.8}` and seeds `42, 43, 44`):

```bash
python -m src.scripts.train +experiment=diffusion/ddpm \
    experiment.dataset.missing_rate=0.3 experiment.training.seed=43
```

## Sampling and imputation

```bash
# Generate samples and (optionally) evaluate FID/IS against the classifier
python -m src.scripts.sample <experiment_path> --num-samples 10000 --save-samples
python -m src.scripts.evaluate_samples <experiment_path> <classifier_path>

# Impute at a 50% test missing rate, save the imputations, then evaluate
python -m src.scripts.impute <experiment_path> \
    --num-imputations 10000 --missing-mechanism mcar --missing-rate 0.5 \
    --method guidance --name imputations --save-imputations
python -m src.scripts.evaluate_imputations <experiment_path> imputations.pt <classifier_path>
```

`--method` is `guidance` (self-guidance, DDPM/LDM), `replacement` (DDPM) or
`autoencoder` (LDM). MSE is computed over the missing entries only; FID/IS are
computed on the imputed images with observed entries restored from the originals.

## Hyperparameter sweeps (optional)

```bash
python -m src.scripts.sweep +sweep=ddpm # or +sweep=ldm, +sweep=mnist_classifier
```

## Reproducing the figures

Pre-computed metrics are in `notebooks/results_data/`. Open
`notebooks/results.ipynb` (sample quality) and `notebooks/imputation.ipynb`
(imputation) and run from the repository root.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{estad2026latentdiffusionmissingdata,
      title={Latent Diffusion for Missing Data}, 
      author={Alberte Heering Estad and Ignacio Peis and Jes Frellsen},
      year={2026},
      eprint={2605.28427},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.28427}, 
}
```

## License

MIT (see `LICENSE`). Parts of the model code are adapted from other projects;
see `THIRD_PARTY_LICENSES.md` for sources and their licenses.
