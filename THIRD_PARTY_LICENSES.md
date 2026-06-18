# Third-Party Code and Licenses

Parts of this repository are adapted from other open-source projects. Each is
listed below with the files it covers, the upstream source, and its license.
The project as a whole is released under the MIT License (see `LICENSE`).

## DDPM++ score network
- **Files:** `src/networks/ddpm_pp.py`
- **Adapted from:** Yang Song et al., *Score-Based Generative Modeling through
  Stochastic Differential Equations* (ICLR 2021), https://github.com/yang-song/score_sde_pytorch
- **License:** Apache License 2.0
- **Notes:** simplified for single-channel MNIST; progressive growing and FIR
  filtering removed.

## VAE encoder / decoder building blocks
- **Files:** `src/networks/components.py`, `src/networks/encoder.py`,
  `src/networks/decoder.py`
- **Adapted from:** Rombach et al., *High-Resolution Image Synthesis with Latent
  Diffusion Models* (CVPR 2022), https://github.com/CompVis/latent-diffusion
- **License:** MIT License

## DiffPuter
- **Files:** `src/models/diffputer.py`
- **Adapted from:** Zhang et al., *DiffPuter: Empowering Diffusion Models for
  Missing Data Imputation* (2025), https://github.com/hengruizhang98/DiffPuter.
- **License:** MIT License
