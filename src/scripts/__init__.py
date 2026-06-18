"""Entry-point scripts.

Importing this package registers the custom OmegaConf resolvers (e.g. ``percent``)
used inside the Hydra configs, so every ``python -m src.scripts.<name>`` entry
point has them available before any config is composed.
"""
from ..utils.hydra_utils import register_resolvers

register_resolvers()
