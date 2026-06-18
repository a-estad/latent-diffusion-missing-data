"""Hydra/OmegaConf helper resolvers.

Register resolvers that let configs perform simple operations like
converting a fractional missing-rate to a percent and multiplying
values inside OmegaConf/Hydra interpolation expressions.
"""
from omegaconf import OmegaConf


def _to_percent(x: str) -> str:
    try:
        mr = float(x)
    except Exception:
        return x
    if mr <= 1:
        return str(int(round(mr * 100)))
    return str(int(mr))


def _mul(x: str, y: str) -> str:
    try:
        return str(float(x) * float(y))
    except Exception:
        # fall back to a readable string if conversion fails
        return f"{x}*{y}"


def register_resolvers() -> None:
    """Register custom OmegaConf resolvers used by Hydra configs.

    Resolvers:
    - `percent`: convert fraction->percent (e.g. 0.5 -> "50") or pass through ints
    - `mul`: multiply two numeric values (returns string)
    """
    OmegaConf.register_new_resolver("percent", lambda x: _to_percent(x), replace=True)
    OmegaConf.register_new_resolver("mul", lambda x, y: _mul(x, y), replace=True)


__all__ = ["register_resolvers"]
