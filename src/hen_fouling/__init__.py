"""Coupled 5-HEX crude-preheat fouling twin, R_f estimator, and MILP scheduler."""

from hen_fouling.params import (
    EconomicsParams,
    ExchangerSpec,
    FoulingParams,
    TrainConfig,
    load_train_config,
)

__all__ = [
    "EconomicsParams",
    "ExchangerSpec",
    "FoulingParams",
    "TrainConfig",
    "load_train_config",
]
__version__ = "0.1.0"
