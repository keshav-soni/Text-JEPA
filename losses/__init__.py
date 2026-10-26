"""Losses package for Text-JEPA."""

from losses.prediction_loss import MultiStepPredictionLoss
from losses.sigreg import SIGRegLoss

__all__ = [
    "MultiStepPredictionLoss",
    "SIGRegLoss",
]
