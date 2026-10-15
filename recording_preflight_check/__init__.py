"""Guided preflight quality check for the shoulder/elbow recording setup."""

from .analysis import Phase, QualityThresholds, analyze_preflight

__all__ = ["Phase", "QualityThresholds", "analyze_preflight"]
