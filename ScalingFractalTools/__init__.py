"""
ScalingFractalTools - A comprehensive tool for fractal dimension calculations

This package provides tools for calculating accurate box-counting dimensions
through visual scaling analysis.
"""

__version__ = "0.2.0"

from .module1 import (
    box_count_histogram_2d,
    box_scaler_preview,
    box_scaler_preview_histogram_multipanel,
    user_defined_box_dim,
)

# Make these functions available at the package level
__all__ = [
    "box_count_histogram_2d",
    "box_scaler_preview",
    "box_scaler_preview_histogram_multipanel",
    "user_defined_box_dim",
]