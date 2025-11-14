"""
FP8 Quantization Module

This module provides quantization utilities for converting FP32/FP16
neural networks to FP8 format.

Main components:
- QuantizationConfig: Configuration classes
- ScaleComputation: Scale factor computation algorithms
- FP8TensorQuantizer: Tensor-level quantization
- LayerQuantizer: Layer-level quantization

Example:
    >>> from src.quantization import (
    ...     QuantizationConfig, FP8TensorQuantizer, BALANCED_CONFIG
    ... )
    >>> quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
    >>> quantized_weight, scale = quantizer.quantize_weight(weight)
"""

from .quantization_config import (
    QuantizationConfig,
    FP8Format,
    CalibrationMethod,
    CONSERVATIVE_CONFIG,
    BALANCED_CONFIG,
    AGGRESSIVE_CONFIG,
)

from .scale_computation import (
    ScaleComputation,
    QuantizationSimulator,
)

from .fp8_quantizer import (
    FP8TensorQuantizer,
    LayerQuantizer,
)

__all__ = [
    # Config
    'QuantizationConfig',
    'FP8Format',
    'CalibrationMethod',
    'CONSERVATIVE_CONFIG',
    'BALANCED_CONFIG',
    'AGGRESSIVE_CONFIG',
    # Scale computation
    'ScaleComputation',
    'QuantizationSimulator',
    # Quantizers
    'FP8TensorQuantizer',
    'LayerQuantizer',
]

__version__ = '0.1.0'
