"""
FP8 Quantization Toolkit

A research toolkit for FP8 quantization in deep learning models.

Example:
    >>> from fp8_quantization_toolkit import (
    ...     FP8TensorQuantizer,
    ...     LayerQuantizer,
    ...     BALANCED_CONFIG,
    ...     FP8Format
    ... )
    >>>
    >>> # Quantize a tensor
    >>> quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
    >>> weight = np.random.randn(256, 128)
    >>> quantized, scale = quantizer.quantize_weight(weight)
"""

__version__ = "0.1.0"
__author__ = "Tim096"

# Import quantization components
from src.quantization.quantization_config import (
    QuantizationConfig,
    FP8Format,
    CalibrationMethod,
    CONSERVATIVE_CONFIG,
    BALANCED_CONFIG,
    AGGRESSIVE_CONFIG,
)

from src.quantization.scale_computation import (
    ScaleComputation,
    QuantizationSimulator,
)

from src.quantization.fp8_quantizer import (
    FP8TensorQuantizer,
    LayerQuantizer,
)

# Import FP8 emulator components
from src.fp8_emulator.fp8_formats import (
    FP8E4M3,
    FP8E5M2,
)

__all__ = [
    # Version
    "__version__",

    # Configuration
    "QuantizationConfig",
    "FP8Format",
    "CalibrationMethod",
    "CONSERVATIVE_CONFIG",
    "BALANCED_CONFIG",
    "AGGRESSIVE_CONFIG",

    # Scale computation
    "ScaleComputation",
    "QuantizationSimulator",

    # Quantizers
    "FP8TensorQuantizer",
    "LayerQuantizer",

    # FP8 formats
    "FP8E4M3",
    "FP8E5M2",
]
