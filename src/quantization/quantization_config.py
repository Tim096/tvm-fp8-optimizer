"""
Quantization Configuration Classes

Defines configuration options for FP8 quantization.
No TVM dependency - can be used standalone.
"""

from dataclasses import dataclass
from typing import Literal, Optional
from enum import Enum


class FP8Format(Enum):
    """FP8 format types"""
    E4M3 = "e4m3"  # 1 sign + 4 exponent + 3 mantissa
    E5M2 = "e5m2"  # 1 sign + 5 exponent + 2 mantissa


class CalibrationMethod(Enum):
    """Methods for computing scale factors"""
    MAX = "max"              # max(abs(tensor))
    PERCENTILE = "percentile"  # 99.9th percentile
    MSE = "mse"              # Minimize mean squared error
    ENTROPY = "entropy"      # Minimize KL divergence


@dataclass
class QuantizationConfig:
    """
    Configuration for FP8 quantization pass.

    This class defines all parameters for the quantization strategy,
    including format selection, scaling method, and optimization options.

    Attributes:
        weight_format: FP8 format for weights (typically E4M3 for precision)
        activation_format: FP8 format for activations (typically E5M2 for range)
        accumulation_dtype: Data type for accumulation (FP32 for accuracy)
        per_channel: Whether to use per-channel quantization (vs per-tensor)
        symmetric: Whether to use symmetric quantization (zero-point = 0)
        calibration_method: Method to compute scale factors
        calibration_percentile: Percentile for PERCENTILE method (e.g., 99.9)
        safety_margin: Safety margin for scale factor (e.g., 1.01 = 1% margin)
        quantize_weights: Whether to quantize weights
        quantize_activations: Whether to quantize activations
        skip_first_layer: Skip quantizing first layer (often sensitive)
        skip_last_layer: Skip quantizing last layer (often sensitive)

    Example:
        >>> # Conservative config for initial testing
        >>> config = QuantizationConfig(
        ...     weight_format=FP8Format.E4M3,
        ...     activation_format=FP8Format.E5M2,
        ...     per_channel=False,  # Start simple
        ...     safety_margin=1.02  # 2% margin
        ... )

        >>> # Aggressive config for maximum performance
        >>> config = QuantizationConfig(
        ...     per_channel=True,  # Better accuracy
        ...     calibration_method=CalibrationMethod.MSE,
        ...     safety_margin=1.0  # No margin
        ... )
    """

    # Format selection
    weight_format: FP8Format = FP8Format.E4M3
    activation_format: FP8Format = FP8Format.E5M2
    accumulation_dtype: str = "float32"

    # Quantization granularity
    per_channel: bool = False  # Start with per-tensor for simplicity
    symmetric: bool = True     # Asymmetric not supported yet

    # Scale computation
    calibration_method: CalibrationMethod = CalibrationMethod.MAX
    calibration_percentile: float = 99.9  # Used if method=PERCENTILE
    safety_margin: float = 1.01  # 1% safety margin

    # What to quantize
    quantize_weights: bool = True
    quantize_activations: bool = True

    # Layer selection
    skip_first_layer: bool = False  # Often sensitive to quantization
    skip_last_layer: bool = False   # Often sensitive to quantization

    def validate(self) -> None:
        """
        Validate configuration parameters.

        Raises:
            ValueError: If configuration is invalid
        """
        if not self.symmetric:
            raise NotImplementedError("Asymmetric quantization not implemented yet")

        if self.per_channel:
            # Per-channel will be implemented in Phase 2
            raise NotImplementedError("Per-channel quantization not implemented yet")

        if self.calibration_method == CalibrationMethod.PERCENTILE:
            if not (0 < self.calibration_percentile < 100):
                raise ValueError(
                    f"Percentile must be in (0, 100), got {self.calibration_percentile}"
                )

        if self.safety_margin < 1.0:
            raise ValueError(
                f"Safety margin must be >= 1.0, got {self.safety_margin}"
            )

        if not (self.quantize_weights or self.quantize_activations):
            raise ValueError("Must quantize at least weights or activations")

    def __post_init__(self):
        """Validate config after initialization"""
        self.validate()

    def to_dict(self) -> dict:
        """Convert config to dictionary for serialization"""
        return {
            'weight_format': self.weight_format.value,
            'activation_format': self.activation_format.value,
            'accumulation_dtype': self.accumulation_dtype,
            'per_channel': self.per_channel,
            'symmetric': self.symmetric,
            'calibration_method': self.calibration_method.value,
            'calibration_percentile': self.calibration_percentile,
            'safety_margin': self.safety_margin,
            'quantize_weights': self.quantize_weights,
            'quantize_activations': self.quantize_activations,
            'skip_first_layer': self.skip_first_layer,
            'skip_last_layer': self.skip_last_layer,
        }

    @classmethod
    def from_dict(cls, config_dict: dict) -> 'QuantizationConfig':
        """Create config from dictionary"""
        # Convert string enums back to enum types
        config_dict = config_dict.copy()
        config_dict['weight_format'] = FP8Format(config_dict['weight_format'])
        config_dict['activation_format'] = FP8Format(config_dict['activation_format'])
        config_dict['calibration_method'] = CalibrationMethod(config_dict['calibration_method'])
        return cls(**config_dict)


# Predefined configurations for common use cases

CONSERVATIVE_CONFIG = QuantizationConfig(
    weight_format=FP8Format.E4M3,
    activation_format=FP8Format.E5M2,
    per_channel=False,
    calibration_method=CalibrationMethod.MAX,
    safety_margin=1.02,  # 2% margin
    skip_first_layer=True,
    skip_last_layer=True,
)
"""Conservative config: Skip sensitive layers, use safety margin"""

BALANCED_CONFIG = QuantizationConfig(
    weight_format=FP8Format.E4M3,
    activation_format=FP8Format.E5M2,
    per_channel=False,
    calibration_method=CalibrationMethod.MAX,
    safety_margin=1.01,  # 1% margin
    skip_first_layer=False,
    skip_last_layer=False,
)
"""Balanced config: Default settings, good starting point"""

AGGRESSIVE_CONFIG = QuantizationConfig(
    weight_format=FP8Format.E4M3,
    activation_format=FP8Format.E4M3,  # Use E4M3 for both (more precision)
    per_channel=False,  # Will be True when implemented
    calibration_method=CalibrationMethod.MAX,
    safety_margin=1.0,  # No margin
    skip_first_layer=False,
    skip_last_layer=False,
)
"""Aggressive config: Maximum quantization, no safety margins"""


if __name__ == "__main__":
    # Test config creation
    print("=== Testing Quantization Configs ===\n")

    # Test conservative config
    print("Conservative Config:")
    print(CONSERVATIVE_CONFIG)
    print(f"Dict: {CONSERVATIVE_CONFIG.to_dict()}\n")

    # Test balanced config
    print("Balanced Config:")
    print(BALANCED_CONFIG)
    print()

    # Test custom config
    print("Custom Config:")
    custom = QuantizationConfig(
        weight_format=FP8Format.E4M3,
        activation_format=FP8Format.E5M2,
        calibration_method=CalibrationMethod.PERCENTILE,
        calibration_percentile=99.5
    )
    print(custom)
    print()

    # Test validation
    print("Testing validation:")
    try:
        invalid = QuantizationConfig(safety_margin=0.9)
    except ValueError as e:
        print(f"✓ Caught invalid config: {e}")

    # Test serialization
    print("\nTesting serialization:")
    config_dict = BALANCED_CONFIG.to_dict()
    restored = QuantizationConfig.from_dict(config_dict)
    print(f"✓ Serialization works: {restored == BALANCED_CONFIG}")
