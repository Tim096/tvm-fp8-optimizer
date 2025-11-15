"""
Unit tests for quantization configuration classes

Tests the QuantizationConfig class and related enums.
"""

import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.quantization.quantization_config import (
    QuantizationConfig,
    FP8Format,
    CalibrationMethod,
    CONSERVATIVE_CONFIG,
    BALANCED_CONFIG,
    AGGRESSIVE_CONFIG,
)


class TestFP8Format:
    """Test FP8Format enum"""

    def test_format_values(self):
        """Test enum values are correct"""
        assert FP8Format.E4M3.value == "e4m3"
        assert FP8Format.E5M2.value == "e5m2"

    def test_format_creation(self):
        """Test creating format from string"""
        assert FP8Format("e4m3") == FP8Format.E4M3
        assert FP8Format("e5m2") == FP8Format.E5M2


class TestCalibrationMethod:
    """Test CalibrationMethod enum"""

    def test_method_values(self):
        """Test enum values"""
        assert CalibrationMethod.MAX.value == "max"
        assert CalibrationMethod.PERCENTILE.value == "percentile"
        assert CalibrationMethod.MSE.value == "mse"
        assert CalibrationMethod.ENTROPY.value == "entropy"


class TestQuantizationConfig:
    """Test QuantizationConfig class"""

    def test_default_config(self):
        """Test default configuration"""
        config = QuantizationConfig()

        assert config.weight_format == FP8Format.E4M3
        assert config.activation_format == FP8Format.E5M2
        assert config.accumulation_dtype == "float32"
        assert config.per_channel == False
        assert config.symmetric == True
        assert config.calibration_method == CalibrationMethod.MAX
        assert config.safety_margin == 1.01
        assert config.quantize_weights == True
        assert config.quantize_activations == True

    def test_custom_config(self):
        """Test creating custom configuration"""
        config = QuantizationConfig(
            weight_format=FP8Format.E5M2,
            activation_format=FP8Format.E4M3,
            safety_margin=1.05,
            skip_first_layer=True,
        )

        assert config.weight_format == FP8Format.E5M2
        assert config.activation_format == FP8Format.E4M3
        assert config.safety_margin == 1.05
        assert config.skip_first_layer == True

    def test_validation_safety_margin(self):
        """Test safety margin validation"""
        with pytest.raises(ValueError, match="Safety margin must be >= 1.0"):
            QuantizationConfig(safety_margin=0.9)

    def test_validation_percentile(self):
        """Test percentile validation"""
        with pytest.raises(ValueError, match="Percentile must be in"):
            QuantizationConfig(
                calibration_method=CalibrationMethod.PERCENTILE,
                calibration_percentile=101.0
            )

    def test_validation_asymmetric(self):
        """Test asymmetric quantization not supported"""
        with pytest.raises(NotImplementedError, match="Asymmetric"):
            QuantizationConfig(symmetric=False)

    def test_validation_per_channel(self):
        """Test per-channel quantization not supported"""
        with pytest.raises(NotImplementedError, match="Per-channel"):
            QuantizationConfig(per_channel=True)

    def test_validation_at_least_one(self):
        """Test must quantize at least weights or activations"""
        with pytest.raises(ValueError, match="Must quantize at least"):
            QuantizationConfig(
                quantize_weights=False,
                quantize_activations=False
            )

    def test_to_dict(self):
        """Test serialization to dictionary"""
        config = QuantizationConfig()
        config_dict = config.to_dict()

        assert isinstance(config_dict, dict)
        assert config_dict['weight_format'] == 'e4m3'
        assert config_dict['activation_format'] == 'e5m2'
        assert config_dict['safety_margin'] == 1.01
        assert config_dict['calibration_method'] == 'max'

    def test_from_dict(self):
        """Test deserialization from dictionary"""
        original = QuantizationConfig(safety_margin=1.05)
        config_dict = original.to_dict()
        restored = QuantizationConfig.from_dict(config_dict)

        assert restored.safety_margin == 1.05
        assert restored.weight_format == original.weight_format
        assert restored.activation_format == original.activation_format

    def test_serialization_round_trip(self):
        """Test serialization and deserialization preserves config"""
        original = QuantizationConfig(
            calibration_method=CalibrationMethod.PERCENTILE,
            calibration_percentile=99.5,
            safety_margin=1.02,
            skip_first_layer=True,
        )

        # Round trip
        config_dict = original.to_dict()
        restored = QuantizationConfig.from_dict(config_dict)

        assert restored.calibration_method == original.calibration_method
        assert restored.calibration_percentile == original.calibration_percentile
        assert restored.safety_margin == original.safety_margin
        assert restored.skip_first_layer == original.skip_first_layer


class TestPresetConfigs:
    """Test preset configurations"""

    def test_conservative_config(self):
        """Test conservative preset"""
        assert CONSERVATIVE_CONFIG.safety_margin == 1.02
        assert CONSERVATIVE_CONFIG.skip_first_layer == True
        assert CONSERVATIVE_CONFIG.skip_last_layer == True

    def test_balanced_config(self):
        """Test balanced preset"""
        assert BALANCED_CONFIG.safety_margin == 1.01
        assert BALANCED_CONFIG.skip_first_layer == False
        assert BALANCED_CONFIG.skip_last_layer == False

    def test_aggressive_config(self):
        """Test aggressive preset"""
        assert AGGRESSIVE_CONFIG.safety_margin == 1.0
        assert AGGRESSIVE_CONFIG.weight_format == FP8Format.E4M3
        assert AGGRESSIVE_CONFIG.activation_format == FP8Format.E4M3  # More precision

    def test_all_presets_valid(self):
        """Test all presets pass validation"""
        # Should not raise
        CONSERVATIVE_CONFIG.validate()
        BALANCED_CONFIG.validate()
        AGGRESSIVE_CONFIG.validate()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
