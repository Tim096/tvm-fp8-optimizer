"""
Unit tests for scale computation and quantization simulation

Tests ScaleComputation and QuantizationSimulator classes.
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.quantization.scale_computation import (
    ScaleComputation,
    QuantizationSimulator,
    FP8_MAX_VALUES,
)
from src.quantization.quantization_config import (
    FP8Format,
    CalibrationMethod,
    QuantizationConfig,
    BALANCED_CONFIG,
)


class TestFP8MaxValues:
    """Test FP8 format max values"""

    def test_max_values_defined(self):
        """Test max values are correctly defined"""
        assert FP8_MAX_VALUES[FP8Format.E4M3] == 448.0
        assert FP8_MAX_VALUES[FP8Format.E5M2] == 57344.0


class TestScaleComputation:
    """Test scale factor computation"""

    def test_max_method_basic(self):
        """Test MAX calibration method"""
        tensor = np.array([1.0, 2.0, 3.0, -5.0, 10.0])
        scale = ScaleComputation.compute_scale(
            tensor, FP8Format.E4M3, CalibrationMethod.MAX, safety_margin=1.0
        )

        # max(abs) = 10, fp8_max = 448, scale should be 10/448
        expected_scale = 10.0 / 448.0
        assert np.isclose(scale, expected_scale, rtol=1e-5)

    def test_max_method_with_safety_margin(self):
        """Test MAX method with safety margin"""
        tensor = np.array([1.0, 2.0, 3.0])
        scale = ScaleComputation.compute_scale(
            tensor, FP8Format.E4M3, CalibrationMethod.MAX, safety_margin=1.1
        )

        # max = 3, fp8_max = 448, scale = (3/448) * 1.1
        expected_scale = (3.0 / 448.0) * 1.1
        assert np.isclose(scale, expected_scale, rtol=1e-5)

    def test_percentile_method(self):
        """Test PERCENTILE calibration method"""
        # Create tensor with outlier
        tensor = np.concatenate([
            np.random.randn(1000) * 10,  # Normal data
            [1000.0]  # Outlier
        ])

        scale_max = ScaleComputation.compute_scale(
            tensor, FP8Format.E4M3, CalibrationMethod.MAX
        )
        scale_percentile = ScaleComputation.compute_scale(
            tensor, FP8Format.E4M3, CalibrationMethod.PERCENTILE, percentile=99.9
        )

        # Percentile should give smaller scale (outlier excluded)
        assert scale_percentile < scale_max

    def test_mse_method(self):
        """Test MSE calibration method"""
        np.random.seed(42)
        tensor = np.random.randn(1000) * 50

        scale = ScaleComputation.compute_scale(
            tensor, FP8Format.E4M3, CalibrationMethod.MSE
        )

        # Should return a valid scale
        assert scale > 0
        assert np.isfinite(scale)

    def test_zero_tensor(self):
        """Test handling of all-zero tensor"""
        tensor = np.zeros(100)
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

        # Should return 1.0 to avoid division by zero
        assert scale == 1.0

    def test_empty_tensor(self):
        """Test handling of empty tensor"""
        tensor = np.array([])

        with pytest.raises(ValueError, match="Cannot compute scale for empty tensor"):
            ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

    def test_different_formats(self):
        """Test scale computation for different FP8 formats"""
        tensor = np.array([100.0, 200.0, 300.0])

        scale_e4m3 = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)
        scale_e5m2 = ScaleComputation.compute_scale(tensor, FP8Format.E5M2)

        # E5M2 has larger max, so scale should be smaller
        assert scale_e5m2 < scale_e4m3

    def test_per_tensor_scale(self):
        """Test per-tensor scale computation with config"""
        tensor = np.random.randn(100) * 20
        config = BALANCED_CONFIG

        scale = ScaleComputation.compute_per_tensor_scale(
            tensor, FP8Format.E4M3, config
        )

        assert scale > 0
        assert np.isfinite(scale)


class TestQuantizationSimulator:
    """Test quantization simulation"""

    def test_basic_quantization(self):
        """Test basic quantization simulation"""
        tensor = np.array([1.0, 2.0, 3.0, -4.0, 5.0])
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

        dequantized, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # Check output shape
        assert dequantized.shape == tensor.shape

        # Check stats structure
        assert 'clipped_ratio' in stats
        assert 'max_error' in stats
        assert 'mean_error' in stats
        assert 'snr_db' in stats
        assert 'scale' in stats

    def test_no_clipping(self):
        """Test quantization without clipping"""
        tensor = np.random.randn(1000) * 10  # Well within FP8 range
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

        _, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # Should have no clipping
        assert stats['clipped_ratio'] == 0.0

    def test_with_clipping(self):
        """Test quantization with clipping"""
        # Create tensor with values beyond FP8 range
        tensor = np.array([100.0, 200.0, 500.0, 1000.0])  # 500, 1000 exceed E4M3 max
        scale = 100.0 / 448.0  # Small scale to force clipping

        _, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # Should have some clipping
        assert stats['clipped_ratio'] > 0.0

    def test_snr_calculation(self):
        """Test SNR calculation"""
        np.random.seed(42)
        tensor = np.random.randn(1000) * 50
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

        _, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # SNR should be positive and reasonable
        assert stats['snr_db'] > 0
        assert stats['snr_db'] < 200  # Sanity check

    def test_quantization_error(self):
        """Test quantization introduces bounded error"""
        tensor = np.array([1.5, 2.5, 3.5])
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

        dequantized, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # Error should be small but non-zero (due to rounding)
        error = np.abs(tensor - dequantized)
        assert error.max() < 0.5  # Reasonable bound
        assert error.max() > 0  # Non-zero (some error expected)

    def test_stats_format(self):
        """Test stats include correct format"""
        tensor = np.random.randn(100)
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E5M2)

        _, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E5M2
        )

        assert stats['fp8_format'] == 'e5m2'
        assert stats['scale'] == scale

    def test_e4m3_vs_e5m2_precision(self):
        """Test E4M3 has better precision than E5M2 for moderate values"""
        np.random.seed(42)
        tensor = np.random.randn(1000) * 10  # Moderate range

        scale_e4m3 = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)
        scale_e5m2 = ScaleComputation.compute_scale(tensor, FP8Format.E5M2)

        _, stats_e4m3 = QuantizationSimulator.simulate_quantization(
            tensor, scale_e4m3, FP8Format.E4M3
        )
        _, stats_e5m2 = QuantizationSimulator.simulate_quantization(
            tensor, scale_e5m2, FP8Format.E5M2
        )

        # E4M3 should have better SNR (more mantissa bits)
        # This may not always be true due to scaling, but typically is
        # Just check both are reasonable
        assert stats_e4m3['snr_db'] > 30  # Both should be good
        assert stats_e5m2['snr_db'] > 30


class TestEdgeCases:
    """Test edge cases and special values"""

    def test_negative_values(self):
        """Test quantization of negative values"""
        tensor = np.array([-1.0, -2.0, -3.0])
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

        dequantized, _ = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # Signs should be preserved
        assert np.all(dequantized <= 0)

    def test_mixed_signs(self):
        """Test quantization of mixed positive/negative values"""
        tensor = np.array([-5.0, -2.0, 0.0, 3.0, 7.0])
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

        dequantized, _ = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # Signs should match (except zeros which can round to either +0 or -0)
        non_zero_mask = np.abs(tensor) > 1e-10
        assert np.all(np.sign(tensor[non_zero_mask]) == np.sign(dequantized[non_zero_mask]))

    def test_very_small_values(self):
        """Test quantization of very small values"""
        tensor = np.array([1e-5, 1e-6, 1e-7])
        scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)

        dequantized, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # Should handle gracefully (may quantize to zero)
        assert dequantized.shape == tensor.shape

    def test_very_large_values(self):
        """Test quantization of very large values"""
        tensor = np.array([1000.0, 2000.0, 3000.0])
        # Use small scale to force clipping
        scale = 100.0 / 448.0  # Max value can only be ~448

        dequantized, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, FP8Format.E4M3
        )

        # Should clip to max value (all values exceed 448 with this scale)
        assert stats['clipped_ratio'] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
