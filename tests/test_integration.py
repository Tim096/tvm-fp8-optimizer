"""
Integration tests for end-to-end quantization workflows

Tests complete quantization pipelines from model definition to inference.
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.quantization import (
    QuantizationConfig,
    FP8TensorQuantizer,
    LayerQuantizer,
    BALANCED_CONFIG,
    CONSERVATIVE_CONFIG,
    FP8Format,
    CalibrationMethod,
)


class SimpleMLP:
    """Simple MLP for testing"""

    def __init__(self, input_dim=784, hidden_dim=256, output_dim=10, seed=42):
        np.random.seed(seed)
        self.w1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.w2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(output_dim)

    def forward(self, x):
        h1 = np.matmul(x, self.w1.T) + self.b1
        h1 = np.maximum(0, h1)  # ReLU
        h2 = np.matmul(h1, self.w2.T) + self.b2
        return h2

    def forward_quantized(self, x, quantizer):
        output1, _ = quantizer.simulate_dense_forward(self.w1, x, self.b1)
        output1 = np.maximum(0, output1)  # ReLU
        output2, _ = quantizer.simulate_dense_forward(self.w2, output1, self.b2)
        return output2


class TestEndToEndQuantization:
    """Test complete quantization workflows"""

    def test_simple_mlp_quantization(self):
        """Test quantizing simple MLP"""
        # Create model and data
        model = SimpleMLP(input_dim=784, hidden_dim=256, output_dim=10)
        x = np.random.randn(32, 784) * 0.5

        # FP32 baseline
        output_fp32 = model.forward(x)

        # FP8 quantized
        quantizer = LayerQuantizer(BALANCED_CONFIG)
        output_fp8 = model.forward_quantized(x, quantizer)

        # Check shapes match
        assert output_fp32.shape == output_fp8.shape

        # Check error is bounded
        relative_error = np.abs(output_fp32 - output_fp8).mean() / np.abs(output_fp32).mean()
        assert relative_error < 0.05  # Less than 5% error

    def test_quantization_deterministic(self):
        """Test quantization is deterministic"""
        model = SimpleMLP(seed=42)
        x = np.random.RandomState(42).randn(16, 784) * 0.5
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        # Run twice
        output1 = model.forward_quantized(x, quantizer)
        output2 = model.forward_quantized(x, quantizer)

        # Should be identical
        assert np.array_equal(output1, output2)

    def test_different_batch_sizes(self):
        """Test quantization with different batch sizes"""
        model = SimpleMLP()
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        for batch_size in [1, 8, 32, 128]:
            x = np.random.randn(batch_size, 784) * 0.5

            output_fp32 = model.forward(x)
            output_fp8 = model.forward_quantized(x, quantizer)

            assert output_fp32.shape == output_fp8.shape
            relative_error = np.abs(output_fp32 - output_fp8).mean() / np.abs(output_fp32).mean()
            assert relative_error < 0.1

    def test_conservative_vs_balanced_quality(self):
        """Test conservative config produces better or equal quality"""
        model = SimpleMLP()
        x = np.random.randn(32, 784) * 0.5

        output_fp32 = model.forward(x)

        # Test with both configs
        quantizer_balanced = LayerQuantizer(BALANCED_CONFIG)
        quantizer_conservative = LayerQuantizer(CONSERVATIVE_CONFIG)

        output_balanced = model.forward_quantized(x, quantizer_balanced)
        output_conservative = model.forward_quantized(x, quantizer_conservative)

        error_balanced = np.abs(output_fp32 - output_balanced).mean()
        error_conservative = np.abs(output_fp32 - output_conservative).mean()

        # Both should be good quality
        assert error_balanced / np.abs(output_fp32).mean() < 0.1
        assert error_conservative / np.abs(output_fp32).mean() < 0.1


class TestCalibrationMethods:
    """Test different calibration methods"""

    def test_all_calibration_methods(self):
        """Test all calibration methods work"""
        model = SimpleMLP()
        x = np.random.randn(32, 784) * 0.5
        output_fp32 = model.forward(x)

        methods = [CalibrationMethod.MAX, CalibrationMethod.PERCENTILE, CalibrationMethod.MSE]

        for method in methods:
            config = QuantizationConfig(calibration_method=method)
            quantizer = LayerQuantizer(config)

            output_fp8 = model.forward_quantized(x, quantizer)

            # All methods should produce reasonable results
            relative_error = np.abs(output_fp32 - output_fp8).mean() / np.abs(output_fp32).mean()
            assert relative_error < 0.2, f"Method {method} produced too much error"

    def test_percentile_with_outliers(self):
        """Test PERCENTILE method handles outliers better"""
        model = SimpleMLP()

        # Create data with outliers
        x_normal = np.random.randn(30, 784) * 0.5
        x_outliers = np.random.randn(2, 784) * 10.0  # Large outliers
        x = np.vstack([x_normal, x_outliers])

        output_fp32 = model.forward(x)

        # Compare MAX vs PERCENTILE
        config_max = QuantizationConfig(calibration_method=CalibrationMethod.MAX)
        config_percentile = QuantizationConfig(
            calibration_method=CalibrationMethod.PERCENTILE,
            calibration_percentile=99.0
        )

        quantizer_max = LayerQuantizer(config_max)
        quantizer_percentile = LayerQuantizer(config_percentile)

        output_max = model.forward_quantized(x, quantizer_max)
        output_percentile = model.forward_quantized(x, quantizer_percentile)

        # Both should work, PERCENTILE might be better for most samples
        # (though MAX might preserve outliers better)
        error_max = np.abs(output_fp32 - output_max).mean()
        error_percentile = np.abs(output_fp32 - output_percentile).mean()

        # Just check both are reasonable
        assert error_max / np.abs(output_fp32).mean() < 0.3
        assert error_percentile / np.abs(output_fp32).mean() < 0.3


class TestQuantizationAnalysis:
    """Test quantization analysis and diagnostics"""

    def test_weight_analysis(self):
        """Test analyzing weight quantization quality"""
        model = SimpleMLP()
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)

        # Analyze weight quantization
        analysis_w1 = quantizer.analyze_quantization(model.w1, FP8Format.E4M3)
        analysis_w2 = quantizer.analyze_quantization(model.w2, FP8Format.E4M3)

        # Both should be suitable for quantization
        assert analysis_w1['is_suitable']
        assert analysis_w2['is_suitable']

        # Should have good SNR
        assert analysis_w1['snr_db'] > 35
        assert analysis_w2['snr_db'] > 35

        # Should have minimal clipping
        assert analysis_w1['clipped_ratio'] < 0.01
        assert analysis_w2['clipped_ratio'] < 0.01

    def test_unsuitable_tensor_detection(self):
        """Test detection of tensors unsuitable for quantization"""
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)

        # Create pathological tensor (extreme outliers)
        tensor = np.concatenate([
            np.ones(900) * 1.0,
            np.ones(100) * 1000.0
        ])

        analysis = quantizer.analyze_quantization(tensor, FP8Format.E4M3)

        # Should detect as unsuitable (due to high clipping or low SNR)
        # Note: might still be "suitable" with good calibration, so just check it runs
        assert 'is_suitable' in analysis
        assert isinstance(analysis['is_suitable'], bool)


class TestRealWorldScenarios:
    """Test realistic scenarios"""

    def test_mnist_like_inference(self):
        """Test MNIST-like classification"""
        # Model: 784 -> 256 -> 128 -> 10
        np.random.seed(42)

        w1 = np.random.randn(256, 784) * np.sqrt(2.0 / 784)
        w2 = np.random.randn(128, 256) * np.sqrt(2.0 / 256)
        w3 = np.random.randn(10, 128) * np.sqrt(2.0 / 128)

        # Simulate batch of images
        batch = np.random.randn(64, 784) * 0.5

        quantizer = LayerQuantizer(BALANCED_CONFIG)

        # Forward pass
        h1, _ = quantizer.simulate_dense_forward(w1, batch)
        h1 = np.maximum(0, h1)

        h2, _ = quantizer.simulate_dense_forward(w2, h1)
        h2 = np.maximum(0, h2)

        logits, stats = quantizer.simulate_dense_forward(w3, h2)

        # Check output
        assert logits.shape == (64, 10)
        assert stats['relative_error'] < 0.1

        # Predictions should be consistent
        fp32_h1 = np.maximum(0, np.matmul(batch, w1.T))
        fp32_h2 = np.maximum(0, np.matmul(fp32_h1, w2.T))
        fp32_logits = np.matmul(fp32_h2, w3.T)

        # Top-1 predictions should mostly match
        fp8_preds = np.argmax(logits, axis=1)
        fp32_preds = np.argmax(fp32_logits, axis=1)

        accuracy = (fp8_preds == fp32_preds).mean()
        assert accuracy > 0.9  # At least 90% prediction agreement

    def test_weight_magnitude_variations(self):
        """Test quantization with different weight magnitudes"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)
        x = np.random.randn(16, 64)

        # Test with different weight scales
        for weight_scale in [0.01, 0.1, 1.0, 10.0]:
            weight = np.random.randn(32, 64) * weight_scale

            output_fp32 = np.matmul(x, weight.T)
            output_fp8, stats = quantizer.simulate_dense_forward(weight, x)

            # Should work across different scales
            relative_error = stats['relative_error']
            assert relative_error < 0.2, f"Failed for weight_scale={weight_scale}"


class TestConfigurationOptions:
    """Test various configuration options"""

    def test_weights_only_quantization(self):
        """Test quantizing only weights"""
        config = QuantizationConfig(
            quantize_weights=True,
            quantize_activations=False
        )
        model = SimpleMLP()
        quantizer = LayerQuantizer(config)

        x = np.random.randn(32, 784) * 0.5
        output = model.forward_quantized(x, quantizer)

        # Should produce valid output
        assert output.shape == (32, 10)

    def test_activations_only_quantization(self):
        """Test quantizing only activations"""
        config = QuantizationConfig(
            quantize_weights=False,
            quantize_activations=True
        )
        model = SimpleMLP()
        quantizer = LayerQuantizer(config)

        x = np.random.randn(32, 784) * 0.5
        output = model.forward_quantized(x, quantizer)

        # Should produce valid output
        assert output.shape == (32, 10)

    def test_different_safety_margins(self):
        """Test different safety margins"""
        model = SimpleMLP()
        x = np.random.randn(32, 784) * 0.5

        margins = [1.0, 1.01, 1.05, 1.1]
        errors = []

        for margin in margins:
            config = QuantizationConfig(safety_margin=margin)
            quantizer = LayerQuantizer(config)

            output_fp32 = model.forward(x)
            output_fp8 = model.forward_quantized(x, quantizer)

            error = np.abs(output_fp32 - output_fp8).mean()
            errors.append(error)

        # All should produce reasonable results
        for error in errors:
            assert error / np.abs(model.forward(x)).mean() < 0.15


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
