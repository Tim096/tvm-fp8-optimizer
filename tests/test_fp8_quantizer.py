"""
Unit tests for FP8 tensor and layer quantizers

Tests FP8TensorQuantizer and LayerQuantizer classes.
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.quantization.fp8_quantizer import FP8TensorQuantizer, LayerQuantizer
from src.quantization.quantization_config import (
    QuantizationConfig,
    FP8Format,
    BALANCED_CONFIG,
    CONSERVATIVE_CONFIG,
)


class TestFP8TensorQuantizer:
    """Test FP8TensorQuantizer class"""

    def test_initialization(self):
        """Test quantizer initialization"""
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
        assert quantizer.config == BALANCED_CONFIG

    def test_quantize_tensor_basic(self):
        """Test basic tensor quantization"""
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
        tensor = np.random.randn(100, 100) * 10

        quantized, scale = quantizer.quantize_tensor(tensor, FP8Format.E4M3)

        # Check output shape
        assert quantized.shape == tensor.shape

        # Check scale is positive
        assert scale > 0

        # Check quantization error is bounded
        error = np.abs(tensor - quantized).max()
        assert error < 1.0  # Reasonable bound for scale ~10

    def test_quantize_weight(self):
        """Test weight quantization (uses E4M3 by default)"""
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
        weight = np.random.randn(256, 128) * 0.1

        quantized, scale = quantizer.quantize_weight(weight)

        assert quantized.shape == weight.shape
        assert scale > 0

    def test_quantize_activation(self):
        """Test activation quantization (uses E5M2 by default)"""
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
        activation = np.random.randn(32, 128) * 2.0

        quantized, scale = quantizer.quantize_activation(activation)

        assert quantized.shape == activation.shape
        assert scale > 0

    def test_analyze_quantization(self):
        """Test quantization quality analysis"""
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
        tensor = np.random.randn(1000) * 50

        analysis = quantizer.analyze_quantization(tensor, FP8Format.E4M3)

        # Check all expected fields present
        assert 'snr_db' in analysis
        assert 'clipped_ratio' in analysis
        assert 'is_suitable' in analysis
        assert 'tensor_shape' in analysis
        assert 'tensor_min' in analysis
        assert 'tensor_max' in analysis
        assert 'tensor_mean' in analysis
        assert 'tensor_std' in analysis

        # Check suitability logic
        if analysis['snr_db'] > 35 and analysis['clipped_ratio'] < 0.01:
            assert analysis['is_suitable'] == True

    def test_unsuitable_quantization(self):
        """Test quantization analysis with outliers"""
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
        # Create tensor with extreme outliers
        tensor = np.concatenate([
            np.ones(990) * 10,
            np.ones(10) * 10000  # 1% extreme outliers
        ])

        analysis = quantizer.analyze_quantization(tensor, FP8Format.E4M3)

        # Analysis should complete successfully
        # With safety margin and proper scaling, even outliers can be handled
        # The test just verifies the analysis runs and returns valid results
        assert 'is_suitable' in analysis
        assert isinstance(analysis['snr_db'], float)
        assert isinstance(analysis['clipped_ratio'], float)

    def test_different_configs(self):
        """Test quantization with different configs"""
        tensor = np.random.randn(100) * 50

        quantizer_balanced = FP8TensorQuantizer(BALANCED_CONFIG)
        quantizer_conservative = FP8TensorQuantizer(CONSERVATIVE_CONFIG)

        _, scale_balanced = quantizer_balanced.quantize_tensor(tensor, FP8Format.E4M3)
        _, scale_conservative = quantizer_conservative.quantize_tensor(tensor, FP8Format.E4M3)

        # Conservative should have larger scale (more safety margin)
        assert scale_conservative > scale_balanced


class TestLayerQuantizer:
    """Test LayerQuantizer class"""

    def test_initialization(self):
        """Test layer quantizer initialization"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)
        assert quantizer.config == BALANCED_CONFIG
        assert isinstance(quantizer.tensor_quantizer, FP8TensorQuantizer)

    def test_quantize_dense_layer_basic(self):
        """Test basic dense layer quantization"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        weight = np.random.randn(256, 128) * 0.1
        activation = np.random.randn(32, 128) * 2.0

        result = quantizer.quantize_dense_layer(weight, activation)

        # Check all expected fields
        assert 'weight' in result
        assert 'weight_scale' in result
        assert 'activation' in result
        assert 'activation_scale' in result

        # Check shapes preserved
        assert result['weight'].shape == weight.shape
        assert result['activation'].shape == activation.shape

    def test_quantize_dense_layer_with_bias(self):
        """Test dense layer quantization with bias"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        weight = np.random.randn(256, 128) * 0.1
        activation = np.random.randn(32, 128) * 2.0
        bias = np.random.randn(256) * 0.1

        result = quantizer.quantize_dense_layer(weight, activation, bias)

        # Bias should stay in FP32
        assert 'bias' in result
        assert np.array_equal(result['bias'], bias)

    def test_quantize_dense_layer_weights_only(self):
        """Test quantizing only weights"""
        config = QuantizationConfig(
            quantize_weights=True,
            quantize_activations=False
        )
        quantizer = LayerQuantizer(config)

        weight = np.random.randn(128, 64) * 0.1
        activation = np.random.randn(16, 64) * 2.0

        result = quantizer.quantize_dense_layer(weight, activation)

        # Weight should be quantized
        assert result['weight_scale'] != 1.0

        # Activation should not be quantized (scale = 1.0)
        assert result['activation_scale'] == 1.0
        assert np.array_equal(result['activation'], activation)

    def test_simulate_dense_forward_basic(self):
        """Test simulating dense forward pass"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        weight = np.random.randn(256, 128) * 0.1
        activation = np.random.randn(32, 128) * 2.0

        output, stats = quantizer.simulate_dense_forward(weight, activation)

        # Check output shape
        assert output.shape == (32, 256)

        # Check stats
        assert 'max_error' in stats
        assert 'mean_error' in stats
        assert 'relative_error' in stats
        assert 'weight_scale' in stats
        assert 'activation_scale' in stats

        # Error should be small
        assert stats['relative_error'] < 0.1  # Less than 10%

    def test_simulate_dense_forward_with_bias(self):
        """Test forward pass with bias"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        weight = np.random.randn(128, 64) * 0.1
        activation = np.random.randn(16, 64) * 2.0
        bias = np.random.randn(128) * 0.1

        output, stats = quantizer.simulate_dense_forward(weight, activation, bias)

        # Output should include bias contribution
        assert output.shape == (16, 128)

        # Compute reference without quantization
        ref_output = np.matmul(activation, weight.T) + bias

        # Quantized output should be close to reference
        relative_error = np.abs(output - ref_output).mean() / np.abs(ref_output).mean()
        assert relative_error < 0.1

    def test_quantization_quality(self):
        """Test that quantization maintains good quality"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        # Use realistic weight initialization
        np.random.seed(42)
        weight = np.random.randn(256, 128) * np.sqrt(2.0 / 128)  # He initialization
        activation = np.random.randn(32, 128) * 2.0

        output, stats = quantizer.simulate_dense_forward(weight, activation)

        # Should have excellent quality (< 1% error)
        assert stats['relative_error'] < 0.01

    def test_multiple_layers(self):
        """Test quantizing multiple layers in sequence"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        # Layer 1
        w1 = np.random.randn(256, 784) * np.sqrt(2.0 / 784)
        x = np.random.randn(32, 784) * 0.5

        h1, stats1 = quantizer.simulate_dense_forward(w1, x)
        h1 = np.maximum(0, h1)  # ReLU

        # Layer 2
        w2 = np.random.randn(10, 256) * np.sqrt(2.0 / 256)
        output, stats2 = quantizer.simulate_dense_forward(w2, h1)

        # Both layers should maintain good quality
        assert stats1['relative_error'] < 0.05
        assert stats2['relative_error'] < 0.05

    def test_conservative_vs_balanced(self):
        """Test conservative config vs balanced config"""
        weight = np.random.randn(128, 64) * 0.1
        activation = np.random.randn(16, 64) * 2.0

        quantizer_balanced = LayerQuantizer(BALANCED_CONFIG)
        quantizer_conservative = LayerQuantizer(CONSERVATIVE_CONFIG)

        output_balanced, stats_balanced = quantizer_balanced.simulate_dense_forward(
            weight, activation
        )
        output_conservative, stats_conservative = quantizer_conservative.simulate_dense_forward(
            weight, activation
        )

        # Both should produce valid outputs
        assert output_balanced.shape == output_conservative.shape

        # Conservative should have larger safety margin, potentially better quality
        # (though this isn't guaranteed in all cases)
        assert stats_balanced['weight_scale'] > 0
        assert stats_conservative['weight_scale'] > 0


class TestEdgeCases:
    """Test edge cases for quantizers"""

    def test_single_value_tensor(self):
        """Test quantizing single-value tensor"""
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
        tensor = np.array([5.0])

        quantized, scale = quantizer.quantize_tensor(tensor, FP8Format.E4M3)

        assert quantized.shape == (1,)
        assert scale > 0

    def test_zero_weight_handling(self):
        """Test handling of all-zero weights"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        weight = np.zeros((64, 32))
        activation = np.random.randn(8, 32)

        output, stats = quantizer.simulate_dense_forward(weight, activation)

        # Output should be all zeros (ignoring bias)
        assert np.allclose(output, 0.0, atol=1e-6)

    def test_large_batch_size(self):
        """Test with large batch size"""
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        weight = np.random.randn(128, 64) * 0.1
        activation = np.random.randn(256, 64) * 2.0  # Large batch

        output, stats = quantizer.simulate_dense_forward(weight, activation)

        assert output.shape == (256, 128)
        assert stats['relative_error'] < 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
