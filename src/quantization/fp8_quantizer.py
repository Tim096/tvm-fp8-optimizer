"""
FP8 Tensor Quantizer

Integrates FP8 emulator with scale computation to perform
actual quantization of tensors.
"""

import numpy as np
from typing import Tuple, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.fp8_emulator.fp8_formats import FP8E4M3, FP8E5M2
from src.quantization.quantization_config import QuantizationConfig, FP8Format
from src.quantization.scale_computation import ScaleComputation, QuantizationSimulator


class FP8TensorQuantizer:
    """
    Quantize FP32/FP16 tensors to FP8 format.

    This class combines:
    1. Scale factor computation
    2. FP8 encoding/decoding (via emulator)
    3. Quantization simulation and analysis

    Example:
        >>> quantizer = FP8TensorQuantizer(config)
        >>> weight_fp8, scale = quantizer.quantize_tensor(
        ...     weight, FP8Format.E4M3
        ... )
    """

    def __init__(self, config: QuantizationConfig):
        """
        Initialize quantizer with configuration.

        Args:
            config: Quantization configuration
        """
        self.config = config

    def quantize_tensor(
        self,
        tensor: np.ndarray,
        fp8_format: FP8Format
    ) -> Tuple[np.ndarray, float]:
        """
        Quantize a tensor to FP8 format.

        Args:
            tensor: Input tensor (FP32/FP16)
            fp8_format: Target FP8 format

        Returns:
            Tuple of (quantized_tensor, scale_factor)

        Example:
            >>> tensor = np.random.randn(128, 128) * 10
            >>> quantizer = FP8TensorQuantizer(BALANCED_CONFIG)
            >>> quantized, scale = quantizer.quantize_tensor(
            ...     tensor, FP8Format.E4M3
            ... )
            >>> print(f"Scale: {scale:.6f}")
            >>> print(f"Error: {np.abs(tensor - quantized).max():.6f}")
        """
        # Compute scale factor
        scale = ScaleComputation.compute_per_tensor_scale(
            tensor, fp8_format, self.config
        )

        # Quantize using simulation (matches hardware behavior)
        quantized, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, fp8_format
        )

        return quantized, scale

    def quantize_weight(self, weight: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Quantize weight tensor (uses E4M3 typically).

        Args:
            weight: Weight tensor

        Returns:
            Tuple of (quantized_weight, scale)
        """
        return self.quantize_tensor(weight, self.config.weight_format)

    def quantize_activation(
        self,
        activation: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Quantize activation tensor (uses E5M2 typically).

        Args:
            activation: Activation tensor

        Returns:
            Tuple of (quantized_activation, scale)
        """
        return self.quantize_tensor(activation, self.config.activation_format)

    def analyze_quantization(
        self,
        tensor: np.ndarray,
        fp8_format: FP8Format
    ) -> dict:
        """
        Analyze quantization quality without actually quantizing.

        Useful for determining if a tensor is suitable for FP8.

        Args:
            tensor: Input tensor
            fp8_format: FP8 format to analyze

        Returns:
            Dictionary of analysis metrics

        Example:
            >>> analysis = quantizer.analyze_quantization(tensor, FP8Format.E4M3)
            >>> if analysis['snr_db'] < 40:
            ...     print("Warning: Low SNR, consider skipping quantization")
        """
        scale = ScaleComputation.compute_per_tensor_scale(
            tensor, fp8_format, self.config
        )

        _, stats = QuantizationSimulator.simulate_quantization(
            tensor, scale, fp8_format
        )

        # Add more analysis
        stats['tensor_shape'] = tensor.shape
        stats['tensor_min'] = float(tensor.min())
        stats['tensor_max'] = float(tensor.max())
        stats['tensor_mean'] = float(tensor.mean())
        stats['tensor_std'] = float(tensor.std())

        # Check if suitable for quantization
        stats['is_suitable'] = (
            stats['snr_db'] > 35  # At least 35dB SNR
            and stats['clipped_ratio'] < 0.01  # Less than 1% clipping
        )

        return stats


class LayerQuantizer:
    """
    Quantize neural network layers (e.g., Dense, Conv).

    Handles both weights and activations.
    """

    def __init__(self, config: QuantizationConfig):
        """
        Initialize layer quantizer.

        Args:
            config: Quantization configuration
        """
        self.config = config
        self.tensor_quantizer = FP8TensorQuantizer(config)

    def quantize_dense_layer(
        self,
        weight: np.ndarray,
        activation: Optional[np.ndarray] = None,
        bias: Optional[np.ndarray] = None
    ) -> dict:
        """
        Quantize a dense (fully connected) layer.

        Args:
            weight: Weight matrix (shape: [out_features, in_features])
            activation: Optional activation input (shape: [batch, in_features])
            bias: Optional bias vector (shape: [out_features])

        Returns:
            Dictionary with quantized tensors and scales

        Example:
            >>> weight = np.random.randn(256, 128)
            >>> activation = np.random.randn(32, 128)
            >>> result = layer_quantizer.quantize_dense_layer(weight, activation)
            >>> print(f"Weight scale: {result['weight_scale']:.6f}")
            >>> print(f"Activation scale: {result['activation_scale']:.6f}")
        """
        result = {}

        # Quantize weight
        if self.config.quantize_weights:
            weight_q, weight_scale = self.tensor_quantizer.quantize_weight(weight)
            result['weight'] = weight_q
            result['weight_scale'] = weight_scale
        else:
            result['weight'] = weight
            result['weight_scale'] = 1.0

        # Quantize activation
        if activation is not None and self.config.quantize_activations:
            act_q, act_scale = self.tensor_quantizer.quantize_activation(activation)
            result['activation'] = act_q
            result['activation_scale'] = act_scale
        elif activation is not None:
            result['activation'] = activation
            result['activation_scale'] = 1.0

        # Bias stays in FP32
        if bias is not None:
            result['bias'] = bias

        return result

    def simulate_dense_forward(
        self,
        weight: np.ndarray,
        activation: np.ndarray,
        bias: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, dict]:
        """
        Simulate forward pass of quantized dense layer.

        Args:
            weight: Weight matrix
            activation: Activation input
            bias: Optional bias

        Returns:
            Tuple of (output, stats)

        Example:
            >>> weight = np.random.randn(256, 128)
            >>> activation = np.random.randn(32, 128)
            >>> output, stats = layer_quantizer.simulate_dense_forward(
            ...     weight, activation
            ... )
            >>> print(f"Output shape: {output.shape}")
            >>> print(f"Quantization error: {stats['relative_error']:.4%}")
        """
        # Quantize inputs
        quant_result = self.quantize_dense_layer(weight, activation, bias)

        # FP32 reference
        output_fp32 = np.matmul(activation, weight.T)
        if bias is not None:
            output_fp32 += bias

        # FP8 forward pass
        # Note: In real hardware, GEMM is done in FP8, accumulation in FP32
        weight_q = quant_result['weight']
        weight_scale = quant_result['weight_scale']

        if 'activation' in quant_result:
            act_q = quant_result['activation']
            act_scale = quant_result['activation_scale']
        else:
            act_q = activation
            act_scale = 1.0

        # Simulate FP8 GEMM: (act_q * act_scale) @ (weight_q * weight_scale).T
        # Optimized hardware computes: (act_q @ weight_q.T) * (act_scale * weight_scale)
        output_fp8 = np.matmul(act_q, weight_q.T) * (act_scale * weight_scale)

        if bias is not None:
            output_fp8 += bias

        # Compute error statistics
        error = np.abs(output_fp32 - output_fp8)
        stats = {
            'max_error': float(error.max()),
            'mean_error': float(error.mean()),
            'relative_error': float(error.mean() / (np.abs(output_fp32).mean() + 1e-10)),
            'weight_scale': weight_scale,
            'activation_scale': act_scale if 'activation' in quant_result else None,
        }

        return output_fp8, stats


if __name__ == "__main__":
    from src.quantization.quantization_config import BALANCED_CONFIG

    print("=== Testing FP8 Tensor Quantizer ===\n")

    # Test 1: Basic quantization
    print("Test 1: Basic tensor quantization")
    tensor = np.random.randn(128, 128) * 50
    quantizer = FP8TensorQuantizer(BALANCED_CONFIG)

    quantized, scale = quantizer.quantize_tensor(tensor, FP8Format.E4M3)
    error = np.abs(tensor - quantized).max()

    print(f"Tensor shape: {tensor.shape}")
    print(f"Scale: {scale:.6f}")
    print(f"Max error: {error:.6f}")
    print(f"Relative error: {error/np.abs(tensor).max():.4%}\n")

    # Test 2: Quantization analysis
    print("Test 2: Quantization analysis")
    analysis = quantizer.analyze_quantization(tensor, FP8Format.E4M3)
    print(f"SNR: {analysis['snr_db']:.2f} dB")
    print(f"Clipped: {analysis['clipped_ratio']:.4%}")
    print(f"Suitable for FP8: {analysis['is_suitable']}\n")

    # Test 3: Layer quantization
    print("Test 3: Dense layer quantization")
    layer_quantizer = LayerQuantizer(BALANCED_CONFIG)

    weight = np.random.randn(256, 128) * 0.1  # Typical weight scale
    activation = np.random.randn(32, 128) * 2.0  # Typical activation scale

    output_fp8, stats = layer_quantizer.simulate_dense_forward(weight, activation)

    print(f"Output shape: {output_fp8.shape}")
    print(f"Weight scale: {stats['weight_scale']:.6f}")
    print(f"Activation scale: {stats['activation_scale']:.6f}")
    print(f"Relative error: {stats['relative_error']:.4%}\n")

    # Test 4: Sensitivity to outliers
    print("Test 4: Outlier handling")
    tensor_with_outlier = np.random.randn(1000) * 10
    tensor_with_outlier[0] = 500  # Add outlier

    analysis_normal = quantizer.analyze_quantization(
        tensor_with_outlier[1:], FP8Format.E4M3
    )
    analysis_outlier = quantizer.analyze_quantization(
        tensor_with_outlier, FP8Format.E4M3
    )

    print(f"Without outlier - SNR: {analysis_normal['snr_db']:.2f} dB, "
          f"Clipped: {analysis_normal['clipped_ratio']:.2%}")
    print(f"With outlier - SNR: {analysis_outlier['snr_db']:.2f} dB, "
          f"Clipped: {analysis_outlier['clipped_ratio']:.2%}")
    print(f"SNR degradation: {analysis_normal['snr_db'] - analysis_outlier['snr_db']:.2f} dB\n")

    print("✓ All tests completed successfully!")
