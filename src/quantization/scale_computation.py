"""
Scale Factor Computation for FP8 Quantization

Implements various methods for computing optimal scale factors
for converting FP32/FP16 tensors to FP8.
"""

import numpy as np
from typing import Union, Tuple
from src.quantization.quantization_config import CalibrationMethod, FP8Format

# FP8 format specifications
FP8_MAX_VALUES = {
    FP8Format.E4M3: 448.0,    # Maximum representable value in E4M3
    FP8Format.E5M2: 57344.0,  # Maximum representable value in E5M2
}


class ScaleComputation:
    """
    Compute scale factors for FP8 quantization.

    Scale factors map the full dynamic range of FP32 tensors
    to the limited range of FP8 formats.

    Formula:
        quantized = clip(round(input / scale), -fp8_max, fp8_max)
        dequantized = quantized * scale
    """

    @staticmethod
    def compute_scale(
        tensor: np.ndarray,
        fp8_format: FP8Format,
        method: CalibrationMethod = CalibrationMethod.MAX,
        percentile: float = 99.9,
        safety_margin: float = 1.01
    ) -> float:
        """
        Compute scale factor for a tensor.

        Args:
            tensor: Input tensor (FP32/FP16)
            fp8_format: Target FP8 format (E4M3 or E5M2)
            method: Calibration method to use
            percentile: Percentile for PERCENTILE method
            safety_margin: Multiplicative safety margin (>= 1.0)

        Returns:
            Scale factor (float)

        Example:
            >>> tensor = np.random.randn(1000) * 10  # Mean 0, std 10
            >>> scale = ScaleComputation.compute_scale(
            ...     tensor, FP8Format.E4M3, CalibrationMethod.MAX
            ... )
            >>> print(f"Scale: {scale:.4f}")  # ~0.067 (30/448)
        """
        if tensor.size == 0:
            raise ValueError("Cannot compute scale for empty tensor")

        fp8_max = FP8_MAX_VALUES[fp8_format]

        if method == CalibrationMethod.MAX:
            # Use maximum absolute value
            abs_max = np.abs(tensor).max()

        elif method == CalibrationMethod.PERCENTILE:
            # Use percentile to handle outliers
            abs_max = np.percentile(np.abs(tensor), percentile)

        elif method == CalibrationMethod.MSE:
            # Minimize mean squared error (more complex)
            abs_max = ScaleComputation._compute_scale_mse(tensor, fp8_max)

        elif method == CalibrationMethod.ENTROPY:
            # Minimize KL divergence (most complex)
            raise NotImplementedError("Entropy method not implemented yet")

        else:
            raise ValueError(f"Unknown calibration method: {method}")

        # Avoid division by zero
        if abs_max == 0:
            return 1.0

        # Compute base scale
        scale = abs_max / fp8_max

        # Apply safety margin
        scale *= safety_margin

        return scale

    @staticmethod
    def _compute_scale_mse(tensor: np.ndarray, fp8_max: float) -> float:
        """
        Compute scale that minimizes mean squared error.

        This is more sophisticated than MAX method - it finds the scale
        that minimizes reconstruction error after quantization.

        Args:
            tensor: Input tensor
            fp8_max: Maximum FP8 value

        Returns:
            Optimal abs_max value for scale computation
        """
        # Grid search over possible scales
        abs_tensor = np.abs(tensor)
        max_val = abs_tensor.max()

        best_abs_max = max_val
        best_mse = float('inf')

        # Search from 80% to 100% of max value
        for ratio in np.linspace(0.8, 1.0, 20):
            candidate_abs_max = max_val * ratio
            scale = candidate_abs_max / fp8_max

            # Simulate quantization
            quantized = np.clip(
                np.round(tensor / scale),
                -fp8_max,
                fp8_max
            )
            dequantized = quantized * scale

            # Compute MSE
            mse = np.mean((tensor - dequantized) ** 2)

            if mse < best_mse:
                best_mse = mse
                best_abs_max = candidate_abs_max

        return best_abs_max

    @staticmethod
    def compute_per_tensor_scale(
        tensor: np.ndarray,
        fp8_format: FP8Format,
        config
    ) -> float:
        """
        Compute per-tensor scale (single scale for entire tensor).

        Args:
            tensor: Input tensor
            fp8_format: FP8 format
            config: QuantizationConfig

        Returns:
            Scale factor
        """
        return ScaleComputation.compute_scale(
            tensor=tensor,
            fp8_format=fp8_format,
            method=config.calibration_method,
            percentile=config.calibration_percentile,
            safety_margin=config.safety_margin
        )

    @staticmethod
    def compute_per_channel_scale(
        tensor: np.ndarray,
        fp8_format: FP8Format,
        config,
        axis: int = 0
    ) -> np.ndarray:
        """
        Compute per-channel scales (different scale per channel).

        Args:
            tensor: Input tensor with shape [..., channels, ...]
            fp8_format: FP8 format
            config: QuantizationConfig
            axis: Channel axis

        Returns:
            Array of scale factors, one per channel

        Note:
            Not implemented yet - placeholder for Phase 2
        """
        raise NotImplementedError("Per-channel quantization not implemented yet")


class QuantizationSimulator:
    """
    Simulate FP8 quantization and dequantization.

    Useful for testing and analyzing quantization error.
    """

    @staticmethod
    def simulate_quantization(
        tensor: np.ndarray,
        scale: float,
        fp8_format: FP8Format
    ) -> Tuple[np.ndarray, dict]:
        """
        Simulate FP8 quantization process.

        Args:
            tensor: Input tensor (FP32)
            scale: Scale factor
            fp8_format: FP8 format

        Returns:
            Tuple of (dequantized_tensor, stats_dict)

        Stats include:
            - clipped_ratio: Fraction of values that were clipped
            - max_error: Maximum absolute error
            - mean_error: Mean absolute error
            - snr_db: Signal-to-noise ratio in dB
        """
        fp8_max = FP8_MAX_VALUES[fp8_format]

        # Quantize
        quantized = tensor / scale
        quantized_clipped = np.clip(quantized, -fp8_max, fp8_max)
        quantized_rounded = np.round(quantized_clipped)

        # Dequantize
        dequantized = quantized_rounded * scale

        # Compute statistics
        clipped_mask = (quantized != quantized_clipped)
        clipped_ratio = clipped_mask.sum() / tensor.size

        error = np.abs(tensor - dequantized)
        max_error = error.max()
        mean_error = error.mean()

        # Signal-to-noise ratio
        signal_power = np.mean(tensor ** 2)
        noise_power = np.mean(error ** 2)
        snr = signal_power / (noise_power + 1e-10)
        snr_db = 10 * np.log10(snr + 1e-10)

        stats = {
            'clipped_ratio': float(clipped_ratio),
            'max_error': float(max_error),
            'mean_error': float(mean_error),
            'snr_db': float(snr_db),
            'scale': float(scale),
            'fp8_format': fp8_format.value,
        }

        return dequantized, stats


if __name__ == "__main__":
    print("=== Testing Scale Computation ===\n")

    # Test 1: Simple example
    print("Test 1: Simple tensor")
    tensor = np.array([1.0, 2.0, 3.0, 100.0, 200.0])
    scale = ScaleComputation.compute_scale(
        tensor, FP8Format.E4M3, CalibrationMethod.MAX
    )
    print(f"Tensor: {tensor}")
    print(f"Scale (MAX method): {scale:.6f}")
    print(f"Expected: {200.0/448.0:.6f}\n")

    # Test 2: Percentile method
    print("Test 2: Handling outliers with percentile")
    tensor_with_outlier = np.concatenate([
        np.random.randn(1000) * 10,  # Normal data
        [1000.0]  # Outlier
    ])
    scale_max = ScaleComputation.compute_scale(
        tensor_with_outlier, FP8Format.E4M3, CalibrationMethod.MAX
    )
    scale_percentile = ScaleComputation.compute_scale(
        tensor_with_outlier, FP8Format.E4M3,
        CalibrationMethod.PERCENTILE, percentile=99.9
    )
    print(f"MAX method scale: {scale_max:.6f}")
    print(f"PERCENTILE method scale: {scale_percentile:.6f}")
    print(f"Reduction: {scale_max/scale_percentile:.2f}x\n")

    # Test 3: Quantization simulation
    print("Test 3: Quantization simulation")
    tensor = np.random.randn(1000) * 50
    scale = ScaleComputation.compute_scale(tensor, FP8Format.E4M3)
    dequantized, stats = QuantizationSimulator.simulate_quantization(
        tensor, scale, FP8Format.E4M3
    )

    print(f"Original range: [{tensor.min():.2f}, {tensor.max():.2f}]")
    print(f"Clipped ratio: {stats['clipped_ratio']:.4%}")
    print(f"Max error: {stats['max_error']:.4f}")
    print(f"Mean error: {stats['mean_error']:.4f}")
    print(f"SNR: {stats['snr_db']:.2f} dB\n")

    # Test 4: Compare formats
    print("Test 4: E4M3 vs E5M2")
    tensor = np.random.randn(10000) * 100

    for fmt in [FP8Format.E4M3, FP8Format.E5M2]:
        scale = ScaleComputation.compute_scale(tensor, fmt)
        _, stats = QuantizationSimulator.simulate_quantization(tensor, scale, fmt)
        print(f"{fmt.value}: SNR = {stats['snr_db']:.2f} dB, "
              f"Clipped = {stats['clipped_ratio']:.2%}")

    print("\n✓ All tests completed successfully!")
