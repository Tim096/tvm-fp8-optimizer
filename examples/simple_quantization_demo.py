"""
Simple FP8 Quantization Demo

Demonstrates end-to-end FP8 quantization on a simple 2-layer MLP.
No TVM required - uses NumPy for computation.
"""

import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.quantization import (
    QuantizationConfig,
    FP8Format,
    FP8TensorQuantizer,
    LayerQuantizer,
    BALANCED_CONFIG,
)


class SimpleMLP:
    """
    Simple 2-layer MLP for demonstration.

    Architecture:
        Input(784) → FC1(784→256) → ReLU → FC2(256→10) → Output(10)
    """

    def __init__(self, input_dim=784, hidden_dim=256, output_dim=10):
        """Initialize MLP with random weights."""
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Initialize weights (Xavier initialization)
        self.w1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)

        self.w2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(output_dim)

    def forward(self, x):
        """Forward pass in FP32."""
        # Layer 1
        h1 = np.matmul(x, self.w1.T) + self.b1
        h1 = np.maximum(0, h1)  # ReLU

        # Layer 2
        h2 = np.matmul(h1, self.w2.T) + self.b2

        return h2, h1  # Return output and intermediate activation

    def forward_quantized(self, x, quantizer: LayerQuantizer):
        """Forward pass with FP8 quantization."""
        # Layer 1 - Quantize weights and activations
        output1, stats1 = quantizer.simulate_dense_forward(
            self.w1, x, self.b1
        )
        output1 = np.maximum(0, output1)  # ReLU

        # Layer 2 - Quantize weights and activations
        output2, stats2 = quantizer.simulate_dense_forward(
            self.w2, output1, self.b2
        )

        return output2, (stats1, stats2)


def main():
    print("=" * 70)
    print("FP8 QUANTIZATION DEMO: 2-Layer MLP on MNIST-like Data")
    print("=" * 70)
    print()

    # 1. Create model
    print("Step 1: Creating 2-layer MLP...")
    model = SimpleMLP(input_dim=784, hidden_dim=256, output_dim=10)
    print(f"  - Input dim: {model.input_dim}")
    print(f"  - Hidden dim: {model.hidden_dim}")
    print(f"  - Output dim: {model.output_dim}")
    print(f"  - W1 shape: {model.w1.shape}")
    print(f"  - W2 shape: {model.w2.shape}")
    print()

    # 2. Create input data (simulating a batch from MNIST)
    print("Step 2: Creating input data (batch of 32 images)...")
    batch_size = 32
    input_data = np.random.randn(batch_size, 784) * 0.5  # Normalized images
    print(f"  - Input shape: {input_data.shape}")
    print(f"  - Input range: [{input_data.min():.3f}, {input_data.max():.3f}]")
    print()

    # 3. FP32 baseline
    print("Step 3: Running FP32 baseline...")
    output_fp32, hidden_fp32 = model.forward(input_data)
    print(f"  - Output shape: {output_fp32.shape}")
    print(f"  - Output range: [{output_fp32.min():.3f}, {output_fp32.max():.3f}]")
    print(f"  - Hidden range: [{hidden_fp32.min():.3f}, {hidden_fp32.max():.3f}]")
    print()

    # 4. Create quantizer
    print("Step 4: Creating FP8 quantizer...")
    print(f"  - Config: {BALANCED_CONFIG.weight_format.value} (weights), "
          f"{BALANCED_CONFIG.activation_format.value} (activations)")
    print(f"  - Calibration: {BALANCED_CONFIG.calibration_method.value}")
    print(f"  - Safety margin: {BALANCED_CONFIG.safety_margin}")
    layer_quantizer = LayerQuantizer(BALANCED_CONFIG)
    print()

    # 5. FP8 quantization
    print("Step 5: Running FP8 quantized inference...")
    output_fp8, (stats1, stats2) = model.forward_quantized(input_data, layer_quantizer)
    print(f"  - Layer 1 stats:")
    print(f"    * Weight scale: {stats1['weight_scale']:.6f}")
    print(f"    * Activation scale: {stats1.get('activation_scale', 'N/A')}")
    print(f"    * Relative error: {stats1['relative_error']:.4%}")
    print(f"  - Layer 2 stats:")
    print(f"    * Weight scale: {stats2['weight_scale']:.6f}")
    print(f"    * Activation scale: {stats2.get('activation_scale', 'N/A')}")
    print(f"    * Relative error: {stats2['relative_error']:.4%}")
    print()

    # 6. Compare results
    print("Step 6: Comparing FP32 vs FP8 results...")
    output_error = np.abs(output_fp32 - output_fp8)
    max_error = output_error.max()
    mean_error = output_error.mean()
    relative_error = mean_error / (np.abs(output_fp32).mean() + 1e-10)

    print(f"  - Max absolute error: {max_error:.6f}")
    print(f"  - Mean absolute error: {mean_error:.6f}")
    print(f"  - Relative error: {relative_error:.4%}")
    print()

    # 7. Analyze quantization quality
    print("Step 7: Analyzing quantization quality...")
    tensor_quantizer = FP8TensorQuantizer(BALANCED_CONFIG)

    w1_analysis = tensor_quantizer.analyze_quantization(model.w1, FP8Format.E4M3)
    w2_analysis = tensor_quantizer.analyze_quantization(model.w2, FP8Format.E4M3)

    print(f"  - W1 quantization:")
    print(f"    * SNR: {w1_analysis['snr_db']:.2f} dB")
    print(f"    * Clipped: {w1_analysis['clipped_ratio']:.4%}")
    print(f"    * Suitable: {w1_analysis['is_suitable']}")

    print(f"  - W2 quantization:")
    print(f"    * SNR: {w2_analysis['snr_db']:.2f} dB")
    print(f"    * Clipped: {w2_analysis['clipped_ratio']:.4%}")
    print(f"    * Suitable: {w2_analysis['is_suitable']}")
    print()

    # 8. Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"✓ Successfully quantized 2-layer MLP to FP8")
    print(f"✓ Relative error: {relative_error:.4%}")
    print(f"✓ Weight quantization SNR: {(w1_analysis['snr_db'] + w2_analysis['snr_db'])/2:.2f} dB (avg)")
    print()

    if relative_error < 0.05:
        print("🎉 Quantization quality is EXCELLENT (< 5% error)")
    elif relative_error < 0.10:
        print("✅ Quantization quality is GOOD (< 10% error)")
    else:
        print("⚠️  Quantization error is HIGH (> 10% error)")
    print()

    print("Next steps:")
    print("  1. Test on real MNIST dataset")
    print("  2. Implement TVM Relay pass for graph-level quantization")
    print("  3. Add GPU kernel generation for hardware acceleration")
    print()


if __name__ == "__main__":
    main()
