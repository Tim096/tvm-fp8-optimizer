#!/usr/bin/env python3
"""
Quick installation verification script

Tests that all key components can be imported and used correctly.
"""

import sys
import numpy as np

def test_imports():
    """Test that all key modules can be imported"""
    print("Testing imports...")

    try:
        from src import (
            FP8TensorQuantizer,
            LayerQuantizer,
            BALANCED_CONFIG,
            CONSERVATIVE_CONFIG,
            AGGRESSIVE_CONFIG,
            FP8Format,
            CalibrationMethod,
            FP8E4M3,
            FP8E5M2,
        )
        print("  ✓ All imports successful")
        return True
    except ImportError as e:
        print(f"  ✗ Import failed: {e}")
        return False


def test_basic_quantization():
    """Test basic quantization functionality"""
    print("\nTesting basic quantization...")

    try:
        from src import FP8TensorQuantizer, BALANCED_CONFIG, FP8Format

        # Create quantizer
        quantizer = FP8TensorQuantizer(BALANCED_CONFIG)

        # Create test tensor
        tensor = np.random.randn(100, 100) * 10

        # Quantize
        quantized, scale = quantizer.quantize_tensor(tensor, FP8Format.E4M3)

        # Check results
        assert quantized.shape == tensor.shape
        assert scale > 0
        error = np.abs(tensor - quantized).max()
        assert error < 2.0  # Reasonable bound

        print(f"  ✓ Quantization works (scale={scale:.4f}, max_error={error:.4f})")
        return True
    except Exception as e:
        print(f"  ✗ Quantization test failed: {e}")
        return False


def test_layer_simulation():
    """Test layer forward simulation"""
    print("\nTesting layer simulation...")

    try:
        from src import LayerQuantizer, BALANCED_CONFIG

        # Create layer quantizer
        quantizer = LayerQuantizer(BALANCED_CONFIG)

        # Create test data
        weight = np.random.randn(128, 64) * 0.1
        activation = np.random.randn(16, 64) * 2.0

        # Simulate forward pass
        output, stats = quantizer.simulate_dense_forward(weight, activation)

        # Check results
        assert output.shape == (16, 128)
        assert 'relative_error' in stats
        assert stats['relative_error'] < 0.1  # Less than 10%

        print(f"  ✓ Layer simulation works (relative_error={stats['relative_error']:.2%})")
        return True
    except Exception as e:
        print(f"  ✗ Layer simulation test failed: {e}")
        return False


def test_fp8_emulator():
    """Test FP8 emulator"""
    print("\nTesting FP8 emulator...")

    try:
        from src import FP8E4M3, FP8E5M2

        # Test E4M3
        e4m3 = FP8E4M3(2.5)
        assert e4m3.value == 2.5

        # Test E5M2
        e5m2 = FP8E5M2(1000.0)
        assert abs(e5m2.value - 1024.0) < 1e-6  # Quantized to nearest

        # Test arithmetic
        a = FP8E4M3(2.0)
        b = FP8E4M3(3.0)
        c = a + b
        assert abs(c.value - 5.0) < 0.1

        print("  ✓ FP8 emulator works")
        return True
    except Exception as e:
        print(f"  ✗ FP8 emulator test failed: {e}")
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("FP8 Quantization Toolkit - Installation Verification")
    print("=" * 60)

    tests = [
        test_imports,
        test_basic_quantization,
        test_layer_simulation,
        test_fp8_emulator,
    ]

    results = [test() for test in tests]

    print("\n" + "=" * 60)
    if all(results):
        print("✓ All tests passed! Installation is working correctly.")
        print("=" * 60)
        return 0
    else:
        print("✗ Some tests failed. Please check the installation.")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
