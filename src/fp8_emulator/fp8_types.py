"""
FP8 Data Type Emulator
Implements E4M3 and E5M2 formats for CPU simulation
"""

import numpy as np
from dataclasses import dataclass
from typing import Union, Tuple


@dataclass
class FP8Config:
    """Configuration for FP8 data types"""
    name: str
    exponent_bits: int
    mantissa_bits: int
    exponent_bias: int
    max_value: float
    min_normal: float
    
    
# Standard FP8 configurations
E4M3_CONFIG = FP8Config(
    name="e4m3",
    exponent_bits=4,
    mantissa_bits=3,
    exponent_bias=7,
    max_value=448.0,
    min_normal=2**-6
)

E5M2_CONFIG = FP8Config(
    name="e5m2", 
    exponent_bits=5,
    mantissa_bits=2,
    exponent_bias=15,
    max_value=57344.0,
    min_normal=2**-14
)


class FP8Emulator:
    """Emulates FP8 arithmetic on CPU"""
    
    def __init__(self, dtype: str = 'e4m3'):
        self.config = E4M3_CONFIG if dtype == 'e4m3' else E5M2_CONFIG
        self.dtype = dtype
        
    def quantize(self, x: np.ndarray, scale: float = 1.0) -> Tuple[np.ndarray, float]:
        """
        Quantize FP32 tensor to FP8 format
        
        Args:
            x: Input tensor (FP32)
            scale: Scaling factor
            
        Returns:
            Quantized tensor (simulated as FP32) and scale
        """
        # Apply scaling
        scaled = x * scale
        
        # Clip to FP8 range
        clipped = np.clip(scaled, -self.config.max_value, self.config.max_value)
        
        # Simulate quantization error
        quantized = self._simulate_precision_loss(clipped)
        
        return quantized, scale
    
    def dequantize(self, x: np.ndarray, scale: float) -> np.ndarray:
        """Dequantize FP8 to FP32"""
        return x / scale
    
    def _simulate_precision_loss(self, x: np.ndarray) -> np.ndarray:
        """Simulate precision loss from FP8 quantization"""
        # Get mantissa precision
        mantissa_precision = 2 ** (-self.config.mantissa_bits)
        
        # Round to nearest representable value
        sign = np.sign(x)
        abs_x = np.abs(x)
        
        # Handle subnormal numbers
        normal_mask = abs_x >= self.config.min_normal
        
        # For normal numbers, round mantissa
        exponent = np.floor(np.log2(np.maximum(abs_x, self.config.min_normal)))
        mantissa_scale = 2 ** exponent
        
        # Quantize mantissa
        quantized_mantissa = np.round(abs_x / mantissa_scale / mantissa_precision) * mantissa_precision
        result = quantized_mantissa * mantissa_scale * sign
        
        # Handle subnormals (flush to zero)
        result[~normal_mask] = 0
        
        return result
    
    def compute_optimal_scale(self, x: np.ndarray, percentile: float = 99.9) -> float:
        """
        Compute optimal scaling factor for tensor
        
        Args:
            x: Input tensor
            percentile: Percentile for outlier clipping
            
        Returns:
            Optimal scale factor
        """
        # Get absolute maximum after outlier removal
        abs_x = np.abs(x)
        max_val = np.percentile(abs_x, percentile)
        
        # Compute scale to fit in FP8 range
        if max_val > 0:
            scale = self.config.max_value / max_val
        else:
            scale = 1.0
            
        return scale


def compare_dtypes(tensor: np.ndarray):
    """Compare E4M3 vs E5M2 for a given tensor"""
    e4m3 = FP8Emulator('e4m3')
    e5m2 = FP8Emulator('e5m2')
    
    # Compute optimal scales
    scale_e4m3 = e4m3.compute_optimal_scale(tensor)
    scale_e5m2 = e5m2.compute_optimal_scale(tensor)
    
    # Quantize
    q_e4m3, _ = e4m3.quantize(tensor, scale_e4m3)
    q_e5m2, _ = e5m2.quantize(tensor, scale_e5m2)
    
    # Compute errors
    error_e4m3 = np.mean(np.abs(tensor - e4m3.dequantize(q_e4m3, scale_e4m3)))
    error_e5m2 = np.mean(np.abs(tensor - e5m2.dequantize(q_e5m2, scale_e5m2)))
    
    return {
        'e4m3': {'scale': scale_e4m3, 'error': error_e4m3},
        'e5m2': {'scale': scale_e5m2, 'error': error_e5m2}
    }


if __name__ == "__main__":
    # Test FP8 emulator
    np.random.seed(42)
    test_tensor = np.random.randn(1000).astype(np.float32) * 10
    
    print("Testing FP8 Emulator...")
    results = compare_dtypes(test_tensor)
    
    print(f"\nE4M3 - Scale: {results['e4m3']['scale']:.4f}, Error: {results['e4m3']['error']:.6f}")
    print(f"E5M2 - Scale: {results['e5m2']['scale']:.4f}, Error: {results['e5m2']['error']:.6f}")