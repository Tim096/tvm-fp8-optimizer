#!/usr/bin/env python3
"""
PackedFunc 使用範例

展示 TVM PackedFunc 的各種使用模式和最佳實踐。
"""

import numpy as np
import time
from typing import Callable, Any, List, Tuple

# 模擬 TVM 的 PackedFunc 機制（因為沒有實際安裝 TVM）
class MockPackedFunc:
    """模擬 TVM PackedFunc 的簡化實現"""
    
    # 全局函數註冊表
    _global_func_registry = {}
    
    def __init__(self, func: Callable):
        self.func = func
    
    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)
    
    @classmethod
    def register(cls, name: str):
        """裝飾器：註冊全局函數"""
        def decorator(func):
            cls._global_func_registry[name] = MockPackedFunc(func)
            return func
        return decorator
    
    @classmethod
    def get_global_func(cls, name: str):
        """獲取已註冊的全局函數"""
        if name not in cls._global_func_registry:
            raise KeyError(f"Function '{name}' not found in registry")
        return cls._global_func_registry[name]


# 範例 1：基本函數註冊和調用
print("=== 範例 1：基本函數註冊 ===")

@MockPackedFunc.register("math.add")
def add_func(a: float, b: float) -> float:
    """簡單的加法函數"""
    return a + b

@MockPackedFunc.register("math.multiply")
def multiply_func(a: float, b: float) -> float:
    """簡單的乘法函數"""
    return a * b

# 使用註冊的函數
add = MockPackedFunc.get_global_func("math.add")
multiply = MockPackedFunc.get_global_func("math.multiply")

result1 = add(10, 20)
result2 = multiply(5, 6)
print(f"add(10, 20) = {result1}")
print(f"multiply(5, 6) = {result2}")


# 範例 2：處理不同類型的參數
print("\n=== 範例 2：多類型參數處理 ===")

@MockPackedFunc.register("tensor.create")
def create_tensor(shape: Tuple[int, ...], dtype: str = "float32") -> np.ndarray:
    """創建張量"""
    if dtype == "float32":
        return np.zeros(shape, dtype=np.float32)
    elif dtype == "int32":
        return np.zeros(shape, dtype=np.int32)
    elif dtype == "float8_e4m3":  # 模擬 FP8
        # 實際上還是用 float16 模擬
        return np.zeros(shape, dtype=np.float16)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")

@MockPackedFunc.register("tensor.info")
def tensor_info(tensor: np.ndarray) -> dict:
    """獲取張量信息"""
    return {
        "shape": tensor.shape,
        "dtype": str(tensor.dtype),
        "size": tensor.size,
        "bytes": tensor.nbytes
    }

# 使用
create = MockPackedFunc.get_global_func("tensor.create")
info = MockPackedFunc.get_global_func("tensor.info")

tensor1 = create((32, 768), "float32")
tensor2 = create((128, 256), "float8_e4m3")

print(f"Tensor 1 info: {info(tensor1)}")
print(f"Tensor 2 info: {info(tensor2)}")


# 範例 3：閉包和高階函數
print("\n=== 範例 3：閉包支援 ===")

@MockPackedFunc.register("optimizer.create_sgd")
def create_sgd_optimizer(learning_rate: float) -> Callable:
    """創建 SGD 優化器（返回閉包）"""
    def update(param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        return param - learning_rate * grad
    return MockPackedFunc(update)

# 創建不同學習率的優化器
create_sgd = MockPackedFunc.get_global_func("optimizer.create_sgd")
sgd_01 = create_sgd(0.1)
sgd_001 = create_sgd(0.01)

# 模擬參數更新
param = np.array([1.0, 2.0, 3.0])
grad = np.array([0.1, 0.2, 0.3])

updated_01 = sgd_01(param, grad)
updated_001 = sgd_001(param, grad)

print(f"Original param: {param}")
print(f"Gradient: {grad}")
print(f"Updated (lr=0.1): {updated_01}")
print(f"Updated (lr=0.01): {updated_001}")


# 範例 4：FP8 量化相關函數
print("\n=== 範例 4：FP8 量化函數 ===")

@MockPackedFunc.register("fp8.compute_scale")
def compute_fp8_scale(tensor: np.ndarray, fp8_format: str = "e4m3") -> float:
    """計算 FP8 量化的 scale factor"""
    abs_max = np.abs(tensor).max()
    
    # FP8 格式的最大值
    fp8_max = {
        "e4m3": 448.0,    # 實際值
        "e5m2": 57344.0   # 實際值
    }
    
    if fp8_format not in fp8_max:
        raise ValueError(f"Unknown FP8 format: {fp8_format}")
    
    # 留一點餘量避免溢出
    scale = abs_max / (fp8_max[fp8_format] * 0.9)
    return max(scale, 1e-8)  # 避免除零

@MockPackedFunc.register("fp8.quantize")
def quantize_to_fp8(tensor: np.ndarray, scale: float, fp8_format: str = "e4m3") -> Tuple[np.ndarray, float]:
    """量化到 FP8"""
    # 實際實現中會轉換到真正的 FP8
    # 這裡用 float16 模擬
    scaled = tensor / scale
    
    # 模擬 FP8 範圍限制
    fp8_max = {"e4m3": 448.0, "e5m2": 57344.0}[fp8_format]
    clipped = np.clip(scaled, -fp8_max, fp8_max)
    
    # 模擬降低精度（實際上還是 float16）
    quantized = clipped.astype(np.float16)
    
    return quantized, scale

@MockPackedFunc.register("fp8.dequantize")
def dequantize_from_fp8(quantized: np.ndarray, scale: float) -> np.ndarray:
    """從 FP8 反量化"""
    return quantized.astype(np.float32) * scale

# 使用 FP8 量化
compute_scale = MockPackedFunc.get_global_func("fp8.compute_scale")
quantize = MockPackedFunc.get_global_func("fp8.quantize")
dequantize = MockPackedFunc.get_global_func("fp8.dequantize")

# 測試數據
test_tensor = np.random.randn(32, 128).astype(np.float32) * 100

# E4M3 量化
scale_e4m3 = compute_scale(test_tensor, "e4m3")
quantized_e4m3, _ = quantize(test_tensor, scale_e4m3, "e4m3")
dequantized_e4m3 = dequantize(quantized_e4m3, scale_e4m3)

# E5M2 量化
scale_e5m2 = compute_scale(test_tensor, "e5m2")
quantized_e5m2, _ = quantize(test_tensor, scale_e5m2, "e5m2")
dequantized_e5m2 = dequantize(quantized_e5m2, scale_e5m2)

print(f"Original tensor range: [{test_tensor.min():.2f}, {test_tensor.max():.2f}]")
print(f"E4M3 scale: {scale_e4m3:.6f}")
print(f"E5M2 scale: {scale_e5m2:.6f}")
print(f"E4M3 quantization error: {np.abs(test_tensor - dequantized_e4m3).mean():.6f}")
print(f"E5M2 quantization error: {np.abs(test_tensor - dequantized_e5m2).mean():.6f}")


# 範例 5：性能測量工具
print("\n=== 範例 5：性能測量 ===")

@MockPackedFunc.register("benchmark.measure")
def benchmark_function(func_name: str, *args, **kwargs) -> dict:
    """測量函數性能"""
    warmup = kwargs.get('warmup', 10)
    repeat = kwargs.get('repeat', 100)
    func = MockPackedFunc.get_global_func(func_name)
    
    # Warmup
    for _ in range(warmup):
        func(*args)
    
    # Measure
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = func(*args)
        end = time.perf_counter()
        times.append(end - start)
    
    times = np.array(times)
    return {
        "mean": times.mean(),
        "std": times.std(),
        "min": times.min(),
        "max": times.max(),
        "median": np.median(times)
    }

# 定義一個計算密集型函數
@MockPackedFunc.register("compute.matmul")
def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """矩陣乘法"""
    return np.matmul(a, b)

# 測量性能
benchmark = MockPackedFunc.get_global_func("benchmark.measure")

# 創建測試矩陣
mat_a = np.random.randn(512, 512).astype(np.float32)
mat_b = np.random.randn(512, 512).astype(np.float32)

perf_stats = benchmark("compute.matmul", mat_a, mat_b, warmup=5, repeat=20)
print(f"MatMul (512x512) performance:")
print(f"  Mean: {perf_stats['mean']*1000:.3f} ms")
print(f"  Std:  {perf_stats['std']*1000:.3f} ms")
print(f"  Min:  {perf_stats['min']*1000:.3f} ms")
print(f"  Max:  {perf_stats['max']*1000:.3f} ms")


# 範例 6：錯誤處理
print("\n=== 範例 6：錯誤處理 ===")

@MockPackedFunc.register("safe.divide")
def safe_divide(a: float, b: float) -> float:
    """安全的除法操作"""
    if abs(b) < 1e-10:
        raise ValueError(f"Division by near-zero value: {b}")
    return a / b

# 測試錯誤處理
divide = MockPackedFunc.get_global_func("safe.divide")

try:
    result = divide(10, 2)
    print(f"10 / 2 = {result}")
    
    result = divide(10, 0.0)
    print(f"10 / 0 = {result}")
except ValueError as e:
    print(f"Error caught: {e}")


# 範例 7：模擬 TVM 編譯流程
print("\n=== 範例 7：模擬編譯流程 ===")

# 模擬 IR 類型
class MockIR:
    def __init__(self, name: str, content: str):
        self.name = name
        self.content = content
    
    def __str__(self):
        return f"{self.name}: {self.content}"

@MockPackedFunc.register("compile.relay_to_tir")
def relay_to_tir(relay_ir: MockIR) -> MockIR:
    """模擬 Relay 到 TIR 的轉換"""
    return MockIR("TIR", f"lowered({relay_ir.content})")

@MockPackedFunc.register("compile.tir_to_llvm")
def tir_to_llvm(tir_ir: MockIR) -> MockIR:
    """模擬 TIR 到 LLVM 的轉換"""
    return MockIR("LLVM", f"codegen({tir_ir.content})")

@MockPackedFunc.register("compile.pipeline")
def compile_pipeline(source: str) -> str:
    """完整編譯管線"""
    # 獲取各階段函數
    to_tir = MockPackedFunc.get_global_func("compile.relay_to_tir")
    to_llvm = MockPackedFunc.get_global_func("compile.tir_to_llvm")
    
    # 執行編譯流程
    relay_ir = MockIR("Relay", source)
    tir_ir = to_tir(relay_ir)
    llvm_ir = to_llvm(tir_ir)
    
    return str(llvm_ir)

# 使用編譯管線
compile = MockPackedFunc.get_global_func("compile.pipeline")
result = compile("dense(x, w)")
print(f"Compilation result: {result}")


# 總結
print("\n=== 總結 ===")
print(f"已註冊函數總數: {len(MockPackedFunc._global_func_registry)}")
print("已註冊函數列表:")
for name in sorted(MockPackedFunc._global_func_registry.keys()):
    print(f"  - {name}")

print("\n關鍵學習點:")
print("1. PackedFunc 提供統一的函數接口")
print("2. 支援各種參數類型和返回值")
print("3. 可以創建閉包和高階函數")
print("4. 適合構建模組化的系統")
print("5. 方便進行性能測量和錯誤處理")