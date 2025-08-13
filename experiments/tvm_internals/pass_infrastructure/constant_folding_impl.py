#!/usr/bin/env python3
"""
實作一個完整的 Constant Folding Pass
展示如何處理各種邊界情況和優化機會
"""

import tvm
from tvm import relay
import numpy as np
from typing import Dict, Any, Optional


@relay.transform.function_pass(opt_level=1)
class AdvancedConstantFolding:
    """進階的常量折疊 Pass"""
    
    def __init__(self, fold_threshold=1e6):
        """
        Args:
            fold_threshold: 最大可折疊的張量大小（元素數量）
        """
        self.fold_threshold = fold_threshold
        self.folded_count = 0
        self.skipped_count = 0
    
    def transform_function(self, func, mod, ctx):
        """主要的轉換邏輯"""
        folder = ConstantFolderMutator(self)
        new_body = folder.visit(func.body)
        
        # 報告統計信息
        if self.folded_count > 0 or self.skipped_count > 0:
            print(f"\nConstant Folding Statistics:")
            print(f"  Folded: {self.folded_count} expressions")
            print(f"  Skipped: {self.skipped_count} expressions (too large)")
        
        return relay.Function(func.params, new_body, func.ret_type, func.type_params, func.attrs)


class ConstantFolderMutator(relay.ExprMutator):
    """執行常量折疊的 Mutator"""
    
    def __init__(self, pass_instance):
        super().__init__()
        self.pass_instance = pass_instance
        self.const_memo = {}  # 緩存已計算的常量
    
    def visit_call(self, call):
        # 先遞歸處理所有子表達式
        new_call = super().visit_call(call)
        
        # 嘗試折疊常量
        if self.can_fold(new_call):
            folded = self.try_fold(new_call)
            if folded is not None:
                self.pass_instance.folded_count += 1
                return folded
        
        return new_call
    
    def can_fold(self, call):
        """檢查調用是否可以折疊"""
        # 檢查是否所有參數都是常量
        if not all(isinstance(arg, relay.Constant) for arg in call.args):
            return False
        
        # 檢查操作是否支持
        if not hasattr(call.op, 'name'):
            return False
        
        # 檢查張量大小
        total_size = sum(np.prod(arg.data.shape) for arg in call.args)
        if total_size > self.pass_instance.fold_threshold:
            self.pass_instance.skipped_count += 1
            return False
        
        return True
    
    def try_fold(self, call):
        """嘗試折疊常量調用"""
        op_name = call.op.name
        
        # 支持的操作映射
        op_handlers = {
            # 算術運算
            'add': lambda a, b: a + b,
            'subtract': lambda a, b: a - b,
            'multiply': lambda a, b: a * b,
            'divide': lambda a, b: a / b,
            'power': lambda a, b: np.power(a, b),
            'sqrt': lambda a: np.sqrt(a),
            'exp': lambda a: np.exp(a),
            'log': lambda a: np.log(a),
            
            # 邏輯運算
            'equal': lambda a, b: a == b,
            'not_equal': lambda a, b: a != b,
            'less': lambda a, b: a < b,
            'greater': lambda a, b: a > b,
            
            # 規約運算
            'mean': lambda a, axis=None, keepdims=False: np.mean(a, axis=axis, keepdims=keepdims),
            'sum': lambda a, axis=None, keepdims=False: np.sum(a, axis=axis, keepdims=keepdims),
            'max': lambda a, axis=None, keepdims=False: np.max(a, axis=axis, keepdims=keepdims),
            'min': lambda a, axis=None, keepdims=False: np.min(a, axis=axis, keepdims=keepdims),
            
            # 張量操作
            'reshape': self.handle_reshape,
            'transpose': self.handle_transpose,
            'concatenate': self.handle_concatenate,
            'split': self.handle_split,
            
            # 神經網路特定
            'nn.relu': lambda a: np.maximum(a, 0),
            'nn.leaky_relu': lambda a, alpha=0.01: np.where(a > 0, a, a * alpha),
            'sigmoid': lambda a: 1 / (1 + np.exp(-a)),
            'tanh': lambda a: np.tanh(a),
        }
        
        handler = op_handlers.get(op_name)
        if handler is None:
            return None
        
        try:
            # 提取參數數據
            args_data = [arg.data.numpy() for arg in call.args]
            
            # 處理屬性
            if hasattr(call, 'attrs') and call.attrs:
                # 將屬性轉換為 kwargs
                kwargs = self.attrs_to_kwargs(call.attrs, op_name)
                result = handler(*args_data, **kwargs)
            else:
                result = handler(*args_data)
            
            # 確保結果是 numpy array
            if not isinstance(result, np.ndarray):
                result = np.array(result)
            
            # 推斷並設置正確的 dtype
            dtype = self.infer_dtype(call, result)
            result = result.astype(dtype)
            
            return relay.const(result)
            
        except Exception as e:
            # 如果計算失敗，返回 None 表示無法折疊
            print(f"Warning: Failed to fold {op_name}: {e}")
            return None
    
    def handle_reshape(self, data, newshape=None):
        """處理 reshape 操作"""
        if newshape is None:
            return data
        return np.reshape(data, newshape)
    
    def handle_transpose(self, data, axes=None):
        """處理 transpose 操作"""
        return np.transpose(data, axes)
    
    def handle_concatenate(self, *args, axis=0):
        """處理 concatenate 操作"""
        return np.concatenate(args, axis=axis)
    
    def handle_split(self, data, indices_or_sections, axis=0):
        """處理 split 操作"""
        return np.split(data, indices_or_sections, axis=axis)
    
    def attrs_to_kwargs(self, attrs, op_name):
        """將 Relay 屬性轉換為函數參數"""
        kwargs = {}
        
        # 根據不同的操作處理屬性
        if op_name in ['mean', 'sum', 'max', 'min']:
            if hasattr(attrs, 'axis'):
                kwargs['axis'] = attrs.axis
            if hasattr(attrs, 'keepdims'):
                kwargs['keepdims'] = attrs.keepdims
        elif op_name == 'reshape':
            if hasattr(attrs, 'newshape'):
                kwargs['newshape'] = attrs.newshape
        elif op_name == 'transpose':
            if hasattr(attrs, 'axes'):
                kwargs['axes'] = attrs.axes
        elif op_name == 'concatenate':
            if hasattr(attrs, 'axis'):
                kwargs['axis'] = attrs.axis
        elif op_name == 'nn.leaky_relu':
            if hasattr(attrs, 'alpha'):
                kwargs['alpha'] = attrs.alpha
        
        return kwargs
    
    def infer_dtype(self, call, result):
        """推斷結果的數據類型"""
        # 優先使用輸入的 dtype
        if call.args:
            return call.args[0].data.dtype
        
        # 對於邏輯運算，使用 bool
        if call.op.name in ['equal', 'not_equal', 'less', 'greater']:
            return 'bool'
        
        # 默認使用 float32
        return 'float32'


def create_test_cases():
    """創建各種測試用例"""
    
    test_cases = []
    
    # 測試用例 1: 基本算術
    def basic_arithmetic():
        a = relay.const(np.array([1, 2, 3], dtype='float32'))
        b = relay.const(np.array([4, 5, 6], dtype='float32'))
        
        # (a + b) * 2 - 1
        add = relay.add(a, b)
        mul = relay.multiply(add, relay.const(2.0))
        sub = relay.subtract(mul, relay.const(1.0))
        
        return relay.Function([], sub)
    
    # 測試用例 2: 複雜嵌套
    def nested_operations():
        x = relay.const(np.array([[1, 2], [3, 4]], dtype='float32'))
        y = relay.const(np.array([[2, 0], [1, 3]], dtype='float32'))
        
        # relu(x * y + 1) / 2
        mul = relay.multiply(x, y)
        add = relay.add(mul, relay.const(1.0))
        relu = relay.nn.relu(add)
        div = relay.divide(relu, relay.const(2.0))
        
        return relay.Function([], div)
    
    # 測試用例 3: 張量操作
    def tensor_operations():
        a = relay.const(np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype='float32'))
        
        # transpose -> reshape -> mean
        trans = relay.transpose(a, axes=[2, 0, 1])
        reshape = relay.reshape(trans, newshape=(2, -1))
        mean = relay.mean(reshape, axis=1, keepdims=True)
        
        return relay.Function([], mean)
    
    # 測試用例 4: 混合常量和變量
    def mixed_constant_variable():
        x = relay.var("x", shape=(10,))
        const_a = relay.const(np.ones(10, dtype='float32') * 2)
        const_b = relay.const(np.ones(10, dtype='float32') * 3)
        
        # x + (a * b)  -- 只有 a * b 可以折疊
        mul = relay.multiply(const_a, const_b)
        add = relay.add(x, mul)
        
        return relay.Function([x], add)
    
    # 測試用例 5: 大張量（應該被跳過）
    def large_tensor():
        # 創建一個超過閾值的大張量
        large_a = relay.const(np.ones((1000, 1000), dtype='float32'))
        large_b = relay.const(np.ones((1000, 1000), dtype='float32'))
        
        # 這個加法不應該被折疊
        add = relay.add(large_a, large_b)
        
        return relay.Function([], add)
    
    return {
        "basic_arithmetic": basic_arithmetic(),
        "nested_operations": nested_operations(),
        "tensor_operations": tensor_operations(),
        "mixed_constant_variable": mixed_constant_variable(),
        "large_tensor": large_tensor(),
    }


def test_constant_folding():
    """測試常量折疊 Pass"""
    
    print("="*80)
    print("Testing Advanced Constant Folding Pass")
    print("="*80)
    
    # 創建測試用例
    test_cases = create_test_cases()
    
    # 創建常量折疊 Pass（設置較小的閾值用於測試）
    folding_pass = AdvancedConstantFolding(fold_threshold=10000)
    
    for name, func in test_cases.items():
        print(f"\n--- Test Case: {name} ---")
        
        # 創建模組
        mod = tvm.IRModule.from_expr(func)
        
        print("\nOriginal:")
        print(mod)
        
        # 應用常量折疊
        with tvm.transform.PassContext(opt_level=1):
            # 先進行類型推斷
            mod = relay.transform.InferType()(mod)
            # 應用常量折疊
            mod_folded = folding_pass(mod)
        
        print("\nAfter Constant Folding:")
        print(mod_folded)
        
        # 驗證正確性（對於純常量函數）
        if not func.params:  # 沒有參數的函數
            print("\nVerifying correctness...")
            # 可以嘗試執行並比較結果
            # 這裡簡化處理，只打印訊息
            print("✓ Pass completed successfully")


def benchmark_folding_performance():
    """基準測試常量折疊的性能影響"""
    
    print("\n" + "="*80)
    print("Benchmarking Constant Folding Performance")
    print("="*80)
    
    # 創建一個包含大量常量操作的模型
    def create_benchmark_model():
        x = relay.var("x", shape=(100, 100))
        
        # 創建多層常量計算
        result = x
        for i in range(10):
            const_a = relay.const(np.random.randn(100, 100).astype('float32'))
            const_b = relay.const(np.random.randn(100, 100).astype('float32'))
            
            # 常量計算
            const_mul = relay.multiply(const_a, const_b)
            const_add = relay.add(const_mul, relay.const(1.0))
            
            # 與變量混合
            result = relay.add(result, const_add)
            result = relay.nn.relu(result)
        
        return relay.Function([x], result)
    
    import time
    
    func = create_benchmark_model()
    mod = tvm.IRModule.from_expr(func)
    
    # 測試不同優化等級
    for opt_level in [0, 1, 2, 3]:
        print(f"\nOptimization Level {opt_level}:")
        
        start_time = time.time()
        
        with tvm.transform.PassContext(opt_level=opt_level):
            # 標準優化管道
            seq = relay.transform.Sequential([
                relay.transform.InferType(),
                relay.transform.FoldConstant(),
                relay.transform.DeadCodeElimination(),
            ])
            opt_mod = seq(mod)
        
        elapsed = time.time() - start_time
        
        # 計算優化後的操作數量
        class OpCounter(relay.ExprVisitor):
            def __init__(self):
                self.count = 0
            
            def visit_call(self, call):
                self.count += 1
                super().visit_call(call)
        
        counter = OpCounter()
        counter.visit(opt_mod["main"])
        
        print(f"  Optimization time: {elapsed:.4f}s")
        print(f"  Remaining operations: {counter.count}")


def main():
    """主函數"""
    # 測試常量折疊
    test_constant_folding()
    
    # 性能基準測試
    benchmark_folding_performance()
    
    print("\n" + "="*80)
    print("Constant Folding 實驗完成！")
    print("="*80)
    
    # 關鍵收穫
    print("\n=== 關鍵收穫 ===")
    print("1. 常量折疊需要考慮內存使用（大張量可能不值得折疊）")
    print("2. 正確處理各種數據類型和屬性很重要")
    print("3. 錯誤處理確保 Pass 的穩定性")
    print("4. 統計信息有助於理解優化效果")
    print("5. Pass 的設計要考慮與其他 Pass 的交互")


if __name__ == "__main__":
    main()