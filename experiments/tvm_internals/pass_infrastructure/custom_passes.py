#!/usr/bin/env python3
"""
自定義 Pass 實現示例
展示 TVM Pass Infrastructure 的使用方法
"""

import tvm
from tvm import relay
from tvm.relay import transform as _transform
import numpy as np


# ============= Pass 實現示例 =============

@relay.transform.function_pass(opt_level=1)
class SimpleConstantFolding:
    """簡單的常量折疊 Pass"""
    
    def transform_function(self, func, mod, ctx):
        
        class ConstantFolder(relay.ExprMutator):
            def visit_call(self, call):
                # 先遞歸處理子表達式
                new_call = super().visit_call(call)
                
                # 檢查是否所有參數都是常量
                if all(isinstance(arg, relay.Constant) for arg in new_call.args):
                    # 嘗試計算常量結果
                    result = self.evaluate_constant_call(new_call)
                    if result is not None:
                        return relay.const(result)
                
                return new_call
            
            def evaluate_constant_call(self, call):
                """計算常量調用的結果"""
                op_name = call.op.name if hasattr(call.op, 'name') else str(call.op)
                
                # 支援基本的二元運算
                if op_name == "add":
                    a = call.args[0].data.numpy()
                    b = call.args[1].data.numpy()
                    return a + b
                elif op_name == "multiply":
                    a = call.args[0].data.numpy()
                    b = call.args[1].data.numpy()
                    return a * b
                elif op_name == "subtract":
                    a = call.args[0].data.numpy()
                    b = call.args[1].data.numpy()
                    return a - b
                
                return None
        
        return ConstantFolder().visit(func)


@relay.transform.function_pass(opt_level=2)
class OperatorCounter:
    """統計算子使用情況的分析 Pass"""
    
    def __init__(self):
        self.op_counts = {}
    
    def transform_function(self, func, mod, ctx):
        
        class OpVisitor(relay.ExprVisitor):
            def __init__(self, counter):
                super().__init__()
                self.counter = counter
            
            def visit_call(self, call):
                op_name = call.op.name if hasattr(call.op, 'name') else str(call.op)
                self.counter.op_counts[op_name] = self.counter.op_counts.get(op_name, 0) + 1
                super().visit_call(call)
        
        OpVisitor(self).visit(func)
        
        # 打印統計結果
        print("\n=== Operator Statistics ===")
        for op, count in sorted(self.op_counts.items()):
            print(f"{op}: {count}")
        
        # 分析 Pass 不修改函數
        return func


@relay.transform.function_pass(opt_level=2)
class PatternBasedOptimization:
    """基於模式匹配的優化 Pass"""
    
    def transform_function(self, func, mod, ctx):
        
        class PatternOptimizer(relay.ExprMutator):
            def visit_call(self, call):
                # 遞歸處理
                new_call = super().visit_call(call)
                
                # 模式：relu(add(x, 0)) -> relu(x)
                if self.is_relu(new_call):
                    relu_input = new_call.args[0]
                    if self.is_add_zero(relu_input):
                        # 消除無效的加零操作
                        actual_input = self.get_non_zero_input(relu_input)
                        return relay.nn.relu(actual_input)
                
                # 模式：add(x, add(y, z)) -> add(add(x, y), z) (結合律)
                if self.is_add(new_call):
                    # 重新排列加法以改善局部性
                    return self.reassociate_add(new_call)
                
                return new_call
            
            def is_relu(self, expr):
                return (isinstance(expr, relay.Call) and 
                       hasattr(expr.op, 'name') and 
                       expr.op.name == "nn.relu")
            
            def is_add(self, expr):
                return (isinstance(expr, relay.Call) and 
                       hasattr(expr.op, 'name') and 
                       expr.op.name == "add")
            
            def is_add_zero(self, expr):
                if not self.is_add(expr):
                    return False
                # 檢查是否有一個參數是零
                for arg in expr.args:
                    if isinstance(arg, relay.Constant):
                        if np.all(arg.data.numpy() == 0):
                            return True
                return False
            
            def get_non_zero_input(self, add_expr):
                # 返回非零的輸入
                for arg in add_expr.args:
                    if isinstance(arg, relay.Constant):
                        if np.all(arg.data.numpy() == 0):
                            continue
                    return arg
                return add_expr.args[0]  # fallback
            
            def reassociate_add(self, add_expr):
                # 簡化版本的加法重結合
                # 實際實現會更複雜
                return add_expr
        
        return PatternOptimizer().visit(func)


# ============= Pass 組合示例 =============

def create_optimization_pipeline():
    """創建優化管道"""
    
    # 定義 Pass 序列
    passes = [
        relay.transform.InferType(),
        SimpleConstantFolding(),
        relay.transform.SimplifyInference(),
        PatternBasedOptimization(),
        relay.transform.DeadCodeElimination(),
        OperatorCounter(),  # 分析 Pass
    ]
    
    return relay.transform.Sequential(passes)


# ============= 自定義 PassContext =============

class CustomPassContext:
    """自定義的 Pass 執行上下文"""
    
    def __init__(self, opt_level=3):
        self.opt_level = opt_level
        self.pass_timings = {}
    
    def time_pass(self, pass_name):
        """記錄 Pass 執行時間的裝飾器"""
        import time
        
        def decorator(pass_func):
            def wrapper(*args, **kwargs):
                start = time.time()
                result = pass_func(*args, **kwargs)
                elapsed = time.time() - start
                self.pass_timings[pass_name] = elapsed
                return result
            return wrapper
        return decorator
    
    def report_timings(self):
        """報告 Pass 執行時間"""
        print("\n=== Pass Execution Times ===")
        for pass_name, timing in sorted(self.pass_timings.items()):
            print(f"{pass_name}: {timing:.4f}s")


# ============= Module Pass 示例 =============

@tvm.ir.transform.module_pass(opt_level=0)
def PrintModuleStructure(mod, ctx):
    """打印模組結構的 Module Pass"""
    print("\n=== Module Structure ===")
    print(f"Number of functions: {len(mod.functions)}")
    
    for gv, func in mod.functions.items():
        print(f"\nFunction: {gv.name_hint}")
        if isinstance(func, relay.Function):
            print(f"  Parameters: {len(func.params)}")
            print(f"  Return type: {func.ret_type}")
            
            # 統計基本信息
            class StatsCollector(relay.ExprVisitor):
                def __init__(self):
                    self.num_ops = 0
                    self.depth = 0
                    self.max_depth = 0
                
                def visit_call(self, call):
                    self.num_ops += 1
                    self.depth += 1
                    self.max_depth = max(self.max_depth, self.depth)
                    super().visit_call(call)
                    self.depth -= 1
            
            stats = StatsCollector()
            stats.visit(func.body)
            print(f"  Number of operations: {stats.num_ops}")
            print(f"  Maximum depth: {stats.max_depth}")
    
    return mod


# ============= 條件 Pass 示例 =============

def create_conditional_pass(threshold=100):
    """創建基於條件的 Pass"""
    
    @relay.transform.function_pass(opt_level=3)
    class ConditionalOptimization:
        def transform_function(self, func, mod, ctx):
            # 先分析函數複雜度
            complexity = self.analyze_complexity(func)
            
            if complexity > threshold:
                print(f"Function complexity ({complexity}) exceeds threshold ({threshold})")
                print("Applying aggressive optimization...")
                # 應用積極的優化
                return self.aggressive_optimize(func)
            else:
                print(f"Function complexity ({complexity}) is below threshold")
                print("Skipping optimization")
                return func
        
        def analyze_complexity(self, func):
            """簡單的複雜度度量"""
            class ComplexityAnalyzer(relay.ExprVisitor):
                def __init__(self):
                    self.complexity = 0
                
                def visit_call(self, call):
                    # 不同操作的複雜度權重
                    op_name = call.op.name if hasattr(call.op, 'name') else ""
                    if "conv" in op_name:
                        self.complexity += 10
                    elif "dense" in op_name:
                        self.complexity += 5
                    else:
                        self.complexity += 1
                    super().visit_call(call)
            
            analyzer = ComplexityAnalyzer()
            analyzer.visit(func)
            return analyzer.complexity
        
        def aggressive_optimize(self, func):
            # 這裡應該實現實際的優化
            # 現在只是返回原函數
            return func
    
    return ConditionalOptimization()


# ============= 測試和演示 =============

def test_custom_passes():
    """測試自定義 Pass"""
    
    # 創建測試模型
    def create_test_model():
        # 包含常量運算的模型
        x = relay.var("x", shape=(10, 10))
        
        # 常量折疊機會
        const_a = relay.const(np.ones((10, 10), dtype="float32"))
        const_b = relay.const(np.ones((10, 10), dtype="float32") * 2)
        const_add = relay.add(const_a, const_b)  # 應該被折疊為 3
        
        # 模式優化機會
        zero = relay.const(np.zeros((10, 10), dtype="float32"))
        y = relay.add(x, zero)  # x + 0 應該被優化掉
        z = relay.nn.relu(y)
        
        # 最終輸出
        out = relay.add(z, const_add)
        
        return relay.Function([x], out)
    
    # 創建模組
    func = create_test_model()
    mod = tvm.IRModule.from_expr(func)
    
    print("=== Original Module ===")
    print(mod)
    
    # 應用自定義 Pass
    print("\n=== Applying Custom Passes ===")
    
    # 1. 單獨測試常量折疊
    print("\n--- Testing Constant Folding ---")
    mod1 = SimpleConstantFolding()(mod)
    
    # 2. 測試完整的優化管道
    print("\n--- Testing Optimization Pipeline ---")
    pipeline = create_optimization_pipeline()
    
    with tvm.transform.PassContext(opt_level=3):
        mod2 = pipeline(mod)
    
    print("\n=== Optimized Module ===")
    print(mod2)
    
    # 3. 測試 Module Pass
    print("\n--- Testing Module Pass ---")
    mod3 = PrintModuleStructure(mod2)
    
    # 4. 測試條件 Pass
    print("\n--- Testing Conditional Pass ---")
    conditional = create_conditional_pass(threshold=5)
    mod4 = conditional(mod3)


def demonstrate_pass_debugging():
    """演示 Pass 調試技術"""
    
    print("\n" + "="*60)
    print("Pass Debugging Demonstration")
    print("="*60)
    
    # 創建追蹤器
    class PassTracer:
        def __init__(self):
            self.trace = []
        
        def __call__(self, mod, info):
            self.trace.append({
                'pass': info.name,
                'opt_level': info.opt_level,
                'module_hash': hash(str(mod))
            })
            return mod
    
    # 創建測試模型
    x = relay.var("x", shape=(1, 3, 224, 224))
    w = relay.var("w", shape=(64, 3, 7, 7))
    conv = relay.nn.conv2d(x, w, kernel_size=(7, 7))
    bn = relay.nn.batch_norm(conv, relay.var("g"), relay.var("b"), 
                            relay.var("m"), relay.var("v"))[0]
    relu = relay.nn.relu(bn)
    func = relay.Function([x, w], relu)
    mod = tvm.IRModule.from_expr(func)
    
    # 使用追蹤器
    tracer = PassTracer()
    
    with tvm.transform.PassContext(opt_level=3, trace=tracer):
        passes = [
            relay.transform.InferType(),
            relay.transform.FoldConstant(),
            relay.transform.SimplifyInference(),
            relay.transform.FuseOps(),
        ]
        seq = relay.transform.Sequential(passes)
        opt_mod = seq(mod)
    
    # 打印追蹤結果
    print("\n=== Pass Execution Trace ===")
    for i, trace_entry in enumerate(tracer.trace):
        print(f"{i+1}. {trace_entry['pass']} (level={trace_entry['opt_level']})")
        print(f"   Module hash: {trace_entry['module_hash']}")


def main():
    """主函數"""
    # 測試自定義 Pass
    test_custom_passes()
    
    # 演示調試技術
    demonstrate_pass_debugging()
    
    print("\n" + "="*60)
    print("Pass Infrastructure 實驗完成！")
    print("="*60)


if __name__ == "__main__":
    main()