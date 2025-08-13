#!/usr/bin/env python3
"""
追蹤 Relay to TensorIR 的轉換過程
深入理解 TVM 的編譯流程
"""

import tvm
from tvm import relay, te
import numpy as np
from typing import Dict, Any


class LoweringTracer:
    """追蹤和記錄 lowering 過程的工具類"""
    
    def __init__(self):
        self.stages = {}
        self.pass_count = 0
    
    def trace_pass(self, pass_name: str):
        """創建追蹤特定 pass 的回調"""
        def callback(mod, pass_info):
            self.pass_count += 1
            print(f"\n{'='*60}")
            print(f"Pass #{self.pass_count}: {pass_name}")
            print(f"Module after {pass_name}:")
            print(mod)
            self.stages[pass_name] = str(mod)
            return mod
        return callback


def create_test_models():
    """創建不同複雜度的測試模型"""
    
    # Model 1: 簡單的線性層
    def simple_linear():
        data = relay.var("data", shape=(32, 784))
        weight = relay.var("weight", shape=(10, 784))
        bias = relay.var("bias", shape=(10,))
        
        dense = relay.nn.dense(data, weight)
        out = relay.nn.bias_add(dense, bias)
        
        return relay.Function([data, weight, bias], out)
    
    # Model 2: 包含融合機會的模型
    def fusion_example():
        data = relay.var("data", shape=(1, 32, 32, 32))
        
        # 多個可融合的操作
        x = relay.nn.relu(data)
        x = relay.add(x, relay.const(1.0))
        x = relay.multiply(x, relay.const(2.0))
        x = relay.nn.relu(x)
        
        return relay.Function([data], x)
    
    # Model 3: 卷積網路層
    def conv_layer():
        data = relay.var("data", shape=(1, 3, 224, 224))
        weight = relay.var("weight", shape=(64, 3, 7, 7))
        
        conv = relay.nn.conv2d(
            data, weight,
            kernel_size=(7, 7),
            padding=(3, 3),
            strides=(2, 2)
        )
        bn_gamma = relay.var("bn_gamma", shape=(64,))
        bn_beta = relay.var("bn_beta", shape=(64,))
        bn_mean = relay.var("bn_mean", shape=(64,))
        bn_var = relay.var("bn_var", shape=(64,))
        
        bn = relay.nn.batch_norm(conv, bn_gamma, bn_beta, bn_mean, bn_var)
        relu = relay.nn.relu(bn[0])
        
        return relay.Function([data, weight, bn_gamma, bn_beta, bn_mean, bn_var], relu)
    
    return {
        "simple_linear": simple_linear(),
        "fusion_example": fusion_example(),
        "conv_layer": conv_layer()
    }


def analyze_relay_to_tir(func, name: str):
    """分析從 Relay 到 TIR 的完整轉換過程"""
    
    print(f"\n{'#'*80}")
    print(f"# Analyzing: {name}")
    print(f"{'#'*80}")
    
    # 創建 IRModule
    mod = tvm.IRModule.from_expr(func)
    tracer = LoweringTracer()
    
    # 1. 原始 Relay
    print("\n=== Original Relay IR ===")
    print(mod)
    
    # 2. 類型推斷
    mod = relay.transform.InferType()(mod)
    print("\n=== After Type Inference ===")
    print(mod)
    
    # 創建一個 PassContext 來追蹤各個 pass
    pass_list = [
        relay.transform.SimplifyInference(),
        relay.transform.FuseOps(fuse_opt_level=2),
        relay.transform.DeadCodeElimination(),
    ]
    
    print("\n=== Applying Optimization Passes ===")
    with tvm.transform.PassContext(opt_level=3, trace=tracer.trace_pass):
        for p in pass_list:
            mod = p(mod)
    
    # 3. 構建並獲取 TIR
    print("\n=== Building and Extracting TIR ===")
    target = tvm.target.Target("llvm")
    
    # 使用較低層級的 API 來獲取更多細節
    with tvm.transform.PassContext(opt_level=3):
        # 獲取 lowered functions
        mod_lowered = relay.build_module.build(mod, target=target)
        
        # 打印生成的 TIR
        print("\n=== Generated TIR Functions ===")
        # 這裡需要更深入的 API 來提取 TIR
        
    return tracer.stages


def demonstrate_te_to_tir():
    """展示從 TE (Tensor Expression) 到 TIR 的轉換"""
    
    print(f"\n{'#'*80}")
    print("# TE to TIR Lowering Demo")
    print(f"{'#'*80}")
    
    # 定義計算
    n = 1024
    m = 512
    k = 256
    
    # 矩陣乘法的 TE 定義
    A = te.placeholder((n, k), name='A')
    B = te.placeholder((k, m), name='B')
    
    k_reduce = te.reduce_axis((0, k), name='k')
    C = te.compute(
        (n, m),
        lambda i, j: te.sum(A[i, k_reduce] * B[k_reduce, j], axis=k_reduce),
        name='C'
    )
    
    # 創建調度
    s = te.create_schedule(C.op)
    
    print("\n=== Original Schedule ===")
    print(tvm.lower(s, [A, B, C], simple_mode=True))
    
    # 應用優化
    print("\n=== Applying Schedule Optimizations ===")
    
    # Tiling
    xo, yo, xi, yi = s[C].tile(C.op.axis[0], C.op.axis[1], 32, 32)
    
    # Reorder
    s[C].reorder(xo, yo, xi, yi, k_reduce)
    
    # Vectorize inner loop
    s[C].vectorize(yi)
    
    # Parallel outer loop
    s[C].parallel(xo)
    
    print("\n=== Optimized Schedule ===")
    print(tvm.lower(s, [A, B, C], simple_mode=True))
    
    # 獲取最終的 TIR
    f = tvm.build(s, [A, B, C], target="llvm", name="matmul")
    print("\n=== Final Built Function ===")
    print(f.imported_modules[0].get_source())


def explore_tir_transformations():
    """探索 TIR 層級的轉換"""
    
    print(f"\n{'#'*80}")
    print("# TIR Transformation Examples")
    print(f"{'#'*80}")
    
    # 創建簡單的 TIR function
    @tvm.script.ir_module
    class Module:
        @T.prim_func
        def main(A: T.Buffer[(128, 128), "float32"],
                B: T.Buffer[(128, 128), "float32"],
                C: T.Buffer[(128, 128), "float32"]):
            # 簡單的逐元素加法
            for i, j in T.grid(128, 128):
                with T.block("compute"):
                    vi, vj = T.axis.remap("SS", [i, j])
                    C[vi, vj] = A[vi, vj] + B[vi, vj]
    
    print("\n=== Original TIR ===")
    print(Module)
    
    # 應用 TIR passes
    mod = Module
    
    # Loop unrolling
    with tvm.transform.PassContext(config={"tir.UnrollLoop": {"max_step": 16}}):
        mod = tvm.tir.transform.UnrollLoop()(mod)
        print("\n=== After Loop Unrolling ===")
        print(mod)


def main():
    """主函數：執行所有實驗"""
    
    # 1. 測試不同模型的 lowering
    models = create_test_models()
    
    for name, func in models.items():
        analyze_relay_to_tir(func, name)
    
    # 2. 展示 TE to TIR
    demonstrate_te_to_tir()
    
    # 3. 探索 TIR 轉換
    # explore_tir_transformations()  # 需要 TVM script 支援
    
    print("\n" + "="*80)
    print("實驗完成！")
    print("="*80)
    
    # 總結
    print("\n=== 關鍵觀察 ===")
    print("1. Relay 是函數式的高階表示，關注算子語義")
    print("2. TE 提供了張量計算的中間表示")
    print("3. TIR 是接近硬體的低階表示，包含明確的循環和記憶體存取")
    print("4. 每個階段都有對應的優化機會")
    print("5. Schedule 是連接高階語義和低階實現的橋樑")


if __name__ == "__main__":
    main()