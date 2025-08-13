#!/usr/bin/env python3
"""
Dense Operation Lowering Tracer

追蹤 TVM 中 dense (全連接層) 操作從 Relay 到 TensorIR 的完整 lowering 過程。
重點分析不同調度策略和硬體目標對生成代碼的影響。
"""

import tvm
from tvm import relay, te, tir, auto_scheduler
from tvm.relay import transform
from tvm.ir import transform as ir_transform
import numpy as np
from typing import Dict, Any, List, Tuple
import logging

# 設置日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DenseLoweringTracer:
    """追蹤 Dense 操作的 lowering 過程"""
    
    def __init__(self):
        self.traces: List[Dict[str, Any]] = []
        self.pass_counter = 0
    
    def trace_pass(self, mod, pass_info):
        """記錄每個 pass 的執行結果"""
        self.pass_counter += 1
        trace = {
            "pass_number": self.pass_counter,
            "pass_name": str(pass_info),
            "module": str(mod),
            "ir_type": type(mod).__name__
        }
        self.traces.append(trace)
        logger.info(f"Pass {self.pass_counter}: {pass_info}")
        return mod
    
    def print_summary(self):
        """打印追蹤摘要"""
        print("\n=== Dense Lowering Trace Summary ===")
        for trace in self.traces:
            print(f"\nPass {trace['pass_number']}: {trace['pass_name']}")
            print(f"IR Type: {trace['ir_type']}")
            if trace['pass_number'] < 5:  # 只打印前幾個 pass 的詳細內容
                print(f"Module:\n{trace['module'][:500]}...")  # 限制輸出長度


def create_dense_models() -> Dict[str, Tuple[relay.Function, Dict]]:
    """創建不同配置的 dense 層模型"""
    models = {}
    
    # 1. 簡單的 dense 層
    data = relay.var("data", shape=(32, 768))
    weight = relay.var("weight", shape=(768, 1024))
    dense = relay.nn.dense(data, weight)
    simple_func = relay.Function([data, weight], dense)
    models["simple_dense"] = (simple_func, {"data": (32, 768), "weight": (768, 1024)})
    
    # 2. Dense + bias + activation
    data = relay.var("data", shape=(128, 512))
    weight = relay.var("weight", shape=(512, 256))
    bias = relay.var("bias", shape=(256,))
    dense = relay.nn.dense(data, weight)
    bias_add = relay.nn.bias_add(dense, bias)
    relu = relay.nn.relu(bias_add)
    activation_func = relay.Function([data, weight, bias], relu)
    models["dense_with_activation"] = (
        activation_func, 
        {"data": (128, 512), "weight": (512, 256), "bias": (256,)}
    )
    
    # 3. 串聯的 dense 層（MLP）
    data = relay.var("data", shape=(64, 1024))
    w1 = relay.var("w1", shape=(1024, 2048))
    b1 = relay.var("b1", shape=(2048,))
    w2 = relay.var("w2", shape=(2048, 1024))
    b2 = relay.var("b2", shape=(1024,))
    
    # 第一層
    dense1 = relay.nn.dense(data, w1)
    bias1 = relay.nn.bias_add(dense1, b1)
    relu1 = relay.nn.relu(bias1)
    
    # 第二層
    dense2 = relay.nn.dense(relu1, w2)
    bias2 = relay.nn.bias_add(dense2, b2)
    
    mlp_func = relay.Function([data, w1, b1, w2, b2], bias2)
    models["mlp"] = (
        mlp_func,
        {
            "data": (64, 1024),
            "w1": (1024, 2048),
            "b1": (2048,),
            "w2": (2048, 1024),
            "b2": (1024,)
        }
    )
    
    # 4. 大規模 dense（模擬 transformer）
    data = relay.var("data", shape=(256, 4096))
    weight = relay.var("weight", shape=(4096, 4096))
    large_dense = relay.nn.dense(data, weight)
    large_func = relay.Function([data, weight], large_dense)
    models["large_dense"] = (large_func, {"data": (256, 4096), "weight": (4096, 4096)})
    
    return models


def analyze_dense_lowering(model_name: str, func: relay.Function, shape_dict: Dict,
                          target: str = "llvm") -> Dict[str, Any]:
    """分析單個 dense 模型的 lowering 過程"""
    logger.info(f"\n=== Analyzing {model_name} on target {target} ===")
    
    # 創建模塊
    mod = tvm.IRModule.from_expr(func)
    tracer = DenseLoweringTracer()
    
    # 1. Relay 層級優化
    relay_passes = [
        transform.InferType(),
        transform.SimplifyInference(),
        transform.FoldConstant(),
        transform.FuseOps(fuse_opt_level=2),
        transform.AlterOpLayout(),
    ]
    
    print(f"\n--- Initial Relay IR for {model_name} ---")
    print(mod)
    
    # 應用 Relay passes
    for pass_obj in relay_passes:
        mod = pass_obj(mod)
        tracer.trace_pass(mod, pass_obj)
    
    print(f"\n--- Optimized Relay IR ---")
    print(mod)
    
    # 2. Lower to TE
    with tvm.transform.PassContext(
        opt_level=3,
        config={"relay.backend.use_auto_scheduler": False}
    ):
        # 獲取 target
        tvm_target = tvm.target.Target(target)
        
        # Build 過程會自動進行 lowering
        with tvm.transform.PassContext(opt_level=3):
            lib = relay.build(mod, target=tvm_target, params=None)
    
    # 3. 獲取生成的 TIR
    # 注意：這需要訪問內部 API
    if hasattr(lib, 'get_lib'):
        device_module = lib.get_lib()
        if hasattr(device_module, 'imported_modules'):
            for m in device_module.imported_modules:
                if hasattr(m, 'get_source'):
                    print(f"\n--- Generated Code for {target} ---")
                    print(m.get_source()[:1000])  # 打印前 1000 字符
    
    # 分析結果
    analysis = {
        "model_name": model_name,
        "target": target,
        "relay_passes_applied": len(relay_passes),
        "total_passes": tracer.pass_counter,
        "traces": tracer.traces
    }
    
    return analysis


def demonstrate_dense_schedules():
    """演示不同的 dense 操作調度策略"""
    print("\n=== Dense Operation Scheduling Strategies ===")
    
    # 創建一個簡單的 dense 操作
    M, N, K = 1024, 1024, 1024
    
    # 使用 TE 創建計算
    A = te.placeholder((M, K), name='A')
    B = te.placeholder((K, N), name='B')
    
    # 定義 reduction axis
    k = te.reduce_axis((0, K), name='k')
    
    # 定義計算
    C = te.compute(
        (M, N),
        lambda i, j: te.sum(A[i, k] * B[k, j], axis=k),
        name='C'
    )
    
    # 創建調度
    s = te.create_schedule(C.op)
    
    print("\n1. Default Schedule:")
    print(tvm.lower(s, [A, B, C], simple_mode=True))
    
    # 策略 1: 簡單的 tiling
    print("\n2. Tiled Schedule:")
    s_tiled = te.create_schedule(C.op)
    xo, yo, xi, yi = s_tiled[C].tile(C.op.axis[0], C.op.axis[1], 32, 32)
    print(tvm.lower(s_tiled, [A, B, C], simple_mode=True))
    
    # 策略 2: Tiling + Reorder + Vectorize
    print("\n3. Optimized Schedule (Tiling + Reorder + Vectorize):")
    s_opt = te.create_schedule(C.op)
    
    # Tile
    xo, yo, xi, yi = s_opt[C].tile(C.op.axis[0], C.op.axis[1], 32, 32)
    
    # Split reduction axis
    ko, ki = s_opt[C].split(k, factor=4)
    
    # Reorder
    s_opt[C].reorder(xo, yo, ko, xi, ki, yi)
    
    # Vectorize innermost loop
    s_opt[C].vectorize(yi)
    
    # Parallel outer loops
    s_opt[C].parallel(xo)
    
    print(tvm.lower(s_opt, [A, B, C], simple_mode=True))
    
    # 策略 3: 使用 shared memory (GPU)
    if tvm.cuda().exist:
        print("\n4. GPU Schedule with Shared Memory:")
        s_gpu = te.create_schedule(C.op)
        
        # Thread binding
        block_x = te.thread_axis("blockIdx.x")
        block_y = te.thread_axis("blockIdx.y")
        thread_x = te.thread_axis("threadIdx.x")
        thread_y = te.thread_axis("threadIdx.y")
        
        # Tile
        xo, yo, xi, yi = s_gpu[C].tile(C.op.axis[0], C.op.axis[1], 16, 16)
        
        # Bind to GPU threads
        s_gpu[C].bind(xo, block_y)
        s_gpu[C].bind(yo, block_x)
        s_gpu[C].bind(xi, thread_y)
        s_gpu[C].bind(yi, thread_x)
        
        # Create shared memory cache
        AA = s_gpu.cache_read(A, "shared", [C])
        BB = s_gpu.cache_read(B, "shared", [C])
        
        # Cooperative fetching
        tx = te.thread_axis("threadIdx.x")
        ty = te.thread_axis("threadIdx.y")
        s_gpu[AA].compute_at(s_gpu[C], ko)
        s_gpu[BB].compute_at(s_gpu[C], ko)
        
        print(tvm.lower(s_gpu, [A, B, C], simple_mode=True))


def compare_targets():
    """比較不同目標平台的 dense lowering 差異"""
    models = create_dense_models()
    
    # 選擇一個模型進行多目標比較
    func, shape_dict = models["simple_dense"]
    
    targets = ["llvm", "llvm -mcpu=core-avx2"]  # CPU targets
    if tvm.cuda().exist:
        targets.append("cuda")
    
    results = {}
    for target in targets:
        try:
            result = analyze_dense_lowering("simple_dense", func, shape_dict, target)
            results[target] = result
        except Exception as e:
            logger.error(f"Failed to analyze for target {target}: {e}")
    
    # 比較結果
    print("\n=== Target Comparison Summary ===")
    for target, result in results.items():
        print(f"\nTarget: {target}")
        print(f"Total passes applied: {result['total_passes']}")


def main():
    """主函數"""
    print("=== TVM Dense Operation Lowering Analysis ===\n")
    
    # 1. 分析不同的 dense 模型配置
    models = create_dense_models()
    
    for name, (func, shape_dict) in models.items():
        analyze_dense_lowering(name, func, shape_dict)
        print("\n" + "="*60 + "\n")
    
    # 2. 演示不同的調度策略
    demonstrate_dense_schedules()
    
    # 3. 比較不同目標平台
    compare_targets()
    
    print("\n=== Analysis Complete ===")


if __name__ == "__main__":
    main()