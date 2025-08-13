# TVM Relay to TensorIR 轉換流程深入理解

## 概述

TVM 的編譯流程是從高階的 Relay IR 逐步 lower 到低階的 TensorIR，最終生成目標硬體的程式碼。這個過程涉及多個階段的轉換和優化。

## 核心概念

### 1. Relay IR
- **定義**：函數式、靜態類型的高階 IR
- **特點**：
  - 支援自動微分
  - 類型推斷
  - 模式匹配
  - 函數式編程範式

### 2. TensorIR (TIR)
- **定義**：張量層級的低階 IR
- **特點**：
  - 明確的循環結構
  - 記憶體存取模式
  - 硬體映射原語

## 轉換流程

```
Relay IR
   ↓ (1) Type Inference & Checking
   ↓ (2) Pass Optimization (FuseOps, etc.)
   ↓ (3) Lower to TE (Tensor Expression)
   ↓ (4) Schedule Primitives
   ↓ (5) Lower to TIR
TensorIR
   ↓ (6) TIR Passes
   ↓ (7) Code Generation
Target Code
```

## 關鍵步驟詳解

### Step 1: Type Inference
```python
# Relay 會推斷每個表達式的類型
# 例如：conv2d 的輸出 shape 基於輸入和權重
mod = relay.transform.InferType()(mod)
```

### Step 2: Relay Pass Optimization
主要的優化 passes：
- **FuseOps**: 融合可以一起執行的操作
- **SimplifyInference**: 簡化推理階段的計算
- **DeadCodeElimination**: 移除未使用的代碼
- **CommonSubexprElimination**: 消除重複計算

### Step 3: Lower to Tensor Expression
```python
# Relay operators 轉換為 TE 計算定義
# 例如：relay.nn.dense → topi.nn.dense
```

### Step 4: Scheduling
```python
# 應用調度原語來優化計算
# - Split: 分割循環
# - Reorder: 重排循環順序
# - Vectorize: 向量化
# - Parallel: 並行化
```

### Step 5: Lower to TIR
```python
# TE 轉換為明確的 TIR 表示
# 包含具體的循環、記憶體分配等
```

## 實驗代碼

### 實驗 1：追蹤簡單模型的轉換
```python
import tvm
from tvm import relay
import numpy as np

# 創建簡單的 Relay 模型
def create_simple_model():
    data = relay.var("data", shape=(1, 3, 224, 224))
    weight = relay.var("weight", shape=(64, 3, 7, 7))
    
    conv = relay.nn.conv2d(data, weight, 
                          kernel_size=(7, 7),
                          padding=(3, 3),
                          strides=(2, 2))
    bn = relay.nn.batch_norm(conv, 
                            relay.var("gamma", shape=(64,)),
                            relay.var("beta", shape=(64,)),
                            relay.var("mean", shape=(64,)),
                            relay.var("var", shape=(64,)))
    relu = relay.nn.relu(bn[0])
    
    func = relay.Function([data, weight], relu)
    return tvm.IRModule.from_expr(func)

# 觀察轉換過程
def trace_lowering(mod):
    print("=== Original Relay IR ===")
    print(mod)
    
    # Apply passes
    with tvm.transform.PassContext(opt_level=3):
        # Type inference
        mod = relay.transform.InferType()(mod)
        print("\n=== After Type Inference ===")
        print(mod)
        
        # Fusion
        mod = relay.transform.FuseOps()(mod)
        print("\n=== After FuseOps ===")
        print(mod)
        
        # Build and get TIR
        target = tvm.target.Target("llvm")
        lib = relay.build(mod, target)
        
        # Access TIR
        print("\n=== Generated TIR ===")
        # TIR can be accessed through the built module
```

### 實驗 2：自定義 Lower 過程
```python
def custom_lower_experiment():
    # 創建 TE 計算
    n = 1024
    A = te.placeholder((n,), name='A')
    B = te.placeholder((n,), name='B')
    C = te.compute((n,), lambda i: A[i] + B[i], name='C')
    
    # 創建 schedule
    s = te.create_schedule(C.op)
    
    # 應用優化
    xo, xi = s[C].split(C.op.axis[0], factor=32)
    s[C].parallel(xo)
    s[C].vectorize(xi)
    
    # Lower to TIR
    tir_func = tvm.lower(s, [A, B, C], simple_mode=True)
    print("=== Lowered TIR ===")
    print(tir_func)
```

## 重要觀察

1. **階段性降低**：每個階段都有明確的目標和抽象層級
2. **保持語義**：轉換過程保證語義等價
3. **優化機會**：不同層級有不同的優化機會
4. **硬體映射**：越低層越接近硬體特性

## 深入研究方向

1. **自定義 Pass**：如何在 Relay/TIR 層級添加自定義優化
2. **調度探索**：Meta-Schedule 如何自動搜索最優調度
3. **硬體特化**：不同後端的 lowering 策略差異

## 相關原始碼位置

- Relay to TE: `python/tvm/relay/backend/te_compiler.py`
- TE to TIR: `python/tvm/te/operation.py`
- TIR Passes: `python/tvm/tir/transform/`
- Build flow: `python/tvm/relay/build_module.py`