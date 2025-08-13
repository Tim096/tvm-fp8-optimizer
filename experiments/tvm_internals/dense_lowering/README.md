# Dense Operation Lowering 深度分析

## 概述

Dense 操作（全連接層/矩陣乘法）是深度學習中最基礎且最重要的操作之一。理解其在 TVM 中的 lowering 過程對於：
- 優化性能
- 支援新硬體
- 實現量化
- 理解編譯器優化

## Dense Lowering 流程

```
Relay Dense Op
    ↓
Relay Optimizations (FuseOps, AlterOpLayout)
    ↓
TE (Tensor Expression)
    ↓
Schedule Primitives
    ↓
TIR (Tensor IR)
    ↓
Target Code (LLVM IR / CUDA)
```

## 關鍵觀察點

### 1. Relay 層級優化

**FuseOps Pass 的影響**：
- Dense + BiasAdd + ReLU 會被融合成單一 kernel
- 減少記憶體訪問，提升性能
- 融合模式可通過 `fuse_opt_level` 控制

```python
# 融合前
%0 = nn.dense(%data, %weight)
%1 = nn.bias_add(%0, %bias)
%2 = nn.relu(%1)

# 融合後
%0 = fn(%data, %weight, %bias) {
  %1 = nn.dense(%data, %weight)
  %2 = nn.bias_add(%1, %bias)
  nn.relu(%2)
}
```

### 2. 調度策略對性能的影響

#### CPU 優化策略

1. **Tiling（分塊）**
   - 目的：優化 cache 使用
   - 典型 tile size：32x32 或 64x64
   - 考慮 L1/L2 cache 大小

2. **向量化（Vectorization）**
   - 利用 SIMD 指令（SSE/AVX）
   - 內層循環向量化
   - 資料對齊很重要

3. **並行化（Parallelization）**
   - 外層循環使用 OpenMP
   - 避免 false sharing
   - 考慮 NUMA 架構

#### GPU 優化策略

1. **Thread Block 配置**
   - Warp 對齊（32 threads）
   - Shared memory 使用
   - Occupancy 優化

2. **Memory Coalescing**
   - 連續記憶體訪問
   - Bank conflict 避免
   - Texture memory 使用

3. **Tensor Core 利用**（Volta+）
   - WMMA 指令
   - 特定的資料佈局要求
   - Mixed precision 支援

### 3. 不同模型配置的優化重點

| 模型類型 | Shape 特徵 | 優化重點 |
|---------|-----------|---------|
| 小型 Dense | M,N,K < 512 | 減少 kernel launch overhead |
| 中型 Dense | 512 < M,N,K < 4096 | Cache 優化、並行度平衡 |
| 大型 Dense | M,N,K > 4096 | Memory bandwidth 優化 |
| Batch GEMM | (B, M, K) x (B, K, N) | Batch 維度並行化 |

### 4. Layout 轉換的影響

**RowMajor vs ColumnMajor**：
- CPU：通常偏好 RowMajor
- GPU：取決於 memory access pattern
- BLAS 庫：可能需要轉置

**NCHW vs NHWC**：
- 影響 Dense 前後的 reshape/transpose
- 不同硬體有不同偏好

## 實驗結果分析

### 1. Pass 執行順序的影響

通過 `trace_dense_op.py` 的追蹤，我們發現：

1. **InferType** 必須最先執行
2. **SimplifyInference** 簡化 batch norm 等
3. **FoldConstant** 消除常量計算
4. **FuseOps** 進行算子融合
5. **AlterOpLayout** 調整資料佈局

### 2. 不同 Target 的程式碼生成差異

#### LLVM (CPU)
```c
// 生成的偽代碼
for (int i = 0; i < M; i += 32) {
  for (int j = 0; j < N; j += 32) {
    float32x4_t acc[8][8] = {0};
    for (int k = 0; k < K; k += 4) {
      // 向量化的內積計算
      load_and_compute_vectorized();
    }
    store_results();
  }
}
```

#### CUDA (GPU)
```c++
// 生成的偽代碼
__global__ void dense_kernel() {
  __shared__ float As[TILE_SIZE][TILE_SIZE];
  __shared__ float Bs[TILE_SIZE][TILE_SIZE];
  
  // Cooperative loading to shared memory
  load_tile_to_shared();
  __syncthreads();
  
  // Compute using shared memory
  compute_tile();
}
```

## 性能調優建議

### 1. Profile-Guided Optimization

```python
# 使用 auto-scheduler
task = auto_scheduler.SearchTask(
    func=dense_func,
    args=(data, weight),
    target="llvm -mcpu=core-avx2"
)

# 搜索最佳 schedule
tuner = auto_scheduler.TaskScheduler(task)
tuner.tune(n_trial=1000)
```

### 2. 手動調優要點

1. **確定瓶頸**
   - Compute bound：優化計算
   - Memory bound：優化訪存
   - 使用 profiler 確認

2. **迭代優化**
   - 從簡單 schedule 開始
   - 逐步添加優化
   - 測量每步的影響

3. **硬體特定優化**
   - 了解目標硬體特性
   - 參考廠商最佳實踐
   - 使用專門指令集

## FP8 量化的 Dense 優化考慮

對於 FP8 量化的 Dense 操作，需要特別考慮：

1. **Scale Factor 管理**
   - Per-tensor vs per-channel scaling
   - Scale 的存儲和訪問模式
   - 融合 scale 操作到 kernel

2. **數值穩定性**
   - Accumulation 使用更高精度（FP16/FP32）
   - Overflow/underflow 處理
   - 動態範圍調整

3. **硬體支援**
   - H100 的 FP8 Tensor Core
   - 專門的 FP8 指令
   - Memory alignment 要求

## 下一步學習計劃

1. **深入研究 AutoTVM/AutoScheduler**
   - 理解搜索空間定義
   - 成本模型設計
   - 與手動 schedule 的比較

2. **實作 FP8 Dense Pass**
   - 基於現有分析設計 FP8 支援
   - 考慮不同的 scale 策略
   - 性能與精度權衡

3. **研究其他重要算子**
   - Convolution 的 lowering
   - Attention 的優化
   - Fusion patterns

## 參考資料

1. [TVM Dense Tutorial](https://tvm.apache.org/docs/tutorial/tensor_expr_get_started.html)
2. [How to optimize GEMM](https://docs.tvm.ai/tutorials/optimize/opt_gemm.html)
3. [TVM Scheduling Primitives](https://tvm.apache.org/docs/how_to/work_with_schedules/schedule_primitives.html)
4. [CUTLASS GEMM Optimizations](https://github.com/NVIDIA/cutlass/blob/master/media/docs/efficient_gemm.md)