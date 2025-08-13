# Dense Operation Lowering 分析報告

## 執行狀態
- 日期：2025-07-20
- 狀態：已完成程式碼編寫和理論分析，待 TVM 環境配置後執行實際追蹤

## 程式碼分析總結

### 1. Dense Lowering 追蹤架構

我們建立了完整的追蹤系統，包含：

1. **DenseLoweringTracer 類**
   - 追蹤每個 optimization pass
   - 記錄 IR 轉換歷程
   - 提供分析摘要

2. **多種 Dense 模型配置**
   - 簡單 dense：基礎矩陣乘法
   - Dense + activation：融合模式測試
   - MLP：多層串聯
   - Large dense：大規模矩陣（transformer 規模）

3. **調度策略比較**
   - Default schedule
   - Tiling 優化
   - Tiling + Vectorization + Parallelization
   - GPU shared memory 優化

### 2. 關鍵學習點

#### Relay 層級優化順序
```
1. InferType()         # 類型推斷，必須最先
2. SimplifyInference() # 簡化推理操作
3. FoldConstant()      # 常量折疊
4. FuseOps()          # 算子融合（最重要）
5. AlterOpLayout()    # 佈局優化
```

#### Dense 操作的優化機會

1. **算子融合**
   - Dense + BiasAdd + ReLU → 單一 kernel
   - 減少 memory traffic
   - 提升 cache 利用率

2. **Memory Access Pattern**
   ```python
   # Naive implementation
   for i in range(M):
       for j in range(N):
           for k in range(K):
               C[i,j] += A[i,k] * B[k,j]
   
   # Tiled implementation (better cache usage)
   for i_outer in range(0, M, TILE_M):
       for j_outer in range(0, N, TILE_N):
           for k_outer in range(0, K, TILE_K):
               # Process tile
               for i in range(TILE_M):
                   for j in range(TILE_N):
                       for k in range(TILE_K):
                           # Compute within tile
   ```

3. **硬體特定優化**
   - CPU：SIMD 向量化、OpenMP 並行
   - GPU：Shared memory、Tensor Core

### 3. FP8 優化考量

基於 dense lowering 分析，FP8 實現需要：

1. **Compute Precision**
   ```python
   # FP8 輸入，但累加使用 FP16/FP32
   def fp8_dense(A_fp8, B_fp8, scale_A, scale_B):
       # Cast to higher precision for accumulation
       A_fp16 = cast(A_fp8, "float16") * scale_A
       B_fp16 = cast(B_fp8, "float16") * scale_B
       
       # Compute in FP16
       C_fp16 = matmul(A_fp16, B_fp16)
       
       # Optional: quantize output
       return C_fp16
   ```

2. **Scale Factor 處理**
   - Per-tensor scaling：簡單但可能損失精度
   - Per-channel scaling：更好的精度但更複雜
   - Dynamic scaling：適應性更好但有 overhead

3. **Kernel Fusion 策略**
   ```
   Dequantize → Compute → Quantize
   應該融合成單一 kernel 以減少 memory traffic
   ```

### 4. 性能模型估算

根據 roofline model：

```
Arithmetic Intensity (AI) = FLOPs / Bytes

Dense(M×K × K×N):
- FLOPs = 2×M×N×K
- Bytes (FP32) = 4×(M×K + K×N + M×N)
- Bytes (FP8) = 1×(M×K + K×N) + 2×M×N

Example (M=N=K=4096):
- FP32 AI = 2×4096³ / (4×3×4096²) ≈ 682
- FP8 AI = 2×4096³ / (1×2×4096² + 2×4096²) ≈ 2048

→ FP8 可達到 3× 更高的 arithmetic intensity
```

### 5. 實驗計劃

當 TVM 環境配置完成後，執行以下實驗：

1. **Baseline 性能測量**
   - 不同 shape 的 dense 性能
   - CPU vs GPU 比較
   - 記憶體頻寬利用率

2. **優化效果驗證**
   - 各種 schedule 的性能差異
   - Fusion 帶來的提升
   - Vectorization 的影響

3. **FP8 實現驗證**
   - FP8 vs FP16 性能比較
   - 精度損失分析
   - Scale factor 策略比較

## 下一步行動

1. ✅ 完成 dense lowering 程式碼架構
2. ✅ 理解優化原理和機會
3. ⏳ 配置 TVM 環境後執行實際追蹤
4. ⏳ 基於分析結果實現 FP8 dense pass

## 總結

通過深入分析 dense operation 的 lowering 過程，我們理解了：
- TVM 的多層次優化架構
- 不同硬體的優化策略
- FP8 實現的關鍵考量
- 性能優化的理論基礎

這些知識為實現高效的 FP8 量化奠定了基礎。