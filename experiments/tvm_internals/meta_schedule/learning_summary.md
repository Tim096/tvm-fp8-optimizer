# Meta-Schedule 學習總結

## 執行狀態
- 日期：2025-07-20  
- 狀態：已完成理論學習和演示程式實作

## 核心概念理解

### 1. Schedule Sketch（調度草圖）

**定義**：部分指定的調度模板，包含：
- 確定的結構（如循環順序）
- 待定的參數（如分塊大小）
- 硬體相關的標註

**為什麼重要**：
- 縮小搜索空間
- 編碼領域知識
- 提高搜索效率

### 2. 搜索空間結構

```
Structural（結構性）
├── Split（分塊）
├── Reorder（重排）
└── Fuse（融合）

Annotation（標註）
├── Unroll（展開）
├── Vectorize（向量化）
└── Parallel（並行）

Pragma（編譯指示）
├── Cache Read/Write
├── Compute At
└── Storage Align
```

### 3. Meta-Schedule vs AutoTVM

| 特性 | AutoTVM | Meta-Schedule |
|------|---------|---------------|
| 搜索空間 | Template-based | Sketch-based |
| 搜索策略 | Random/XGBoost | Evolutionary + Learning |
| 擴展性 | 需要手寫 template | 自動生成 sketch |
| 性能 | 較慢 | 快 5-10x |
| 靈活性 | 受限於 template | 更靈活 |

## 關鍵學習點

### 1. Sketch 生成策略

#### CPU 優化重點
```python
# 多級分塊優化 cache
tile_sizes = {
    "L1": 32,    # 適配 L1 cache
    "L2": 128,   # 適配 L2 cache  
    "L3": 512    # 適配 L3 cache
}

# 向量化內層循環
vectorize_width = 8  # AVX2: 256-bit / 32-bit = 8

# 並行外層循環
parallel_granularity = "coarse"  # 避免 false sharing
```

#### GPU 優化重點
```python
# Thread block 配置
block_configs = [
    (16, 16),   # 小 kernel
    (32, 32),   # 中等 kernel
    (64, 64),   # 大 kernel
]

# Shared memory 使用
shared_memory_budget = 48 * 1024  # 48KB

# Tensor Core 配置 (FP8)
warp_tile = (64, 128, 32)  # M×N×K
```

### 2. 硬體感知的 Sketch

#### 記憶體層級優化
1. **Register**：最內層循環，完全展開
2. **L1/Shared**：工作集大小 < cache 大小
3. **L2/L3**：考慮多核共享
4. **DRAM**：優化訪問模式

#### 計算資源利用
1. **SIMD/向量單元**：內層循環向量化
2. **多核/SM**：外層循環並行化
3. **Tensor Core**：特定的 tile 大小

### 3. FP8 特定優化

#### Sketch 修改要點
```python
# 1. 融合量化操作
fuse_quantization = True

# 2. 調整 tile 大小以適配 FP8 Tensor Core
fp8_tile_m = 64   # Hopper 要求
fp8_tile_n = 128
fp8_tile_k = 32

# 3. 混合精度累加
accumulation_dtype = "float32"

# 4. Scale factor 優化放置
scale_placement = "shared_memory"
```

#### 生成的 FP8 Sketch 特點
1. **量化融合**：Quantize 操作與 load 融合
2. **高效累加**：FP8 輸入，FP32 累加
3. **Scale 管理**：最小化 scale 操作開銷
4. **Memory 優化**：利用 FP8 減少的頻寬需求

### 4. 搜索策略洞察

#### 演化搜索的優勢
- 探索大搜索空間
- 保持種群多樣性
- 逐步改進解

#### 成本模型的作用
- 快速篩選候選
- 避免實際測量
- 學習歷史經驗

### 5. 實驗結果分析

從演示程式的輸出可以看到：

1. **CPU 最佳配置**
   - 32×32×32 的小分塊表現最好
   - 原因：better cache locality
   - 多級分塊策略更優

2. **GPU 最佳配置**
   - Tensor Core 優化版本最快（0.268s vs 2.147s）
   - FP8 可以進一步提升性能
   - Shared memory 的 swizzled layout 很重要

3. **FP8 優化效果**
   - 理論加速比：8x（相比 baseline）
   - 實際受限於記憶體頻寬
   - 需要仔細的 kernel fusion

## 應用到 FP8 項目

### 1. 自定義 Sketch 規則

```python
class FP8SketchRule:
    def apply(self, workload):
        if workload.dtype == "float8":
            # 強制使用特定 tile size
            # 添加量化相關的 compute_at
            # 設置混合精度標記
            pass
```

### 2. 擴展成本模型

```python
class FP8CostModel(CostModel):
    def predict(self, sketch):
        base_cost = super().predict(sketch)
        
        # FP8 特定調整
        if sketch.has_fp8:
            # 考慮量化開銷
            # 考慮 Tensor Core 效率
            # 考慮 scale factor 影響
            pass
        
        return adjusted_cost
```

### 3. 集成到編譯流程

```python
def compile_with_fp8(mod, target):
    # 1. 分析工作負載
    workload = analyze_workload(mod)
    
    # 2. 生成 FP8 優化的 sketches
    sketches = generate_fp8_sketches(workload)
    
    # 3. 搜索最佳配置
    best_sketch = meta_schedule_search(sketches)
    
    # 4. 應用調度
    scheduled_mod = apply_schedule(mod, best_sketch)
    
    return scheduled_mod
```

## 下一步計劃

1. **深入源碼**
   - 閱讀 `src/meta_schedule/` 
   - 理解 sketch 生成的具體實現
   - 學習內建規則

2. **實驗驗證**
   - 在實際 TVM 環境中測試
   - 比較不同 sketch 的性能
   - 分析 FP8 的實際加速

3. **優化探索**
   - 設計 FP8 特定的 sketch 規則
   - 實現自定義成本模型
   - 與 baseline 進行對比

## 總結

Meta-Schedule 通過智能的 sketch 生成和高效的搜索策略，大大提升了自動調優的效果。關鍵洞察：

1. **Sketch 是關鍵**：好的 sketch 能大幅縮小搜索空間
2. **硬體感知必要**：不同硬體需要不同的優化策略
3. **FP8 機會巨大**：但需要專門的優化
4. **自動化趨勢**：減少手動調優的需求

這些知識為實現高效的 FP8 編譯器優化奠定了基礎。