# TVM Meta-Schedule 深度解析

## 概述

Meta-Schedule 是 TVM 的第二代自動調度框架，相比 AutoTVM 有以下改進：
- **更大的搜索空間**：支援更多調度原語
- **更快的搜索速度**：基於學習的搜索策略
- **更好的可擴展性**：易於添加新的調度規則
- **統一的接口**：同時支援 CPU/GPU/NPU

## 核心概念

### 1. Schedule Sketch（調度草圖）

Sketch 是 Meta-Schedule 的核心概念，代表一個部分指定的調度模板：

```
Original Program:
for i in range(N):
    for j in range(M):
        C[i,j] = A[i,j] + B[i,j]

Schedule Sketch:
for i_outer in range(0, N, ???):      # tile size 待定
    for j_outer in range(0, M, ???):  # tile size 待定
        for i_inner in range(???):
            for j_inner in range(???):
                C[...] = A[...] + B[...]
```

### 2. 搜索空間結構

```
                    Schedule Space
                          │
              ┌───────────┼───────────┐
              │           │           │
         Structural   Annotation   Pragma
              │           │           │
        ┌─────┼─────┐     │      ┌────┴────┐
        │     │     │     │      │         │
      Split Reorder Fuse Unroll Vectorize Parallel
```

## Meta-Schedule 工作流程

```
┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│   Workload   │ ──► │ Sketch Gen  │ ──► │   Sketches   │
└──────────────┘     └─────────────┘     └──────┬───────┘
                                                │
                          ┌─────────────────────▼────────┐
                          │      Search Strategy         │
                          │  • Evolutionary Search       │
                          │  • Cost Model Guidance       │
                          │  • Multi-level Sampling      │
                          └──────────────┬───────────────┘
                                         │
┌──────────────┐     ┌─────────────┐     │    ┌────────────┐
│ Measurement  │ ◄── │  Candidate  │  ◄──┘──► │ Cost Model │
└──────┬───────┘     │  Schedules  │          └────────────┘
       │             └─────────────┘
       │
┌──────▼───────┐
│ Best Schedule│
└──────────────┘
```

## Sketch 生成機制詳解

### 1. 規則基礎的 Sketch 生成

```python
class SketchGenerator:
    def __init__(self):
        self.rules = [
            TilingRule(),        # 分塊規則
            FusionRule(),        # 融合規則
            VectorizationRule(), # 向量化規則
            ParallelRule(),      # 並行化規則
        ]
    
    def generate_sketches(self, compute_dag):
        sketches = []
        
        # 應用每個規則生成候選
        for rule in self.rules:
            if rule.is_applicable(compute_dag):
                candidates = rule.apply(compute_dag)
                sketches.extend(candidates)
        
        # 組合不同規則
        combined = self.combine_rules(sketches)
        
        return combined
```

### 2. 分塊（Tiling）策略

```python
class TilingRule:
    def apply(self, loop_nest):
        """生成不同的分塊方案"""
        sketches = []
        
        # 單層分塊
        for tile_size in [4, 8, 16, 32, 64]:
            sketch = self.apply_tiling(loop_nest, tile_size)
            sketches.append(sketch)
        
        # 多層分塊
        for outer in [32, 64]:
            for inner in [4, 8, 16]:
                if outer % inner == 0:
                    sketch = self.apply_multi_level_tiling(
                        loop_nest, outer, inner
                    )
                    sketches.append(sketch)
        
        return sketches
```

### 3. 硬體感知的 Sketch

```python
class HardwareAwareSketch:
    def __init__(self, target):
        self.target = target
        self.constraints = self.analyze_hardware()
    
    def analyze_hardware(self):
        """分析硬體特性"""
        if self.target.kind == "cuda":
            return {
                "max_threads": 1024,
                "max_shared_memory": 49152,
                "warp_size": 32,
                "sm_count": 80,  # for A100
            }
        elif self.target.kind == "llvm":
            return {
                "vector_width": 256,  # AVX2
                "cache_line": 64,
                "l1_cache": 32768,
                "l2_cache": 262144,
            }
    
    def generate_gpu_sketch(self, workload):
        """GPU 特定的 sketch 生成"""
        # Thread block 配置
        block_sizes = [
            (32, 1), (16, 2), (8, 4), (4, 8),
            (64, 1), (32, 2), (16, 4), (8, 8)
        ]
        
        sketches = []
        for bx, by in block_sizes:
            if bx * by <= self.constraints["max_threads"]:
                sketch = self.create_gpu_sketch(workload, bx, by)
                sketches.append(sketch)
        
        return sketches
```

### 4. 算子特定的 Sketch 模板

#### Dense/GEMM Sketch
```python
def generate_dense_sketch(M, N, K, target):
    """為 Dense 操作生成優化 sketch"""
    if target == "cuda":
        # Tensor Core 友好的配置
        return [
            {"tile_m": 128, "tile_n": 128, "tile_k": 32},
            {"tile_m": 256, "tile_n": 128, "tile_k": 32},
            {"tile_m": 128, "tile_n": 256, "tile_k": 32},
        ]
    else:  # CPU
        # Cache 友好的配置
        return [
            {"tile_m": 64, "tile_n": 64, "tile_k": 64},
            {"tile_m": 32, "tile_n": 32, "tile_k": 128},
            {"tile_m": 128, "tile_n": 32, "tile_k": 32},
        ]
```

#### Conv2D Sketch
```python
def generate_conv2d_sketch(N, C, H, W, K, R, S, target):
    """為 Conv2D 生成優化 sketch"""
    sketches = []
    
    # 空間維度分塊
    spatial_tiles = [(7, 7), (14, 14), (28, 28)]
    
    # 通道維度分塊
    channel_tiles = [8, 16, 32]
    
    for st in spatial_tiles:
        for ct in channel_tiles:
            sketch = {
                "spatial_tile": st,
                "channel_tile": ct,
                "unroll_kernel": R * S <= 9,  # 小 kernel 展開
                "vectorize": True,
            }
            sketches.append(sketch)
    
    return sketches
```

### 5. 搜索策略

#### 演化搜索（Evolutionary Search）
```python
class EvolutionarySearch:
    def __init__(self, population_size=64):
        self.population_size = population_size
        self.mutation_rate = 0.1
    
    def search(self, sketches, cost_model, num_trials=1000):
        # 初始化種群
        population = self.init_population(sketches)
        
        for trial in range(num_trials):
            # 評估適應度
            fitness = [cost_model.predict(s) for s in population]
            
            # 選擇
            parents = self.selection(population, fitness)
            
            # 交叉
            offspring = self.crossover(parents)
            
            # 突變
            offspring = self.mutate(offspring)
            
            # 更新種群
            population = self.update_population(
                population + offspring, fitness
            )
        
        return population[0]  # 最佳個體
```

#### 基於學習的搜索
```python
class LearnedCostModel:
    def __init__(self):
        self.features_extractor = FeatureExtractor()
        self.model = XGBoostModel()
    
    def extract_features(self, schedule):
        """提取調度特徵"""
        features = []
        
        # 計算特徵
        features.extend([
            self.compute_reuse_distance(schedule),
            self.compute_parallelism(schedule),
            self.compute_vectorization_factor(schedule),
            self.compute_memory_access_pattern(schedule),
        ])
        
        # 硬體特徵
        features.extend([
            self.target.num_cores,
            self.target.vector_width,
            self.target.cache_size,
        ])
        
        return np.array(features)
    
    def predict(self, schedule):
        """預測性能"""
        features = self.extract_features(schedule)
        return self.model.predict(features)
```

## FP8 優化中的應用

### 1. FP8 特定的 Sketch 規則

```python
class FP8SketchRule:
    def generate_fp8_gemm_sketch(self, M, N, K):
        """為 FP8 GEMM 生成特殊 sketch"""
        sketches = []
        
        # FP8 Tensor Core 配置 (Hopper)
        tc_configs = [
            {"warp_m": 64, "warp_n": 128, "warp_k": 32},
            {"warp_m": 128, "warp_n": 128, "warp_k": 32},
            {"warp_m": 64, "warp_n": 256, "warp_k": 32},
        ]
        
        for config in tc_configs:
            sketch = self.create_fp8_sketch(M, N, K, config)
            
            # 添加 FP8 特定優化
            sketch.annotations["use_fp8_accumulation"] = False  # FP32 累加
            sketch.annotations["scale_mode"] = "per_tensor"
            sketch.annotations["align_for_tma"] = True  # Hopper TMA
            
            sketches.append(sketch)
        
        return sketches
```

### 2. 量化感知的調度

```python
def generate_quantization_aware_sketch(workload, quant_config):
    """生成量化感知的調度"""
    base_sketches = generate_base_sketches(workload)
    
    qa_sketches = []
    for sketch in base_sketches:
        # 插入量化/反量化節點
        qa_sketch = insert_quant_nodes(sketch, quant_config)
        
        # 融合量化操作
        if can_fuse_quant_ops(qa_sketch):
            qa_sketch = fuse_quant_ops(qa_sketch)
        
        # 調整內存佈局
        qa_sketch = optimize_layout_for_quant(qa_sketch)
        
        qa_sketches.append(qa_sketch)
    
    return qa_sketches
```

## 實驗：追蹤 Sketch 生成

```python
def trace_sketch_generation(workload):
    """追蹤 sketch 生成過程"""
    print(f"Workload: {workload}")
    
    # 1. 分析工作負載
    analysis = analyze_workload(workload)
    print(f"Workload type: {analysis['type']}")
    print(f"Dimensions: {analysis['dims']}")
    
    # 2. 生成初始 sketches
    generator = SketchGenerator()
    sketches = generator.generate(workload)
    print(f"Generated {len(sketches)} initial sketches")
    
    # 3. 篩選可行 sketches
    valid_sketches = []
    for sketch in sketches:
        if is_valid_sketch(sketch, workload):
            valid_sketches.append(sketch)
    
    print(f"Valid sketches: {len(valid_sketches)}")
    
    # 4. 評分和排序
    scored_sketches = []
    for sketch in valid_sketches:
        score = evaluate_sketch(sketch)
        scored_sketches.append((score, sketch))
    
    scored_sketches.sort(key=lambda x: x[0], reverse=True)
    
    # 5. 返回最佳 sketches
    return [s[1] for s in scored_sketches[:10]]
```

## 關鍵洞察

### 1. 搜索空間設計
- 太大：搜索效率低
- 太小：錯過最優解
- 需要領域知識指導

### 2. 硬體約束
- GPU：thread block、shared memory 限制
- CPU：cache size、向量寬度
- NPU：特定的 tile 大小

### 3. 啟發式規則
- 內存訪問局部性
- 計算與訪存比
- 並行度與同步開銷

### 4. 學習型優化
- 從歷史數據學習
- 遷移學習加速
- 持續改進模型

## 總結

Meta-Schedule 通過智能的 sketch 生成和搜索策略，大大提高了自動調度的效率和效果。對於 FP8 優化：
1. 需要定制 FP8 特定的 sketch 規則
2. 考慮量化引入的額外約束
3. 利用硬體的 FP8 加速特性
4. 平衡精度和性能的權衡

理解 Meta-Schedule 的原理對於開發高效的 FP8 優化至關重要。