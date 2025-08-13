# 學習計畫：TVM FP8 優化專案

## 🎯 專案目標重新定位

**核心價值主張**：展示「編譯器優化 + 硬體感知」的系統級思維
**時程**：14-21 天（分階段交付）
**預算**：< 2000 TWD（可選：AWS/Colab Pro 驗證）
**差異化**：不只是寫 Pass，而是展示完整的量化系統設計

## 🔧 硬體無關的開發策略

```python
# 分層實作策略
development_layers = {
    "fp8_emulator": "任何機器都能跑，先做對",
    "tvm_pass": "x86 + CUDA 11.x 就能開發",
    "kernel_analysis": "用 Nsight Compute 分析生成的 kernel",
    "h100_validation": "最後階段，可選項目"
}
```

**重點**：不要把成功綁定在特定硬體上，先在 CPU 上驗證正確性

## 📊 階段式交付計畫

### Phase 0: 前置研究 (2-3天)
**目標**：建立紮實的理論基礎，避免後續返工

#### Day 1: FP8 數學基礎與硬體架構
- [ ] **理論學習** (4hr)
  - IEEE 754 vs OCP FP8 規格差異
  - E4M3/E5M2 的數值特性分析
  - Hopper SM90 wgmma 指令集架構
  - 閱讀資源：[arXiv:2209.05433](https://arxiv.org/abs/2209.05433)

- [ ] **實作 FP8 模擬器** (4hr)
  ```python
  # 目標：bit-accurate FP8 emulation
  class FP8E4M3:
      def __init__(self, value):
          self.sign, self.exp, self.mantissa = self._encode(value)
      
      def _encode(self, value):
          # 實作 IEEE-like encoding
          # 處理 special values (NaN, Inf, subnormal)
  ```
  
**產出**：
- `src/fp8_emulator/fp8_formats.py` - 完整 FP8 實作
- `docs/fp8_analysis.ipynb` - 數值範圍視覺化

#### Day 2-3: TVM 架構深入理解
- [ ] **TVM 內部機制** (6hr)
  - Relay → TensorIR 轉換流程
  - Pass Infrastructure 設計模式
  - Meta-Schedule 的 sketch 生成
  - 研讀 TVM codebase: `python/tvm/relay/transform/`

- [ ] **動手實驗** (2hr)
  - 寫一個簡單的 constant folding pass
  - 追蹤 dense op 的 lowering 過程
  - 理解 packed func 機制

**產出**：
- `experiments/tvm_internals/` - 實驗筆記
- 流程圖：TVM compilation pipeline

### Phase 1: 核心技術實作 (7-8天)

#### Day 4-5: Quantization Pass 架構設計
**重點**：不只是寫 code，要展示系統設計能力

- [ ] **設計文檔** (2hr)
  ```markdown
  ## FP8 Quantization Pass Design
  
  ### 設計原則
  1. Composability: 可與其他 passes 組合
  2. Extensibility: 易於支援新的 op types
  3. Debuggability: 提供視覺化中間結果
  
  ### 架構決策
  - Why visitor pattern for IR traversal
  - Scale factor 的生命週期管理
  - Error propagation 策略
  ```

- [ ] **核心實作** (6hr)
  ```python
  @relay.transform.function_pass(opt_level=3)
  class FP8QuantizationPass:
      def __init__(self, config: QuantConfig):
          self.config = config
          self.profiler = QuantProfiler()
          
      def transform_function(self, func, mod, ctx):
          # 1. Profile activation ranges
          # 2. Compute optimal scales
          # 3. Insert quant/dequant nodes
          # 4. Verify numerical stability
  ```

**關鍵差異化**：
- 實作 outlier-aware quantization
- 支援 per-channel 和 per-tensor scaling
- 加入 calibration framework

#### Day 6-7: TensorIR Schedule 優化
**目標**：展示對硬體的理解（但不依賴特定硬體）

- [ ] **通用 GPU 優化原則** (3hr)
  - Thread block tiling 原理
  - Shared memory 使用
  - Bank conflict 避免
  - 適用於任何 CUDA GPU

- [ ] **實作通用優化 Schedule** (5hr)
  ```python
  def schedule_fp8_gemm_generic(sch, block):
      # 1. 基本的 thread block tiling
      # 2. Shared memory 優化
      # 3. 簡單的 vectorization
      # 在任何 CUDA GPU 上都能運行
      
      # 通用的 bank conflict 處理
      sch.storage_align(block, buffer_index=0, 
                       axis=1, factor=8, offset=1)
  ```
  
  註：Hopper 特定優化（TMA, wgmma）作為進階內容，而非必要

**產出**：
- `src/kernels/hopper_optimized.py`
- Performance model spreadsheet

#### Day 8-9: Benchmark 系統建立
**重點**：專業的性能分析，不只是跑個數字

- [ ] **簡單的 Benchmark 工具** (4hr)
  ```python
  def benchmark_simple(model, input_data, num_runs=100):
      """簡單但有效的性能測量"""
      # Warmup
      for _ in range(10):
          model(input_data)
      
      # Measure
      start = time.time()
      for _ in range(num_runs):
          model(input_data)
      
      avg_time = (time.time() - start) / num_runs
      return avg_time
  ```

- [ ] **多維度分析** (4hr)
  - Roofline model 分析
  - Memory bandwidth utilization
  - Arithmetic intensity 計算
  - Power efficiency modeling

- [ ] **實驗設計** (2hr)
  - A/B testing different scale computation methods
    - Static vs dynamic scaling
    - Per-tensor vs per-channel scaling
    - Different momentum values (0.9, 0.95, 0.99)
  - Sensitivity analysis for different model types
    - Vision models (ResNet, ViT)
    - Language models (BERT, GPT)
    - Diffusion models (Stable Diffusion)

**產出**：
- `benchmarks/` - 完整 benchmark suite
- `results/performance_analysis.ipynb`
- `experiments/ablation_studies.md`

### Phase 2: 系統整合與優化 (4-5天)

#### Day 10-11: End-to-End Pipeline
- [ ] **整合真實模型** (4hr)
  - ResNet50 (computer vision)
  - BERT-Base (NLP)
  - 選一個 diffusion model

- [ ] **Mixed Precision 策略** (4hr)
  ```python
  class MixedPrecisionOptimizer:
      def analyze_sensitivity(self, model):
          # 1. 分析每層的 gradient magnitude
          # 2. 識別 quantization-sensitive layers
          # 3. 自動決定 E4M3 vs E5M2
  ```

- [ ] **與現有方案對比** (2hr)
  - 對比 NVIDIA TransformerEngine 的實作
    - 分析其 FP8 recipe 設計
    - 比較 scaling factor 計算方法
    - 理解其 loss scaling 策略
  - 分析 DeepSpeed/FairScale 的 FP8 approach
    - 研究其分散式訓練下的 FP8 處理
    - 比較 gradient accumulation 方法
  - 撰寫對比報告：`docs/comparison_with_existing_solutions.md`

#### Day 12: 錯誤處理與驗證
**簡單有效的驗證方法**

- [ ] **簡單驗證函數** (2hr)
  ```python
  def validate_quantization(original, quantized, threshold=0.1):
      """簡單有效的量化驗證"""
      error = torch.abs(original - quantized).mean()
      return error < threshold, error.item()
  
  def check_overflow_underflow(tensor, fp8_format):
      """檢查數值範圍"""
      max_val = FP8_FORMATS[fp8_format]['max_value']
      overflow = (tensor.abs() > max_val).sum().item()
      return overflow == 0, overflow
  ```

- [ ] **基本錯誤處理** (2hr)
  - 簡單的 assert 和 logging
  - 清晰的錯誤訊息
  - 不需要複雜的視覺化

### Phase 3: 展示與部署 (3-4天)

#### Day 13-14: 文檔與視覺化
- [ ] **技術文章** (4hr)
  - 標題：「From Theory to Practice: Implementing FP8 in TVM」
  - 包含互動式圖表 (Plotly)
  - 對比 NVIDIA's approach

- [ ] **視覺化 Demo** (4hr)
  - Web UI 展示 quantization 效果
  - Real-time performance metrics
  - Before/after 對比

- [ ] **技術寫作與分享** (3hr)
  - 準備投稿到 TVM discuss forum
    - 標題：「FP8 Quantization Pass Design Decisions」
    - 重點：設計取捨和實驗結果
    - 徵求社群 feedback
  - 撰寫技術 blog post
    - 解釋 outlier-aware scaling 的設計決策
    - 分享 A/B testing 結果
    - 討論與現有方案的差異
  - LinkedIn 技術文章
    - 強調學習過程中的關鍵洞察
    - 分享最有趣的技術挑戰

#### Day 15: 生產環境考量
- [ ] **Production Checklist**
  - Docker 容器化
  - CI/CD with GitHub Actions
  - 性能回歸測試
  - API 設計文檔

## 🎓 深度學習資源

### 必讀論文（按優先級）
1. **FP8 Formats for Deep Learning** (2022) - 理解數值格式
2. **FP8 Quantization: The Power of the Exponent** (2023) - 實作細節
3. **Mixed Precision Training** (2018) - 理論基礎

### 程式碼研讀
1. **CUTLASS** - `examples/45_fp8_gemm/`
2. **TVM** - `src/relay/transforms/quantize/`
3. **TransformerEngine** - FP8 recipe 實作

### 實作參考
```python
# 關鍵實作順序
1. fp8_types.py      # 基礎數值類型
2. calibration.py    # 統計收集
3. quantize_pass.py  # Pass 實作
4. schedule_fp8.py   # 硬體優化
5. benchmark.py      # 性能測試
```

## 🚀 進階挑戰（Optional）

### 如果時間充裕
1. **支援 AMD MI300 FP8**
   - 研究 MFMA 指令
   - 調整 memory layout

2. **自動混合精度搜索**
   - 用 RL 找最佳 precision assignment
   - 整合 hardware cost model

3. **Kernel Fusion 機會**
   - Quantize + GEMM + Dequantize fusion
   - Epilogue fusion patterns

## 📈 成功指標（更新版）

### 技術深度
- [ ] 能解釋 FP8 overflow 的處理策略
- [ ] Schedule 達到 >80% 的理論峰值性能
- [ ] 支援至少 3 種不同的 calibration 方法

### 工程品質
- [ ] 測試覆蓋率 >90%
- [ ] 文檔包含架構決策記錄 (ADR)
- [ ] Benchmark 可重現

### 影響力
- [ ] GitHub 討論品質 > 星星數量
- [ ] 技術文章被分享到專業社群
- [ ] 收到來自 TVM/NVIDIA 工程師的 feedback
- [ ] TVM discuss forum 發文獲得有價值的技術討論
- [ ] Blog post 被引用或分享

## 🔄 每日 Review 模板

```markdown
## Day X - [日期]

### 完成項目
- [x] 具體成果...

### 技術洞察
- 發現了什麼有趣的技術細節？
- 哪些假設被推翻了？

### 遇到的挑戰
- 問題描述
- 嘗試的解法
- 最終方案

### 明日計畫調整
- 根據今天的發現，需要調整什麼？

### 可分享的 Nugget
- 一個可以發 Twitter/LinkedIn 的技術洞察
```

## 💡 關鍵提醒

1. **深度 > 廣度**：寧可把 GEMM 優化到極致，也不要做一堆平庸的 ops
2. **展示思考過程**：commit message 和 PR 描述要展現設計思維
3. **建立信譽**：在 TVM discuss 提出有見地的問題
4. **保持現實**：標註哪些是 "production-ready"，哪些是 "proof-of-concept"

---

**Remember**: 這個專案的真正價值在於：
1. **深入理解 FP8 量化的數值細節** - 不只是會調用 API
2. **掌握 TVM 的 pass 開發流程** - 理解編譯器的設計模式
3. **建立編譯器優化的思維模式** - 能夠分析和解決類似問題

專注於學習過程，而非完美的產品。每個決定都要能說出 "why"，而不只是 "how"。