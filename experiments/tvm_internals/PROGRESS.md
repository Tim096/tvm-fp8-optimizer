# TVM 內部機制學習進度

## 2025-07-20 學習記錄

### ✅ 今日完成項目

1. **完成 dense op lowering 追蹤分析**
   - 建立了完整的追蹤腳本 (`dense_lowering/trace_dense_op.py`)
   - 分析了不同調度策略對性能的影響
   - 理解了 CPU vs GPU 優化的差異
   - 記錄了 FP8 優化的關鍵考量點

2. **深入理解 packed func 機制**
   - 學習了 TVM 的統一函數接口設計
   - 實作了模擬 PackedFunc 的範例程式
   - 理解了跨語言調用、類型安全、閉包支援等特性
   - 設計了 FP8 項目中的 PackedFunc 應用方案

3. **探索 Meta-Schedule 的 sketch 生成機制**
   - 理解了 Schedule Sketch 的概念和作用
   - 實作了 sketch 生成演示程式
   - 分析了 CPU/GPU 不同的優化策略
   - 設計了 FP8 特定的 sketch 優化方案

### 🔑 關鍵學習收穫

1. **Dense Lowering 洞察**
   - Relay → TensorIR 的多層次優化架構
   - FuseOps 是最重要的優化之一
   - Memory access pattern 決定性能上限
   - FP8 需要特殊的累加精度處理

2. **PackedFunc 設計精髓**
   - 統一接口簡化了複雜系統
   - 零開銷抽象實現高性能
   - 模組化設計便於擴展
   - 是整個 TVM 的基礎設施

3. **Meta-Schedule 優勢**
   - Sketch-based 比 template-based 更靈活
   - 硬體感知的搜索空間生成
   - 演化搜索 + 學習型優化
   - FP8 可以通過自定義規則受益

### 📋 明日計劃（2025-07-21）

1. **研讀 TVM codebase - relay/transform 目錄**
   - 深入閱讀內建 Pass 的實現
   - 理解 quantization 相關的 passes
   - 分析 FoldConstant、FuseOps 等核心 passes

2. **繪製 TVM compilation pipeline 流程圖**
   - 整合所有學習到的知識
   - 製作視覺化的編譯流程圖
   - 標註 FP8 優化的插入點

3. **開始設計 FP8 Quantization Pass**
   - 基於學到的知識設計 Pass 架構
   - 定義 FP8 量化的 IR 節點
   - 規劃實現步驟

## 2025-07-17 學習記錄

### ✅ 已完成項目

1. **研究 TVM Relay → TensorIR 轉換流程**
   - 建立了詳細的轉換流程文檔 (`relay_to_tir/README.md`)
   - 實作了追蹤轉換過程的腳本 (`relay_to_tir/trace_lowering.py`)
   - 理解了從高階 IR 到低階 IR 的階段性降低過程

2. **理解 Pass Infrastructure 設計模式**
   - 深入研究了 TVM Pass 框架的設計原則
   - 學習了 ModulePass、FunctionPass、Sequential 等不同類型
   - 掌握了 Visitor Pattern 和 Mutator Pattern 的使用
   - 建立了完整的文檔 (`pass_infrastructure/README.md`)

3. **實作簡單的 constant folding pass**
   - 實作了自定義 Pass 範例 (`pass_infrastructure/custom_passes.py`)
   - 實作了進階的常量折疊 Pass (`pass_infrastructure/constant_folding_impl.py`)
   - 學習了如何處理邊界情況和優化機會
   - 理解了 Pass 的測試和驗證方法

4. **建立實驗目錄結構**
   - 創建了組織良好的目錄結構
   - 每個主題都有獨立的文檔和程式碼

### 🔄 進行中項目

- **追蹤 dense op 的 lowering 過程**
  - 已開始編寫追蹤腳本 (`dense_lowering/trace_dense_op.py`)
  - 尚未完成執行和分析

### 📋 待完成項目（明天繼續）

1. **完成 dense op lowering 追蹤**
   - 執行追蹤腳本
   - 分析不同調度策略的影響
   - 理解硬體特定優化

2. **理解 packed func 機制**
   - TVM 的 FFI (Foreign Function Interface) 系統
   - 跨語言調用機制
   - 運行時系統設計

3. **探索 Meta-Schedule 的 sketch 生成機制**
   - 自動調度的核心概念
   - 搜索空間定義
   - 成本模型設計

4. **研讀 TVM codebase**
   - 深入閱讀 `python/tvm/relay/transform/`
   - 理解內建 Pass 的實現

5. **繪製 TVM compilation pipeline 流程圖**
   - 整理以上所有學到的知識
   - 製作視覺化流程圖

## 關鍵學習收穫

1. **分層抽象的重要性**
   - TVM 通過多層 IR 實現了靈活性和效率的平衡
   - 每層都有特定的優化機會

2. **Pass Infrastructure 的優雅設計**
   - 模組化、可組合的設計讓擴展變得容易
   - 統一的接口簡化了開發

3. **實踐的價值**
   - 通過實作 constant folding 深入理解了 Pass 開發
   - 動手實驗幫助理解抽象概念

## 明日計劃

1. 完成 dense op lowering 的完整分析
2. 深入研究 packed func 機制
3. 開始探索 Meta-Schedule
4. 整理學習筆記，
5. 更新 '/mnt/e/Side Project/tvm-fp8-optimizer/learning_progress/daily_log.md'

---
## 小結
今天完成了：
   - Relay → TensorIR 轉換流程研究
   - Pass Infrastructure 設計模式理解
   - Constant folding pass 實作

明天繼續：
   - Dense op lowering 追蹤
   - Packed func 機制
   - Meta-Schedule 探索

