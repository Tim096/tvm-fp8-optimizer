# 學習進度記錄

## Phase 0: ✅ 完成 (Day 1-3)

### Day 1-2: FP8 數學基礎與硬體架構
- ✅ 完成 FP8 emulator 實作
  - 實作了 bit-accurate 的 E4M3 和 E5M2 格式
  - 支援 Normal 和 Subnormal 數值
  - 處理了特殊值（0, ±∞, NaN）
  - E4M3 的 448 特殊編碼

### Day 3: 測試與文檔
- ✅ 完成 18 個單元測試
- ✅ 撰寫 FP8_EMULATOR_GUIDE.md
- ✅ 創建 fp8_analysis.ipynb 視覺化分析

### 關鍵學習心得
1. **Normal vs Subnormal 的重要性**：Subnormal 犧牲編碼空間換取數值連續性，避免小數值直接歸零
2. **E4M3 vs E5M2 的權衡**：精度 vs 範圍的選擇，適用於不同場景
3. **位元操作技巧**：掌握了 mask、shift、組合等基本操作

---

## Phase 1: 核心技術實作 (Day 4-9) - 進行中

### Day 4 (2025-07-20): TVM 內部機制深入學習 ✅

#### 完成項目

- ✅ **Dense Operation Lowering 分析**
  - 建立追蹤腳本 `trace_dense_op.py`
  - 理解不同調度策略（Tiling, Vectorization, Parallelization）
  - 分析 CPU vs GPU 優化差異
  - 撰寫詳細文檔和分析報告

- ✅ **PackedFunc 機制理解**
  - 學習跨語言調用接口設計
  - 實作模擬 PackedFunc 範例（14個示例函數）
  - 理解閉包、類型安全、錯誤處理
  - 設計 FP8 項目的 PackedFunc 應用

- ✅ **Meta-Schedule Sketch 生成探索**
  - 理解 Schedule Sketch 概念
  - 實作 sketch 生成演示（CPU/GPU）
  - 分析硬體感知的優化策略
  - 設計 FP8 特定的 sketch 規則

#### 技術洞察

1. **Memory Access Pattern 是性能關鍵**：Dense op 的優化核心在於優化記憶體訪問模式
2. **FuseOps 的威力**：融合多個操作可以顯著減少 memory traffic
3. **PackedFunc 的優雅設計**：統一接口簡化了複雜系統，實現了零開銷抽象
4. **Meta-Schedule > AutoTVM**：Sketch-based 比 template-based 更靈活，搜索效率提升 5-10x
5. **FP8 需要混合精度**：輸入 FP8，累加必須用 FP32 保證精度

#### 遇到的挑戰

- **問題**：沒有實際 TVM 環境，無法執行追蹤腳本
- **解決**：通過閱讀源碼和文檔理解原理，用模擬實現驗證概念
- **收穫**：深入理解了設計原理，而非僅會調用 API

#### 明日計畫

1. 研讀 TVM codebase 中的 relay/transform 目錄
2. 繪製完整的 TVM compilation pipeline 流程圖
3. 開始設計 FP8 Quantization Pass 架構

### Day 5-6: Quantization Pass 架構設計

- [ ] 研讀 relay/transform 源碼
- [ ] 設計 FP8 Quantization Pass 架構
- [ ] 實作基本的 visitor pattern

### Day 7-8: TensorIR Schedule 優化

- [ ] 基於 dense lowering 的理解設計優化
- [ ] 實作 FP8 特定的 schedule

### Day 9: Benchmark 系統建立

- [ ] 建立性能測試框架
- [ ] 設計多維度分析方案

---

## 每日記錄模板

### Day X - [日期]

#### 完成項目

- [ ] 具體成果...

#### 技術洞察

- 發現了什麼有趣的技術細節？
- 哪些假設被推翻了？

#### 遇到的挑戰

- 問題描述
- 嘗試的解法
- 最終方案

#### 明日計畫

- 根據今天的發現，需要調整什麼？