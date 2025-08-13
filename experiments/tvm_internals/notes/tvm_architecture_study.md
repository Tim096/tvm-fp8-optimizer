# TVM 架構深入理解筆記

## 學習目標
1. 理解 Relay → TensorIR 轉換流程
2. 掌握 Pass Infrastructure 設計模式  
3. 實作 constant folding pass
4. 追蹤 dense op 的 lowering 過程

## TVM 編譯流程概述

```
Frontend (PyTorch/ONNX/TF)
    ↓
Relay IR (高階圖表示)
    ↓ [Relay Passes]
Optimized Relay IR
    ↓ [Lower]
TensorIR (張量程序表示)
    ↓ [Schedule/AutoTVM/MetaSchedule]
Optimized TensorIR
    ↓ [CodeGen]
Target Code (CUDA/CPU/etc)
```

## 核心概念

### 1. Relay IR
- 函數式編程風格的計算圖表示
- 支援自動微分、類型推導
- 適合做高階優化（fusion、quantization）

### 2. TensorIR (TIR)
- 低階張量程序表示
- 更接近硬體的 loop nest 表示
- 可以精確控制 memory access pattern

### 3. Pass Infrastructure
- 模組化的優化框架
- 支援 function/module level passes
- 可組合、可配置

## 今日實驗計畫

### 實驗 1: Constant Folding Pass
目標：實作一個簡單的 pass，將常數運算在編譯時計算

### 實驗 2: Dense Op Lowering
目標：追蹤 `nn.dense` 如何轉換成 TensorIR

### 實驗 3: Pass 組合
目標：理解多個 passes 如何組合執行