# TVM Compilation Pipeline 流程圖

## 主要編譯流程

```
┌─────────────────────────────────────────────────────────────────┐
│                         Frontend Import                         │
│  ┌─────────┐ ┌──────────┐ ┌──────┐ ┌───────┐ ┌────────┐         │
│  │ PyTorch │ │TensorFlow│ │ ONNX │ │ MXNet │ │ Others │         │
│  └────┬────┘ └────┬─────┘ └──┬───┘ └───┬───┘ └───┬────┘         │
│       └───────────┴──────────┴──────────┴─────────┘             │
└─────────────────────────────────┬───────────────────────────────┘
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Relay IR (High-Level Graph IR)               │
│                 Computational Graph with Types & Shapes         │
└─────────────────────────────────┬───────────────────────────────┘
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Relay Optimization Passes                    │
│  ┌──────────┐ ┌──────────────────┐ ┌──────────────┐             │
│  │InferType │ │SimplifyInference │ │ FoldConstant │             │
│  └──────────┘ └──────────────────┘ └──────────────┘             │
│  ┌─────────┐ ┌───────────────┐ ┌────────────────────┐           │
│  │ FuseOps │ │ AlterOpLayout │ │EliminateCommonSubex│           │
│  └─────────┘ └───────────────┘ └────────────────────┘           │
│                                                                 │
│  ╔══════════════════╗ ← FP8 Quantization Pass 插入點            │
│  ║ FP8 Quantization ║                                           │
│  ║      Pass        ║                                           │
│  ╚══════════════════╝                                           │
└─────────────────────────────────┬───────────────────────────────┘
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Lowering to TensorIR                        │
│                  Relay → TE → TensorIR                          │
│                    (Hardware-aware IR)                          │
└─────────────────────────────────┬───────────────────────────────┘
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│              TensorIR Schedule & Optimization                   │
│  ┌──────────┐ ┌──────────────┐ ┌────────────────┐               │
│  │ AutoTVM  │ │Meta-Schedule │ │Manual Schedule │               │
│  └──────────┘ └──────┬───────┘ └────────────────┘               │
│                      │                                          │
│               ╔══════╧═══════╗                                  │
│               ║ FP8 Schedule ║                                  │
│               ╚══════════════╝                                  │
└─────────────────────────────────┬───────────────────────────────┘
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Code Generation                          │
│  ┌──────┐ ┌──────┐ ┌───────┐ ┌────────┐ ┌───────┐               │
│  │ LLVM │ │ CUDA │ │ Metal │ │ Vulkan │ │ WebGL │               │
│  │(CPU) │ │(GPU) │ │(Apple)│ │        │ │       │               │
│  └──────┘ └──────┘ └───────┘ └────────┘ └───────┘               │
└─────────────────────────────────┬───────────────────────────────┘
                                  ▼
┌─────────────────────────────────────────────────────────────────┐
│                         TVM Runtime                             │
│                  Graph Runtime / VM Runtime                     │
└─────────────────────────────────────────────────────────────────┘
```

## 關鍵組件說明

### 1. Frontend Import
- **功能**：將不同框架的模型轉換為統一的 Relay IR
- **支援框架**：PyTorch, TensorFlow, ONNX, MXNet 等
- **使用 PackedFunc**：跨語言接口調用

### 2. Relay IR
- **特點**：高層次的計算圖表示
- **包含信息**：
  - 算子類型
  - 張量形狀
  - 數據類型
  - 計算依賴關係

### 3. Relay Optimization Passes
- **InferType**：推斷每個節點的類型和形狀
- **SimplifyInference**：簡化推理操作（如 BatchNorm）
- **FoldConstant**：常量折疊優化
- **FuseOps**：算子融合（最重要的優化之一）
- **AlterOpLayout**：調整數據佈局以適應硬體
- **EliminateCommonSubexpr**：消除公共子表達式

#### 🔴 FP8 Quantization Pass
- **插入位置**：在標準優化 passes 之後
- **主要功能**：
  - 收集統計信息
  - 計算量化參數
  - 插入 quantize/dequantize 節點
  - 優化量化圖

### 4. Lowering to TensorIR
- **過程**：Relay → Tensor Expression (TE) → TensorIR
- **目的**：從高層次 IR 轉換為硬體相關的低層次 IR
- **特點**：保留了調度優化的空間

### 5. TensorIR Schedule & Optimization
- **AutoTVM**：基於機器學習的自動調優
- **Meta-Schedule**：新一代自動調度框架
- **Manual Schedule**：手動編寫調度
- **FP8 Schedule**：針對 FP8 優化的特殊調度

### 6. Code Generation
- **目標平台**：
  - LLVM (CPU): x86, ARM, RISC-V
  - CUDA (NVIDIA GPU)
  - Metal (Apple GPU)
  - Vulkan (跨平台 GPU)
  - WebGL (瀏覽器)

### 7. TVM Runtime
- **Graph Runtime**：輕量級執行引擎
- **VM Runtime**：支援動態圖和控制流
- **功能**：載入和執行編譯後的模型

## FP8 優化流程

```
┌──────────────────┐
│ Input Model      │
│   (FP32)         │
└────────┬─────────┘
         ▼
┌──────────────────┐
│ Profile &        │
│ Collect Stats    │
└────────┬─────────┘
         ▼
╔══════════════════╗
║ Insert FP8       ║ ← 關鍵步驟
║ Quant Nodes      ║
║ • E4M3 weights   ║
║ • E5M2 acts      ║
║ • Per-tensor     ║
║ • Mixed prec     ║
╚════════┬═════════╝
         ▼
┌──────────────────┐
│ Optimize Quant   │
│ Graph            │
│ • Fusion         │
│ • Scale prop     │
└────────┬─────────┘
         ▼
┌──────────────────┐
│ Generate FP8     │
│ Kernels          │
│ • Tensor Core    │
│ • Memory opt     │
└────────┬─────────┘
         ▼
┌──────────────────┐
│ Optimized FP8    │
│ Model            │
└──────────────────┘
```

## PackedFunc 層的作用

PackedFunc 貫穿整個編譯流程，提供：
1. **跨語言調用**：Python ↔ C++
2. **統一接口**：所有 passes 使用相同的調用約定
3. **擴展性**：易於添加新的 passes 和功能

## 重要優化點

### 1. 算子融合 (FuseOps)
```
融合前：Conv2D → BiasAdd → ReLU (3次內存訪問)
融合後：FusedConv2DBiasReLU (1次內存訪問)
```

### 2. FP8 量化融合
```
普通流程：FP32 → Quantize → FP8 → Compute → Dequantize → FP32
優化流程：FP32 → FusedFP8Compute → FP32
```

### 3. Meta-Schedule 反饋
- Schedule 搜索結果反饋到 lowering
- 迭代優化找到最佳配置

## 硬體特定優化

### NVIDIA GPU (H100/A100)
- 使用 Tensor Core FP8 指令
- Warp-level 優化
- Shared memory 管理

### CPU (x86/ARM)
- SIMD 向量化
- Cache 優化
- 多核並行

## 總結

TVM 的編譯流程是一個多層次的優化過程：
1. **前端統一**：支援多種框架
2. **高層優化**：在 Relay 層進行圖優化
3. **FP8 量化**：在適當位置插入量化
4. **硬體適配**：通過 TensorIR 和 Schedule 優化
5. **高效執行**：生成優化的目標代碼

FP8 優化的關鍵在於：
- 正確的插入點（Relay 優化之後）
- 智能的量化策略（E4M3/E5M2 選擇）
- 與其他優化的協同（融合、調度）
- 硬體特性的充分利用（Tensor Core）