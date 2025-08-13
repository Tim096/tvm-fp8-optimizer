# TVM Relay Transform Passes 深度分析

## 概述

TVM 的 `python/tvm/relay/transform/` 目錄包含了所有 Relay IR 的優化 passes。這些 passes 負責對計算圖進行各種優化，從簡單的常量折疊到複雜的算子融合。

## 核心 Transform Passes 分類

### 1. 結構優化 Passes

#### InferType
```python
@function_pass(opt_level=0)
class InferType:
    """類型推斷 - 所有優化的基礎"""
    def transform_function(self, func, mod, ctx):
        # 推斷每個節點的類型和 shape
        # 必須在其他優化之前執行
        pass
```

#### SimplifyInference
```python
@function_pass(opt_level=0)
class SimplifyInference:
    """簡化推理操作"""
    # 例如：BatchNorm 在推理時可以簡化為線性操作
    # y = (x - mean) / sqrt(var + eps) * gamma + beta
    # 可以預計算為：y = x * scale + bias
```

### 2. 算子融合 Passes

#### FuseOps
```python
@function_pass(opt_level=1)
class FuseOps:
    """算子融合 - 最重要的優化之一"""
    
    # 融合模式：
    # - kElemWise: 逐元素操作（add, multiply, relu）
    # - kBroadcast: 廣播操作
    # - kInjective: 單射操作（reshape, transpose）
    # - kCommReduce: 規約操作（sum, max）
    # - kOutEWiseFusable: 可與輸出融合的操作（conv2d, dense）
    
    def can_fuse(self, producer, consumer):
        """判斷兩個操作是否可以融合"""
        # 規則：
        # 1. ElemWise 可以融合到任何操作
        # 2. Broadcast 可以融合到 CommReduce
        # 3. Injective 可以融合到 Injective
        # 4. 不能跨越 CommReduce 融合
```

範例：
```python
# 融合前
%1 = nn.conv2d(%input, %weight)
%2 = nn.bias_add(%1, %bias)
%3 = nn.relu(%2)

# 融合後
%1 = fn(%input, %weight, %bias) {
    %1 = nn.conv2d(%input, %weight)
    %2 = nn.bias_add(%1, %bias)
    nn.relu(%2)
}
```

### 3. 內存優化 Passes

#### AlterOpLayout
```python
@function_pass(opt_level=3)
class AlterOpLayout:
    """改變算子的數據佈局以優化性能"""
    
    # 常見轉換：
    # - NCHW → NHWC (CPU 友好)
    # - NHWC → NCHW (GPU 友好)
    # - 考慮硬體特性選擇最佳 layout
```

#### EliminateCommonSubexpr
```python
@function_pass(opt_level=3)
class EliminateCommonSubexpr:
    """消除公共子表達式"""
    
    # 例如：
    # %1 = add(%x, %y)
    # %2 = multiply(%1, 2)
    # %3 = add(%x, %y)  # 重複計算
    # %4 = multiply(%3, 3)
    
    # 優化後：
    # %1 = add(%x, %y)
    # %2 = multiply(%1, 2)
    # %3 = multiply(%1, 3)  # 重用 %1
```

### 4. 量化相關 Passes

#### QuantizeAnnotate
```python
@function_pass(opt_level=1)
class QuantizeAnnotate:
    """標註需要量化的節點"""
    
    def annotate_expr(self, expr):
        if self.should_quantize(expr):
            # 添加量化標註
            return QAnnotateExpr(expr, QConfig())
        return expr
```

#### QuantizeRealize
```python
@function_pass(opt_level=1)
class QuantizeRealize:
    """實現量化操作"""
    
    def visit_qannotate(self, expr):
        # 插入 quantize/dequantize 節點
        data = expr.data
        qconfig = expr.qconfig
        
        # 計算 scale 和 zero_point
        scale, zp = compute_scale_zp(data, qconfig)
        
        # 插入量化節點
        quantized = relay.qnn.quantize(data, scale, zp)
        return quantized
```

#### QuantizePartition
```python
@function_pass(opt_level=1)
class QuantizePartition:
    """將量化圖分區為量化和非量化部分"""
    
    # 策略：
    # 1. 識別量化友好的子圖
    # 2. 保持精度敏感操作在 FP32
    # 3. 最小化 quantize/dequantize 操作
```

### 5. 優化 Passes 執行順序

```python
def optimize_relay(mod, params=None):
    """標準優化流程"""
    
    # Phase 1: 準備
    passes = [
        relay.transform.RemoveUnusedFunctions(),
        relay.transform.InferType(),
    ]
    
    # Phase 2: 高層優化
    passes += [
        relay.transform.SimplifyInference(),
        relay.transform.FoldConstant(),
        relay.transform.FoldScaleAxis(),
        relay.transform.CanonicalizeOps(),
    ]
    
    # Phase 3: 算子融合
    passes += [
        relay.transform.FuseOps(fuse_opt_level=2),
    ]
    
    # Phase 4: 內存優化
    passes += [
        relay.transform.AlterOpLayout(),
        relay.transform.EliminateCommonSubexpr(),
    ]
    
    # Phase 5: 目標相關優化
    if target == "cuda":
        passes += [
            relay.transform.CombineParallelConv2d(),
            relay.transform.CombineParallelDense(),
        ]
    
    # 執行所有 passes
    optimize = relay.transform.Sequential(passes)
    return optimize(mod)
```

## FP8 Quantization Pass 設計

基於對現有 passes 的理解，設計 FP8 量化 pass：

### FP8QuantizationPass 架構

```python
@relay.transform.function_pass(opt_level=2)
class FP8QuantizationPass:
    """FP8 量化 Pass"""
    
    def __init__(self, config):
        self.config = config
        self.calibration_data = {}
    
    def transform_function(self, func, mod, ctx):
        """主要轉換邏輯"""
        
        # Step 1: 收集統計信息
        collector = FP8StatsCollector()
        collector.visit(func)
        
        # Step 2: 計算量化參數
        quant_params = self.compute_quant_params(
            collector.stats, 
            self.config
        )
        
        # Step 3: 插入量化節點
        quantizer = FP8Quantizer(quant_params)
        quantized_func = quantizer.visit(func)
        
        # Step 4: 優化量化圖
        optimizer = FP8GraphOptimizer()
        optimized_func = optimizer.optimize(quantized_func)
        
        return optimized_func
```

### FP8 特定優化

```python
class FP8GraphOptimizer:
    """FP8 圖優化"""
    
    def optimize(self, func):
        # 1. 融合連續的量化/反量化
        func = self.fuse_quant_dequant(func)
        
        # 2. 量化算子融合
        func = self.fuse_quantized_ops(func)
        
        # 3. Scale 傳播優化
        func = self.propagate_scales(func)
        
        # 4. 混合精度優化
        func = self.optimize_mixed_precision(func)
        
        return func
    
    def fuse_quantized_ops(self, func):
        """融合量化算子"""
        # 例如：
        # quantize → dense → dequantize
        # 可以融合為：
        # fp8_dense (with scale handling)
        pass
```

## 關鍵學習點

### 1. Pass 設計原則

1. **單一職責**：每個 pass 只做一件事
2. **可組合性**：passes 可以任意組合
3. **冪等性**：多次執行結果相同
4. **保持正確性**：每個 pass 後程序語義不變

### 2. 優化順序重要性

1. **依賴關係**：某些 pass 依賴其他 pass 的結果
2. **優化機會**：某些 pass 會創造新的優化機會
3. **性能考量**：expensive passes 放在後面

### 3. 量化的挑戰

1. **精度保持**：如何最小化精度損失
2. **性能優化**：如何最大化硬體利用率
3. **圖優化**：如何減少量化/反量化開銷

## FP8 Pass 實現計劃

### Phase 1: 基礎設施
1. 定義 FP8 數據類型
2. 實現基本的 quantize/dequantize 算子
3. 創建 FP8Config 類

### Phase 2: 核心 Pass
1. 實現 FP8Annotate - 標註量化點
2. 實現 FP8Realize - 插入量化節點
3. 實現 FP8Optimize - 優化量化圖

### Phase 3: 高級優化
1. 混合精度策略
2. 量化算子融合
3. Scale 優化放置

### Phase 4: 硬體特定優化
1. Tensor Core 適配
2. Memory layout 優化
3. Kernel 生成優化

## 總結

通過研讀 relay/transform，我們理解了：
1. TVM 的 pass 系統設計精妙，模塊化程度高
2. 量化是一個複雜的過程，需要多個 passes 協同
3. FP8 量化可以借鑒現有量化 passes 的設計
4. 優化順序和組合策略對最終性能影響很大

這些知識為實現高效的 FP8 量化奠定了基礎。