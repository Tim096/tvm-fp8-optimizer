# TVM Pass Infrastructure 設計模式深入理解

## 概述

TVM 的 Pass Infrastructure 是一個精心設計的編譯器優化框架，採用了現代編譯器設計的最佳實踐。它提供了統一的接口來實現各種程序轉換和優化。

## 核心設計原則

1. **Composability（可組合性）**：Pass 可以自由組合
2. **Reusability（可重用性）**：Pass 可跨不同 IR 層級重用
3. **Extensibility（可擴展性）**：易於添加新的 Pass
4. **Debuggability（可調試性）**：提供追蹤和診斷機制

## Pass 層級結構

```
PassInfo
    ↓
PassContext
    ↓
Pass (Abstract)
    ├─ ModulePass
    ├─ FunctionPass
    └─ Sequential

IRModule → Pass → IRModule'
```

## Pass 類型詳解

### 1. ModulePass
對整個模組進行轉換，可以看到並修改所有函數。

```python
@tvm.ir.transform.module_pass(opt_level=0)
def MyModulePass(mod, ctx):
    # 處理整個模組
    return mod
```

### 2. FunctionPass
對模組中的每個函數獨立進行轉換。

```python
@relay.transform.function_pass(opt_level=1)
class MyFunctionPass:
    def transform_function(self, func, mod, ctx):
        # 處理單個函數
        return func
```

### 3. Sequential
按順序執行多個 Pass。

```python
seq = tvm.transform.Sequential([
    relay.transform.InferType(),
    relay.transform.FoldConstant(),
    relay.transform.FuseOps()
])
```

## Pass 實現機制

### PassContext
管理 Pass 執行的上下文環境：
- 優化等級 (opt_level)
- 配置參數
- 錯誤處理
- 追蹤信息

### PassInfo
包含 Pass 的元信息：
- 名稱
- 優化等級
- 依賴關係

## 重要設計模式

### 1. Visitor Pattern
用於遍歷 IR 節點：

```python
class ExprVisitor:
    def visit(self, expr):
        # 分發到具體的訪問方法
        return self.visit_(expr)
    
    def visit_call(self, call):
        # 處理函數調用
        pass
```

### 2. Mutator Pattern
用於修改 IR 節點：

```python
class ExprMutator:
    def visit(self, expr):
        # 遞歸訪問並可能修改節點
        return self.visit_(expr)
```

### 3. Builder Pattern
用於構建新的 IR 節點：

```python
builder = relay.ScopeBuilder()
with builder:
    # 構建新的表達式
    pass
```

## Pass 開發最佳實踐

### 1. 保持 Pass 的單一職責
每個 Pass 應該只做一件事，這樣更容易測試和組合。

### 2. 使用適當的優化等級
- Level 0: 不影響語義的基本轉換
- Level 1: 局部優化
- Level 2: 積極的局部優化
- Level 3: 全局優化
- Level 4: 實驗性優化

### 3. 處理錯誤和邊界情況
```python
def transform_function(self, func, mod, ctx):
    try:
        # 轉換邏輯
        return transformed_func
    except Exception as e:
        # 優雅地處理錯誤
        ctx.emit_warning(f"Pass failed: {e}")
        return func  # 返回原始函數
```

### 4. 提供診斷信息
```python
with tvm.transform.PassContext(
    opt_level=3,
    config={"relay.backend.use_auto_scheduler": False},
    trace=my_tracer
):
    # Pass 執行
    pass
```

## 常見 Pass 模式

### 1. 分析 Pass
收集信息但不修改 IR：
```python
def analyze_ops(func):
    op_count = {}
    
    class OpCounter(ExprVisitor):
        def visit_call(self, call):
            op = call.op.name
            op_count[op] = op_count.get(op, 0) + 1
            super().visit_call(call)
    
    OpCounter().visit(func)
    return op_count
```

### 2. 轉換 Pass
修改 IR 結構：
```python
class ConstantFolder(ExprMutator):
    def visit_call(self, call):
        # 檢查是否可以折疊常量
        if self.is_constant_expr(call):
            return self.eval_constant(call)
        return super().visit_call(call)
```

### 3. 優化 Pass
改進性能或資源使用：
```python
def fuse_ops(func):
    # 識別可融合的操作模式
    # 創建融合的操作
    # 返回優化後的函數
    pass
```

## Pass 組合策略

### 1. 固定順序
某些 Pass 必須按特定順序執行：
```python
passes = [
    relay.transform.InferType(),      # 必須先推斷類型
    relay.transform.FuseOps(),        # 然後融合操作
    relay.transform.DeadCodeElimination()  # 最後清理
]
```

### 2. 迭代執行
某些優化需要多次迭代：
```python
def iterative_optimization(mod, max_iter=10):
    for i in range(max_iter):
        old_mod = mod
        mod = optimization_pass(mod)
        if tvm.ir.structural_equal(old_mod, mod):
            break  # 達到固定點
    return mod
```

### 3. 條件執行
基於分析結果決定是否執行：
```python
def conditional_pass(mod):
    if should_optimize(mod):
        return expensive_optimization(mod)
    return mod
```

## 實際案例：自定義 Pass

### 示例：簡單的算子替換 Pass
```python
@relay.transform.function_pass(opt_level=2)
class ReplaceAddWithCustomOp:
    """將 add 操作替換為自定義操作的示例 Pass"""
    
    def transform_function(self, func, mod, ctx):
        class AddReplacer(relay.ExprMutator):
            def visit_call(self, call):
                # 先遞歸處理子節點
                new_call = super().visit_call(call)
                
                # 檢查是否是 add 操作
                if call.op == relay.op.get("add"):
                    # 替換為自定義操作
                    return relay.Call(
                        relay.op.get("custom_add"),
                        new_call.args,
                        new_call.attrs
                    )
                
                return new_call
        
        return AddReplacer().visit(func)
```

## 調試技巧

### 1. 使用 Print Pass
```python
def print_pass(name):
    def _pass(mod, ctx):
        print(f"=== {name} ===")
        print(mod)
        return mod
    return _pass
```

### 2. 使用斷言檢查不變量
```python
def check_invariant(mod):
    # 檢查某些屬性在 Pass 前後保持不變
    assert property_holds(mod), "Invariant violated!"
    return mod
```

### 3. 漸進式開發
先實現簡單版本，逐步增加複雜度。

## 性能考量

1. **避免重複遍歷**：盡可能在一次遍歷中完成多個任務
2. **緩存結果**：對於昂貴的分析，緩存結果
3. **早期退出**：如果不需要修改，盡早返回
4. **使用高效的數據結構**：選擇適合的數據結構

## 相關源碼位置

- Pass 基礎設施：`include/tvm/ir/transform.h`
- Relay Pass：`python/tvm/relay/transform/`
- TIR Pass：`python/tvm/tir/transform/`
- Pass 實現示例：`src/relay/transforms/`