# TVM Packed Function 機制深度解析

## 概述

PackedFunc 是 TVM 的核心基礎設施之一，提供了一個統一的函數調用接口，實現了：
- **跨語言調用**：Python ↔ C++ ↔ JavaScript
- **類型安全**：運行時類型檢查
- **零開銷抽象**：編譯時優化
- **擴展性**：易於註冊新函數

## 為什麼需要 PackedFunc？

### 傳統 FFI 的問題
1. **類型系統不匹配**：Python 動態類型 vs C++ 靜態類型
2. **內存管理複雜**：誰負責釋放內存？
3. **接口繁瑣**：每個函數都需要寫 wrapper
4. **性能開銷**：多層轉換

### PackedFunc 的解決方案
```cpp
// C++ 端註冊
TVM_REGISTER_GLOBAL("my_add")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    *ret = args[0].operator int() + args[1].operator int();
});

// Python 端調用
import tvm
my_add = tvm.get_global_func("my_add")
result = my_add(10, 20)  # 返回 30
```

## PackedFunc 架構

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Python API    │ ──► │  PackedFunc FFI  │ ──► │   C++ Backend   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
         │                        │                        │
         │                   ┌────▼────┐                   │
         └──────────────────►│ Registry │◄─────────────────┘
                             └─────────┘
                                  │
                          ┌───────┼───────┐
                          │       │       │
                      ┌───▼──┐  ┌─▼──┐ ┌──▼───┐
                      │ Func1│  │Func2││ Func3│
                      └──────┘  └────┘ └──────┘
```

## 核心組件

### 1. TVMArgs - 參數容器
```cpp
class TVMArgs {
  // 存儲類型信息
  std::vector<int> type_codes_;
  // 存儲值（統一用 TVMValue union）
  std::vector<TVMValue> values_;
  
  // 類型安全的訪問
  template<typename T>
  T operator[](int i) const;
};
```

### 2. TVMRetValue - 返回值容器
```cpp
class TVMRetValue {
  // 可以存儲任意類型
  TVMValue value_;
  int type_code_;
  
  // 自動類型轉換
  template<typename T>
  operator T() const;
};
```

### 3. Registry - 全局函數註冊表
```cpp
class Registry {
  // 函數名 -> PackedFunc 映射
  std::unordered_map<std::string, PackedFunc> fmap_;
  
  // 線程安全的註冊
  static Registry* Global();
};
```

## 類型系統

### 支援的基本類型
```cpp
enum TVMTypeCode {
  kInt = 0,
  kUInt = 1,  
  kFloat = 2,
  kHandle = 3,    // void*
  kNull = 4,
  kStr = 5,       // std::string
  kBytes = 6,     // byte array
  kNDArrayHandle = 7,  // DLTensor*
  kObjectHandle = 8,   // Object*
  // ... 更多類型
};
```

### 類型轉換機制
```cpp
// 自動類型轉換範例
TVM_REGISTER_GLOBAL("process_tensor")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    // 自動從 Python numpy array 轉換為 DLTensor
    DLTensor* tensor = args[0];
    
    // 處理 tensor...
    
    // 自動轉換回 Python 對象
    *ret = tensor;
});
```

## 高級特性

### 1. 閉包支援
```cpp
TVM_REGISTER_GLOBAL("create_adder")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    int base = args[0];
    // 返回一個 PackedFunc（閉包）
    *ret = PackedFunc([base](TVMArgs args, TVMRetValue* ret) {
        *ret = base + args[0].operator int();
    });
});
```

Python 使用：
```python
create_adder = tvm.get_global_func("create_adder")
add_10 = create_adder(10)
result = add_10(5)  # 返回 15
```

### 2. 物件系統整合
```cpp
// 定義 TVM Object
class MyOpNode : public Object {
  int value;
  void VisitAttrs(AttrVisitor* v) {
    v->Visit("value", &value);
  }
  static constexpr const char* _type_key = "MyOp";
  TVM_DECLARE_FINAL_OBJECT_INFO(MyOpNode, Object);
};

// 註冊構造函數
TVM_REGISTER_GLOBAL("MyOp")
.set_body_typed([]() {
    return MyOp(make_object<MyOpNode>());
});
```

### 3. 設備管理
```cpp
TVM_REGISTER_GLOBAL("device.create_context")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    int device_type = args[0];
    int device_id = args[1];
    *ret = Device{static_cast<DLDeviceType>(device_type), device_id};
});
```

## 實際應用案例

### 1. 編譯流程中的使用
```python
# Python 端
def relay_build(mod, target, params=None):
    # 調用 C++ 編譯函數
    build_func = tvm.get_global_func("relay.build_module._Build")
    return build_func(mod, target, params)
```

### 2. 運行時函數調用
```python
# 載入編譯好的模組
lib = tvm.runtime.load_module("model.so")

# 獲取函數
func = lib.get_function("main")

# 準備輸入輸出
input_data = tvm.nd.array(numpy_array)
output = tvm.nd.empty(output_shape)

# 調用（通過 PackedFunc）
func(input_data, output)
```

### 3. 自定義算子註冊
```cpp
TVM_REGISTER_GLOBAL("custom.fp8_quantize")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    DLTensor* input = args[0];
    DLTensor* output = args[1];
    float scale = args[2];
    
    // FP8 量化邏輯
    fp8_quantize_kernel(input, output, scale);
});
```

## 性能考量

### 1. 零開銷原則
- 編譯時類型檢查（模板）
- 內聯優化
- 避免虛函數調用

### 2. 內存管理
```cpp
// Object 使用引用計數
class Object {
  std::atomic<int32_t> ref_counter_{0};
  
  void IncRef() { ref_counter_.fetch_add(1); }
  void DecRef() {
    if (ref_counter_.fetch_sub(1) == 1) {
      delete this;
    }
  }
};
```

### 3. 批量操作優化
```cpp
// 批量註冊函數，減少鎖競爭
TVM_REGISTER_GLOBAL("batch.operations")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    // 一次調用處理多個操作
    std::vector<PackedFunc> ops;
    for (int i = 0; i < args.size(); i += 2) {
        ops.push_back(args[i]);
    }
    // 批量執行
});
```

## 調試技巧

### 1. 類型檢查
```cpp
TVM_REGISTER_GLOBAL("debug.check_type")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    CHECK_EQ(args.size(), 1) << "Expect 1 argument";
    CHECK_EQ(args[0].type_code(), kTVMNDArrayHandle) 
        << "Expect NDArray";
    
    DLTensor* tensor = args[0];
    LOG(INFO) << "Tensor shape: " << tensor->shape[0];
});
```

### 2. 錯誤處理
```cpp
TVM_REGISTER_GLOBAL("safe.operation")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    try {
        // 危險操作
        risky_operation();
    } catch (const std::exception& e) {
        LOG(FATAL) << "Operation failed: " << e.what();
    }
});
```

## 最佳實踐

### 1. 命名規範
```cpp
// 使用分層命名
TVM_REGISTER_GLOBAL("relay.op._make.add")
TVM_REGISTER_GLOBAL("tir.transform.lower")
TVM_REGISTER_GLOBAL("runtime.module.load")
```

### 2. 參數驗證
```cpp
TVM_REGISTER_GLOBAL("validated.func")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    // 始終檢查參數數量
    CHECK_EQ(args.size(), 2);
    
    // 檢查類型
    CHECK(args[0].IsObjectRef<TensorType>());
    
    // 檢查值範圍
    int value = args[1];
    CHECK_GE(value, 0) << "Value must be non-negative";
});
```

### 3. 文檔化
```cpp
TVM_REGISTER_GLOBAL("well_documented.func")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    /* 
     * args[0]: input tensor (DLTensor*)
     * args[1]: scale factor (float)
     * returns: scaled tensor (DLTensor*)
     */
    // 實現...
});
```

## FP8 項目中的應用

在 FP8 優化項目中，PackedFunc 可用於：

1. **註冊 FP8 量化/反量化函數**
```cpp
TVM_REGISTER_GLOBAL("fp8.quantize")
.set_body_typed([](NDArray input, float scale, String format) {
    return fp8_quantize(input, scale, format);
});
```

2. **自定義 Pass 註冊**
```cpp
TVM_REGISTER_GLOBAL("relay.transform.FP8Quantization")
.set_body_typed([]() {
    return CreateFP8QuantizationPass();
});
```

3. **性能測量工具**
```cpp
TVM_REGISTER_GLOBAL("fp8.benchmark")
.set_body([](TVMArgs args, TVMRetValue* ret) {
    auto start = std::chrono::high_resolution_clock::now();
    // 執行 FP8 kernel
    auto end = std::chrono::high_resolution_clock::now();
    *ret = std::chrono::duration<double>(end - start).count();
});
```

## 總結

PackedFunc 是 TVM 成功的關鍵基礎設施之一：
- 提供了優雅的跨語言接口
- 保持了高性能（零開銷抽象）
- 易於擴展和維護
- 統一了整個 TVM stack 的函數調用

理解 PackedFunc 對於：
- 開發 TVM 擴展
- 調試 TVM 程序
- 優化性能
- 理解 TVM 內部機制

都至關重要。