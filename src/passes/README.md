# FP8 Quantization Pass Design

> **Status**: Architecture design complete, TVM integration pending
> **Last Updated**: 2025-11-14

## Overview

This directory contains the FP8 quantization pass for TVM Relay IR. The pass transforms a standard FP32/FP16 model into an FP8-quantized version by inserting quantization and dequantization nodes.

## Architecture

### Design Principles

1. **Composability**: Works with other TVM passes
2. **Configurability**: Flexible quantization strategies
3. **Correctness**: Maintains numerical accuracy
4. **Debuggability**: Clear intermediate results

### Core Components

```
src/passes/
├── fp8_quantization_pass.py    # Main pass implementation
├── quantization_config.py      # Configuration classes
├── ir_visitors.py              # IR traversal utilities
└── scale_computation.py        # Scale factor computation
```

## Quantization Strategy

### Format Selection

- **E4M3** for weights (better precision)
- **E5M2** for activations (larger range)
- **FP32** for accumulation (accuracy)

### Scale Factor Computation

```python
# Per-tensor symmetric quantization
scale = max(abs(tensor)) / FP8_MAX_VALUE

# With safety margin
scale = scale * (1 + epsilon)  # epsilon = 0.01
```

### Quantization Flow

```
Original Graph:
  Input → Dense(W) → ReLU → Dense(W2) → Output

Quantized Graph:
  Input → Quantize(E5M2) →
    Dense(Quantize(W, E4M3)) → Scale → ReLU →
    Dense(Quantize(W2, E4M3)) → Scale → Output
```

## Implementation Plan

### Phase 1: Basic Infrastructure (Current)

**Objective**: Create pass skeleton without TVM dependency

Files:
- `quantization_config.py` - Configuration classes
- `scale_computation.py` - Scale computation logic
- `fp8_quantizer.py` - Quantization utilities

**Status**: ✅ In Progress

### Phase 2: TVM Integration

**Objective**: Implement actual Relay pass

Requirements:
- TVM installed and configured
- Understanding of Relay IR structure

Files:
- `fp8_quantization_pass.py` - Main pass
- `ir_visitors.py` - Relay IR traversal

**Status**: ⏳ Pending TVM setup

### Phase 3: Testing & Validation

**Objective**: Validate on simple models

Tests:
- Unit tests for each component
- Integration test with 2-layer MLP
- Accuracy validation

**Status**: ⏳ Pending Phase 2

## Usage (Planned)

```python
from tvm import relay
from src.passes import FP8QuantizationPass, QuantizationConfig

# Configure quantization
config = QuantizationConfig(
    weight_format='e4m3',
    activation_format='e5m2',
    per_channel=False,  # Start with per-tensor
    calibration_method='max'
)

# Create and apply pass
fp8_pass = FP8QuantizationPass(config)
quantized_mod = fp8_pass(original_mod)
```

## Design Decisions

### Q: Why per-tensor first, not per-channel?

**Answer**: Simplicity for initial implementation
- Per-tensor is easier to implement and debug
- Per-channel can be added later as enhancement
- Many models work well with per-tensor quantization

### Q: Why symmetric quantization?

**Answer**: Hardware efficiency
- Simpler hardware implementation
- Zero-point is always 0
- Slightly lower accuracy but much faster

### Q: Why separate scale factors for weight and activation?

**Answer**: Different numerical characteristics
- Weights are static, can be pre-computed
- Activations are dynamic, need runtime computation
- Different formats have different optimal scales

## Limitations & Future Work

### Current Limitations

1. **No TVM integration yet** - Conceptual design only
2. **CPU-only implementation** - No GPU kernel generation
3. **Limited operator support** - Only dense layers initially
4. **No mixed precision search** - Manual format selection

### Future Enhancements

1. **Per-channel quantization** - Better accuracy
2. **Dynamic vs static quantization** - Flexibility
3. **Operator fusion** - Fuse quant/dequant nodes
4. **Automatic format selection** - ML-based search
5. **Calibration dataset support** - Better scale factors

## References

- [TVM Relay Pass Infrastructure](https://tvm.apache.org/docs/arch/pass_infra.html)
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)
- [Quantization and Training of Neural Networks](https://arxiv.org/abs/1712.05877)

## Development Guidelines

### Adding New Features

1. Update this README with design rationale
2. Add unit tests first (TDD approach)
3. Implement with clear documentation
4. Validate on simple test case
5. Update ROADMAP.md with progress

### Code Style

- Follow PEP 8
- Use type hints
- Write docstrings (Google style)
- Keep functions small and focused

## Next Steps

See [ROADMAP.md](../../ROADMAP.md) Phase 1.2-1.4 for detailed implementation timeline.

Priority:
1. ✅ Create architecture design (this document)
2. 🔄 Implement config and utils (no TVM needed)
3. ⏳ Set up TVM environment
4. ⏳ Implement Relay pass
5. ⏳ Test on simple model
