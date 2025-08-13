#!/usr/bin/env python3
"""
生成 TVM Compilation Pipeline 流程圖

使用 matplotlib 和 networkx 繪製 TVM 編譯流程的視覺化圖表。
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import numpy as np

# 設置中文字體
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def create_tvm_pipeline_diagram():
    """創建 TVM 編譯流程圖"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    # 定義顏色方案
    colors = {
        'frontend': '#E8F4FD',      # 淺藍
        'relay': '#B8E0D2',          # 淺綠
        'optimization': '#FFDDC1',   # 淺橙
        'lowering': '#FFB6C1',       # 淺粉
        'codegen': '#DDA0DD',        # 淺紫
        'runtime': '#F0E68C',        # 淺黃
        'fp8': '#FF6B6B',            # 紅色（FP8 相關）
    }
    
    # 標題
    ax.text(5, 13.5, 'TVM Compilation Pipeline', 
            fontsize=24, fontweight='bold', ha='center')
    ax.text(5, 13, 'From Model to Optimized Code', 
            fontsize=16, ha='center', style='italic')
    
    # 階段 1: Frontend
    y_base = 11.5
    draw_stage(ax, 1, y_base, 8, 1, 'Frontend Import', colors['frontend'])
    
    # Frontend 選項
    frontend_options = [
        ('PyTorch', 1.5, y_base - 0.8),
        ('TensorFlow', 3, y_base - 0.8),
        ('ONNX', 4.5, y_base - 0.8),
        ('MXNet', 6, y_base - 0.8),
        ('Others', 7.5, y_base - 0.8),
    ]
    
    for name, x, y in frontend_options:
        draw_box(ax, x, y, 1.2, 0.5, name, '#FFFFFF')
        draw_arrow(ax, x + 0.6, y + 0.5, 5, y_base - 0.5)
    
    # 階段 2: Relay IR
    y_base = 9.5
    draw_stage(ax, 1, y_base, 8, 1.2, 'Relay IR (High-Level Graph IR)', colors['relay'])
    
    # Relay 表示
    ax.text(5, y_base + 0.4, 'Computational Graph with Types & Shapes', 
            fontsize=10, ha='center')
    
    # 階段 3: Relay Optimization Passes
    y_base = 7.5
    draw_stage(ax, 1, y_base, 8, 1.5, 'Relay Optimization Passes', colors['optimization'])
    
    # 優化 passes
    passes = [
        'InferType', 'SimplifyInference', 'FoldConstant',
        'FuseOps', 'AlterOpLayout', 'EliminateCommonSubexpr'
    ]
    
    for i, pass_name in enumerate(passes):
        x = 1.5 + (i % 3) * 2.5
        y = y_base + 0.8 - (i // 3) * 0.5
        draw_small_box(ax, x, y, 2, 0.35, pass_name, '#FFFFFF')
    
    # FP8 Quantization Pass (突出顯示)
    draw_box(ax, 7.5, y_base + 0.3, 1.3, 0.9, 'FP8\nQuantization\nPass', colors['fp8'])
    ax.text(7.5 + 0.65, y_base - 0.2, '← Insert Here', 
            fontsize=10, ha='center', color='red', weight='bold')
    
    # 階段 4: Lowering
    y_base = 5.5
    draw_stage(ax, 1, y_base, 8, 1.2, 'Lowering to TensorIR', colors['lowering'])
    
    # Lowering 步驟
    ax.text(3, y_base + 0.6, 'Relay → TE → TensorIR', fontsize=10, ha='center')
    ax.text(7, y_base + 0.6, 'Hardware-aware', fontsize=10, ha='center', style='italic')
    
    # 階段 5: TensorIR Optimization
    y_base = 3.8
    draw_stage(ax, 1, y_base, 8, 1.5, 'TensorIR Schedule & Optimization', colors['optimization'])
    
    # Schedule 選項
    schedule_options = [
        ('AutoTVM', 2, y_base + 0.8),
        ('Meta-Schedule', 4, y_base + 0.8),
        ('Manual Schedule', 6, y_base + 0.8),
        ('FP8 Schedule', 8, y_base + 0.8),
    ]
    
    for name, x, y in schedule_options:
        color = colors['fp8'] if 'FP8' in name else '#FFFFFF'
        draw_small_box(ax, x - 0.7, y - 0.5, 1.4, 0.4, name, color)
    
    # 階段 6: Code Generation
    y_base = 2
    draw_stage(ax, 1, y_base, 8, 1.2, 'Code Generation', colors['codegen'])
    
    # Target 選項
    targets = [
        ('LLVM\n(CPU)', 2, y_base + 0.4),
        ('CUDA\n(GPU)', 3.5, y_base + 0.4),
        ('Metal\n(Apple)', 5, y_base + 0.4),
        ('Vulkan', 6.5, y_base + 0.4),
        ('WebGL', 8, y_base + 0.4),
    ]
    
    for name, x, y in targets:
        draw_small_box(ax, x - 0.5, y - 0.3, 1, 0.6, name, '#FFFFFF')
    
    # 階段 7: Runtime
    y_base = 0.3
    draw_stage(ax, 1, y_base, 8, 1, 'TVM Runtime', colors['runtime'])
    
    ax.text(5, y_base + 0.5, 'Graph Runtime / VM Runtime', 
            fontsize=10, ha='center')
    
    # 繪製主要流程箭頭
    main_flow_y = [11, 9.5, 7.5, 5.5, 3.8, 2, 0.8]
    for i in range(len(main_flow_y) - 1):
        draw_arrow(ax, 5, main_flow_y[i], 5, main_flow_y[i+1] + 0.7, 
                  width=3, color='black')
    
    # 添加 Meta-Schedule 反饋循環
    draw_curved_arrow(ax, 4, 3.8, 4, 5.5, 'Feedback', direction='left')
    
    # 添加 PackedFunc 標註
    draw_annotation(ax, 0.2, 6, 'PackedFunc Layer', angle=90)
    
    # 添加圖例
    legend_elements = [
        mpatches.Patch(color=colors['frontend'], label='Frontend'),
        mpatches.Patch(color=colors['relay'], label='IR Representation'),
        mpatches.Patch(color=colors['optimization'], label='Optimization'),
        mpatches.Patch(color=colors['lowering'], label='Lowering'),
        mpatches.Patch(color=colors['codegen'], label='Code Generation'),
        mpatches.Patch(color=colors['runtime'], label='Runtime'),
        mpatches.Patch(color=colors['fp8'], label='FP8 Related'),
    ]
    
    ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    # 添加註解
    notes = [
        "1. Frontend converts models to Relay IR",
        "2. Relay passes optimize high-level graph",
        "3. FP8 Quantization inserted here",
        "4. Lower to hardware-specific IR",
        "5. Schedule optimization for performance",
        "6. Generate target-specific code",
        "7. Runtime executes optimized code"
    ]
    
    ax.text(9.5, 11, 'Key Points:', fontsize=12, fontweight='bold')
    for i, note in enumerate(notes):
        ax.text(9.5, 10.5 - i * 0.4, note, fontsize=9)
    
    plt.tight_layout()
    return fig


def draw_stage(ax, x, y, width, height, text, color):
    """繪製流程階段"""
    rect = FancyBboxPatch((x, y), width, height,
                          boxstyle="round,pad=0.1",
                          facecolor=color,
                          edgecolor='black',
                          linewidth=2)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height/2, text, 
            fontsize=12, ha='center', va='center', fontweight='bold')


def draw_box(ax, x, y, width, height, text, color):
    """繪製普通框"""
    rect = Rectangle((x, y), width, height,
                    facecolor=color,
                    edgecolor='black',
                    linewidth=1)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height/2, text, 
            fontsize=9, ha='center', va='center')


def draw_small_box(ax, x, y, width, height, text, color):
    """繪製小框"""
    rect = Rectangle((x, y), width, height,
                    facecolor=color,
                    edgecolor='gray',
                    linewidth=0.5)
    ax.add_patch(rect)
    ax.text(x + width/2, y + height/2, text, 
            fontsize=8, ha='center', va='center')


def draw_arrow(ax, x1, y1, x2, y2, width=2, color='black'):
    """繪製箭頭"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='-|>',
                           mutation_scale=20,
                           linewidth=width,
                           color=color)
    ax.add_patch(arrow)


def draw_curved_arrow(ax, x1, y1, x2, y2, text, direction='left'):
    """繪製彎曲箭頭"""
    if direction == 'left':
        connectionstyle = "arc3,rad=-0.3"
    else:
        connectionstyle = "arc3,rad=0.3"
    
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle='->',
                           connectionstyle=connectionstyle,
                           mutation_scale=15,
                           linewidth=1.5,
                           color='blue',
                           linestyle='dashed')
    ax.add_patch(arrow)
    
    # 添加文字
    mid_x = (x1 + x2) / 2 - 0.5 if direction == 'left' else (x1 + x2) / 2 + 0.5
    mid_y = (y1 + y2) / 2
    ax.text(mid_x, mid_y, text, fontsize=8, ha='center', color='blue')


def draw_annotation(ax, x, y, text, angle=0):
    """添加註解"""
    ax.text(x, y, text, fontsize=10, rotation=angle, 
            va='center', ha='center', style='italic', color='gray')


def create_fp8_optimization_flow():
    """創建 FP8 優化流程圖"""
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # 標題
    ax.text(5, 9.5, 'FP8 Optimization Flow in TVM', 
            fontsize=20, fontweight='bold', ha='center')
    
    # 流程步驟
    steps = [
        (5, 8.5, 'Input Model\n(FP32)', '#E8F4FD'),
        (5, 7, 'Profile & Collect Stats', '#FFE4B5'),
        (5, 5.5, 'Insert FP8 Quant Nodes', '#FF6B6B'),
        (5, 4, 'Optimize Quant Graph', '#90EE90'),
        (5, 2.5, 'Generate FP8 Kernels', '#DDA0DD'),
        (5, 1, 'Optimized FP8 Model', '#87CEEB'),
    ]
    
    for i, (x, y, text, color) in enumerate(steps):
        if i == 2:  # FP8 Quant Nodes - 特殊處理
            draw_stage(ax, x - 2, y - 0.4, 4, 0.8, text, color)
            
            # 添加詳細信息
            details = [
                'E4M3 for weights',
                'E5M2 for activations',
                'Per-tensor scaling',
                'Mixed precision'
            ]
            for j, detail in enumerate(details):
                ax.text(1 + j * 2, y - 1, f'• {detail}', fontsize=8)
        else:
            draw_stage(ax, x - 1.5, y - 0.4, 3, 0.8, text, color)
        
        # 添加箭頭
        if i < len(steps) - 1:
            draw_arrow(ax, x, y - 0.4, x, steps[i+1][1] + 0.4)
    
    # 添加側邊優化策略
    ax.text(0.5, 6, 'Optimization\nStrategies:', fontsize=12, fontweight='bold')
    
    strategies = [
        'Outlier-aware quantization',
        'Kernel fusion',
        'Scale propagation',
        'Tensor Core utilization'
    ]
    
    for i, strategy in enumerate(strategies):
        ax.text(0.5, 5 - i * 0.5, f'✓ {strategy}', fontsize=9)
    
    # 添加硬體支援
    ax.text(8, 6, 'Hardware\nSupport:', fontsize=12, fontweight='bold')
    
    hardware = [
        'H100 (Native FP8)',
        'A100 (Emulated)',
        'RTX 4090 (Native)',
        'CPU (Emulated)'
    ]
    
    for i, hw in enumerate(hardware):
        ax.text(8, 5 - i * 0.5, f'• {hw}', fontsize=9)
    
    plt.tight_layout()
    return fig


def main():
    """主函數"""
    print("生成 TVM 編譯流程圖和 FP8 優化流程圖...")
    # 創建主流程圖
    fig1 = create_tvm_pipeline_diagram()
    fig1.savefig('tvm_compilation_pipeline.png', dpi=300, bbox_inches='tight')
    fig1.savefig('tvm_compilation_pipeline.pdf', bbox_inches='tight')
    
    # 創建 FP8 優化流程圖
    fig2 = create_fp8_optimization_flow()
    fig2.savefig('fp8_optimization_flow.png', dpi=300, bbox_inches='tight')
    fig2.savefig('fp8_optimization_flow.pdf', bbox_inches='tight')
    
    print("流程圖已生成:")
    print("  - tvm_compilation_pipeline.png/pdf")
    print("  - fp8_optimization_flow.png/pdf")
    
    # 關閉圖表以釋放資源
    plt.close('all')


if __name__ == "__main__":
    main()