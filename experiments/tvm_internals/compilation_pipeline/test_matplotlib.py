#!/usr/bin/env python3
"""測試 matplotlib 問題"""

import sys
print("Python version:", sys.version)

# 測試 1: 基本導入
try:
    import matplotlib
    print("matplotlib version:", matplotlib.__version__)
    print("matplotlib backend:", matplotlib.get_backend())
except Exception as e:
    print("Error importing matplotlib:", e)
    sys.exit(1)

# 測試 2: 設置非交互式後端
try:
    matplotlib.use('Agg')  # 使用非交互式後端
    print("Switched to Agg backend")
except Exception as e:
    print("Error setting backend:", e)

# 測試 3: 簡單繪圖
try:
    import matplotlib.pyplot as plt
    import numpy as np
    
    print("Creating simple plot...")
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.linspace(0, 10, 100)
    y = np.sin(x)
    ax.plot(x, y)
    ax.set_title('Test Plot')
    
    print("Saving plot...")
    fig.savefig('test_plot.png')
    print("Plot saved successfully!")
    
    plt.close(fig)
    print("Figure closed")
    
except Exception as e:
    print("Error in plotting:", e)
    import traceback
    traceback.print_exc()

print("\nTest completed!")