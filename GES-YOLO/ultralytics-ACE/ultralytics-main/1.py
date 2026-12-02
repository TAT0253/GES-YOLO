import matplotlib.pyplot as plt
import numpy as np

# ==========================
# 直接填入你的 20 个 mAP 值（每组）
# ==========================
ssd_map = [
    0.26, 0.29, 0.31, 0.34, 0.33,
    0.47, 0.52, 0.55, 0.57, 0.58,
    0.60, 0.60, 0.60, 0.61, 0.62,
    0.60, 0.62, 0.62, 0.62, 0.62
]

yolo_map = [
    0.33, 0.49, 0.58, 0.64, 0.66,
    0.69, 0.71, 0.73, 0.75, 0.76,
    0.75, 0.76, 0.76, 0.76, 0.77,
    0.77, 0.77, 0.77, 0.77, 0.77
]

# 检查长度
if len(ssd_map) != 20 or len(yolo_map) != 20:
    raise ValueError("ssd_map 和 yolo_map 必须各包含 20 个值（对应 10,20,...,200 轮）。")

# 横坐标：10,20,...,200
epochs = np.arange(10, 201, 10)

# 绘图
plt.figure(figsize=(10, 5))
plt.plot(epochs, ssd_map, marker='o', linestyle='-', label='SSD', linewidth=2)
plt.plot(epochs, yolo_map, marker='s', linestyle='-', label='YOLO', linewidth=2)

plt.title('SSD vs YOLO mAP (每 10 轮)', fontsize=14)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('mAP', fontsize=12)
plt.xticks(epochs)               # 显示所有刻度 10,20,...,200
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=12)
plt.tight_layout()

# 保存文件（可选）
# plt.savefig('map_comparison_10epoch.png', dpi=300)

plt.show()
