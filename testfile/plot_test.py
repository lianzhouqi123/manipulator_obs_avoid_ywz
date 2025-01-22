import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np


# 示例数据
x = np.random.rand(100)
y = np.random.rand(100)
z = np.random.rand(100)
colors = np.sqrt(x**2 + y**2 + z**2)  # 根据距离计算颜色

# 创建图形和三维坐标轴
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# 绘制三维散点图
scatter = ax.scatter(x, y, z, c=colors, cmap='viridis', marker='o')

# # 添加颜色条
# plt.colorbar(scatter, ax=ax, shrink=0.6)

# 添加标签和标题
ax.set_xlabel('X Label')
ax.set_ylabel('Y Label')
ax.set_zlabel('Z Label')
plt.title('3D Scatter Plot with Color Mapping')

# 显示图形
plt.show()