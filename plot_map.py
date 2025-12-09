import numpy as np
import matplotlib.pyplot as plt

# # 设置字体为Times New Roman
# plt.rcParams['font.family'] = 'Times New Roman'
# # 字体加粗
# plt.rcParams['font.weight'] = 'bold'

# 设置随机种子以确保结果可复现
np.random.seed(42)

# Circle 映射
def circle_map(x, a=0.5, b=0.2):
    return (x + b - (a / (2 * np.pi)) * np.sin(2 * np.pi * x)) % 1.0

# Logistic 映射
def logistic_map(x, r=4.0):
    return r * x * (1 - x)

# Tent 映射
def tent_map(x, c=0.7):
    if x < c:
        return x / c
    else:
        return (1 - x) / (1 - c)

# 生成数据
n_points = 100
x0_1 = 0.7  # 初始值
x0_2 = 0.7  # 初始值
x0_3 = 0.6  # 初始值

# Circle 映射序列
circle_sequence = [x0_1]
for _ in range(n_points - 1):
    circle_sequence.append(circle_map(circle_sequence[-1]))

# Logistic 映射序列
logistic_sequence = [x0_2]
for _ in range(n_points - 1):
    logistic_sequence.append(logistic_map(logistic_sequence[-1]))

# Tent 映射序列
tent_sequence = [x0_3]
for _ in range(n_points - 1):
    tent_sequence.append(tent_map(tent_sequence[-1]))

# 绘图
plt.figure(figsize=(10, 8))

# Circle 映射
plt.subplot(3, 1, 1)
plt.plot(circle_sequence, color='black', linewidth=1.0, alpha=1.0)
plt.title('Circle map')
plt.xlabel('Iteration')
plt.ylabel('Amplitude')
plt.ylim(0, 1)
# plt.grid(True, linestyle='--', alpha=0.5)

# Logistic 映射
plt.subplot(3, 1, 2)
plt.plot(logistic_sequence, color='black', linewidth=1.0, alpha=1.0)
plt.title('Logistic map')
plt.xlabel('Iteration')
plt.ylabel('Amplitude')
plt.ylim(0, 1)
# plt.grid(True, linestyle='--', alpha=0.5)

# Tent 映射
plt.subplot(3, 1, 3)
plt.plot(tent_sequence, color='black', linewidth=1.0, alpha=1.0)
plt.title('Tent map')
plt.xlabel('Iteration')
plt.ylabel('Amplitude')
plt.ylim(0, 1)
# plt.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()