import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# 1. 读取 job_num=300 的数据
df = pd.read_excel("results.xlsx", sheet_name="job_300")

# 2. 选择需要分析的方法
methods = ["RL", "CR", "SRO", "MS"]
df_sel = df[methods]

# 3. 计算统计量
mean_values = df_sel.mean()
std_values = df_sel.std()
median_values = df_sel.median()

print("Standard Deviation:")
print(std_values)
print("\nMedian:")
print(median_values)
print("\nMean")
print(mean_values)
# 4. 计算 win rate（RL vs 其他方法）
def win_rate(a, b):
    return np.mean(a < b)  # RL 较小即胜利

for m in methods[1:]:
    wr = win_rate(df_sel["RL"], df_sel[m])
    print(f"Win rate RL vs {m}: {wr:.3f}")

# 3. 绘制箱线图（展示分布、中位数、极值）
plt.figure(figsize=(8,6))
box = plt.boxplot([df_sel[m] for m in methods], labels=methods, patch_artist=True, showmeans=True)

# 设置颜色
colors = ['skyblue', 'lightgreen', 'lightpink', 'lightyellow']
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)

plt.ylabel("Tardiness")
plt.title("Tardiness Distribution for Job_num=300")
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.savefig('a.png')