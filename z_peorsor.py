import numpy as np
from scipy.stats import pearsonr,spearmanr
import math
import pandas as pd

# -----------------------------
# 函数：计算 Pearson r 和 95% CI
# -----------------------------
def pearson_ci(x, y, alpha=0.05):
    r, p = pearsonr(x, y)
    n = len(x)
    if n < 4:  # 样本太少无法计算
        return r, p, np.nan, np.nan
    # Fisher z 变换
    z = 0.5 * np.log((1+r)/(1-r))
    se = 1 / math.sqrt(n - 3)
    z_crit = 1.96  # 对应95%置信区间
    lo_z, hi_z = z - z_crit*se, z + z_crit*se
    lo_r = (math.exp(2*lo_z)-1)/(math.exp(2*lo_z)+1)
    hi_r = (math.exp(2*hi_z)-1)/(math.exp(2*hi_z)+1)
    return r, p, lo_r, hi_r

# -----------------------------
# 加载数据
# -----------------------------
episode_rewards = np.load('episode_rewards.npy', allow_pickle=True)  # dtype=object
tardiness = np.load('tardiness.npy')
print(type(episode_rewards[0,0]))
print(tardiness.shape)
# print(tardiness)
# -----------------------------
# 分场景统计
# -----------------------------
scene_results = []
for i in range(len(episode_rewards)):
    # 每个 episode 聚合成总 reward
    episode_total_rewards = [np.sum(ep) for ep in episode_rewards[i] if len(ep) > 0]
    tardi = tardiness[i][:len(episode_total_rewards)]  # 保证长度一致
    r, p, ci_lo, ci_hi = pearson_ci(episode_total_rewards, tardi)
    scene_results.append({
        "Scene": i,
        "Pearson_r": r,
        "p_value": p,
        "95%_CI_lo": ci_lo,
        "95%_CI_hi": ci_hi
    })

# -----------------------------
# 总体统计（不分场景）
# -----------------------------
all_rewards = []
all_tardiness = []
spare_rate = []
for i in range(len(episode_rewards)):
    episode_total_rewards = [np.sum(ep) for ep in episode_rewards[i] if len(ep) > 0]
    spare_rate = [np.count_nonzero(ep)/len(ep) for ep in episode_rewards[i]]
    tardi = tardiness[i][:len(episode_total_rewards)]
    all_rewards.extend(episode_total_rewards)
    all_tardiness.extend(tardi)

r, p, ci_lo, ci_hi = pearson_ci(all_rewards, all_tardiness)
scene_results.append({
    "Scene": "Overall",
    "Pearson_r": r,
    "p_value": p,
    "95%_CI_lo": ci_lo,
    "95%_CI_hi": ci_hi
})

# -----------------------------
# 输出结果
# -----------------------------
df = pd.DataFrame(scene_results)
print(df)

# 保存为 CSV（可选）
df.to_csv("reward_tardiness_correlation.csv", index=False)

# 生成 LaTeX 表格（直接用于论文）
latex_table = df.to_latex(index=False, float_format="%.3f")
with open("reward_tardiness_correlation.tex", "w") as f:
    f.write(latex_table)

print("\nLaTeX 表格已保存到 reward_tardiness_correlation.tex")
print(np.mean(spare_rate))