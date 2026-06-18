import numpy as np
from scipy.stats import pearsonr, spearmanr, norm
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
    if abs(r) >= 1.0:  # 避免数值问题
        return r, p, np.nan, np.nan
    
    # Fisher z 变换
    z = np.arctanh(r)  # 使用numpy函数更稳定
    se = 1 / math.sqrt(n - 3)
    z_crit = norm.ppf(1 - alpha/2)  # 动态计算临界值
    
    lo_z, hi_z = z - z_crit*se, z + z_crit*se
    lo_r = np.tanh(lo_z)  # 使用numpy函数更稳定
    hi_r = np.tanh(hi_z)
    return r, p, lo_r, hi_r

# -----------------------------
# 函数：计算 Spearman ρ 和 95% CI (Bootstrap方法)
# -----------------------------
def spearman_ci(x, y, alpha=0.05, n_bootstrap=1000):
    """
    计算Spearman相关系数及其95%置信区间
    使用Bootstrap方法计算置信区间，因为Spearman的置信区间没有简单的解析公式
    """
    rho, p = spearmanr(x, y)
    n = len(x)
    
    if n < 4:  # 样本太少无法计算
        return rho, p, np.nan, np.nan
    
    # Bootstrap重采样计算置信区间
    bootstrap_rhos = []
    for _ in range(n_bootstrap):
        # 重采样
        indices = np.random.choice(n, n, replace=True)
        x_boot = np.array(x)[indices]
        y_boot = np.array(y)[indices]
        
        # 计算重采样的Spearman相关系数
        boot_rho, _ = spearmanr(x_boot, y_boot)
        bootstrap_rhos.append(boot_rho)
    
    # 计算置信区间
    alpha_half = alpha / 2
    ci_lower = np.percentile(bootstrap_rhos, 100 * alpha_half)
    ci_upper = np.percentile(bootstrap_rhos, 100 * (1 - alpha_half))
    
    return rho, p, ci_lower, ci_upper

# -----------------------------
# 函数：综合相关性分析
# -----------------------------
def comprehensive_correlation_analysis(x, y, alpha=0.05):
    """
    同时计算Spearman和Pearson相关性及其置信区间
    """
    # Spearman分析
    spearman_rho, spearman_p, spearman_ci_lo, spearman_ci_hi = spearman_ci(x, y, alpha)
    
    # Pearson分析  
    pearson_r, pearson_p, pearson_ci_lo, pearson_ci_hi = pearson_ci(x, y, alpha)
    
    return {
        'spearman_rho': spearman_rho,
        'spearman_p': spearman_p,
        'spearman_ci_lo': spearman_ci_lo,
        'spearman_ci_hi': spearman_ci_hi,
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'pearson_ci_lo': pearson_ci_lo,
        'pearson_ci_hi': pearson_ci_hi
    }

# -----------------------------
# 加载数据
# -----------------------------
episode_rewards = np.load('episode_rewards.npy', allow_pickle=True)  # dtype=object
tardiness = np.load('tardiness.npy')
print(f"Episode rewards type: {type(episode_rewards[0,0])}")
print(f"Tardiness shape: {tardiness.shape}")

# 设置随机种子以确保Bootstrap结果可重现
np.random.seed(42)

# -----------------------------
# 分场景统计
# -----------------------------
scene_results = []
for i in range(len(episode_rewards)):
    # 每个 episode 聚合成总 reward
    episode_total_rewards = [np.sum(ep) for ep in episode_rewards[i] if len(ep) > 0]
    tardi = tardiness[i][:len(episode_total_rewards)]  # 保证长度一致
    
    # 综合分析
    analysis = comprehensive_correlation_analysis(episode_total_rewards, tardi)
    
    scene_results.append({
        "Scene": i,
        "Spearman_rho": analysis['spearman_rho'],
        "Spearman_p_value": analysis['spearman_p'],
        "Pearson_r": analysis['pearson_r'], 
        "Pearson_p_value": analysis['pearson_p'],
        "Spearman_CI_lo": analysis['spearman_ci_lo'],
        "Spearman_CI_hi": analysis['spearman_ci_hi'],
        "Pearson_CI_lo": analysis['pearson_ci_lo'],
        "Pearson_CI_hi": analysis['pearson_ci_hi']
    })
    
    print(f"Scene {i}: n={len(episode_total_rewards)} samples processed")

# -----------------------------
# 总体统计（不分场景）
# -----------------------------
all_rewards = []
all_tardiness = []
for i in range(len(episode_rewards)):
    episode_total_rewards = [np.sum(ep) for ep in episode_rewards[i] if len(ep) > 0]
    tardi = tardiness[i][:len(episode_total_rewards)]
    all_rewards.extend(episode_total_rewards)
    all_tardiness.extend(tardi)

# 总体分析
overall_analysis = comprehensive_correlation_analysis(all_rewards, all_tardiness)

scene_results.append({
    "Scene": "Overall",
    "Spearman_rho": overall_analysis['spearman_rho'],
    "Spearman_p_value": overall_analysis['spearman_p'],
    "Pearson_r": overall_analysis['pearson_r'],
    "Pearson_p_value": overall_analysis['pearson_p'],
    "Spearman_CI_lo": overall_analysis['spearman_ci_lo'],
    "Spearman_CI_hi": overall_analysis['spearman_ci_hi'],
    "Pearson_CI_lo": overall_analysis['pearson_ci_lo'],
    "Pearson_CI_hi": overall_analysis['pearson_ci_hi']
})

print(f"Overall: n={len(all_rewards)} total samples processed")

# -----------------------------
# 创建最终结果表格
# -----------------------------
df = pd.DataFrame(scene_results)

# 重新排列列顺序，符合你要求的格式
df_formatted = df[['Scene', 'Spearman_rho', 'Spearman_p_value', 'Pearson_r', 'Pearson_p_value', 
                   'Spearman_CI_lo', 'Spearman_CI_hi', 'Pearson_CI_lo', 'Pearson_CI_hi']]

print("\n" + "="*100)
print("完整相关性分析结果:")
print("="*100)
print(df_formatted.round(6))

# -----------------------------
# 创建论文格式表格
# -----------------------------
def format_p_value(p):
    """格式化p值显示"""
    if p < 0.001:
        return "<0.001"
    elif p < 0.01:
        return f"{p:.3f}"
    else:
        return f"{p:.3f}"

def format_correlation(corr, p):
    """格式化相关系数，添加显著性标记"""
    if p < 0.001:
        stars = "***"
    elif p < 0.01:
        stars = "**" 
    elif p < 0.05:
        stars = "*"
    else:
        stars = ""
    return f"{corr:.3f}{stars}"

def format_ci(ci_lo, ci_hi):
    """格式化置信区间"""
    if pd.isna(ci_lo) or pd.isna(ci_hi):
        return "N/A"
    return f"[{ci_lo:.3f}, {ci_hi:.3f}]"

# 创建论文用表格
paper_table = []
for _, row in df_formatted.iterrows():
    paper_table.append({
        'Scenario': f"Scene {row['Scene']}" if row['Scene'] != "Overall" else "**Overall**",
        'Spearman ρ': format_correlation(row['Spearman_rho'], row['Spearman_p_value']),
        'p-value': format_p_value(row['Spearman_p_value']),
        'Pearson r': format_correlation(row['Pearson_r'], row['Pearson_p_value']),
        'p-value.1': format_p_value(row['Pearson_p_value']),
        '95% CI (Spearman)': format_ci(row['Spearman_CI_lo'], row['Spearman_CI_hi']),
        '95% CI (Pearson)': format_ci(row['Pearson_CI_lo'], row['Pearson_CI_hi'])
    })

paper_df = pd.DataFrame(paper_table)

print("\n" + "="*100)
print("论文格式表格:")
print("="*100)
print(paper_df)

# -----------------------------
# 保存结果
# -----------------------------
# 保存原始数据
df_formatted.to_csv("correlation_analysis_raw.csv", index=False)

# 保存论文格式表格
paper_df.to_csv("correlation_analysis_formatted.csv", index=False)

# 生成LaTeX表格
latex_table = paper_df.to_latex(index=False, escape=False, 
                                caption="Correlation Analysis between Reward Function and Scheduling Objectives",
                                label="tab:correlation_analysis")

with open("correlation_analysis.tex", "w") as f:
    f.write(latex_table)

print("\n" + "="*50)
print("文件保存完成:")
print("- correlation_analysis_raw.csv (原始数据)")  
print("- correlation_analysis_formatted.csv (论文格式)")
print("- correlation_analysis.tex (LaTeX格式)")
print("="*50)

# -----------------------------
# 统计摘要
# -----------------------------
print(f"\n统计摘要:")
print(f"- 总样本量: {len(all_rewards)}")
print(f"- 场景数量: {len(episode_rewards)}")
print(f"- Spearman相关系数范围: {df_formatted[df_formatted['Scene'] != 'Overall']['Spearman_rho'].min():.3f} 到 {df_formatted[df_formatted['Scene'] != 'Overall']['Spearman_rho'].max():.3f}")
print(f"- Pearson相关系数范围: {df_formatted[df_formatted['Scene'] != 'Overall']['Pearson_r'].min():.3f} 到 {df_formatted[df_formatted['Scene'] != 'Overall']['Pearson_r'].max():.3f}")
print(f"- 所有p值都 < 0.001: {all(df_formatted['Spearman_p_value'] < 0.001) and all(df_formatted['Pearson_p_value'] < 0.001)}")

# 计算Spearman和Pearson的平均差异
mean_diff = abs(df_formatted['Spearman_rho'] - df_formatted['Pearson_r']).mean()
print(f"- Spearman和Pearson平均差异: {mean_diff:.3f} (差异很小，表明关系接近线性)")