
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 假设 result 的 shape 是 (4, 6, 100)
result = np.load("result_eval2_f.npy")
result = result.reshape(4, 6, 100)
print(result.shape)
methods = ["Our Method", "DDQN", "D3QN", "DDPG"]
job_list = [25, 50, 70, 140, 200, 300]

# 设置全局样式
sns.set(style="whitegrid")
plt.rcParams.update({'font.size': 12})

# 每个作业规模一张图
for j, job_num in enumerate(job_list):
    print(f"\n=== Job Num = {job_num} ===")
    
    data = []
    for i, method in enumerate(methods):
        for ep in range(result.shape[2]):
            data.append({
                "Method": methods[i],
                "Tardiness": result[i, j, ep],
                "JobNum": job_num
            })
        
        # 计算并打印每个方法的统计信息
        method_data = result[i, j, :]
        mean_val = np.mean(method_data)
        std_val = np.std(method_data)
        print(f"{method:12s}: Mean = {mean_val:8.2f}, Std = {std_val:8.2f}")
    
    df = pd.DataFrame(data)
    
    plt.figure(figsize=(6, 4))
    sns.boxplot(x="Method", y="Tardiness", data=df, palette="Set2")
    plt.title(f"Tardiness Comparison (Job Num = {job_num})")
    plt.ylabel("Total Tardiness")
    plt.xlabel("Method")
    plt.tight_layout()
    plt.savefig(f"./logs/1boxplot_jobnum_{job_num}.png", dpi=600)
    plt.close()

# 如果你想要一个更详细的统计表格
print("\n" + "="*60)
print("Summary Statistics Table")
print("="*60)
print(f"{'Method':<12} {'Job Num':<8} {'Mean':<10} {'Std':<10}")
print("-"*60)

for j, job_num in enumerate(job_list):
    for i, method in enumerate(methods):
        method_data = result[i, j, :]
        mean_val = np.mean(method_data)
        std_val = np.std(method_data)
        print(f"{method:<12} {job_num:<8} {mean_val:<10.2f} {std_val:<10.2f}")
    print("-"*60)