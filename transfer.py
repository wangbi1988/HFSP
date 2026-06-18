import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 假设 result 的 shape 是 (4, 6, 100)
result = np.load("result_eval2_final.npy")
result = result.reshape(4, 6, 100)
print(result.shape)
methods = ["Ours", "DHMARL", "CSR-DDQN", "CA-DDPG"]
job_list = [25, 50, 70, 140, 200, 300]

# 设置全局样式
sns.set(style="whitegrid")
plt.rcParams.update({'font.size': 12})

# 每个作业规模一张图
for j, job_num in enumerate(job_list):
    data = []
    for i, method in enumerate(methods):
        for ep in range(result.shape[2]):
            data.append({
                "Method": methods[i],
                "Tardiness": result[i, j, ep],
                "JobNum": job_num
            })
    
    df = pd.DataFrame(data)
    
    # 计算Our Method的中位数（对应箱线图中间的线）
    our_method_median = np.median(result[0, j, :])
    
    plt.figure(figsize=(6, 4))
    ax = sns.boxplot(x="Method", y="Tardiness", data=df, palette="Set2")
    
    # # 添加Our Method中位数的虚线
    # plt.axhline(y=our_method_median, color='red', linestyle='--', linewidth=2, 
    #             label=f'Our Method Median: {our_method_median:.2f}', alpha=0.8)
    
    plt.title(f"Tardiness Comparison (Job Num = {job_num})")
    plt.ylabel("Total Tardiness")
    plt.xlabel("Method")
    # plt.legend()
    plt.tight_layout()
    plt.savefig(f"./logs/boxplot_jobnum_{job_num}.png", dpi=800)
    plt.close()