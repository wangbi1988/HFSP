import numpy as np

# 数据加载
result = np.load("result_eval2_final.npy")
result = result.reshape(4, 6, 100)  # shape: (methods, scales, repeats)

methods = ["Our Method", "D3QN", "DDQN", "DDPG"]
job_list = [25, 50, 70, 140, 200, 300]

X_percent_all_scales = []  # 如果你以后有 PDR 可以放这里
Y_percent_all_scales = []

for scale_idx, jobs in enumerate(job_list):
    ours_avg = np.mean(result[0, scale_idx, :])  # Ours平均
    rl_avg = np.mean(np.mean(result[1:, scale_idx, :], axis=1))  # 每个RL baseline先平均，再对3个baseline平均
    Y = (rl_avg - ours_avg) / rl_avg * 100
    Y_percent_all_scales.append(Y)
    print(f"Jobs={jobs}: Reduction vs RL baselines = {Y:.2f}%")

# 整体平均
overall_Y = np.mean(Y_percent_all_scales)
print(f"Overall reduction vs RL baselines across all scales: {overall_Y:.2f}%")

# 生成论文可用英文表述
paper_sentence = f"Our approach reduces total tardiness by approximately {overall_Y:.1f}% compared with RL baselines across all tested job scales ({', '.join(map(str, job_list))})."
print("\nPaper sentence:\n", paper_sentence)
