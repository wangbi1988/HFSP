from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize,SubprocVecEnv
import numpy as np
import pandas as pd
import pickle
from scheduling_env.training_env import TrainingEnv
from params import PARAMS
from scheduling_env.basic_scheduling_algorithms import PDR_RULES
from scheduling_env.basic_scheduling_algorithms import MS,CR,SRO
MODEL_SAVE_PATH = "./models/25/z_best1"
MODEL_FULL_PATH = MODEL_SAVE_PATH +".zip"
EPISODES = 100
episode_rewards = [[] for _ in range(len(PARAMS['max_job_num']))]
tardiness = [[] for _ in range(len(PARAMS['max_job_num']))]
r1_rates = []
if __name__ == "__main__":
    result = []
    mean_value = []
    std_value = []
    def make_env(i):
        def _init():
            return TrainingEnv(
                state_dim=PARAMS["state_dim"],
                action_dim=PARAMS["action_dim"],
                machine_num=PARAMS["machine_num"],
                max_job_num = PARAMS["max_job_num"][i],
                lambda_rate = PARAMS["lambda_rate"][i],
                job_file_path = PARAMS["fjsp_same_path"],
                seed_list = PARAMS["seed_list"],
            )
        return _init
    methods = [method.__name__ for method in PDR_RULES.values()]
    methods = ['RL']+methods
    writer = pd.ExcelWriter("1results1.xlsx", engine="openpyxl")
    for i in range(len(PARAMS["max_job_num"])):

        env_fns = [make_env(i)]
        env = DummyVecEnv(env_fns)
        env = VecNormalize.load(f"{MODEL_SAVE_PATH}.pkl", env)
    
        # 3. 设置自定义参数
        env.norm_obs = True        # 是否归一化观测
        env.norm_reward = True  # 是否归一化奖励  
        env.training = False       # 是否为训练模式
        model = PPO.load(MODEL_FULL_PATH, env=env, device="cuda")
        all_episode_tardiness_sums = [
            [] for _ in range(len(PDR_RULES)+1)
        ]
        action_counts = []
        # #评估model
        for episode in range(EPISODES):
            rewards = []
            obs = env.reset()
            done = [False]
            while not done[0]:  # 假设 DummyVecEnv 中只有一个环境
                # 使用 deterministic=True 进行评估，以获得确定性行为
                action, _states = model.predict(obs, deterministic=True)

                # env.step() 返回的是一个元组，每个元素都是一个列表/数组 (对应每个子环境)
                obs, reward, done,  info = env.step(action)
                rewards.append(reward[0])
                r1_rates.append(info[0]['r1_rate'])
                if done[0]:
                    all_episode_tardiness_sums[0].append(np.sum(info[0]["tardiness"]))
                    action_counts.append(info[0]['actions_count'])
                    episode_rewards[i].append(rewards)
                    tardiness[i].append(np.sum(info[0]["tardiness"]))

        # 测试PDR
        for pdr in range(len(PDR_RULES)):
            method = PDR_RULES[pdr]
            # print(f"Testing PDR: {method.__name__}")
            env = TrainingEnv(
                state_dim=PARAMS["state_dim"],
                action_dim=PARAMS["action_dim"],
                machine_num=PARAMS["machine_num"],
                max_job_num = PARAMS["max_job_num"][i],
                lambda_rate = PARAMS["lambda_rate"][i],
                job_file_path = PARAMS["fjsp_same_path"],
                seed_list = PARAMS["seed_list"],
            )
            for episode in range(EPISODES):
                obs,info = env.reset()
                done = False
                while not done:
                    _, _, done,_, info = env.step_by_sr(pdr)
                    if done:
                        all_episode_tardiness_sums[pdr+1].append(np.sum(info["tardiness"]))
        
        df = pd.DataFrame({m: vals for m, vals in zip(methods, all_episode_tardiness_sums)})
        df.to_excel(writer, sheet_name=f"job_{PARAMS['max_job_num'][i]}", index=False)
        mean_value.append(np.mean(all_episode_tardiness_sums,axis=1))
        std_value.append(np.std(all_episode_tardiness_sums, axis=1))
    writer.close()
    mean_value = np.array(mean_value)
    std_value = np.array(std_value)
    # print(mean_value)
    # print(std_value)
    # print(np.sum(action_counts,axis=0))

    # 将结果分别保存为两张表
    # 重新排列方法顺序，将RL放到最后
    methods_reordered = methods[1:] + [methods[0]]  # PDR方法 + RL

    # 准备Mean表的数据
    mean_data = {}
    for config_idx in range(len(mean_value)):
        # 重新排列数据，将RL（原索引0）放到最后
        reordered_mean = mean_value[config_idx][1:].tolist() + [mean_value[config_idx][0]]
        mean_data[f'jobs_num={PARAMS["max_job_num"][config_idx]}'] = reordered_mean

    # 准备Std表的数据
    std_data = {}
    for config_idx in range(len(std_value)):
        # 重新排列数据，将RL（原索引0）放到最后
        reordered_std = std_value[config_idx][1:].tolist() + [std_value[config_idx][0]]
        std_data[f'jobs_num={PARAMS["max_job_num"][config_idx]}'] = reordered_std

    # 创建两个DataFrame
    mean_df = pd.DataFrame(mean_data, index=methods_reordered)
    std_df = pd.DataFrame(std_data, index=methods_reordered)

    # 保存到CSV文件
    mean_df.to_csv('1validation_mean_results.csv')
    std_df.to_csv('1validation_std_results.csv')

    print("Mean results saved to validation_mean_results.csv")
    print("Std results saved to validation_std_results.csv")

    print("\nMean results preview:")
    print(mean_df)
    print("\nStd results preview:")
    print(std_df)
    np.save(f'1episode_rewards.npy',np.array(episode_rewards,dtype=object))
    np.save(f'1tardiness.npy', np.array(tardiness))