import os
# 设置环境变量来避免PyTorch的某些问题
os.environ['TORCH_DYNAMO_DISABLE'] = '1'
os.environ['PYTORCH_DISABLE_ONNX_SHAPE_INFERENCE'] = '1'

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import numpy as np
import pandas as pd
from scheduling_env.training_env import TrainingEnv
from params import PARAMS

# 对应训练时的参数
GAMMA_VALUES = [0.95, 0.9, 0.85, 0.8]
MAX_JOB_NUM = 300
LAMBDA_RATE = 0.05
EPISODE = 100

def make_env():
    def _init():
        return TrainingEnv(
            state_dim=PARAMS["state_dim"],
            action_dim=PARAMS["action_dim"],
            machine_num=PARAMS["machine_num"],
            max_job_num=MAX_JOB_NUM,
            lambda_rate=LAMBDA_RATE,
            job_file_path=PARAMS["fjsp_same_path"],
            seed_list=PARAMS["seed_list"],
            is_train=False
        )
    return _init

if __name__ == "__main__":
    results = []
    
    for i, gamma in enumerate(GAMMA_VALUES):
        print(f"Evaluating model {i} with gamma={gamma}")
        
        model_dir = f"./models/gamma_{i}"
        
        # 创建环境
        env_fns = [make_env()]
        env = DummyVecEnv(env_fns)
        env = VecNormalize.load(f"{model_dir}/vec_normalize.pkl", env)
        env.norm_obs = True
        env.norm_reward = False
        env.training = False
        
        # 加载模型
        model = PPO.load(f"{model_dir}/final_model", env=env)
        
        episode_results = []
        for episode in range(EPISODE):
            obs = env.reset()
            done = [False]
            while not done[0]:
                action, _ = model.predict(obs, deterministic=True)
                _, _, done, info = env.step(action)
            
            if done[0]:
                tardiness = np.sum(info[0]['tardiness'])
                episode_results.append(tardiness)
        
        results.append(episode_results)
        mean_tardiness = np.mean(episode_results)
        std_tardiness = np.std(episode_results)
        
        print(f"Gamma {gamma}: Mean Tardiness = {mean_tardiness:.2f}, Std = {std_tardiness:.2f}")
        
        # 清理
        env.close()
        del model, env
    
    # 保存结果
    results = np.array(results)
    np.save('results/gamma_comparison_results', results)
    
    # 计算统计信息
    mean_results = results.mean(axis=1)
    std_results = results.std(axis=1)
    
    print("\n==== Final Results ====")
    for i, gamma in enumerate(GAMMA_VALUES):
        print(f"Gamma {gamma}: Mean={mean_results[i]:.2f}, Std={std_results[i]:.2f}")
    
    # 保存到CSV
    df = pd.DataFrame({
        'Gamma': GAMMA_VALUES,
        'Mean_Tardiness': mean_results,
        'Std_Tardiness': std_results
    })
    df.to_csv("results/gamma_comparison.csv", index=False)
    print("\nResults saved to results/gamma_comparison.csv")