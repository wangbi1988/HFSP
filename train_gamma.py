import os


from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import numpy as np
import torch
from scheduling_env.training_env import TrainingEnv
from params import PARAMS
from callback import EpisodeMetricsCallback, ActionStatsOnlyCallback
# 固定job数量为300，调整gamma参数
GAMMA_VALUES = [0.95, 0.9, 0.85, 0.8]
MAX_JOB_NUM = 300
LAMBDA_RATE = 0.05
TOTAL_TIMESTEPS = 5e6
custom_policy_kwargs = {
    "net_arch": [128, 128, 64],
    "activation_fn": torch.nn.LeakyReLU,
}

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
            is_train=True
        )
    return _init

if __name__ == "__main__":
    for i, gamma in enumerate(GAMMA_VALUES):
        print(f"Training model {i} with gamma={gamma}")
        
        # 创建环境
        env_fns = [make_env()]
        env = DummyVecEnv(env_fns)
        env = VecNormalize(env, norm_obs=True, norm_reward=False)
        
        # 创建模型目录
        model_dir = f"./models/gamma_{i}"
        os.makedirs(model_dir, exist_ok=True)
        
        # 创建PPO模型，调整gamma参数
        model = PPO(
            "MlpPolicy",
            env,
            gamma=gamma,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            clip_range=0.2,
            verbose=0,
            tensorboard_log=f"./tensorboard/gamma_{i}/",
            policy_kwargs=custom_policy_kwargs,
            device="cuda" if torch.cuda.is_available() else "cpu"
        )
        
        callback1 = EpisodeMetricsCallback(log_path=f"./ppo_logs/delete.csv")
        callback2 = ActionStatsOnlyCallback(action_space_size=PARAMS["action_dim"])
        # 训练模型
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=[callback1, callback2],
            tb_log_name=f"gamma_{gamma}",
            progress_bar=True,
            
        )
        
        # 保存最终模型和环境标准化参数
        model.save(f"{model_dir}/final_model")
        env.save(f"{model_dir}/vec_normalize.pkl")
        
        print(f"Model {i} (gamma={gamma}) training completed and saved to {model_dir}")
        
        # 清理环境
        env.close()
        del model, env
        
    print("All models training completed!")