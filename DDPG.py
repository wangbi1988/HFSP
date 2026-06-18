"""Dynamic scheduling for flexible job shop using a deep reinforcement learning approach """
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize,SubprocVecEnv,VecMonitor
from callback import EpisodeMetricsCallback,ActionStatsOnlyCallback
import numpy as np
from scheduling_env.ddpg_env import TrainingEnv
from params import PARAMS
import torch
# 你的 custom policy kwargs
custom_policy_kwargs = dict(net_arch=[128, 64])  # 可自定义

# 动作维度（必须为连续空间）
n_actions = PARAMS["action_dim"]
action_noise = NormalActionNoise(mean=np.zeros(n_actions), sigma=0.1 * np.ones(n_actions))

if __name__ == "__main__":

    def make_env(i):
        def _init():
            return Monitor(TrainingEnv(
                state_dim=PARAMS["state_dim"],
                action_dim=PARAMS["action_dim"],
                machine_num=PARAMS["machine_num"],
                max_job_num=PARAMS["max_job_num"][i],
                lambda_rate=PARAMS["lambda_rate"][i],
                job_file_path=PARAMS["fjsp_same_path"],
                seed_list=PARAMS["seed_list"],
            ))
        return _init

    env_fns = [make_env(2) for i in range(1)]
    env = DummyVecEnv(env_fns)
    env = VecMonitor(env)  # 保留 VecMonitor，用于记录日志

    model = DDPG(
        "MlpPolicy",
        env,
        verbose=0,
        device="cuda",
        tensorboard_log="./ddpg_logs/",
        policy_kwargs=custom_policy_kwargs,
        learning_rate=3e-4,
        batch_size=128,
        gamma=0.99,
        action_noise=action_noise,
        buffer_size=100_000,
        train_freq=(1, "episode"),
        gradient_steps=-1,  # 每个step更新所有采样的经验
    )

    callback1 = EpisodeMetricsCallback(log_path="./ddpg_logs/ddpg.csv")
    callback2 = ActionStatsOnlyCallback(action_space_size=PARAMS["action_dim"])
    
    model.learn(total_timesteps=2_000_000, callback=[callback1, callback2], progress_bar=True)

    model.save("models/ddpg")
    env.save("models/ddpg.pkl")
