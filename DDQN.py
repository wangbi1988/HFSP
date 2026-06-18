"A Double Deep Q-Network framework for a flexible job shop scheduling  problem with dynamic job arrivals and urgent job insertions "
import os
from stable_baselines3 import PPO,DQN
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize,SubprocVecEnv,VecMonitor
from callback import EpisodeMetricsCallback,ActionStatsOnlyCallback
import numpy as np
from scheduling_env.training_env import TrainingEnv,D3QNENV
from params import PARAMS
import torch
custom_policy_kwargs = {
    "net_arch": [128,128,64],  # 3层：128, 128, 64
    "activation_fn": torch.nn.LeakyReLU
}
if __name__ == "__main__":

    def make_env(i):
        def _init():
            return Monitor(D3QNENV(
                state_dim=PARAMS["state_dim"],
                action_dim=PARAMS["action_dim"],
                machine_num=PARAMS["machine_num"],
                max_job_num = PARAMS["max_job_num"][i],
                lambda_rate = PARAMS["lambda_rate"][i],
                job_file_path = PARAMS["fjsp_same_path"],
                seed_list = PARAMS["seed_list"],
            ))
        return _init
    env_fns = [make_env(2) for i in range(1)]
    
    env = DummyVecEnv(env_fns)
    env = VecMonitor(env)
    env = VecNormalize(env, norm_obs=True, norm_reward=True)
    model = DQN("MlpPolicy", env, verbose=0,device="cuda",policy_kwargs=custom_policy_kwargs, tensorboard_log="./ppo_logs/ddqn")
    callback1 = EpisodeMetricsCallback(log_path="./ppo_logs/DDQN.csv")
    callback2 = ActionStatsOnlyCallback(action_space_size=PARAMS["action_dim"])
    model.learn(total_timesteps=1_000_000, callback=[callback1,callback2],progress_bar=True)
    model.save("models/DDQN")
    env.save("models/DDQN.pkl")
