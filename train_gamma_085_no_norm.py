import os
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch
from scheduling_env.training_env import TrainingEnv
from params import PARAMS
from callback import EpisodeMetricsCallback, ActionStatsOnlyCallback

GAMMA = 0.85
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
    print(f"Training model with gamma={GAMMA}, norm_obs=False")
    
    env_fns = [make_env()]
    env = DummyVecEnv(env_fns)
    env = VecNormalize(env, norm_obs=False, norm_reward=False)
    
    model_dir = "./models/gamma_085_no_norm2"
    os.makedirs(model_dir, exist_ok=True)
    
    model = PPO(
        "MlpPolicy",
        env,
        gamma=GAMMA,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        clip_range=0.2,
        verbose=0,
        tensorboard_log=f"./tensorboard/gamma_085_no_norm2/",
        policy_kwargs=custom_policy_kwargs,
        device="cpu"
    )
    
    callback1 = EpisodeMetricsCallback(log_path=f"./ppo_logs/deletew.csv")
    callback2 = ActionStatsOnlyCallback(action_space_size=PARAMS["action_dim"])
    
    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=[callback1, callback2],
        tb_log_name=f"gamma_{GAMMA}_no_norm2",
        progress_bar=True,
    )
    
    model.save(f"{model_dir}/final_model")
    env.save(f"{model_dir}/vec_normalize.pkl")
    
    print(f"Model (gamma={GAMMA}, norm_obs=False) training completed and saved to {model_dir}")
    
    env.close()