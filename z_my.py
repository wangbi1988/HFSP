




import os
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, SubprocVecEnv, VecMonitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import numpy as np
from gymnasium import spaces

# 导入您的环境和回调
from callback import EpisodeMetricsCallback, ActionStatsOnlyCallback
from scheduling_env.training_env import  TrainingEnv
from params import PARAMS

class SplitFeaturesExtractor(BaseFeaturesExtractor):
    """
    自定义特征提取器：为actor和critic提供不同维度的输入
    """
    def __init__(self, observation_space: spaces.Box):
        # 输出维度为55（完整状态）
        super().__init__(observation_space, features_dim=55)
        
    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # 直接返回完整的观察值，策略网络会在内部分割
        return observations

class CustomActorCriticPolicy(ActorCriticPolicy):
    """
    自定义ActorCritic策略：actor使用前50维，critic使用全部55维
    """
    def __init__(self, observation_space, action_space, lr_schedule, 
                 net_arch=None, activation_fn=nn.Tanh, **kwargs):
        
        # 设置网络架构
        if net_arch is None:
            net_arch = [128, 128, 64]
        
        self.actor_dim = 50  # actor输入维度
        self.critic_dim = 55  # critic输入维度
        
        super().__init__(observation_space, action_space, lr_schedule, 
                        net_arch=net_arch, activation_fn=activation_fn, 
                        features_extractor_class=SplitFeaturesExtractor,
                        **kwargs)
    
    def _build_mlp_extractor(self) -> None:
        """
        构建分离的actor和critic网络
        """
        self.mlp_extractor = CustomMlpExtractor(
            feature_dim=55,  # 特征提取器输出维度
            actor_dim=self.actor_dim,
            critic_dim=self.critic_dim,
            net_arch=self.net_arch,
            activation_fn=self.activation_fn,
            device=self.device,
        )

class CustomMlpExtractor(nn.Module):
    """
    自定义MLP提取器：为actor和critic创建不同的输入处理
    """
    def __init__(self, feature_dim: int, actor_dim: int, critic_dim: int, 
                 net_arch, activation_fn, device):
        super().__init__()
        
        self.actor_dim = actor_dim
        self.critic_dim = critic_dim
        self.latent_dim_pi = net_arch[-1]  # actor输出维度
        self.latent_dim_vf = net_arch[-1]  # critic输出维度
        
        # 构建actor网络（输入50维）
        actor_layers = []
        input_dim = actor_dim
        for layer_size in net_arch:
            actor_layers.append(nn.Linear(input_dim, layer_size))
            actor_layers.append(activation_fn())
            input_dim = layer_size
        self.policy_net = nn.Sequential(*actor_layers)
        
        # 构建critic网络（输入55维）
        critic_layers = []
        input_dim = critic_dim
        for layer_size in net_arch:
            critic_layers.append(nn.Linear(input_dim, layer_size))
            critic_layers.append(activation_fn())
            input_dim = layer_size
        self.value_net = nn.Sequential(*critic_layers)
    
    def forward(self, features: torch.Tensor):
        """
        前向传播
        Args:
            features: 形状为 (batch_size, 55) 的完整状态
        Returns:
            actor和critic的特征
        """
        # Actor使用前50维
        actor_features = features[:, :self.actor_dim]
        actor_latent = self.policy_net(actor_features)
        
        # Critic使用全部55维
        critic_features = features[:, :self.critic_dim]
        critic_latent = self.value_net(critic_features)
        
        return actor_latent, critic_latent
    
    def forward_actor(self, features: torch.Tensor):
        """只进行actor前向传播"""
        actor_features = features[:, :self.actor_dim]
        return self.policy_net(actor_features)
    
    def forward_critic(self, features: torch.Tensor):
        """只进行critic前向传播"""
        critic_features = features[:, :self.critic_dim]
        return self.value_net(critic_features)

# 包装您的环境以确保返回55维状态
class StateWrapper:
    """
    环境包装器，确保状态维度正确
    """
    def __init__(self, env):
        self.env = env
        # 确保observation_space是55维
        if hasattr(env, 'observation_space'):
            if env.observation_space.shape[0] != 55:
                print(f"Warning: Environment returns {env.observation_space.shape[0]} dim state, expected 55")
    
    def __getattr__(self, name):
        return getattr(self.env, name)

# 修改您的主训练代码
if __name__ == "__main__":
    
    def make_env(i):
        def _init():
            # 创建您的环境
            env = TrainingEnv(
                state_dim=PARAMS['state_dim'],  # 注意：这里可能需要调整为55
                action_dim=PARAMS["action_dim"],
                machine_num=PARAMS["machine_num"],
                max_job_num=PARAMS["max_job_num"][i],
                lambda_rate=PARAMS["lambda_rate"][i],
                job_file_path=PARAMS["fjsp_same_path"],
                seed_list=PARAMS["seed_list"],
                is_train=True
            )
            
            # 包装环境

            return Monitor(env)
        return _init

    # 创建环境
    train_config = [4]
    for i in train_config:
        env_fns = [make_env(i) for _ in range(8)]
        env = DummyVecEnv(env_fns)
        env = VecMonitor(env)
        env = VecNormalize(env, norm_obs=True, norm_reward=True)

        # 自定义策略参数
        custom_policy_kwargs = {
            "net_arch": [128, 128, 64],
            "activation_fn": torch.nn.LeakyReLU,
        }

        def linear_schedule(initial_value):
            def func(progress_remaining: float):
                return progress_remaining * initial_value
            return func

        model = PPO("MlpPolicy", env, verbose=0,device="cuda",policy_kwargs=custom_policy_kwargs, tensorboard_log=f"./z_my/models/config{train_config[i]}/",
                    clip_range=0.2,n_steps=2048,batch_size=2048,ent_coef=0.001,learning_rate=3e-4,gamma=0.995,target_kl=0.02)

        # model = PPO(
        #     CustomActorCriticPolicy,
        #     env,  # VecEnv with 8 parallel envs
        #     verbose=1,
        #     device="cuda",
        #     policy_kwargs=custom_policy_kwargs,
        #     tensorboard_log="./z_my/",
        #     # === PPO core ===
        #     n_steps=250,             # 每个 env rollout 250 步，合计2000
        #     batch_size=128,          # 2000/128 ≈ 15 batch/epoch
        #     n_epochs=10,             # 每次更新10轮，足够消化数据
        #     gamma=1.0,               # 因为奖励只在episode末尾出现
        #     gae_lambda=0.95,         # 标准配置（可调 0.95~0.98）
        #     clip_range=0.1,          # 稳定保守
        #     ent_coef=0.01,           # 鼓励探索
        #     learning_rate=1e-4,      # 训练稳定（也可用 schedule 形式）
        #     target_kl=0.02,          # 过拟合保护
        # )


        # 设置回调
        callback1 = EpisodeMetricsCallback(log_path=f"./ppo_logs/{train_config[0]}.csv")
        callback2 = ActionStatsOnlyCallback(action_space_size=PARAMS["action_dim"])
        
        print("开始训练...")
        print(f"Actor网络输入维度: 50")
        print(f"Critic网络输入维度: 55")
        
        # 开始训练
        model.learn(
            total_timesteps=5_000_000,
            callback=[callback1, callback2],
            progress_bar=True
        )

        # 保存模型
        model.save(f"models/{train_config[0]}/test")
        env.save(f"models/{train_config[0]}/z.pkl")
        
        print("训练完成并保存模型！")
