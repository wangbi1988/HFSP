"""Dynamic flexible job-shop scheduling by multi-agent reinforcement learning with reward-shaping"""
import torch
import torch.nn as nn
from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.dqn.policies import QNetwork
import gymnasium as gym
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize,SubprocVecEnv,VecMonitor
from scheduling_env.training_env import TrainingEnv as D3QNENV
from params import PARAMS
from callback import EpisodeMetricsCallback
class DuelingQNetwork(nn.Module):
    """
    Dueling DQN网络结构
    """
    def __init__(self, observation_space, action_space, features_extractor, features_dim):
        super(DuelingQNetwork, self).__init__()
        
        self.features_extractor = features_extractor
        self.features_dim = features_dim
        self.action_dim = action_space.n
        
        # 共享特征提取层
        self.feature_layer = nn.Sequential(
            nn.Linear(features_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        
        # 价值函数分支 V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # 优势函数分支 A(s,a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, self.action_dim)
        )
    
    def forward(self, observations):
        features = self.features_extractor(observations)
        features = self.feature_layer(features)
        
        # 计算状态价值 V(s)
        value = self.value_stream(features)
        
        # 计算优势函数 A(s,a)
        advantage = self.advantage_stream(features)
        
        # Dueling公式: Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values

class D3QN(DQN):
    """
    Dueling Double DQN (D3QN) 实现
    继承自SB3的DQN，添加Dueling网络结构
    """
    def __init__(self, *args, **kwargs):
        super(D3QN, self).__init__(*args, **kwargs)
    
    def _build_network(self):
        """重写网络构建方法"""
        # 获取特征提取器
        net_arch = self.net_arch
        activation_fn = self.activation_fn
        features_extractor = self.make_features_extractor()
        features_dim = features_extractor.features_dim
        
        # 创建Dueling Q网络
        net = DuelingQNetwork(
            self.observation_space,
            self.action_space, 
            features_extractor,
            features_dim
        )
        
        return net

# 使用示例
def train_d3qn(env):
    """训练D3QN示例"""
    # 创建环境
    
    # 创建D3QN模型
    model = D3QN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=50000,
        learning_starts=1000,
        batch_size=32,
        tau=1.0,  # 目标网络更新频率
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=1000,
        exploration_fraction=0.1,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        max_grad_norm=10,
        tensorboard_log="./ppo_logs/",
        verbose=0,
    )
    
    # 训练模型
    model.learn(total_timesteps=2_000_000,callback=EpisodeMetricsCallback(log_path='./ppo_logs/d3qn.csv'),progress_bar=True)
    
    # 保存模型
    model.save("./models/d3qn")
    
    return model

# 自定义Dueling DQN策略
class DuelingMlpPolicy(nn.Module):
    """
    自定义Dueling MLP策略
    """
    def __init__(self, observation_space, action_space, lr_schedule, net_arch=None, activation_fn=nn.ReLU, *args, **kwargs):
        super(DuelingMlpPolicy, self).__init__()
        
        self.observation_space = observation_space
        self.action_space = action_space
        self.net_arch = net_arch or [64, 64]
        self.activation_fn = activation_fn
        
        # 构建网络
        self._build_mlp_extractor()
    
    def _build_mlp_extractor(self):
        """构建MLP特征提取器"""
        input_dim = self.observation_space.shape[0]
        
        # 共享层
        layers = []
        last_layer_dim = input_dim
        
        for layer_size in self.net_arch:
            layers.append(nn.Linear(last_layer_dim, layer_size))
            layers.append(self.activation_fn())
            last_layer_dim = layer_size
        
        self.shared_net = nn.Sequential(*layers)
        
        # Dueling分支
        self.value_net = nn.Linear(last_layer_dim, 1)
        self.advantage_net = nn.Linear(last_layer_dim, self.action_space.n)
    
    def forward(self, obs):
        shared_features = self.shared_net(obs)
        
        value = self.value_net(shared_features)
        advantage = self.advantage_net(shared_features)
        
        # Dueling aggregation
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values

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
    # 训练D3QN
    model = train_d3qn(env= env)

    env.close()