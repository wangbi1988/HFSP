import json
from scheduling_env.training_env import TrainingEnv
from scheduling_env.MAPPO import AsyncMAPPO

from scheduling_env.utils import ExponentialTempScheduler
from params import PARAMS
import os
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize,SubprocVecEnv,VecMonitor
import numpy as np
from scheduling_env.training_env import TrainingEnv
from params import PARAMS
import torch
from collections import deque
from tensorboardX import SummaryWriter
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
def train_async_mappo(
    env: TrainingEnv,
    mappo: AsyncMAPPO,
    num_episodes=2000,
    batch_size=8,
    epochs=20,
    output_path="default",
):
    writer = SummaryWriter(logdir=f"./z_my/mappo/")  # Tensorboard 记录器
    temp_scheduler = ExponentialTempScheduler(
        initial_temp=4, min_temp=0.001, decay_rate=0.995
    )
    current_temp = 0
    action = None
    info = {}
    rew_deque = deque(maxlen=100)
    trd_deque = deque(maxlen=100)
    train_loss = deque(maxlen=100)
    train_loss = deque(maxlen=100)
    value_loss = deque(maxlen=100)
    total_steps = 0
    reward = 0
    for episode in range(num_episodes):

        current_temp = temp_scheduler.step()
        state = env.reset()
        done = [False]
        while not done[0]:  # 假设 DummyVecEnv 中只有一个环境
                # 使用 deterministic=True 进行评估，以获得确定性行为
            action, log_prob, _ = mappo.select_action(
                state,
                tau=current_temp,
                hard=(current_temp < 0.5),
                )
            total_steps += 1
            next_state, reward, done,  info = env.step([action])
            if done[0]:
                pass
            job_id = info[0]['action_job_id']
            machine_id = info[0]['current_machine_id']
            mappo.store_experience(
                state,
                action,
                reward,
                next_state,
                True,
                log_prob,
                machine_id,
                job_id
            )
            state = next_state
        # mappo.update_last_reward(reward) # 只给最终奖励
        jid,tardiness = info[0]['jt']
        t = np.array(tardiness, dtype=np.float32)
        global_t = np.sum(t)
        rewards = -t - global_t*0.01
        print_rewards = 0
        for jid,reward in zip(jid,rewards):
            mappo.update_reward(reward, jid)
        for i,buffer in enumerate(mappo.buffers,1):
            reward_sum = buffer.rewards[:buffer.ptr].clone().sum().item()
            print_rewards += reward_sum
        actor_loss, critic_loss, entropy = mappo.update(
            batch_size,
            epochs,
            tau=current_temp,
            hard=(current_temp < 0.5),
        )
        rew_deque.append(print_rewards)
        trd_deque.append(sum(info[0]['tardiness']))
        train_loss.append(actor_loss)
        value_loss.append(critic_loss)
        corr = 0.0
        if len(rew_deque) > 1:
            corr = np.corrcoef(list(rew_deque), list(trd_deque))[0, 1]
        
        print(
            f"Episode {episode + 1}/{num_episodes}: "
            f"Actor Loss {actor_loss:.4f}, Critic Loss {critic_loss:.4f}, "
            f"avg_reward {0/10:.4f}, tau {current_temp:.4f}, "
            f"entropy: {entropy:.4f}, tard_sum: {sum(info[0]['tardiness'])}, " 
        )
        writer.add_scalar("rollout/ep_rew_mean",np.mean(rew_deque),global_step=total_steps)
        writer.add_scalar("rollout/tardiness", np.mean(trd_deque),global_step=total_steps)
        writer.add_scalar("rollout/reward_tardiness_corr",corr,global_step=total_steps)
        writer.add_scalar("train/loss",np.mean(train_loss),global_step=total_steps)
        writer.add_scalar("train/value_loss",np.mean(value_loss),global_step=total_steps)
    writer.close()
    mappo.save_model()

if __name__ == "__main__":
    def make_env(i):
        def _init():
            return Monitor(TrainingEnv(
                state_dim=PARAMS["state_dim"],
                action_dim=PARAMS["action_dim"],
                machine_num=PARAMS["machine_num"],
                max_job_num = PARAMS["max_job_num"][i],
                lambda_rate = PARAMS["lambda_rate"][i],
                job_file_path = PARAMS["fjsp_same_path"],
                seed_list = PARAMS["seed_list"],
            ))
        return _init
    env_fns = [make_env(0) for i in range(1)]
    env = DummyVecEnv(env_fns)
    env = VecMonitor(env)
    env = VecNormalize(env, norm_obs=True, norm_reward=True)
    mappo = AsyncMAPPO(
            n_agents=PARAMS["machine_num"],
            state_dim = PARAMS['state_dim'],
            act_dim=PARAMS["action_dim"],
            actor_lr=3e-4,
            critic_lr=3e-5,
            gamma=0.995,
            device=device,
            model_save_path="./models/mappo.pth",
        )
    train_async_mappo(
            env=env,
            mappo=mappo,
            num_episodes=20000,
            batch_size=8,
            epochs=10,
            output_path="MAPPO",
        )
