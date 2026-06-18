import os
import torch
import numpy as np
import json
import time
from scheduling_env.training_env import TrainingEnv
from scheduling_env.MAPPO import AsyncMAPPO

from scheduling_env.basic_scheduling_algorithms import EDD, MS, SRO, CR, noname_2
from scheduling_env.utils import ExponentialTempScheduler
from params import PARAMS
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
def train_async_mappo(
    env: TrainingEnv,
    mappo: AsyncMAPPO,
    num_episodes=2000,
    batch_size=8,
    epochs=20,
    output_path="default",
):
    record = {
        "reward": {},
        "utilization_rate": {},
        "makespan": [],
        "actor_loss": [],
        "critic_loss": [],
        "entropy": [],
        "wait_time": {},
        "tardiness": {},
    }
    for i in range(1, env.machine_num + 1):
        record["reward"][f"agent_{i}"] = []
        record["utilization_rate"][f"agent_{i}"] = []
    for i in range(1, 100+1):
        record["wait_time"][f"job_{i}"] = []
        record["tardiness"][f"job_{i}"] = []
    temp_scheduler = ExponentialTempScheduler(
        initial_temp=4, min_temp=0.001, decay_rate=0.995
    )
    current_temp = 0
    action = None
    for episode in range(num_episodes):
        G = {}
        for i in range(1, env.machine_num + 1):
            G[f"agent_{i}"] = 0
        current_temp = temp_scheduler.step()
        state,info = env.reset()
        done, truncated = False, False
        while not done and not truncated:
            action, log_prob, _ = mappo.select_action(
                state,
                tau=current_temp,
                hard=(current_temp < 0.5),
            )
            job_id = env.available_jobs[action].id
            machine_id = env.current_machine.id
            next_state, reward, done, truncated, info= env.step(action)
            G[f"agent_{env.current_machine.id}"] += reward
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


        list(
            record["utilization_rate"][f"agent_{machine.id}"].append(
                machine.get_utilization_rate(env.time_step)
            )
            for machine in env.machines
        )

            
        record["makespan"].append(env.time_step)
        # 奖励设计
        jid,tardiness = env.get_tardiness()
        t = np.array(tardiness, dtype=np.float32)
        # print(t)
        global_t = np.sum(t)
        # # 分段逻辑
        # x = t
        # rewards[x <= 0] = 0                        # 提前完成 → 正奖励
        # rewards[(x > 0) & (x <= 10)] = -np.log1p(x[(x > 0) & (x <= 10)])  # 轻微迟到 → log 惩罚
        # rewards[x > 10] = -np.sqrt(x[x > 10])             # 严重迟到 → sqrt 惩罚
        
        # rewards = -np.sqrt(t)
        # print(rewards)
        # rewards = -(t/(t.mean()+1e-6))
        rewards = -t - global_t*0.01
        print_rewards = 0
        for jid,reward in zip(jid,rewards):
            mappo.update_reward(reward, jid)
        for i,buffer in enumerate(mappo.buffers,1):
            reward_sum = buffer.rewards[:buffer.ptr].clone().sum().item()
            record["reward"][f"agent_{i}"].append(reward_sum)
            print_rewards += reward_sum
        actor_loss, critic_loss, entropy = mappo.update(
            batch_size,
            epochs,
            tau=current_temp,
            hard=(current_temp < 0.5),
        )
        for i in range(1, env.machine_num + 1):
            record["reward"][f"agent_{i}"].append(G[f"agent_{i}"])
        record["reward"][f"agent_{i}"]
        record["actor_loss"].append(actor_loss)
        record["critic_loss"].append(critic_loss)
        record["entropy"].append(entropy)
        tard_sum, tard_count = 0, 0
        job = env.complete_job.head
        while job:
            record["wait_time"][f"job_{job.id}"].append(job.wait_time)
            record["tardiness"][f"job_{job.id}"].append(job.tard_time)
            tard_sum += job.tard_time
            if job.tard_time > 0:
                tard_count += 1
            job = job.next


        _ , system_info = env.reward_calculator.calculate_system_reward(env.time_step)
        print(system_info)
        print(
            f"Episode {episode + 1}/{num_episodes}: "
            f"Actor Loss {actor_loss:.4f}, Critic Loss {critic_loss:.4f}, "
            f"avg_reward {0/10:.4f}, tau {current_temp:.4f}, "
            f"entropy: {entropy:.4f}, tard_sum: {tard_sum}, " 
        )



    with open(f"result/record_{output_path}_rl.json", "w") as f:
        json.dump(record, f)
    mappo.save_model()



if __name__ == "__main__":
        env = TrainingEnv(
            state_dim=PARAMS["state_dim"],
            action_dim=PARAMS["action_dim"],
            machine_num=PARAMS["machine_num"],
            max_job_num = PARAMS["max_job_num"][1],
            lambda_rate = PARAMS["lambda_rate"][1],
            job_file_path = PARAMS["fjsp_same_path"],
            seed_list = PARAMS["seed_list"],
        )
        mappo = AsyncMAPPO(
            n_agents=PARAMS["machine_num"],
            state_dim = PARAMS['state_dim'],
            act_dim=PARAMS["action_dim"],
            actor_lr=3e-4,
            critic_lr=3e-5,
            gamma=0.99,
            device=device,
            model_save_path="./models/mappo.pth",
        )
        train_async_mappo(
            env=env,
            mappo=mappo,
            num_episodes=2000,
            batch_size=64,
            epochs=10,
            output_path="MAPPO",
        )
