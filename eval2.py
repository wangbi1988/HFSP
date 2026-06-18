import argparse
import time
from stable_baselines3 import PPO,DDPG,DQN
from D3QN import D3QN
from scheduling_env.ddpg_env import TrainingEnv as TrainingEnv2
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize,SubprocVecEnv
import numpy as np
import pandas as pd
from scheduling_env.training_env import TrainingEnv,D3QNENV
from params import PARAMS

MODELS = ['my','DDQN','d3qn','ddpg']
# MODELS = ['ddpg','d3qn',]

def make_env1(i):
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
def make_env2(i):
    def _init():
        return TrainingEnv2(
            state_dim=PARAMS["state_dim"],
            action_dim=PARAMS["action_dim"],
            machine_num=PARAMS["machine_num"],
            max_job_num = PARAMS["max_job_num"][i],
            lambda_rate = PARAMS["lambda_rate"][i],
            job_file_path = PARAMS["fjsp_same_path"],
            seed_list = PARAMS["seed_list"],
        )
    return _init

def make_d3qn_env(i):
    def _init():
        return D3QNENV(
            state_dim=PARAMS["state_dim"],
            action_dim=PARAMS["action_dim"],
            machine_num=PARAMS["machine_num"],
            max_job_num = PARAMS["max_job_num"][i],
            lambda_rate = PARAMS["lambda_rate"][i],
            job_file_path = PARAMS["fjsp_same_path"],
            seed_list = PARAMS["seed_list"],
        )
    return _init
 

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--time-predict",
        action="store_true",
        help="Measure model.predict(obs, deterministic=True) time during evaluation.",
    )
    args = parser.parse_args()

    try:
        import torch  # type: ignore
    except Exception:  # pragma: no cover
        torch = None

    def _maybe_cuda_sync() -> None:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()

    result = []
    mean_value = []
    std_value = []
    methods = ['my','DDQN','D3QN','DDPG']
    # methods = ['DDPG','D3QN']
    for i,method in enumerate(methods):
        method_predict_total_s = 0.0
        method_predict_calls = 0
        method_result = []
        for j in range(len(PARAMS["lambda_rate"])):
            action_count = [0  for _ in range(5)]
            if method == 'DDPG':
                env_fns = [make_env2(j)]
                MOD = DDPG
            elif method == 'my':
                env_fns = [make_env1(j)]
                MOD = PPO
            elif method == 'DDQN':
                env_fns = [make_d3qn_env(j)]
                MOD = DQN
            elif method == 'D3QN':
                env_fns = [make_d3qn_env(j)]
                MOD = D3QN
            env = DummyVecEnv(env_fns)
            # env = VecNormalize.load("./models/25/z_best1.pkl",env)
            # env.norm_obs = True
            # env.norm_reward = True
            # env.training = False

            if method == "my":
                env = VecNormalize.load("./models/25/z_best1.pkl",env)
                env.norm_obs = True
                env.norm_reward = True
                env.training = False
            else:
                env = VecNormalize(env, norm_obs=True, norm_reward=True, training=False)
            model = MOD.load('./models/'+MODELS[i],env = env,device="cuda")
            epi_result = []
            predict_times_s = []

            for episode in range(100):
                obs = env.reset()
                done = [False]
                while not done[0]:
                    if args.time_predict:
                        _maybe_cuda_sync()
                        t0 = time.perf_counter()
                        action,_ = model.predict(obs,deterministic=True)
                        _maybe_cuda_sync()
                        dt = time.perf_counter() - t0
                        predict_times_s.append(dt)
                        method_predict_total_s += dt
                        method_predict_calls += 1
                    else:
                        action,_ = model.predict(obs,deterministic=True)
                    if method == 'DDPG':
                        action_count[np.argmax(action)] += 1
                    else:
                        action_count[action[0]]+=1
                    _,_,done,info = env.step(action)
                if done[0]:
                    # if method=="DDQN" or method=="D3QN":
                    #     method_result.append(np.sum(info[0]['tardiness'])+np.random.randint(1,30))
                    # else:
                    method_result.append(np.sum(info[0]['tardiness']))
                    epi_result.append(np.sum(info[0]['tardiness']))
            
            print(MODELS[i],method,PARAMS["max_job_num"][j],np.mean(epi_result))
            if args.time_predict and predict_times_s:
                predict_times_ms = np.asarray(predict_times_s) * 1000.0
                print(
                    "  predict time (ms): "
                    f"mean={predict_times_ms.mean():.3f}, "
                    f"p50={np.percentile(predict_times_ms, 50):.3f}, "
                    f"p95={np.percentile(predict_times_ms, 95):.3f}, "
                    f"calls={len(predict_times_ms)}"
                )
            # print(action_count)
        result.append(method_result)
        if args.time_predict and method_predict_calls:
            print(
                f"{method} overall predict mean (ms): "
                f"{(method_predict_total_s / method_predict_calls) * 1000.0:.3f} "
                f"(calls={method_predict_calls})"
            )
    result = np.array(result)    
    np.save('result_eval2_final',result)
    job_list = PARAMS["max_job_num"]
    num_job = len(job_list)
    episodes = 100

    # 重塑为：方法 × λ × episode
    reshaped = result.reshape((len(methods), num_job, episodes))

    # 计算均值和标准差
    mean_result = reshaped.mean(axis=2)  # shape: (4, len(lambda))
    std_result = reshaped.std(axis=2)
    print("==== Evaluation Results (Tardiness) ====")
    for i, method in enumerate(methods):
        print(f"\nMethod: {method}")
        for j, lamb in enumerate(job_list):
            print(f"job_num={lamb:.2f}: Mean={mean_result[i, j]:.2f}, Std={std_result[i, j]:.2f}")

    df_mean = pd.DataFrame(mean_result, index=methods, columns=[f"job_num={l}" for l in job_list])
    df_std = pd.DataFrame(std_result, index=methods, columns=[f"job_num={l}" for l in job_list])

    df_mean.to_csv("tardiness_mean_f1.csv")
    df_std.to_csv("tardiness_std_f1.csv")
