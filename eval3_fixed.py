import os
# 设置环境变量来避免PyTorch的某些问题
os.environ['TORCH_DYNAMO_DISABLE'] = '1'
os.environ['PYTORCH_DISABLE_ONNX_SHAPE_INFERENCE'] = '1'

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize,SubprocVecEnv
import numpy as np
import pandas as pd
from scheduling_env.training_env import TrainingEnv
from params import PARAMS

MODELS = ['0','1','2','3','4','5']

EPISODE = 100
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
            is_train= False
        )
    return _init

if __name__ == "__main__":
    result = []
    mean_value = []
    std_value = []
    for i,method in enumerate(PARAMS["max_job_num"]):
        method_result = []
        for j in range(len(PARAMS["lambda_rate"])):
            env_fns = [make_env1(j)]
            env = DummyVecEnv(env_fns)
            env = VecNormalize.load(f"./models/{MODELS[i]}/z.pkl",env)
            env.norm_obs = True
            env.norm_reward = False
            env.training = False
            model = PPO.load(f'./models/{MODELS[i]}/test.zip',env = env)
            epi_result = []
            for episode in range(EPISODE):
                obs = env.reset()
                done = [False]
                while not done[0]:
                    action,_ = model.predict(obs,deterministic=True)
                    # if method == 'DDPG':
                    #     action_count[np.argmax(action)] += 1
                    # else:
                    #     action_count[action[0]]+=1
                    _,_,done,info = env.step(action)
                if done[0]:
                    method_result.append(np.sum(info[0]['tardiness']))
                    epi_result.append(np.sum(info[0]['tardiness']))
            
            print(MODELS[i],method,PARAMS["max_job_num"][j],np.mean(epi_result))

        result.append(method_result)
    result = np.array(result)    
    np.save('results/all_config_models_results',result)
    job_list = PARAMS["max_job_num"]
    num_job = len(job_list)
    episodes = EPISODE
    # 重塑为：方法 × λ × episode
    reshaped = result.reshape((len(MODELS), num_job, episodes))

    # 计算均值和标准差
    mean_result = reshaped.mean(axis=2)  # shape: (4, len(lambda))
    std_result = reshaped.std(axis=2)
    print("==== Evaluation Results (Tardiness) ====")
    for i, method in enumerate(MODELS):
        print(f"\nMethod: {method}")
        for j, lamb in enumerate(job_list):
            print(f"job_num={lamb:.2f}: Mean={mean_result[i, j]:.2f}, Std={std_result[i, j]:.2f}")

    df_mean = pd.DataFrame(mean_result, index=MODELS, columns=[f"job_num={l}" for l in job_list])
    df_std = pd.DataFrame(std_result, index=MODELS, columns=[f"job_num={l}" for l in job_list])

    df_mean.to_csv("results/tardiness_mean.csv")
    df_std.to_csv("results/tardiness_std.csv")