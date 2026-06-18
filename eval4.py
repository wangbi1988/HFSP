from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import numpy as np
import pandas as pd
from scheduling_env.training_env import TrainingEnv
from params import PARAMS

MODELS = ['0','1','2','3','4','5']
EPISODES = 100


def make_env(job_idx):
    def _init():
        return TrainingEnv(
            state_dim=PARAMS["state_dim"],
            action_dim=PARAMS["action_dim"],
            machine_num=PARAMS["machine_num"],
            max_job_num=PARAMS["max_job_num"][job_idx],
            lambda_rate=PARAMS["lambda_rate"][job_idx],
            job_file_path=PARAMS["fjsp_same_path"],
            seed_list=PARAMS["seed_list"],
            is_train=False
        )
    return _init


if __name__ == "__main__":

    # 结构化保存：model × job × episode
    results = np.zeros(
        (len(MODELS), len(PARAMS["max_job_num"]), EPISODES)
    )

    for m_idx, model_id in enumerate(MODELS):
        print(f"\n===== Evaluating Model {model_id} =====")

        for j_idx, job_num in enumerate(PARAMS["max_job_num"]):
            print(f"  JobNum = {job_num}")

            # 每一个 (model, job) 对应一个独立 env
            env = DummyVecEnv([make_env(j_idx)])
            env = VecNormalize.load(f"./models/{model_id}/z.pkl", env)
            env.training = False
            env.norm_obs = True
            env.norm_reward = False

            model = PPO.load(f"./models/{model_id}/test.zip", env=env)

            for ep in range(EPISODES):
                obs = env.reset()
                done = [False]

                while not done[0]:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, done, info = env.step(action)

                tardiness_sum = np.sum(info[0]["tardiness"])
                results[m_idx, j_idx, ep] = tardiness_sum

            print(
                f"    Mean tardiness: {results[m_idx, j_idx].mean():.2f}"
            )

    # ===== 汇总统计 =====
    mean_result = results.mean(axis=2)
    std_result = results.std(axis=2)

    job_cols = [f"job_num={j}" for j in PARAMS["max_job_num"]]

    df_mean = pd.DataFrame(mean_result, index=MODELS, columns=job_cols)
    df_std = pd.DataFrame(std_result, index=MODELS, columns=job_cols)

    df_mean.to_csv("results/tardiness_mean2.csv")
    df_std.to_csv("results/tardiness_std2.csv")

    np.save("results/all_config_models_results2.npy", results)

    print("\nEvaluation finished.")
