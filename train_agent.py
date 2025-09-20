from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from driving_env import DrivingEnv
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def make_env():
    def _thunk():
        env = DrivingEnv()
        return env
    return _thunk


if __name__ == "__main__":
    num_envs = 1
    env_fns = [make_env() for _ in range(num_envs)]
    env = DummyVecEnv(env_fns)
    env = VecTransposeImage(env)

    logging.info("Checking environment...")
    check_env(DrivingEnv(), warn=True)

    logging.info("Initializing PPO model and starting training...")
    total_timesteps = 500_000  # increase for meaningful training

    def print_step_callback(locals, globals):
        dones = locals.get("dones", [False] * num_envs)
        return True  # must return True, otherwise training stops

    model = PPO(
        "CnnPolicy",      # CNN since observations are images
        env,
        verbose=1,
        device="cuda",    # use GPU
        batch_size=256,
        n_steps=2048,
        learning_rate=3e-4,
        tensorboard_log="./ppo_driving_tensorboard/"
    )

    model.learn(
        total_timesteps=total_timesteps,
        callback=print_step_callback,
        progress_bar=True
    )

    save_path = "ppo_driving"
    logging.info(f"Attempting to save model to {os.path.abspath(save_path)}...")
    try:
        model.save(save_path)
        logging.info(f"Model successfully saved to {os.path.abspath(save_path)}")
    except Exception as e:
        logging.error(f"Failed to save model: {e}")
        raise

    env.close()
    logging.info("Environment closed, script completed.")
