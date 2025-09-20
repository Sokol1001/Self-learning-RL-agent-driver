import cv2
from driving_env import DrivingEnv
from stable_baselines3 import PPO

env = DrivingEnv()
model = PPO.load("ppo_driving", env=env)

obs, _ = env.reset()
while True:
    action, _ = model.predict(obs)
    obs, reward, done, truncated, info = env.step(action)
    print(f"Action: {action}, Reward: {reward}, Done: {done}")

    cv2.imshow("Game", obs)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if done:
        obs, _ = env.reset()

env.close()
cv2.destroyAllWindows()
