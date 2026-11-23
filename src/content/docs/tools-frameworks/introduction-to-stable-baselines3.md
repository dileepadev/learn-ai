---
title: Introduction to Stable-Baselines3 - Reliable Reinforcement Learning Implementations
description: Learn how Stable-Baselines3 provides well-tested PyTorch implementations of PPO, SAC, DQN, and other algorithms on top of Gymnasium environments.
---

Stable-Baselines3 (SB3) is a library of reliable, well-documented implementations of deep reinforcement learning algorithms in PyTorch. Reinforcement learning results are notoriously sensitive to small implementation details, so having tested reference implementations lets you focus on your environment and problem instead of debugging an algorithm.

## Algorithms

SB3 includes the common model-free algorithms, with a consistent interface:

- **PPO** and **A2C**: on-policy policy-gradient methods. PPO is a strong, stable default.
- **DQN**: value-based, for discrete action spaces.
- **SAC**, **TD3**, and **DDPG**: off-policy actor-critic methods for continuous control.

The companion `sb3-contrib` package adds additional algorithms such as recurrent PPO and maskable PPO (for invalid-action masking).

## Training and Evaluating an Agent

```python
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

model = PPO("MlpPolicy", "CartPole-v1", verbose=1)
model.learn(total_timesteps=50_000)
model.save("ppo_cartpole")

mean_reward, std_reward = evaluate_policy(model, model.get_env(), n_eval_episodes=20)
print(f"reward: {mean_reward:.1f} +/- {std_reward:.1f}")
```

Environments follow the Gymnasium API, so you can plug in your own by implementing `reset` and `step` and declaring observation and action spaces. The `check_env` utility validates a custom environment before you spend time training on it.

## Useful Features

- **Policies**: `MlpPolicy` for vector observations, `CnnPolicy` for images, and `MultiInputPolicy` for dictionary observations.
- **Vectorized environments**: run many environment copies in parallel to collect experience faster and stabilize on-policy training.
- **Callbacks**: periodically evaluate, save the best checkpoint, or stop early when a reward threshold is reached.
- **Logging**: integrates with TensorBoard, and with experiment trackers such as [Weights & Biases](introduction-to-wandb).

## Practical Advice

Reinforcement learning is high-variance, so run several random seeds and report the spread rather than a single run. Normalizing observations and rewards (`VecNormalize`) often matters a great deal. Reward design affects what the agent learns, and agents readily exploit loopholes, as covered in [reward shaping](../reinforcement-learning/reward-shaping). SB3 favors clarity over raw speed, so for very large-scale training, JAX-based or distributed libraries may be a better fit, while SB3 is an excellent choice for learning, prototyping, and benchmarking.
