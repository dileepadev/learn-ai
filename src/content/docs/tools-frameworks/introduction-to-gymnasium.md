---
title: Introduction to Gymnasium - The Standard Interface for Reinforcement Learning Environments
description: Learn how Gymnasium defines the reset and step API, observation and action spaces, and wrappers that reinforcement learning algorithms and environments share.
---

Gymnasium is a Python library that defines a standard API for reinforcement learning (RL) environments, along with a collection of reference environments. It is the maintained successor to OpenAI Gym, now developed by the Farama Foundation. Having one interface means any compatible algorithm library, such as [Stable-Baselines3](introduction-to-stable-baselines3), can train on any compatible environment.

## The Interaction Loop

```python
import gymnasium as gym

env = gym.make("CartPole-v1")
obs, info = env.reset(seed=42)

done = False
total_reward = 0.0
while not done:
    action = env.action_space.sample()          # replace with a policy
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

env.close()
```

`reset` starts an episode and returns the first observation, and `step` applies an action and returns the next observation, a reward, and episode-ending flags.

## Terminated Versus Truncated

Gymnasium separates two kinds of episode end:

- **terminated**: the environment reached a real terminal state (the pole fell, the goal was reached).
- **truncated**: the episode was cut off by something outside the task, usually a time limit.

The distinction matters for learning. When bootstrapping value estimates, a terminal state has no future value, but a truncated one does, so treating time-limit cutoffs as true terminations biases value estimates.

## Spaces

Environments declare what observations and actions look like through **spaces**: `Discrete(n)`, `Box(low, high, shape)` for continuous values, `MultiDiscrete`, `Dict`, and `Tuple`. Algorithms inspect these to build appropriate networks and action distributions.

## Writing a Custom Environment

```python
import numpy as np
import gymnasium as gym
from gymnasium import spaces

class GridWalk(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Box(0, 9, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)       # 0 = left, 1 = right

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = 5
        return np.array([self.pos], dtype=np.float32), {}

    def step(self, action):
        self.pos += 1 if action == 1 else -1
        terminated = self.pos in (0, 9)
        reward = 1.0 if self.pos == 9 else 0.0
        return np.array([self.pos], dtype=np.float32), reward, terminated, False, {}
```

## Wrappers and Vectorization

Wrappers modify an environment without changing its code, for example to normalize observations, clip rewards, stack frames, or limit episode length. Vector environments run many copies in parallel to collect experience faster. Your reward function defines the behavior you get, so design it carefully, as discussed in [reward shaping](../reinforcement-learning/reward-shaping).
