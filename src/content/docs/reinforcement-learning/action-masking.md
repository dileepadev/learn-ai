---
title: Action Masking in Reinforcement Learning - Handling Invalid Actions
description: Learn how to stop a reinforcement learning agent from choosing impossible actions by masking logits, and why it usually beats penalties for invalid moves.
---

In many problems, not every action is possible all the time. A chess piece can't move through another, a warehouse robot can't pick up an item that isn't there, and a scheduler can't assign a machine that is already busy. **Action masking** removes the impossible choices before the agent picks one.

## The Alternatives

- **Penalize invalid actions.** The agent has to discover each rule by breaking it. This is slow when most actions are invalid, and the size of the penalty becomes one more thing to tune.
- **Ignore invalid actions**, or replace them with a default. The agent then gets confusing feedback, since what it chose isn't what happened.
- **Mask them.** The rules are already known, so give them to the agent directly.

## How It Works

A policy network outputs one raw score, or logit, per action. Masking sets the logits of invalid actions to a very large negative number before the softmax, so their probability becomes zero and the valid actions share the rest.

```python
import numpy as np

def masked_policy(logits, valid):
    if not np.any(valid):
        raise ValueError("At least one action must be valid")
    masked = np.where(valid, logits, -np.inf)
    exp = np.exp(masked - masked.max())
    return exp / exp.sum()

logits = np.array([2.0, 1.0, 0.5, 3.0])
valid = np.array([True, True, False, False])
print(masked_policy(logits, valid).round(3))  # [0.731 0.269 0.    0.   ]
```

Action 3 had the highest score, but it isn't allowed, so it can never be sampled.

For value-based methods such as DQN, apply the mask when taking the maximum over Q-values. Do this both when choosing an action and when computing the target for the next state. Forgetting the second one is a common bug, because the target can then be based on an action that is impossible.

## Getting It Right in Policy Gradient Methods

- **Store the mask** with each transition, and apply the same mask during the update. If the probabilities are recomputed without it, they no longer match the policy that collected the data.
- **Compute entropy over valid actions only**, or the exploration bonus is distorted.
- **Expose the mask from the environment**, since that is where the rules are.

In the Stable-Baselines3 family, the `sb3-contrib` package provides a masked version of PPO.

## Limits

- The mask must be **correct**. If it hides a good action, the agent can never learn to use it.
- It fits **discrete** actions best. Continuous actions usually need clipping or projection onto the allowed range.
- The rules must be **known**. When limits are uncertain or only discovered by acting, safe reinforcement learning methods are a better match.
- An agent trained with a mask hasn't learned the rules, so it needs the mask **in deployment** too.

Use masks for what is impossible, not for what you think is unwise. Hiding actions that are merely bad stops the agent from finding out when they are good.

## Related Topics

See [proximal policy optimization](proximal-policy-optimization) and [deep Q-networks](deep-q-networks-dqn) for algorithms that can use masks, [safe reinforcement learning](safe-reinforcement-learning) for softer limits, and [reward shaping](reward-shaping) for guiding the agent through rewards.
