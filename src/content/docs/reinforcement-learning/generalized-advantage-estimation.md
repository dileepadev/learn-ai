---
title: Generalized Advantage Estimation (GAE) - Balancing Bias and Variance
description: Learn how GAE blends short- and long-horizon advantage estimates with one parameter, how to compute it in a single backward pass, and how to set lambda.
---

Policy gradient methods need to know whether an action was better or worse than usual in its situation. That quantity is the **advantage**. It cannot be observed directly, so it has to be estimated, and the quality of the estimate strongly affects how stable training is. **Generalized Advantage Estimation** (GAE) is the standard way to do it in PPO and similar algorithms.

## The Trade-Off

There are two simple ways to estimate the advantage:

- **One step ahead**: compare the reward plus the value of the next state with the value of the current state. This has low variance, but it is biased whenever the value network is wrong, which it always is early in training.
- **The full return**: add up all the real rewards until the end of the episode and subtract the value of the current state. This does not depend on later value estimates, but it is very noisy, because it includes the luck of every later step.

GAE blends every horizon between these two, with weights that shrink as the horizon grows.

## The Formula

GAE is built from one-step errors:

```text
delta_t     = reward_t + gamma * value(state_t+1) - value(state_t)
advantage_t = delta_t + gamma * lambda * advantage_t+1
```

- With `lambda = 0`, only the one-step error is left: low variance, more bias.
- With `lambda = 1`, the sum becomes the full return minus the value: little bias, high variance.

`gamma` describes how much the task values future rewards. `lambda` only controls the quality of the estimate.

## Computing It

The second line refers to the next step, so one backward pass is enough.

```python
import numpy as np

def gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    advantages = np.zeros(len(rewards))
    running, next_value = 0.0, last_value
    for t in reversed(range(len(rewards))):
        alive = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * alive - values[t]
        running = delta + gamma * lam * alive * running
        advantages[t] = running
        next_value = values[t]
    return advantages, advantages + np.asarray(values)

adv, returns = gae([0, 0, 1], [0.2, 0.4, 0.7], [0, 0, 1], last_value=0.0)
print(adv.round(3))
```

The second result, advantages plus values, is the usual training target for the value network.

## Details That Matter

- **Stop at episode ends.** `dones` prevents rewards from one episode leaking into the previous one.
- **Time limits are not real endings.** If an episode was cut off by a step limit, use the value of the final state instead of zero, or the agent learns that the world ends there.
- **Normalize advantages** within each batch. Most PPO implementations do this to keep the size of updates steady.
- **Don't send gradients** through the advantages. They are fixed targets for the policy update.

## Choosing Lambda

Values from 0.9 to 0.97 are common, and 0.95 is a widely used default. Lower it if training is very noisy, and raise it if the value network is unreliable.

## Related Topics

See [proximal policy optimization](proximal-policy-optimization) for the algorithm that uses it most, [advantage actor-critic](advantage-actor-critic-a2c-a3c) for the idea of an advantage, and [eligibility traces](eligibility-traces-in-reinforcement-learning) for the closely related use of lambda in value learning.
