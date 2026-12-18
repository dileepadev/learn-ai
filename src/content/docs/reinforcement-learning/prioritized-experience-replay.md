---
title: Prioritized Experience Replay - Learning More from Surprising Transitions
description: Learn how prioritized replay samples transitions by TD error, why importance-sampling weights correct the bias, and how to choose the main settings.
---

Off-policy agents such as DQN store past experience in a replay buffer and learn from random samples of it. Uniform sampling treats every memory as equally useful. **Prioritized experience replay** (PER), introduced in 2015, samples the transitions with the most left to teach more often.

## Measuring Usefulness

PER uses the size of the **temporal-difference (TD) error**, which is the gap between what the agent predicted and what it then observed. A large error means that the agent was surprised, so there is probably something to learn. This helps most when rewards are rare, since the few rewarding transitions would seldom be picked by uniform sampling.

The priority of a transition is its absolute TD error plus a small constant, so that no transition has zero probability:

```text
priority_i    = |td_error_i| + epsilon
probability_i = priority_i ^ alpha / sum over j of (priority_j ^ alpha)
```

`alpha` controls how strong the effect is. At 0, sampling is uniform. At 1, it is fully proportional to priority.

## Correcting the Bias

Replaying some transitions more often changes the distribution the agent learns from, which biases its value estimates. Importance-sampling weights reduce the update for transitions that are sampled often:

```text
weight_i = (1 / (N * probability_i)) ^ beta, then divided by the largest weight in the batch
```

`beta` usually starts around 0.4 and rises to 1 by the end of training, because an unbiased update matters most near convergence.

## A Minimal Version

```python
import numpy as np

class PrioritizedReplay:
    def __init__(self, capacity, alpha=0.6, eps=1e-5, seed=0):
        self.capacity, self.alpha, self.eps = capacity, alpha, eps
        self.data, self.next = [], 0
        self.priorities = np.zeros(capacity)
        self.rng = np.random.default_rng(seed)

    def add(self, transition):
        # New transitions get the highest priority, so each is likely to be seen soon
        priority = self.priorities.max() if self.data else 1.0
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            self.data[self.next] = transition
        self.priorities[self.next] = priority
        self.next = (self.next + 1) % self.capacity

    def sample(self, batch_size, beta=0.4):
        scaled = self.priorities[:len(self.data)] ** self.alpha
        probs = scaled / scaled.sum()
        idx = self.rng.choice(len(self.data), batch_size, p=probs)
        weights = (len(self.data) * probs[idx]) ** -beta
        return idx, [self.data[i] for i in idx], weights / weights.max()

    def update(self, idx, td_errors):
        self.priorities[idx] = np.abs(td_errors) + self.eps
```

Multiply each sample's loss by its weight, then call `update` with the new TD errors. This version scans every priority for each sample. Real implementations use a **sum tree**, which samples and updates in logarithmic time.

## Limitations

- **Noise looks like surprise.** With random rewards, TD errors stay large even when nothing can be learned, and PER keeps returning to those transitions.
- **Stale priorities.** A priority is only refreshed when its transition is sampled, so most are out of date.
- **More settings** to tune, and more code to get wrong. Forgetting the weights is a common bug.

Start with uniform replay, and add PER when rewards are sparse or learning is slow.

## Related Topics

See [deep Q-networks](deep-q-networks-dqn) for the algorithm PER was built for, [temporal-difference learning](temporal-difference-learning) for the error it uses, and [hindsight experience replay](hindsight-experience-replay-her) for another answer to sparse rewards.
