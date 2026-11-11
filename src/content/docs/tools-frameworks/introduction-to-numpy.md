---
title: Introduction to NumPy - The Array Engine Behind Scientific Python
description: Learn how NumPy's ndarray, broadcasting, and vectorized operations form the numerical foundation that machine learning libraries are built on.
---

NumPy provides the `ndarray`, a fixed-type, multi-dimensional array stored in contiguous memory, along with fast operations over it. PyTorch tensors, pandas columns, scikit-learn inputs, and many other structures either are NumPy arrays or convert to and from them cheaply, which makes NumPy the common language of numerical Python.

## Why Arrays Instead of Lists

A Python list holds pointers to separate objects, while an `ndarray` holds raw values of one dtype side by side. Operations are executed in compiled loops over that contiguous memory, which is why array code is typically much faster than the equivalent Python loop.

```python
import numpy as np

x = np.arange(1_000_000, dtype=np.float32)
y = x * 2.0 + 1.0         # vectorized, no Python loop
total = y.sum()
```

## Shapes and Broadcasting

Broadcasting lets arrays of different shapes combine without copying data, by virtually stretching dimensions of size 1 (or missing leading dimensions) to match.

```python
X = np.random.default_rng(0).normal(size=(1000, 3))   # (1000, 3)
mean = X.mean(axis=0)                                  # (3,)
std = X.std(axis=0)                                    # (3,)
X_scaled = (X - mean) / std                            # (1000, 3) op (3,) broadcasts
```

Most bugs in array code are shape bugs, so checking `.shape` frequently, and keeping `keepdims=True` in mind for reductions, pays off.

## Linear Algebra and einsum

```python
A = np.random.rand(64, 128)
B = np.random.rand(128, 32)
C = A @ B                                  # matrix multiply
C2 = np.einsum("ij,jk->ik", A, B)          # same result, explicit index notation
```

`np.linalg` offers decompositions (SVD, eigendecomposition, QR) and solvers. `einsum` expresses contractions such as batched attention scores compactly, and the same notation carries over directly to PyTorch and JAX.

## Things to Know

- **Views versus copies.** Basic slicing returns a view that shares memory, so modifying it modifies the original. Fancy (integer or boolean array) indexing returns a copy.
- **Dtypes matter.** Mixing `float32` and `float64` silently upcasts and doubles memory, and integer overflow wraps around without raising an error.
- **Use the `Generator` API for randomness.** `np.random.default_rng(seed)` gives reproducible, statistically better streams than the legacy `np.random.seed` global state.

## Where It Fits

NumPy runs on the CPU and does not compute gradients, so deep learning uses frameworks like PyTorch or [JAX](introduction-to-jax) for GPU execution and autodiff. NumPy remains the standard tool for preprocessing, evaluation metrics, prototyping algorithms, and exchanging data between libraries.
