"""A small numpy multilayer perceptron with Adam (no deep learning framework needed)."""
import numpy as np


class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.standard_normal((a, b)) * np.sqrt(2.0 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0
        self.mu = None
        self.sd = None

    def set_scaling(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-8

    def forward(self, X):
        h = (X - self.mu) / self.sd
        self.cache = [h]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = np.tanh(z) if i < len(self.W) - 1 else z
            self.cache.append(h)
        return h

    def backward(self, dout, lr=1e-3, wd=0.0):
        grads_W, grads_b = [], []
        d = dout
        for i in reversed(range(len(self.W))):
            h_in = self.cache[i]
            grads_W.insert(0, h_in.T @ d + wd * self.W[i])
            grads_b.insert(0, d.sum(0))
            if i > 0:
                d = (d @ self.W[i].T) * (1 - self.cache[i] ** 2)
        self.t += 1
        params = self.W + self.b
        grads = grads_W + grads_b
        for k, (p, g) in enumerate(zip(params, grads)):
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * g * g
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
