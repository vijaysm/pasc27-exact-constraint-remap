"""Shared experiment setup: training and test mesh pairs, field sets."""
import numpy as np
from remap_core import *

SEED = 12345


def build_meshes(quad):
    rng = np.random.default_rng(SEED)
    rot = lambda pts: pts @ random_rotation(rng).T
    train = {
        "cs12": cubed(12), "cs16": rot(cubed(16)), "cs22": rot(cubed(22)),
        "ll24": latlon(24, 48), "ll36": rot(latlon(36, 72)),
        "ico4": icosahedral(4), "ico4r": rot(icosahedral(4)),
        "fib1200": fibonacci(1200), "fib3000": rot(fibonacci(3000)),
    }
    test = {  # families never seen in training: jittered Voronoi and variable resolution
        "jit2500": jittered(2500, 1), "jit6000": jittered(6000, 2),
        "vr4000": variable_resolution(4000, (0.3, -0.8, 0.5), 4.0, 3),
        "cs20": rot(cubed(20)), "ll30": rot(latlon(30, 60)),
    }
    M = {k: Mesh(v, quad, k) for k, v in {**train, **test}.items()}
    return M, list(train), list(test)


TRAIN_PAIRS = [("cs12", "ll36"), ("ll36", "cs12"), ("cs16", "ico4"), ("ico4", "cs16"),
               ("fib1200", "cs22"), ("cs22", "fib1200"), ("ll24", "fib3000"), ("fib3000", "ll24"),
               ("ico4r", "ll24"), ("cs22", "ico4r"), ("fib3000", "cs16"), ("ll36", "fib1200")]

TEST_PAIRS = [("jit2500", "vr4000"), ("vr4000", "jit2500"), ("cs20", "jit6000"), ("jit6000", "ll30")]


def field_set(quad, n_random, seed):
    rng = np.random.default_rng(seed)
    return [random_field(rng)(quad.p) for _ in range(n_random)]
