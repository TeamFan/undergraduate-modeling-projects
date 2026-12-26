"""Partition GBM draws in units of independent samples."""
import numpy as np

from bs import merge, moments, simulate


def units(paths, antithetic, chunk):
    stride = 2 if antithetic else 1
    if paths % stride or paths < 2*stride:
        raise ValueError("at least two independent observations and complete pairs required")
    if chunk < stride:
        raise ValueError("chunk must fit a complete observation")
    return paths // stride, chunk // stride, stride


def work(paths, antithetic, chunk, rank, size, stream="rank"):
    """Yield (child stream index, physical paths) for each chunk on one rank."""
    count, capacity, stride = units(paths, antithetic, chunk)
    if not 0 <= rank < size:
        raise ValueError("rank outside communicator")
    if stream == "rank":
        share = count // size + int(rank < count % size)
        for first in range(0, share, capacity):
            yield rank, stride*min(capacity, share-first)
    elif stream == "block":
        blocks = (count+capacity-1)//capacity
        for i in range(rank, blocks, size):
            yield i, stride*min(capacity, count-i*capacity)
    else:
        raise ValueError("stream must be rank or block")


def simulate_rank(paths, antithetic, chunk, rank, size, seed, stream, **params):
    stats, child = {}, None
    for key, n in work(paths, antithetic, chunk, rank, size, stream):
        if key != child:
            rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(key,)))
            child = key
        stats = merge([stats, moments(simulate(rng, n, antithetic=antithetic, **params))])
    return stats
