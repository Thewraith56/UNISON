"""Evaluation protocol (paper Sec. 6): 5 environments x 10 navigation tasks x 3 trials.

Environments and tasks are generated from fixed seeds so every configuration is evaluated on
exactly the same layouts and start/goal sets. Trials differ only in the controller's random
seed (used by the exploration sampler)."""
from __future__ import annotations

import numpy as np

from .env import generate_world, sample_task

ENV_SEED0, TASK_SEED0, TRIAL_SEED0 = 1000, 2000, 3000  # evaluation seeds (dev 90000+, expert 50000+)


def episodes(cfg):
    ev = cfg["eval"]
    for e in range(ev["n_envs"]):
        world = generate_world(np.random.default_rng(ENV_SEED0 + e), cfg["world"])
        for k in range(ev["n_tasks"]):
            rng = np.random.default_rng(TASK_SEED0 + 100 * e + k)
            S, G, L = sample_task(rng, world, cfg["n_agents"], cfg["task"], cfg["agent"]["radius"])
            for tr in range(ev["n_trials"]):
                yield dict(env=e, task=k, trial=tr, world=world, S=S, G=G, L=L,
                           seed=TRIAL_SEED0 + 10000 * e + 100 * k + tr)
