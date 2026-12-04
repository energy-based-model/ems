"""The regular OGBench transition stream, first-state padding, and limits scaling."""
from pathlib import Path

import numpy as np
import torch

from model import HORIZON

ENVS = tuple(f'pointmaze-{size}-stitch-v0' for size in ('medium', 'large', 'giant'))
PADDED = 264


class Windows:
    def __init__(self, env, directory, device='cpu'):
        self.env = env
        directory = Path(directory).expanduser()
        path = directory / f'{env}.npz'
        if not path.exists():
            from ogbench import download_datasets
            download_datasets([env], dataset_dir=str(directory))
        with np.load(path) as raw:
            terminals = raw['terminals'].reshape(-1)
            ends = np.flatnonzero(terminals)
            if not len(ends) or ends[-1] != len(terminals) - 1:
                raise ValueError('Expected complete episodes ending in terminal-only observations')
            starts = np.r_[0, ends[:-1] + 1]
            lengths = ends - starts
            if np.any(lengths < 1) or np.any(lengths > PADDED):
                raise ValueError('Unexpected PointMaze stitch episode length')
            obs = raw['observations'][:, :2].astype(np.float32, copy=False)
            # The raw NPZ includes one final observation without a corresponding action.
            # Like OGBench regular mode, exclude that row before fitting the limits.
            valid = obs[terminals == 0]
            lower, upper = valid.min(axis=0), valid.max(axis=0)
            if not np.all(upper > lower):
                raise ValueError('Each XY dimension needs a nonzero training range')
            self.limits = torch.from_numpy(np.stack((lower, upper)))
            positions = starts[:, None] + np.maximum(
                0, np.arange(PADDED)[None, :] - (PADDED - lengths[:, None]))
            episodes = 2 * ((obs[positions] - lower) / (upper - lower)) - 1
        self.episodes = torch.from_numpy(episodes).to(device)
        self.starts_per_episode = PADDED - HORIZON + 1
        self.offsets = torch.arange(HORIZON, device=device)

    def __len__(self):
        return len(self.episodes) * self.starts_per_episode

    def batch(self, indices):
        indices = indices.to(self.episodes.device)
        episode = indices // self.starts_per_episode
        start = indices % self.starts_per_episode
        return self.episodes[episode[:, None], start[:, None] + self.offsets]
