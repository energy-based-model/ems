"""Save optional videos and plots of PointMaze rollouts."""
import imageio.v2 as imageio
import numpy as np

from plotting import save_grid


class EpisodeRecording:
    def __init__(self, directory, index, start):
        self.directory = directory
        self.index = index
        self.plans = []
        self.actual = [start.copy()]
        self.waypoints = []
        directory.mkdir(parents=True, exist_ok=True)
        self.video = directory / f'ep{index}.mp4'

    def __enter__(self):
        self.writer = imageio.get_writer(self.video, format='FFMPEG', fps=120, macro_block_size=2)
        return self

    def __exit__(self, *exc):
        self.writer.close()

    def record_step(self, frame, waypoint, obs):
        if not self.waypoints:
            for _ in range(10):
                self.writer.append_data(frame)
        self.writer.append_data(frame)
        self.waypoints.append(waypoint.copy())
        self.actual.append(obs.copy())

    def finish(self, env_name, goal, result):
        success = result['success']
        self.video.rename(self.directory / f'ep{self.index}_{success}.mp4')
        save_grid(self.directory / f'ep{self.index}_allpred.png', env_name, self.plans,
                  columns=min(5, len(self.plans)))
        # The release overwrites its fused path at each replan and pads the tail
        # with the last waypoint. Repeated tail points add no path geometry.
        last_start = result['plans'][-1]['step']
        prefix = np.asarray(self.waypoints[:last_start]).reshape(-1, 2)
        fused = np.concatenate((prefix, self.plans[-1]))
        return self.index, success, goal, np.asarray(self.actual), fused


def save_comparison(directory, env_name, episodes):
    """Alternate a row of executed paths with the corresponding row of fused plans."""
    paths, titles, goals = [], [], []
    columns = min(5, len(episodes))
    for offset in range(0, len(episodes), columns):
        row = episodes[offset:offset + columns]
        for kind in ('Executed', 'Planned'):
            for index, success, goal, actual, fused in row:
                paths.append(actual if kind == 'Executed' else fused)
                titles.append(f'{kind} {index} · {"success" if success else "failure"}')
                goals.append(goal)
            padding = columns - len(row)
            paths.extend([None] * padding)
            titles.extend([''] * padding)
            goals.extend([None] * padding)
    directory.mkdir(parents=True, exist_ok=True)
    save_grid(directory / f'ep{episodes[0][0]}-{episodes[-1][0]}_executed_planned.png',
              env_name, paths, titles=titles, goals=goals, columns=columns)
