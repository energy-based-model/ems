"""Plot planned and executed PointMaze trajectories."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def save_grid(path, env, trajectories, *, titles=None, goals=None, columns=5):
    """Draw world-space XY paths in the release renderer's row/column frame."""
    from ogbench.luo_utils.d4rl_m2d_const import get_str_maze_spec

    rows = get_str_maze_spec(env).split('\\')
    walls = np.array([[cell == '#' for cell in row] for row in rows])[1:-1, 1:-1]
    nx, ny = walls.shape
    nrows = (len(trajectories) + columns - 1) // columns
    # The reference renderer puts maze row (world y) on the horizontal axis.
    extent = (0.5, nx + 0.5, 0.5, ny + 0.5)
    fig, axes = plt.subplots(nrows, columns, squeeze=False, figsize=(columns * 3, nrows * 3 * ny / nx))
    try:
        for i, ax in enumerate(axes.flat):
            if i >= len(trajectories) or trajectories[i] is None:
                ax.set_visible(False)
                continue
            points = trajectories[i][..., ::-1] / 4 + 1
            ax.imshow(walls.T, origin='lower', extent=extent, interpolation='nearest',
                      cmap=ListedColormap(['lightgray', 'black']), vmin=0, vmax=1)
            ax.set_xticks(np.arange(nx) + 0.5)
            ax.set_yticks(np.arange(ny) + 0.5)
            ax.tick_params(length=0, labelbottom=False, labelleft=False)
            ax.grid(color='white', linewidth=0.5, alpha=0.65)
            ax.scatter(*points.T, c=np.arange(len(points)), cmap='Reds', s=8, zorder=3)
            ax.scatter(*points[0], c='black', marker='o', s=24, edgecolors='white', zorder=5)
            goal = points[-1] if goals is None else goals[i][::-1] / 4 + 1
            ax.scatter(*goal, c='black', marker='*', s=64, edgecolors='white', zorder=6)
            if titles is not None:
                ax.set_title(titles[i], fontsize=9, pad=2)
            ax.set(xlim=extent[:2], ylim=extent[2:])
        fig.subplots_adjust(left=0.006, right=0.994, bottom=0.006, top=0.93 if titles else 0.994,
                            wspace=0.045, hspace=0.15 if titles else 0.045)
        fig.savefig(path, dpi=120)
    finally:
        plt.close(fig)

