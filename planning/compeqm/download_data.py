"""Download the OGBench PointMaze training and validation splits."""
import argparse
import os
from pathlib import Path

from ogbench import download_datasets


def main():
    mazes = ('medium', 'large', 'giant')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mazes', nargs='+', choices=mazes, default=mazes)
    parser.add_argument('--data-dir', type=Path, default=os.environ.get('DATA_DIR', '~/.ogbench/data'))
    args = parser.parse_args()
    directory = args.data_dir.expanduser()
    names = [f'pointmaze-{size}-stitch-v0' for size in args.mazes]
    download_datasets(names, dataset_dir=str(directory))
    for name in names:
        print(f'{name} training and validation splits ready in {directory}')


if __name__ == '__main__':
    main()
