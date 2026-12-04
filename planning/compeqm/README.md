# Trajectory Stitching on OGBench PointMaze

EMS learns an energy over short trajectory segments, refines them conditioned on neighboring overlaps, and stitches them into a plan. This code follows [CompDiffuser](https://github.com/devinluo27/comp_diffuser_release), using its fixed evaluation problems and OGBench fork.

## Setup

From the EMS repository root, use a Python 3.10 environment with CUDA-enabled PyTorch:

```bash
cd planning/compeqm
pip install -r requirements.txt
python download_data.py
```

Data are cached in `~/.ogbench/data`. To download one maze, use `python download_data.py --mazes medium`. The three evaluation sets are included in `problems/`.

## Training

Train a separate model for each maze:

```bash
./run.sh train medium
./run.sh train large
./run.sh train giant
```

Defaults use Adam, learning rate `0.0002`, batch size `128`, target scale `8`, and EMA weights. Contrastive supervision is disabled. The default update counts match the final checkpoints used in the paper; these runs were stopped before the originally planned training budgets.

| Setting | Medium | Large | Giant |
| --- | ---: | ---: | ---: |
| Training updates | 1,132,000 | 1,028,000 | 1,004,000 |
| Initial segments | 3 | 6 | 8 |
| Overlap guidance | 1 | 0.5 | 1 |
| Maximum replans | 0 | 0 | 10 |

Checkpoints are saved every 4,000 updates and at completion to `logs/pointmaze-<size>-stitch-v0/seed-0/latest.pt`. They contain model, EMA, optimizer, and RNG states. Resume with the same training settings; `--steps` is the total update count:

```bash
./run.sh train medium --resume
./run.sh train medium --resume --steps 2000000
```

Use `--microbatch 64` if a full batch does not fit in GPU memory. To change another setting, pass the corresponding Python option, such as `--seed 1`, `--target-scale 8`, or `--out logs/my-run`. Run `python train.py --help` for all options.

## Evaluation

Evaluate each maze's EMA checkpoint:

```bash
./run.sh eval medium
./run.sh eval large
./run.sh eval giant
```

Defaults use planner seed `0`, 100 fixed problems, 40 candidates, 50 GD sweeps, and step size `0.01`. Segment counts and guidance follow the table above. Candidates are selected by overlap mismatch, not energy. The controller has a 1,000-step limit; Giant can replan up to ten times.

Results are written to a timestamped JSON file in the checkpoint's `eval/` directory. The final `EVAL_REPORT` includes success rate, settings, and successes by task. The paper reports 100%, 70%, and 8% for Medium, Large, and Giant from one training seed and one planner seed. Retraining and hardware differences can change these results.

```bash
# Use a checkpoint saved in another directory.
./run.sh eval large --checkpoint logs/my-run/latest.pt

# Evaluate more planner seeds using the same trained model.
./run.sh eval medium --seed 0 1 2 3 4

# Optionally save rollout videos and trajectory plots.
./run.sh eval medium --save-media
```

On headless Linux, the evaluator tries EGL and then OSMesa. If neither is available, install `libosmesa6` and run with `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa`. The pinned OGBench fork is required for the evaluation API.

`run.sh` is only a shortcut. For example, `./run.sh eval large` is equivalent to `python eval.py --env pointmaze-large-stitch-v0`. Use `python eval.py --help` for all options.
