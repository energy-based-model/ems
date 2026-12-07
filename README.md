# Unifying Reasoning and Planning through Energy Minimization

Code for *Unifying Reasoning and Planning through Energy Minimization* (NeurIPS 2026).

[Project website](https://energy-based-model.github.io/ems/) · [arXiv](https://arxiv.org/abs/2612.07853) · [PDF](https://arxiv.org/pdf/2612.07853)

## Setup

The code was run with Python 3.10. Each part has its own requirements. Install the requirements for the part you want to run; use a separate environment for PointMaze, which pins its simulator dependencies:

```bash
pip install -r reasoning/requirements.txt
pip install -r planning/ired-eqm/requirements.txt
pip install -r planning/compeqm/requirements.txt
```

## Reasoning

Run every command from the `reasoning/` directory:

```bash
cd reasoning
```

### Data

All reasoning data come from [Oarga & Du (2025)](https://github.com/alexOarga/compositional_reasoning). Clone their repository first:

```bash
git clone https://github.com/alexOarga/compositional_reasoning.git
```

**Graph coloring and N-Queens** are in the repository:

```bash
mkdir -p data/coloring data/nqueens
cp compositional_reasoning/comp_reasoning/data/random_graphs/*.graph data/coloring/
cp compositional_reasoning/comp_reasoning/data/nqueens/*.txt data/nqueens/
```

**3-SAT:** download the data from [this link](https://drive.google.com/file/d/1FGPS0Ox4lOp5UCaFRqwfVTy2SvtqOAuQ/view?usp=sharing) (from their README), and put its `train/`, `valid/`, and `test/` folders in `data/sat/`. The test formulas should end up in `data/sat/test/uf20-91/`.

**Crosswords:** download the precomputed clue embeddings from [this link](https://drive.google.com/file/d/1_YteXjmiRs4T4GhBJgHCZaL7y279IRvI/view?usp=sharing) (from their README), and put `train.pkl`, `valid.pkl`, and `test.pkl` in `data/crossword/`. Then copy the puzzles:

```bash
cp compositional_reasoning/comp_reasoning/data/crosswords_qa/mini0505.json data/crossword/
```

The finished layout:

```
data/
├── coloring/    *.graph
├── nqueens/     {N}_queens_{train,valid,test}.txt
├── sat/         train/  valid/  test/uf20-91/
└── crossword/   train.pkl  valid.pkl  test.pkl  mini0505.json
```

### Training and Evaluation

Each task has a `train_<task>.py` and an `eval_<task>.py`. Checkpoints are saved to `checkpoints/`.

```bash
# Graph coloring
python train_coloring.py
python eval_coloring.py

# N-Queens
python train_nqueens.py
python eval_nqueens.py

# 3-SAT (seeds 0, 13, 42)
python train_sat.py --seed 0
python eval_sat.py --seed 0

# Crosswords
python train_crossword.py
python eval_crossword.py
```

### Settings

All training and search settings for a task (model size, λ, β, epochs, search method, candidates, refinement steps, step size, data paths) live in `configs/<task>_config.py`. The defaults follow the reported configurations, except N-Queens uses our retrained 8-Queens settings (λ = 12, 256 candidates). To change a setting, edit the config file or override the field from the command line:

```bash
python train_nqueens.py --n_queen 9
python eval_nqueens.py --n_queen 9 --num_particles 1024
python eval_sat.py --seed 13
```

N-Queens requires a separately trained checkpoint for each board size. Results can vary with training randomness and hardware. Changing refinement steps (`--sampling_steps`) or candidates (`--num_particles`) changes the inference budget and does not guarantee an improvement.

## Planning

### Shortest Path

Starting from the EMS repository root, run shortest-path commands from `planning/ired-eqm/`:

```bash
cd planning/ired-eqm
```

#### Data

The graphs are generated locally with IRED's generator (15-node graphs for training, 25-node graphs for generalization):

```bash
python gen_planning_dataset.py shortest-path-15 --size 100000
python gen_planning_dataset.py shortest-path-25 --size 10000
```

#### Training and Evaluation

```bash
python train.py
python infer.py --ckpt results/ds_shortest-path-15-1d/model_gnn-conv-1d-v2_eqm_lam1.0_bs512/model-90.pt
```

The defaults are the paper's settings. Training evaluates on both graph sizes as IRED does and saves a checkpoint every 1,000 updates; the paper uses `model-90.pt`. `first_action_accuracy_2` is the reported metric.

`infer.py` seeds the starting noise (`--seed`, default 0), so repeated runs on the same machine give the same numbers. To try other starting noise:

```bash
python infer.py --ckpt <checkpoint> --seed 1
```

Results can differ from the paper. The training-time evaluation does not seed its starting noise, and each evaluation scores 1,408 graphs per graph size, so different starting noise changes which minimum some graphs end in. The graph generator is not seeded either, so each generated dataset has different graphs, and results can also vary with the GPU.

`infer.py` also evaluates the final energy of each candidate for selection, even with one candidate. Its printed model-evaluation count covers refinement only: the default uses 110 refinement evaluations plus one final scoring evaluation per candidate.

### Trajectory Stitching (OGBench PointMaze)

Starting from the EMS repository root:

```bash
cd planning/compeqm
python download_data.py
./run.sh train medium
./run.sh eval medium
```

Replace `medium` with `large` or `giant` to run the other mazes. Defaults use the final paper settings, including maze-specific guidance. See the [PointMaze README](planning/compeqm/README.md) for setup, checkpoint paths, resuming training, and optional rollout videos.

## Acknowledgements

The reasoning task data, encodings, and evaluation protocols follow [Oarga & Du (2025)](https://arxiv.org/abs/2510.20607). The crossword puzzles are from Tree of Thoughts (Yao et al., 2023). The 3-SAT test formulas are from SATLIB.

The shortest-path code builds on [IRED](https://github.com/yilundu/ired_code_release) (Du et al., 2024), including its graph generator, backbone, negatives, training loop, and evaluation metrics. IRED's training loop derives from [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch) by Phil Wang, released under the MIT License (`planning/ired-eqm/LICENSE`).

The PointMaze implementation follows CompDiffuser's architecture, data processing, trajectory stitching, and rollout protocol. The fixed evaluation problems and upstream license are included in `planning/compeqm/`. [CompDiffuser](https://github.com/devinluo27/comp_diffuser_release) · [OGBench](https://github.com/seohongpark/ogbench)

## Citation

```bibtex
@inproceedings{rodriguez2026ems,
  title     = {Unifying Reasoning and Planning through Energy Minimization},
  author    = {Rodriguez, Adrian and Kim, Angelica and Guo, Yunhui and Du, Yilun},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
