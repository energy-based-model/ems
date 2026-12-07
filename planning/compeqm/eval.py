"""Evaluate EMA plans on CompDiffuser's fixed OGBench PointMaze problems."""
import argparse
import json
import math
from contextlib import nullcontext
from datetime import datetime
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch

from dataset import ENVS
from model import ChunkEnergy
from planner import DEFAULT_CANDIDATES, plan

SIZES = {'medium': (3, 0, 'Me'), 'large': (6, 0, 'Lg'), 'giant': (8, 10, 'Gi')}


def configure_renderer(device):
    if not sys.platform.startswith('linux'):
        return
    requested = os.environ.get('MUJOCO_GL') or os.environ.get('PYOPENGL_PLATFORM')
    if requested and requested not in ('egl', 'osmesa'):
        return  # Leave explicitly configured window-system backends to MuJoCo.
    if not requested and os.environ.get('DISPLAY') and torch.device(device).type != 'cuda':
        return

    # The fork renders once to initialize its camera, even for XY observations.
    # PyOpenGL fixes its platform on import. Probe in fresh interpreters so a
    # failed EGL import cannot poison the software-rendering fallback.
    failures = []
    for backend in ([requested] if requested else ['egl', 'osmesa']):
        config = {'MUJOCO_GL': backend, 'PYOPENGL_PLATFORM': backend}
        probe = subprocess.run(
            [sys.executable, '-c', 'import mujoco; c = mujoco.GLContext(16, 16); c.make_current(); c.free()'],
            env={**os.environ, **config}, capture_output=True, text=True,
        )
        if probe.returncode == 0:
            os.environ.update(config)
            print(f'MuJoCo camera backend: {backend}', flush=True)
            return
        failures.append(f'{backend} (exit {probe.returncode}): {probe.stderr.strip()}')
    raise SystemExit('\n'.join(failures) + '\nCould not initialize headless rendering. On Ubuntu, '
                     'install libosmesa6 and run MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python eval.py --env <maze>')


def rollout(env, start, goal, make_plan, count, max_replans, recording=None):
    env.reset()
    env.set_xy_with_0vel(start)
    env.set_goal(goal_xy=goal.copy())
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    obs = env.get_ob()
    env.set_start_marker(obs[:2])
    calls = []
    first_success = None
    reward_sum = 0.0
    for step in range(1000):
        replan = False
        if step:
            elapsed = step - plan_start
            missed = np.linalg.norm(obs - waypoint) > 1
            expired = elapsed > len(path) + 150
            replan = len(calls) <= max_replans and (missed or expired)
            if replan:
                # The ten-waypoint allowance is the Giant preset's m_2 rule.
                count = max(1, math.ceil((1 - max(0, elapsed - 10) / len(path)) * count))
        if step == 0 or replan:
            before = perf_counter()
            path, search_seconds = make_plan(obs, goal, count)
            calls.append({'step': step, 'chunks': count, 'seconds': perf_counter() - before,
                          'search_seconds': search_seconds})
            if not np.isfinite(path).all():
                raise FloatingPointError(f'Planner returned a nonfinite waypoint at rollout step {step}')
            if recording is not None:
                recording.plans.append(path)
            plan_start = step
        waypoint = path[min(step - plan_start, len(path) - 1)]
        env.set_subgoal_waypnt(waypoint)
        action = (waypoint - obs) * 5
        # LimitsNormalizer.unnormalize with the released action limits of [-1,1].
        if np.abs(action).max() > 1.0001:
            action = np.clip(action, -1, 1)
        obs, reward, _, _, info = env.step(action)
        if recording is not None:
            recording.record_step(env.render(), waypoint, obs)
        reward_sum += reward
        if info['success'] and first_success is None:
            first_success = step
        if first_success is not None and step - first_success == 29:
            break
    return dict(success=first_success is not None, steps=step + 1, reward=float(reward_sum),
                replans=len(calls) - 1, plans=calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=ENVS, required=True)
    parser.add_argument('--checkpoint', type=Path, help='default: logs/<env>/seed-0/latest.pt')
    parser.add_argument('--seed', type=int, nargs='+', default=[0], help='planner seed(s)')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--chunks', type=int, help='default: 3/6/8 for Medium/Large/Giant')
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--candidates', type=int, default=DEFAULT_CANDIDATES,
                        help='independent trajectories refined per plan and replan')
    parser.add_argument('--step-size', type=float, default=0.01)
    parser.add_argument('--guidance', type=float, help='default: 0.5 for Large, 1 for Medium/Giant')
    parser.add_argument('--out', type=Path, help='output JSON path')
    parser.add_argument('--save-media', action='store_true', help='also save rollout videos and trajectory plots')
    args = parser.parse_args()
    size = args.env.split('-')[1]
    if args.guidance is None:
        args.guidance = 0.5 if size == 'large' else 1.0
    count, max_replans, suffix = SIZES[size]
    if args.chunks is not None:
        count = args.chunks
    if min(args.steps, args.step_size, count, args.candidates) <= 0:
        parser.error('search sizes, candidate count and step size must be positive')
    if not 1 <= args.episodes <= 100 or len(set(args.seed)) != len(args.seed):
        parser.error('use 1 to 100 episodes and distinct seeds')
    configure_renderer(args.device)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    path = args.checkpoint or Path('logs') / args.env / 'seed-0' / 'latest.pt'
    ckpt = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if ckpt['settings']['env'] != args.env:
        parser.error('checkpoint and evaluation maze differ')
    model = ChunkEnergy(dropout=ckpt['settings'].get('dropout', 0.0)).eval().requires_grad_(False)
    model.load_state_dict(ckpt['ema'])
    model.to(args.device)
    limits = ckpt['limits'].to(args.device)
    settings, step = ckpt['settings'], ckpt['step']
    del ckpt
    target_scale = settings.get('target_scale')
    print(f'{args.env} at update {step}: {args.candidates} candidates, {args.steps} GD sweeps, '
          f'{count} initial chunks, lambda {target_scale}, guidance {args.guidance:g}, '
          f'step size {args.step_size:g}', flush=True)
    problems = Path(__file__).parent / 'problems' / f'ogb_pointM_{suffix}_ev_prob_numEp20_eSdSt0.hdf5'
    with h5py.File(problems) as f:
        starts, goals = f['start_state'][:], f['goal_pos'][:]
        if f.attrs['dataset_name'] != args.env or starts.shape != goals.shape or starts.shape != (100, 2):
            raise ValueError(f'Wrong problem set: {problems}')

    def make_plan(obs, goal, n):
        return plan(model, limits, obs, goal, n, args.steps, args.step_size, args.guidance, args.candidates)

    destination = args.out or path.parent / 'eval' / (datetime.now().strftime('%Y%m%d-%H%M%S-%f') + '.json')
    if args.save_media:
        from rollout_media import EpisodeRecording, save_comparison
        media_root = destination.parent / (destination.stem + '-media')
        print(f'Writing rollout media to {media_root}', flush=True)

    # Use the unwrapped simulator and the same 1000-step clock as the release.
    import ogbench
    wrapped = ogbench.make_env_and_datasets(args.env, env_only=True)
    runs = []
    try:
        for seed in args.seed:
            wrapped.unwrapped.set_seed_addn(0)
            torch.manual_seed(seed)
            np.random.seed(seed)
            episodes = []
            comparisons = []
            successes = 0
            for i in range(args.episodes):
                recorder = nullcontext()
                if args.save_media:
                    seed_dir = media_root / f'seed-{seed}'
                    recorder = EpisodeRecording(seed_dir / f'{i // 10 * 10}', i, starts[i])
                with recorder as recording:
                    result = rollout(wrapped.unwrapped, starts[i], goals[i], make_plan, count, max_replans,
                                     recording)
                if recording is not None:
                    comparisons.append(recording.finish(args.env, goals[i], result))
                    if len(comparisons) == 10 or i + 1 == args.episodes:
                        save_comparison(seed_dir / 'total', args.env, comparisons)
                        comparisons.clear()
                episodes.append(dict(problem=i, task=i // 20 + 1, **result))
                successes += int(result['success'])
                print(f'seed {seed}  problem {i}  success {result["success"]}  '
                      f'steps {result["steps"]}  replans {result["replans"]}  '
                      f'running {successes}/{len(episodes)}', flush=True)
            # The release's appendix times the largest chunk count, dropping two warm-up calls.
            times = [call['search_seconds'] for ep in episodes for call in ep['plans']
                     if call['chunks'] == count][2:]
            timing = dict(n=len(times), t=round(float(np.mean(times)), 4) if times else None,
                          e=round(float(np.std(times)), 4) if times else None)
            runs.append({
                'seed': seed,
                'avg_t_dict': {count: timing},
                'ep_fail_idxs': [ep['problem'] for ep in episodes if not ep['success']],
                'ep_srate': 100 * np.mean([ep['success'] for ep in episodes]),
                'avg_ep_rewards': np.mean([ep['reward'] for ep in episodes]),
                'episodes': episodes,
            })
    finally:
        wrapped.close()
    rates = [r['ep_srate'] for r in runs]
    summary = dict(mean_success_pct=float(np.mean(rates)), std_success_pct=float(np.std(rates)))
    episodes = [ep for run in runs for ep in run['episodes']]
    by_task = {}
    for ep in episodes:
        counts = by_task.setdefault(ep['task'], dict(successes=0, rollouts=0))
        counts['successes'] += int(ep['success'])
        counts['rollouts'] += 1
    report = dict(env=args.env, update=step, target_scale=target_scale, train_seed=settings.get('seed'),
                  planner_seeds=args.seed, guidance=args.guidance, step_size=args.step_size,
                  gd_steps=args.steps, candidates=args.candidates, initial_chunks=count,
                  successes=sum(ep['success'] for ep in episodes), rollouts=len(episodes),
                  **summary, by_task=by_task)
    options = {k: v for k, v in vars(args).items() if k not in ('out', 'checkpoint')}
    options.update(chunks=count, max_replans=max_replans, trajectories_per_plan=args.candidates)
    output = dict(checkpoint=str(path), training_settings=settings, update=step,
                  evaluation=options, runs=runs, report=report, **summary)
    if args.save_media:
        output['media_directory'] = media_root.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + '\n')
    print('EVAL_REPORT', json.dumps(report), flush=True)
    print('Results saved to', destination)


if __name__ == '__main__':
    main()
