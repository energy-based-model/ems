"""Train a separate PointMaze energy per maze."""
import argparse
import copy
import os
from pathlib import Path

import torch
from torch.optim.swa_utils import get_ema_multi_avg_fn

from dataset import ENVS, Windows
from model import ChunkEnergy, eqm_loss


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', choices=ENVS, required=True)
    parser.add_argument('--data-dir', default=os.environ.get('DATA_DIR', '~/.ogbench/data'))
    parser.add_argument('--out', type=Path, help='default: logs/<env>/seed-<seed>')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--steps', type=int, help='total optimizer updates (default: final paper checkpoint for the maze)')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--microbatch', type=int, help='examples per backward pass (default: full batch)')
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--optimizer', choices=('adam', 'adamw'), default='adam')
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.0, help='U-Net residual channel dropout')
    parser.add_argument('--target-scale', type=float, default=8.0)
    parser.add_argument('--save-every', type=int, default=4000)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.microbatch is None:
        args.microbatch = args.batch_size
    if args.steps is None:
        args.steps = {'medium': 1_132_000, 'large': 1_028_000, 'giant': 1_004_000}[args.env.split('-')[1]]
    if min(args.steps, args.batch_size, args.microbatch, args.save_every, args.lr,
           args.target_scale) <= 0:
        parser.error('training sizes, scales, and intervals must be positive')
    if not 0 <= args.dropout < 1 or not args.weight_decay >= 0:
        parser.error('dropout must be in [0, 1) and weight decay must be nonnegative')
    return args


def batches(dataset, batch_size, seed, completed):
    """Reconstruct the current shuffled epoch on resume, including its final short batch."""
    per_epoch = (len(dataset) + batch_size - 1) // batch_size
    epoch, skip = divmod(completed, per_epoch)
    while True:
        rng = torch.Generator().manual_seed(seed + epoch)
        # Preserve the CPU shuffle on resume and transfer the order once per epoch.
        order = torch.randperm(len(dataset), generator=rng).to(dataset.episodes.device)
        for start in range(skip * batch_size, len(order), batch_size):
            yield dataset.batch(order[start:start + batch_size])
        epoch += 1
        skip = 0


def check_update(loss, model, step):
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    # One batched reduction and one device synchronization on the healthy path.
    norms = torch._foreach_norm(grads, 2)
    finite = torch.isfinite(torch.stack([loss.detach(), *norms]))
    if not finite.all().item():
        names = ['loss', *(f'{name} gradient norm' for name, p in model.named_parameters()
                           if p.grad is not None)]
        first = names[finite.tolist().index(False)]
        raise FloatingPointError(f'Update {step}: nonfinite {first} before optimizer.step()')


def main():
    args = arguments()
    folder = args.out or Path('logs') / args.env / f'seed-{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'latest.pt'
    if path.exists() and not args.resume:
        raise FileExistsError(f'{path} exists. Use --resume or choose another --out.')
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    dataset = Windows(args.env, args.data_dir, device=device)
    model = ChunkEnergy(dropout=args.dropout).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    model_params, ema_params = list(model.parameters()), list(ema.parameters())
    update_ema = get_ema_multi_avg_fn(0.995)
    optimizer_cls = torch.optim.AdamW if args.optimizer == 'adamw' else torch.optim.Adam
    optimizer = optimizer_cls(model_params, lr=args.lr, weight_decay=args.weight_decay,
                              fused=device.type == 'cuda')
    settings = {k: getattr(args, k) for k in
                ('env', 'seed', 'batch_size', 'microbatch', 'lr', 'target_scale',
                 'optimizer', 'weight_decay', 'dropout')}
    completed = 0
    if args.resume:
        ckpt = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        # Checkpoints predating these switches used ordinary Adam and zero regularization.
        previous = {'optimizer': 'adam', 'weight_decay': 0.0, 'dropout': 0.0, **ckpt['settings']}
        old_microbatch = previous['microbatch']
        previous['microbatch'] = args.microbatch  # Only the split within an optimizer step may change.
        if previous != settings or not torch.equal(ckpt['limits'], dataset.limits):
            raise ValueError('Checkpoint training settings or dataset limits differ from this run')
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['optimizer'])
        completed = ckpt['step']
        print(f'Resuming at update {completed}, microbatch {old_microbatch} -> {args.microbatch}, '
              f'effective batch {args.batch_size}', flush=True)
        torch.set_rng_state(ckpt['cpu_rng'])
        if device.type == 'cuda' and ckpt['cuda_rng'] is not None:
            torch.cuda.set_rng_state(ckpt['cuda_rng'], device)
        del ckpt
    print(f'{args.env}: {len(dataset)} windows, {sum(p.numel() for p in model.parameters()):,} parameters',
          flush=True)
    stream = batches(dataset, args.batch_size, args.seed, completed)
    for index in range(completed, args.steps):
        batch = next(stream)
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for part in batch.split(args.microbatch):
            loss = eqm_loss(model, part, args.target_scale) * (len(part) / len(batch))
            loss.backward()
            total += loss.detach()
        check_update(total, model, index + 1)
        optimizer.step()
        if index % 10 == 0:
            if index < 2000:
                with torch.no_grad():
                    for shadow, param in zip(ema_params, model_params):
                        shadow.copy_(param)
            else:
                update_ema(ema_params, model_params, index)
        step = index + 1
        if index % 100 == 0 or step == args.steps:
            print(f'update {step}  EqM MSE {total.item():.7g}', flush=True)
        if step % args.save_every == 0 or step == args.steps:
            state = dict(settings=settings, step=step, limits=dataset.limits,
                         model=model.state_dict(), ema=ema.state_dict(), optimizer=optimizer.state_dict(),
                         cpu_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
            tmp = path.with_suffix('.tmp')
            torch.save(state, tmp)
            tmp.replace(path)
        if step % 400000 == 0:
            # Keep EMA-only snapshots every 400k updates alongside the resumable checkpoint.
            snapshot = folder / f'ema-{step}.pt'
            tmp = snapshot.with_suffix('.tmp')
            torch.save(dict(settings=settings, step=step, limits=dataset.limits,
                            ema=ema.state_dict()), tmp)
            tmp.replace(snapshot)


if __name__ == '__main__':
    main()
