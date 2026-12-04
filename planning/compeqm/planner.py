"""Interleaved conditional gradient descent for one overlapping trajectory."""
import math
from time import perf_counter

import torch

from model import HORIZON, OVERLAP

DEFAULT_CANDIDATES = 40


@torch.no_grad()
def encode_condition(model, x, start, goal, left, right, guidance):
    pins = torch.tensor([start is not None, goal is not None], device=x.device).expand(len(x), 2)
    context = model.condition(pins, left, right)
    if guidance != 1 and any(item is not None for item in (left, right, start, goal)):
        # The dropped branch retains the very same endpoint tokens and pinned input.
        # The release also runs both branches on a pinned single-chunk replan.
        context = torch.cat((context, model.condition(pins)))
    return context


@torch.no_grad()
def refine(model, x, start, goal, context, step_size, guidance):
    def pin_endpoints(chunk):
        if start is not None:
            chunk[:, 0] = start
        if goal is not None:
            chunk[:, -1] = goal

    pin_endpoints(x)
    with torch.enable_grad():
        x = x.detach().requires_grad_()
        if len(context) == 2 * len(x):
            conditioned, dropped = model(torch.cat((x, x)), context).chunk(2)
            energy = dropped + guidance * (conditioned - dropped)
        else:
            energy = model(x, context)
        gradient, = torch.autograd.grad(energy.sum(), x)
    updated = (x - step_size * gradient).clamp_(-1, 1)
    pin_endpoints(updated)
    return updated


@torch.no_grad()
def sample_chunks(model, start, goal, count, steps, step_size, guidance, candidates):
    chunks = [torch.randn(candidates, HORIZON, 2, device=start.device) for _ in range(count)]
    for _ in range(steps):
        for i, chunk in enumerate(chunks):
            # The left neighbor has already advanced in this sweep. The right has not.
            pinned_start = start if i == 0 else None
            pinned_goal = goal if i == count - 1 else None
            context = encode_condition(
                model, chunk, pinned_start, pinned_goal,
                chunks[i-1][:, -OVERLAP:] if i else None,
                chunks[i+1][:, :OVERLAP] if i+1 < count else None, guidance)
            chunks[i] = refine(model, chunk, pinned_start, pinned_goal, context, step_size, guidance)
    return torch.stack(chunks)  # chunk, candidate, waypoint, xy


def overlap_scores(chunks):
    """CompDiffuser's world-space overlap error per complete candidate."""
    gaps = chunks[:-1, :, -OVERLAP:] - chunks[1:, :, :OVERLAP]
    seam_mse = gaps.square().mean(dim=(-2, -1))
    return seam_mse.sum(dim=0)


def select_candidate(chunks):
    if chunks.shape[0] == 1 or chunks.shape[1] == 1:
        return chunks[:, 0]
    return chunks[:, overlap_scores(chunks).argmin()]


def blend(chunks):
    """Join the refined chunks in world coordinates."""
    weight = torch.linspace(0, 1, OVERLAP, device=chunks.device)
    weight = ((torch.exp(-2 * weight) - math.exp(-2)) / (1 - math.exp(-2)))[:, None]
    pieces = [chunks[0]]
    for chunk in chunks[1:]:
        prev = pieces.pop()
        pieces.extend([prev[:-OVERLAP], torch.lerp(chunk[:OVERLAP], prev[-OVERLAP:], weight),
                       chunk[OVERLAP:]])
    return torch.cat(pieces)


@torch.no_grad()
def plan_candidates(model, limits, start, goal, count, steps, step_size, guidance, candidates):
    lower, upper = limits
    start, goal = (2 * (torch.as_tensor(x, dtype=lower.dtype, device=lower.device) - lower)
                   / (upper - lower) - 1 for x in (start, goal))
    if lower.is_cuda:
        torch.cuda.synchronize(lower.device)
    before = perf_counter()
    chunks = sample_chunks(model, start, goal, count, steps, step_size, guidance, candidates)
    if lower.is_cuda:
        torch.cuda.synchronize(lower.device)
    search_seconds = perf_counter() - before
    # LimitsNormalizer clips out-of-range predictions before the inverse transform.
    if chunks.abs().amax() > 1.0001:
        chunks.clamp_(-1, 1)
    chunks = (chunks + 1) * 0.5 * (upper - lower) + lower
    return chunks, search_seconds


@torch.no_grad()
def plan(model, limits, start, goal, count, steps, step_size, guidance, candidates=DEFAULT_CANDIDATES):
    chunks, search_seconds = plan_candidates(model, limits, start, goal, count, steps,
                                             step_size, guidance, candidates)
    return blend(select_candidate(chunks)).cpu().numpy(), search_seconds
