"""The paper's batched EGBO arm, written as a FormulateBench method.

Requires a checkout of this repository and the paper stack
(`pip install -e '.[paper]'`). It follows the paper's batched EGBO arm step
for step: given the paper runner's nutrient arrays it reproduces that runner
bit for bit on the same machine (formulateBench/tests/test_protocol.py checks
this), and on the machine that produced them, the frozen records in
formulateBench/results/batched_r10_v1. With the public evaluator
the losses differ from the paper runner's in the last bit (it parses the CSVs
with pandas), and GP fitting amplifies that, so individual trajectories differ
while the aggregate matches the paper.

    formulatebench run examples/egbo_method.py:propose --name EGBO --out runs/egbo

BO runs over the expert's ingredient set in logit space with the paper's
LLM-configured GP and qLogNEI, optimizing a batch of q recipes per round.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "formulateBench"))


def propose(ctx):
    import torch
    from botorch.optim import optimize_acqf
    from botorch.utils.transforms import normalize, unnormalize

    import egbo_bo_config as configured
    import run_formulatebench as fb

    names = list(ctx.expert_ingredients)
    if not names:
        raise ValueError("EGBO needs the expert's ingredient set (use --init shared)")
    k = len(names)
    state = ctx.state
    if "Z" not in state:  # first call (round 2): seed exactly as run_batched.py does
        torch.set_num_threads(1)
        torch.manual_seed(ctx.seed)
        state["rng"] = np.random.RandomState(ctx.seed)
        state["Z"] = [
            np.clip(np.log(np.clip([o.recipe.get(n, 0.0) for n in names], np.exp(-12.0), 1.0)), -12.0, 0.0)
            for o in ctx.history
        ]
        state["cfg"] = configured.BOConfig()
    bounds = torch.tensor([[-12.0] * k, [0.0] * k], dtype=torch.double)
    Zt = normalize(torch.tensor(np.array(state["Z"]), dtype=torch.double), bounds)
    Yt = -torch.tensor([o.observed_loss for o in ctx.history], dtype=torch.double).unsqueeze(-1)
    try:
        gp, mll = configured.build_gp(Zt, Yt, state["cfg"])
        ok = fb._fit_gpytorch_mll_with_warning(mll, f"egbo {ctx.task.id} seed {ctx.seed}")
    except Exception:  # noqa: BLE001
        ok = False
    if ok:
        acq = configured.build_acqf(gp, Zt, state["cfg"])
        cand, _ = optimize_acqf(acq, bounds=torch.stack([torch.zeros(k), torch.ones(k)]).double(),
                                q=ctx.batch_size, num_restarts=10, raw_samples=512, sequential=True)
        new_z = unnormalize(cand, bounds).detach().numpy()
    else:
        new_z = state["rng"].uniform(-12.0, 0.0, size=(ctx.batch_size, k))
    recipes = []
    for z in new_z:
        state["Z"].append(z)
        f = np.exp(z - z.max())
        f /= f.sum()
        recipes.append({n: float(v) for n, v in zip(names, f)})
    return recipes
