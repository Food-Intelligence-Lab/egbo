"""Template method for the batched FormulateBench protocol (NumPy only).

Run it under the paper's protocol (10 rounds x 3 recipes, noise 0.15) on all
24 tasks with 10 seeds, then compare with EGBO, the LLM arms and the
conventional baselines:

    formulatebench run examples/batched_method.py:propose --out runs/local_search
    formulatebench compare runs/local_search --plot runs/local_search.png

Replace the body of ``propose`` with your method. It receives a
``formulatebench.Context`` and must return ``ctx.batch_size`` recipes, each a
dict of ingredient name -> fraction (nonnegative, summing to 1). It sees only
*observed* (noisy) losses in ``ctx.history``. Round 1 is fixed by the protocol
(the expert's first recipe plus two perturbations), so ``propose`` is first
called for round 2.
"""

from __future__ import annotations

import numpy as np


def propose(ctx):
    """Perturb the best observed recipe in log space, within the expert's ingredients."""
    names = list(ctx.expert_ingredients) or list(ctx.task.ingredient_names)
    best = ctx.best().recipe if ctx.history else {}
    center = np.log(np.array([max(best.get(n, 0.0), 1e-6) for n in names]))
    step = 0.5 * (1.0 - (ctx.round - 1) / ctx.rounds) + 0.1  # shrink over rounds
    recipes = []
    for _ in range(ctx.batch_size):
        z = center + ctx.rng.normal(0.0, step, size=len(names))
        w = np.exp(z - z.max())
        w /= w.sum()
        recipes.append({n: float(v) for n, v in zip(names, w)})
    return recipes
