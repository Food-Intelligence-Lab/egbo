"""The batched FormulateBench protocol: run any method the way the paper does.

The paper's main comparison mirrors the laboratory deployment: 10 rounds of
3 recipes (30 evaluations), Gaussian observation noise with
sd = 0.15 x the task normalizer, and a round 1 shared by every method (an LLM
expert's first recipe plus two seeded perturbations of it). A method sees only
the noisy observed losses. It is scored by the *true* loss of the recipe it
would recommend, i.e. the recipe with the best observed loss so far.

A method is a function ``propose(ctx) -> list[recipe]`` that returns
``ctx.batch_size`` recipes for round ``ctx.round``; see :class:`Context`.
:func:`run_method` handles everything else, so results from different methods
are directly comparable with each other and with the frozen paper runs
(``formulatebench compare``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .core import FormulationTask, RecipeError, _data_path, get_task

SCHEMA_VERSION = "2.0"
DEFAULT_EXPERT = "anthropic/claude-opus-4.7"
EXPERTS = ("anthropic/claude-opus-4.7", "openai/gpt-6.1-sol", "google/gemini-4-argon")
INIT_MODES = ("shared", "none")

Recipe = Mapping[str, float]


@dataclass(frozen=True)
class Protocol:
    """Evaluation protocol. The defaults are the paper's main setting."""

    rounds: int = 10
    batch_size: int = 3
    noise_level: float = 0.15
    init: str = "shared"
    expert: str = DEFAULT_EXPERT

    def __post_init__(self) -> None:
        if self.rounds < 1 or self.batch_size < 1:
            raise ValueError("rounds and batch_size must be at least 1")
        if self.noise_level < 0:
            raise ValueError("noise_level must be nonnegative")
        if self.init not in INIT_MODES:
            raise ValueError(f"init must be one of {INIT_MODES}")
        if self.expert not in EXPERTS:
            raise ValueError(f"expert must be one of {EXPERTS}")

    @property
    def is_paper_setting(self) -> bool:
        """True when frozen paper results exist for this protocol."""
        return (
            self.rounds == 10
            and self.batch_size == 3
            and self.noise_level in (0.0, 0.15)
            and self.init == "shared"
        )

    def as_dict(self) -> dict:
        return asdict(self)


PAPER_PROTOCOL = Protocol()


@dataclass(frozen=True)
class Observation:
    """One evaluated recipe as the method sees it (observed loss only)."""

    round: int
    recipe: dict[str, float]
    observed_loss: float


@dataclass
class Context:
    """Everything a method may use when proposing round ``round``.

    Attributes:
        task: the :class:`FormulationTask` (ingredient names, dimension, ...).
        round: 1-based index of the round being proposed.
        rounds: total number of rounds.
        batch_size: number of recipes to return.
        history: all earlier evaluations, oldest first, with *observed* losses.
        initial_recipe: the expert's first recipe (``init='shared'``), else None.
        expert_ingredients: ingredients of ``initial_recipe`` (the set EGBO
            optimizes over); empty when there is no initial recipe.
        noise_level: observation-noise level as a fraction of the normalizer.
        seed: the run's seed.
        rng: a NumPy generator for the method's own randomness, seeded per run.
        state: a dict that persists across rounds of one run.
    """

    task: FormulationTask
    round: int
    rounds: int
    batch_size: int
    history: tuple[Observation, ...]
    initial_recipe: dict[str, float] | None
    expert_ingredients: tuple[str, ...]
    noise_level: float
    seed: int
    rng: np.random.Generator
    state: dict = field(default_factory=dict)

    def best(self) -> Observation | None:
        """The observation with the lowest observed loss so far."""
        if not self.history:
            return None
        return min(self.history, key=lambda o: o.observed_loss)


Method = Callable[[Context], Sequence[Recipe]]


@lru_cache(maxsize=1)
def _initial_recipes() -> dict:
    with _data_path("initial_recipes.json").open("r", encoding="utf-8") as stream:
        return json.load(stream)


def initial_recipe(task: FormulationTask | str, expert: str = DEFAULT_EXPERT) -> list[dict]:
    """The frozen first recipe that ``expert`` proposed for ``task``."""
    task = get_task(task) if isinstance(task, str) else task
    try:
        return [dict(item) for item in _initial_recipes()[expert][task.id]]
    except KeyError as exc:
        raise KeyError(f"no initial recipe for expert {expert!r} on {task.id}") from exc


def _shared_round1(task: FormulationTask, expert: str, seed: int, n: int) -> tuple[list[np.ndarray], list[int]]:
    """The expert's recipe plus n-1 seeded logit-normal perturbations (sigma 0.35).

    Matches ``_round1`` in formulateBench/run_batched.py exactly.
    """
    lookup = {name.casefold(): i for i, name in enumerate(task.ingredient_names)}
    x0 = np.zeros(task.dimension)
    selected: list[int] = []
    for item in initial_recipe(task, expert):
        i = lookup[item["ingredient"].strip().casefold()]
        if i not in selected:
            selected.append(i)
        x0[i] += float(item["fraction"])
    x0 /= x0.sum()
    rng = np.random.RandomState(seed)
    xs = [x0.copy()]
    z0 = np.log(np.clip(x0[selected], np.exp(-12.0), 1.0))
    for _ in range(n - 1):
        z = np.clip(z0 + rng.normal(0.0, 0.35, size=len(selected)), -12.0, 0.0)
        f = np.exp(z - z.max())
        f /= f.sum()
        x = np.zeros_like(x0)
        x[selected] = f
        xs.append(x)
    return xs, selected


def noise_seed(seed: int, noise_level: float) -> int:
    """Seed of the observation-noise stream.

    Every method gets the same stream for a given (seed, level): the i-th
    evaluation of any method receives the same noise draw. It equals the seed
    the frozen EGBO arm used, so EGBO re-run through this harness reproduces
    the paper records exactly.
    """
    return int(10_007 * seed + int(noise_level * 1000) + 17)


def _as_vector(task: FormulationTask, recipe: Any, where: str) -> np.ndarray:
    try:
        return task._vectorize(recipe)
    except RecipeError as exc:
        raise RecipeError(f"{where}: {exc}") from exc


def _as_dict(task: FormulationTask, x: np.ndarray) -> dict[str, float]:
    return {task.ingredient_names[i]: float(x[i]) for i in np.flatnonzero(x > 0)}


def run_method(
    task: FormulationTask | str,
    method: Method,
    *,
    seed: int = 0,
    protocol: Protocol = PAPER_PROTOCOL,
    method_name: str = "my-method",
) -> dict:
    """Run ``method`` on one task under ``protocol`` and return a result record."""
    task = get_task(task) if isinstance(task, str) else task
    sigma = protocol.noise_level * task.normalizer
    nseed = noise_seed(seed, protocol.noise_level)
    noise_rng = np.random.default_rng(nseed)
    q = protocol.batch_size

    init_dict: dict[str, float] | None = None
    expert_ingredients: tuple[str, ...] = ()
    round1: list[np.ndarray] | None = None
    if protocol.init == "shared":
        round1, selected = _shared_round1(task, protocol.expert, seed, q)
        init_dict = _as_dict(task, round1[0])
        expert_ingredients = tuple(task.ingredient_names[i] for i in selected)

    evaluations: list[dict] = []
    history: list[Observation] = []
    state: dict = {}
    method_rng = np.random.default_rng([seed, 20_261_210])

    for r in range(1, protocol.rounds + 1):
        if r == 1 and round1 is not None:
            vectors = round1
        else:
            ctx = Context(
                task=task, round=r, rounds=protocol.rounds, batch_size=q,
                history=tuple(history), initial_recipe=init_dict,
                expert_ingredients=expert_ingredients, noise_level=protocol.noise_level,
                seed=seed, rng=method_rng, state=state,
            )
            proposals = list(method(ctx))
            if len(proposals) != q:
                raise RecipeError(
                    f"{task.id} seed {seed} round {r}: method returned "
                    f"{len(proposals)} recipes, expected {q}"
                )
            vectors = [
                _as_vector(task, p, f"{task.id} seed {seed} round {r} recipe {j + 1}")
                for j, p in enumerate(proposals)
            ]
        for x in vectors:
            true_loss = task.evaluate(_as_dict(task, x)).loss
            # Subtracting the draw matches the paper runner, which adds noise to -loss.
            observed = true_loss - (float(noise_rng.normal(0.0, sigma)) if sigma > 0 else 0.0)
            recipe = _as_dict(task, x)
            evaluations.append(
                {"round": r, "recipe": recipe, "observed_loss": observed, "true_loss": true_loss}
            )
            history.append(Observation(round=r, recipe=dict(recipe), observed_loss=observed))

    recommended = recommended_true_loss(evaluations)
    return {
        "schema_version": SCHEMA_VERSION,
        "task": task.id,
        "method": method_name,
        "seed": seed,
        "protocol": protocol.as_dict(),
        "noise_sd": sigma,
        "noise_seed": nseed,
        "normalizer": task.normalizer,
        "evaluations": evaluations,
        "recommended_true_loss": recommended,
        "final_normalized_loss": recommended[-1] / task.normalizer,
    }


def recommended_true_loss(evaluations: Sequence[Mapping[str, Any]]) -> list[float]:
    """True loss of the best-observed recipe after each evaluation (first wins ties)."""
    out, best = [], 0
    for t, row in enumerate(evaluations):
        if float(row["observed_loss"]) < float(evaluations[best]["observed_loss"]):
            best = t
        out.append(float(evaluations[best]["true_loss"]))
    return out


def per_round(record: Mapping[str, Any]) -> list[float]:
    """Recommended true loss at the end of each round, normalized."""
    protocol = record["protocol"]
    q, rec = int(protocol["batch_size"]), record["recommended_true_loss"]
    norm = float(record["normalizer"])
    return [rec[(r + 1) * q - 1] / norm for r in range(int(protocol["rounds"]))]


def validate_record(record: Mapping[str, Any]) -> None:
    """Check a schema-2.0 record for internal consistency; raise ValueError if not."""
    required = {"schema_version", "task", "method", "seed", "protocol", "normalizer",
                "evaluations", "recommended_true_loss"}
    missing = sorted(required - set(record))
    if missing:
        raise ValueError(f"missing required fields: {', '.join(missing)}")
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}")
    task = get_task(str(record["task"]))
    protocol = Protocol(**record["protocol"])
    evaluations = record["evaluations"]
    if len(evaluations) != protocol.rounds * protocol.batch_size:
        raise ValueError(
            f"expected {protocol.rounds * protocol.batch_size} evaluations, got {len(evaluations)}"
        )
    for t, row in enumerate(evaluations):
        expected_round = t // protocol.batch_size + 1
        if int(row["round"]) != expected_round:
            raise ValueError(f"evaluation {t + 1} should be in round {expected_round}")
        true_loss = task.evaluate(row["recipe"]).loss
        if not np.isclose(true_loss, float(row["true_loss"]), rtol=1e-9, atol=1e-9):
            raise ValueError(f"evaluation {t + 1}: true_loss does not match the recipe")
    if not np.isclose(float(record["normalizer"]), task.normalizer):
        raise ValueError("normalizer does not match the task")
    if not np.allclose(recommended_true_loss(evaluations), record["recommended_true_loss"]):
        raise ValueError("recommended_true_loss is inconsistent with the evaluations")
