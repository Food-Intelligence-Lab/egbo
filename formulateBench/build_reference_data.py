#!/usr/bin/env python3
"""Build the compact package data used by `formulatebench run` and `compare`.

Writes two files into formulatebench/data/ from the frozen paper records:

  initial_recipes.json
      The shared first recipe each LLM expert proposed for each task. Round 1
      of the batched protocol is built from it (the recipe plus two seeded
      perturbations), and new methods may use its ingredient set.

  reference_batched_r10.json
      Per-round recommended true loss (the true loss of the best observed
      recipe so far, at the end of each 3-recipe round) for every frozen arm
      of the 10 x 3 batched experiment, at noise levels 0 and 0.15.

Run from the repository root:  python3 formulateBench/build_reference_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE / "results"
DATA = HERE / "formulatebench" / "data"
BATCHED = R / "batched_r10_v1"
MODELS = {
    "anthropic/claude-opus-4.7": None,
    "openai/gpt-6.1-sol": R / "multi_llm_v1" / "openai__gpt-6.1-sol",
    "google/gemini-4-argon": R / "multi_llm_v1" / "google__gemini-4-argon",
}
LLM_ARMS = ("egbo", "llm_unres", "llm_fixed")
BASELINE_ARMS = ("random", "vanilla_bo", "turbo")
LEVELS = ("0", "0.15")


def _categories(domain: str) -> list[str]:
    return sorted(json.loads((R / "final_protocol_core_v1" / domain / "summary.json").read_text()))


def _initial_recipe(model: str, domain: str, category: str) -> list[dict]:
    slug = category.replace(" ", "_")
    root = MODELS[model]
    if root is None:
        raw = json.loads((R / "final_protocol_egbo_llm_config_v1" / domain / slug / "raw.json").read_text())
        recipe = raw["config"]["shared_initial_recipe"]
    else:
        recipe = json.loads((root / domain / slug / "meta.json").read_text())["shared_recipe"]
    return [{"ingredient": str(r["ingredient"]), "fraction": float(r["fraction"])} for r in recipe]


def _per_round(record: dict) -> list[float]:
    q, rec = int(record["q"]), record["recommended_true_loss"]
    return [round(float(rec[(r + 1) * q - 1]), 8) for r in range(int(record["rounds"]))]


def _collect(folder: Path, arm: str, level: str) -> list[list[float]]:
    out = []
    for seed in range(100):
        path = folder / f"{arm}_noise{level}_seed{seed}.json"
        if not path.exists():
            break
        rec = json.loads(path.read_text())
        assert rec["rounds"] == 10 and rec["q"] == 3, path
        out.append(_per_round(rec))
    return out


def main() -> None:
    initial: dict = {}
    reference: dict = {
        "description": "Recommended true loss at the end of each round (10 rounds x 3 recipes) "
                       "for the frozen batched FormulateBench runs. Lists are per seed.",
        "source": "formulateBench/results/batched_r10_v1",
        "rounds": 10,
        "batch_size": 3,
        "experts": {},
        "baselines": {},
    }
    for model in MODELS:
        slug = model.replace("/", "__")
        initial[model] = {}
        reference["experts"][model] = {lvl: {} for lvl in LEVELS}
        for domain in ("meat", "dairy"):
            for cat in _categories(domain):
                tid = f"{domain}/{cat}"
                initial[model][tid] = _initial_recipe(model, domain, cat)
                folder = BATCHED / slug / domain / cat.replace(" ", "_")
                for lvl in LEVELS:
                    arms = {arm: _collect(folder, arm, lvl) for arm in LLM_ARMS}
                    if all(arms.values()):
                        reference["experts"][model][lvl][tid] = arms
    for lvl in LEVELS:
        reference["baselines"][lvl] = {}
        for domain in ("meat", "dairy"):
            for cat in _categories(domain):
                folder = BATCHED / "baselines" / domain / cat.replace(" ", "_")
                arms = {arm: _collect(folder, arm, lvl) for arm in BASELINE_ARMS}
                if all(arms.values()):
                    reference["baselines"][lvl][f"{domain}/{cat}"] = arms
    (DATA / "initial_recipes.json").write_text(json.dumps(initial, indent=1, sort_keys=True) + "\n")
    (DATA / "reference_batched_r10.json").write_text(json.dumps(reference, separators=(",", ":")) + "\n")
    for model, levels in reference["experts"].items():
        print(model, {lvl: len(t) for lvl, t in levels.items()})
    print("baselines", {lvl: len(t) for lvl, t in reference["baselines"].items()})


if __name__ == "__main__":
    main()
