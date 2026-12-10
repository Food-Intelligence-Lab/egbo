"""Tests for the batched protocol harness (`formulatebench run` / `compare`)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from formulatebench import PAPER_PROTOCOL, Protocol, RecipeError, get_task, run_method
from formulatebench.compare import compare, load_results, reference_methods
from formulatebench.protocol import noise_seed, validate_record

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "formulateBench" / "results" / "batched_r10_v1" / "anthropic__claude-opus-4.7"
EXAMPLES = ROOT / "examples"


def stay(ctx):
    """Re-propose the best observed recipe."""
    return [ctx.best().recipe] * ctx.batch_size


def uniform(ctx):
    names = ctx.task.ingredient_names
    return [{n: 1 / len(names) for n in names}] * ctx.batch_size


def _frozen(task_id, seed, level="0.15", arm="egbo"):
    domain, category = task_id.split("/", 1)
    path = FROZEN / domain / category.replace(" ", "_") / f"{arm}_noise{level}_seed{seed}.json"
    return json.loads(path.read_text())


@pytest.mark.parametrize("task_id,seed", [("dairy/yogurt", 0), ("meat/burgers", 3)])
def test_round1_and_noise_match_frozen_paper_records(task_id, seed):
    record = run_method(task_id, stay, seed=seed)
    frozen = _frozen(task_id, seed)
    assert record["noise_seed"] == frozen["noise_seed"]
    for t in range(3):
        assert record["evaluations"][t]["true_loss"] == pytest.approx(frozen["true_loss"][t], abs=1e-12)
        assert record["evaluations"][t]["observed_loss"] == pytest.approx(frozen["observed_loss"][t], abs=1e-12)


def test_every_method_gets_the_same_noise_stream():
    a = run_method("dairy/milk", stay, seed=2)
    b = run_method("dairy/milk", uniform, seed=2)
    noise_a = [e["observed_loss"] - e["true_loss"] for e in a["evaluations"]]
    noise_b = [e["observed_loss"] - e["true_loss"] for e in b["evaluations"]]
    assert np.allclose(noise_a, noise_b, atol=1e-12)
    assert noise_seed(2, 0.15) == a["noise_seed"]


def test_noiseless_protocol_observes_true_loss():
    record = run_method("dairy/milk", uniform, seed=0, protocol=Protocol(noise_level=0.0))
    assert all(e["observed_loss"] == e["true_loss"] for e in record["evaluations"])


def test_record_validates_and_tampering_is_caught():
    record = run_method("dairy/yogurt", stay, seed=1)
    validate_record(record)
    assert len(record["evaluations"]) == 30
    assert record["final_normalized_loss"] == pytest.approx(
        record["recommended_true_loss"][-1] / get_task("dairy/yogurt").normalizer
    )
    record["evaluations"][5]["true_loss"] *= 0.5
    with pytest.raises(ValueError):
        validate_record(record)


def test_scoring_uses_true_loss_of_best_observed_recipe():
    record = run_method("meat/bacon", uniform, seed=0)
    obs = [e["observed_loss"] for e in record["evaluations"]]
    best = int(np.argmin(obs))
    assert record["recommended_true_loss"][-1] == record["evaluations"][best]["true_loss"]


def test_init_none_calls_method_for_round_one():
    rounds = []

    def track(ctx):
        rounds.append(ctx.round)
        assert ctx.initial_recipe is None and ctx.expert_ingredients == ()
        return uniform(ctx)

    run_method("dairy/milk", track, seed=0, protocol=Protocol(rounds=3, init="none"))
    assert rounds == [1, 2, 3]


def test_bad_proposals_are_rejected():
    with pytest.raises(RecipeError, match="returned 1 recipes"):
        run_method("dairy/milk", lambda ctx: [stay(ctx)[0]], seed=0)
    with pytest.raises(RecipeError, match="round 2"):
        run_method("dairy/milk", lambda ctx: [{"oat milk": 0.5}] * 3, seed=0)


def test_reference_data_matches_frozen_records():
    methods = {m.name.split(" [")[0]: m for m in reference_methods(PAPER_PROTOCOL)}
    assert set(methods) >= {"EGBO", "LLM (any ingredients)", "Vanilla BO", "TuRBO", "Random search"}
    assert all(len(m.curves) == 24 for m in methods.values())
    frozen = _frozen("dairy/yogurt", 4)
    norm = get_task("dairy/yogurt").normalizer
    expected = [frozen["recommended_true_loss"][3 * r + 2] / norm for r in range(10)]
    assert np.allclose(methods["EGBO"].curves["dairy/yogurt"][4], expected, atol=1e-6)
    assert reference_methods(Protocol(rounds=5)) == []


def test_compare_reproduces_paper_headline(tmp_path):
    for seed in range(2):
        rec = run_method("dairy/yogurt", stay, seed=seed, method_name="stay")
        (tmp_path / f"s{seed}.json").write_text(json.dumps(rec))
    methods, protocol = load_results([tmp_path])
    result = compare(methods, protocol)
    assert result["n_tasks"] == 1 and result["focal_method"] == "stay"
    full = compare(reference_methods(PAPER_PROTOCOL), PAPER_PROTOCOL, include_reference=False)
    egbo = next(r for r in full["methods"] if r["method"].startswith("EGBO"))
    assert full["n_tasks"] == 24
    assert egbo["mean_final_normalized_loss"] == pytest.approx(0.481, abs=0.0015)


def test_mixed_protocols_are_refused(tmp_path):
    a = run_method("dairy/milk", stay, seed=0)
    b = run_method("dairy/milk", stay, seed=0, protocol=Protocol(noise_level=0.0))
    (tmp_path / "a.json").write_text(json.dumps(a))
    (tmp_path / "b.json").write_text(json.dumps(b))
    with pytest.raises(ValueError, match="different protocols"):
        load_results([tmp_path])


def test_cli_run_validate_compare(tmp_path):
    out = tmp_path / "runs"
    cli = [sys.executable, "-m", "formulatebench"]
    subprocess.run(cli + ["run", f"{EXAMPLES / 'batched_method.py'}:propose", "--tasks", "dairy/yogurt",
                          "--seeds", "2", "--out", str(out), "--name", "local"], check=True)
    files = sorted(out.rglob("seed*.json"))
    assert len(files) == 2
    subprocess.run(cli + ["validate-result", str(files[0])], check=True)
    shown = subprocess.run(cli + ["compare", str(out)], check=True, capture_output=True, text=True).stdout
    assert "local" in shown and "EGBO" in shown


def test_egbo_example_matches_paper_runner_exactly(tmp_path):
    """The EGBO example reproduces the paper's batched runner bit for bit.

    Both run on the same machine, so the check does not depend on platform
    floating point. (On the machine that produced them, both also match the
    frozen records in results/batched_r10_v1 exactly.)
    """
    pytest.importorskip("botorch")
    pytest.importorskip("pandas")
    sys.path.insert(0, str(ROOT / "formulateBench"))
    sys.path.insert(0, str(EXAMPLES))
    import run_batched
    from run_noise_sweep import _setup

    import egbo_method

    rounds, seed = 3, 0
    out = tmp_path / "paper.json"
    status = run_batched.run_task(("anthropic/claude-opus-4.7", None, "dairy", "yogurt", 0.15, "egbo",
                                   seed, str(out), None, False, rounds))[1]
    assert status == "ok", status
    paper = json.loads(out.read_text())

    # Use the paper runner's nutrient arrays (it parses the CSVs with pandas).
    fb, df, M, target, mask, *_ = _setup("dairy", "yogurt")
    task = get_task("dairy/yogurt")
    task._matrix, task._mean = M, M.mean(axis=0)
    sd = M.std(axis=0)
    task._sigma = np.where(sd > 0, sd, 1.0)
    task._target, task._z_target = target, (target - task._mean) / task._sigma
    record = run_method(task, egbo_method.propose, seed=seed, protocol=Protocol(rounds=rounds))
    assert [e["true_loss"] for e in record["evaluations"]] == paper["true_loss"]
    assert [e["observed_loss"] for e in record["evaluations"]] == paper["observed_loss"]
    assert record["recommended_true_loss"] == paper["recommended_true_loss"]
