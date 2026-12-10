"""Run a method over many tasks and seeds and write one record per run."""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

from .protocol import Method, Protocol, run_method


def load_method(spec: str) -> Method:
    """Load ``path/to/file.py:function`` or ``package.module:function``."""
    if ":" not in spec:
        raise ValueError("method must look like path/to/file.py:function or package.module:function")
    target, attr = spec.rsplit(":", 1)
    if target.endswith(".py") or os.sep in target or "/" in target:
        path = Path(target).resolve()
        if not path.exists():
            raise FileNotFoundError(f"method file not found: {path}")
        module_name = f"_formulatebench_method_{abs(hash(str(path)))}"
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    try:
        method = getattr(module, attr)
    except AttributeError as exc:
        raise ValueError(f"{target} has no attribute {attr!r}") from exc
    if not callable(method):
        raise ValueError(f"{spec} is not callable")
    return method


def result_path(out: Path, task_id: str, seed: int) -> Path:
    domain, category = task_id.split("/", 1)
    return Path(out) / domain / category.replace(" ", "_") / f"seed{seed}.json"


def _run_one(job: tuple) -> tuple[str, str]:
    spec, task_id, seed, protocol_dict, out_path, method_name = job
    try:
        method = load_method(spec)
        record = run_method(task_id, method, seed=seed, protocol=Protocol(**protocol_dict),
                            method_name=method_name)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record) + "\n", encoding="utf-8")
        tmp.replace(out_path)
        return task_id, f"seed {seed}: final normalized loss {record['final_normalized_loss']:.4f}"
    except Exception:  # noqa: BLE001 - report and continue with other runs
        return task_id, f"seed {seed}: FAILED\n{traceback.format_exc()}"


def run_many(
    spec: str,
    task_ids: Sequence[str],
    seeds: Sequence[int],
    protocol: Protocol,
    out: Path,
    *,
    method_name: str,
    workers: int = 1,
    overwrite: bool = False,
) -> int:
    """Run every (task, seed); return the number of failures."""
    load_method(spec)  # fail fast on a bad spec
    jobs = []
    for task_id in task_ids:
        for seed in seeds:
            path = result_path(out, task_id, seed)
            if path.exists() and not overwrite:
                continue
            jobs.append((spec, task_id, seed, protocol.as_dict(), str(path), method_name))
    skipped = len(task_ids) * len(seeds) - len(jobs)
    print(f"{len(jobs)} runs to do ({skipped} already done) -> {out}", flush=True)
    failures = 0
    if workers <= 1:
        results = (_run_one(job) for job in jobs)
        for i, (task_id, status) in enumerate(results, 1):
            failures += "FAILED" in status
            print(f"[{i}/{len(jobs)}] {task_id} {status}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_one, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                task_id, status = future.result()
                failures += "FAILED" in status
                print(f"[{i}/{len(jobs)}] {task_id} {status}", flush=True)
    if failures:
        print(f"{failures} run(s) failed; fix the method and rerun (finished runs are kept).", flush=True)
    return failures
