"""Comparison of performance and outputs between two git refs."""

import os
import pickle
import subprocess
import sys
import tempfile
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
import pandas as pd

from sktime.utils.profiling._measure import (
    COUNTERS,
    _format_error,
    _get_calls,
    _merge,
    _prepare,
    _summarize,
)
from sktime.utils.profiling._parity import _compare_runs

_SUMMARIES = ["wall_min", "wall_riqr", "cpu_min", "peak_mb", *COUNTERS]


def _git(*args, repo):
    result = subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


@contextmanager
def _checkout(ref, repo):
    """Check out ref to a temporary worktree, yield its path and commit."""
    if ref == ".":
        yield Path(repo), "working tree"
        return
    commit = _git(
        "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}", repo=repo
    )
    with tempfile.TemporaryDirectory(prefix="sktime-profiling-") as tmp:
        path = Path(tmp) / "repo"
        _git("worktree", "add", "--detach", str(path), commit, repo=repo)
        try:
            yield path, commit[:9]
        finally:
            _git("worktree", "remove", "--force", str(path), repo=repo)


class _Worker:
    """Process that runs scenarios with the sktime version at path."""

    def __init__(self, path):
        self.path = Path(path).resolve()

    def __enter__(self):
        python_path = [str(self.path), os.environ.get("PYTHONPATH", "")]
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join(filter(None, python_path)),
            "PYTHONHASHSEED": "0",
        }
        self.log = tempfile.TemporaryFile()
        self.process = subprocess.Popen(  # noqa: S603
            [sys.executable, "-P", str(Path(__file__).parent / "_worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=env,
            cwd=self.path,
        )
        try:
            self.info = self("info")
            if not Path(self.info["path"]).resolve().is_relative_to(self.path):
                raise RuntimeError(
                    f"Expected sktime from {self.path}, found {self.info['path']}."
                )
        except BaseException:
            self.__exit__()
            raise
        return self

    def __call__(self, command, **kwargs):
        try:
            pickle.dump((command, kwargs), self.process.stdin)
            self.process.stdin.flush()
            return pickle.load(self.process.stdout)
        except (EOFError, BrokenPipeError) as e:
            self.process.wait()
            self.log.seek(0)
            log = self.log.read().decode(errors="replace")[-2000:]
            raise RuntimeError(f"Worker for {self.path} stopped:\n{log}") from e

    def __exit__(self, *args):
        self.process.kill()
        self.process.wait()
        with suppress(BrokenPipeError):
            self.process.stdin.close()
        self.process.stdout.close()
        self.log.close()


def _run_interleaved(workers, repeats, **request):
    """Run one scenario in both workers in alternating order, return both results."""
    results = [({}, None), ({}, None)]
    for i in range(repeats):
        for j in [0, 1] if i % 2 == 0 else [1, 0]:
            raw, error = results[j]
            if error is None:
                new, error = workers[j]("run", full=i == 0, **request)
                _merge(raw, new)
                results[j] = raw, error
    return results


def _compare_estimator(workers, spec, repeats, options, **scenario_options):
    """Compare one estimator between both workers, return list of rows."""
    from sktime.registry import craft

    described = [worker("describe", spec=spec) for worker in workers]
    errors = [d["error"] for d in described]
    if not any(errors):
        # both refs run the same calls, as scenarios may differ between refs
        try:
            all_calls = _get_calls(_prepare(craft(spec)), **scenario_options)
        except Exception as e:
            errors = [_format_error(e)] * 2
    if any(errors):
        runs = [({}, error) for error in errors]
        return _compare_runs(*runs, False, options)

    stochastic = any(d["stochastic"] for d in described)
    rows = []
    for name, calls in all_calls.items():
        runs = _run_interleaved(workers, repeats, spec=spec, calls=calls)
        for row in _compare_runs(*runs, stochastic, options):
            row["scenario"] = name
            if row["method"] is not None:
                ref, cand = (_summarize(raw[row["method"]]) for raw, _ in runs)
                row["speedup"] = ref["wall_min"] / cand["wall_min"]
                row.update({f"{k}_ref": ref[k] for k in _SUMMARIES})
                row.update({f"{k}_cand": cand[k] for k in _SUMMARIES})
            rows.append(row)
    return rows


def compare_refs(
    ref1,
    ref2,
    estimators,
    scenarios=None,
    n_timepoints=None,
    n_instances=None,
    repeats=5,
    rtol=1e-12,
    atol=1e-12,
    exact=False,
    repo=None,
):
    """Compare performance and outputs of estimators between two git refs.

    Each ref is checked out to a temporary git worktree, and measured in a separate
    process. Timed runs alternate between the two processes.
    Both use the current python environment, and the current version of this utility,
    so refs do not need to contain it.

    Parameters
    ----------
    ref1, ref2 : str
        git refs to compare, e.g., branch, tag or commit. ``ref1`` is the reference.
        "." is the current working tree, including uncommitted changes.
    estimators : str or list of str
        estimators to compare, as specification strings for ``sktime.registry.craft``,
        e.g., "NaiveForecaster" or "NaiveForecaster(strategy='mean')"
    scenarios : list of TestScenario or str, or dict of these, optional
        see ``measure``, default = all applicable scenarios.
        The same data is used for both refs, from the scenarios in the current sktime.
    n_timepoints, n_instances : int, optional, default = default size of each scenario
        see ``measure``
    repeats : int, optional, default = 5
        number of timed runs per ref and scenario
    rtol, atol : float, optional, default = 1e-12
        see ``compare_outputs``
    exact : bool, optional, default = False
        see ``compare_outputs``
    repo : str or Path, optional, default = git repository of the working directory
        path to the sktime repository

    Returns
    -------
    pd.DataFrame
        One row per estimator, scenario and method, with columns:

        * ``estimator``, ``scenario``, ``method``
        * ``parity``, ``max_abs_diff``, ``message``: see ``check_parity``.
          ``parity`` is missing for methods without output, such as ``fit``.
        * ``speedup``: ``wall_min_ref / wall_min_cand``
        * measurements for both refs, with suffixes ``_ref`` and ``_cand``,
          see ``measure``

        ``attrs`` contains ``refs``, ``commits``, ``sizes`` and ``environment``.
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, found {repeats}.")
    if isinstance(estimators, str):
        estimators = [estimators]
    repo = _git("rev-parse", "--show-toplevel", repo=repo)
    options = {"rtol": rtol, "atol": atol, "exact": exact}
    sizes = {"n_timepoints": n_timepoints, "n_instances": n_instances}
    scenario_options = {"scenarios": scenarios, **sizes}

    rows = []
    with (
        _checkout(ref1, repo) as (path1, commit1),
        _checkout(ref2, repo) as (
            path2,
            commit2,
        ),
    ):
        with _Worker(path1) as worker1, _Worker(path2) as worker2:
            workers = [worker1, worker2]
            for spec in estimators:
                for row in _compare_estimator(
                    workers, spec, repeats, options, **scenario_options
                ):
                    rows.append({"estimator": spec, **row})
            environment = worker2.info["environment"]

    columns = ["estimator", "scenario", "method"]
    columns += ["parity", "max_abs_diff", "message", "speedup"]
    columns += [f"{k}_{s}" for k in _SUMMARIES for s in ["ref", "cand"]]
    results = pd.DataFrame(rows, columns=columns)
    results.attrs = {
        "refs": [ref1, ref2],
        "commits": [commit1, commit2],
        "sizes": {k: v for k, v in sizes.items() if v is not None},
        "environment": environment,
    }
    return results


def _parity_holds(results):
    """Check that no output differs, and that each estimator was compared."""
    if results["parity"].isin(["different", "candidate error"]).any():
        return False
    compared = results["parity"].isin(["equal", "skipped"])
    return len(results) > 0 and compared.groupby(results["estimator"]).any().all()


def _to_markdown(results):
    """Format the result of ``compare_refs`` as a markdown report."""
    refs, commits = results.attrs["refs"], results.attrs["commits"]
    names = [r if r == "." else f"{r} ({c})" for r, c in zip(refs, commits)]
    names = ["working tree" if n == "." else n for n in names]
    env = ", ".join(f"{k} {v}" for k, v in results.attrs["environment"].items())

    header = ["Estimator", "Scenario", "Method", "Time (ms)", "Speedup", "Noise"]
    header += ["Peak memory (MB)", *[f"`{c}`" for c in COUNTERS]]
    header += ["Parity", "Max abs diff"]

    def pair(row, key, fmt, scale=1):
        values = [row[f"{key}_{s}"] * scale for s in ["ref", "cand"]]
        return " -> ".join("-" if np.isnan(v) else format(v, fmt) for v in values)

    lines = []
    for _, row in results.iterrows():
        scenario = "-" if pd.isna(row["scenario"]) else row["scenario"]
        failed = pd.isna(row["method"])
        cells = [f"`{row['estimator']}`", scenario, "-" if failed else row["method"]]
        if failed:
            cells += ["-"] * (4 + len(COUNTERS))
        else:
            cells += [pair(row, "wall_min", ".2f", 1e3), f"{row['speedup']:.2f}x"]
            cells += [pair(row, "wall_riqr", ".0%"), pair(row, "peak_mb", ".2f")]
            cells += [pair(row, c, ",.0f") for c in COUNTERS]
        diff = row["max_abs_diff"]
        cells += ["-" if pd.isna(row["parity"]) else row["parity"]]
        cells += ["-" if np.isnan(diff) else f"{diff:.2g}"]
        lines.append([str(c).replace("|", "\\|") for c in cells])

    table = [header, ["---"] * len(header), *lines]
    sizes = "".join(f", {k}={v}" for k, v in results.attrs["sizes"].items())
    report = [f"Comparing {names[0]} -> {names[1]}{sizes}", ""]
    report += ["| " + " | ".join(line) + " |" for line in table]
    messages = results[results["message"].fillna("") != ""]
    if len(messages) > 0:
        report.append("")
    for _, row in messages.iterrows():
        where = [row[k] for k in ["estimator", "scenario", "method"]]
        where = ", ".join(str(x) for x in where if not pd.isna(x))
        report.append(f"- {where}: {row['parity']}, {row['message']}")
    report += ["", "Time is the minimum, noise the relative interquartile range."]
    report += [f"Environment: {env}"]
    return "\n".join(report)
