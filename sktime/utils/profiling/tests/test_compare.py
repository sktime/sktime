"""Tests for comparison of git refs."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sktime
from sktime.tests.test_switch import run_test_module_changed
from sktime.utils._testing.hierarchical import _make_hierarchical
from sktime.utils._testing.scenarios import TestScenario
from sktime.utils.profiling import compare_refs
from sktime.utils.profiling.__main__ import main
from sktime.utils.profiling._compare import _parity_holds, _Worker

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("sktime.utils.profiling"),
    reason="run only if profiling module has changed",
)

REPO = Path(sktime.__file__).parents[1]


def _git(*args, cwd):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    cmd = ["git", *identity, *args]
    subprocess.run(cmd, cwd=cwd, check=True, capture_output=True)  # noqa: S603


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    """Clone of sktime, with commits that change the output and cost of estimators."""
    if not (REPO / ".git").exists():
        pytest.skip("requires a git checkout of sktime")
    path = tmp_path_factory.mktemp("clone") / "sktime"
    _git("clone", "--shared", "--no-tags", str(REPO), str(path), cwd=REPO)
    _git("tag", "base", cwd=path)

    _git("switch", "-c", "old", cwd=path)
    utils = path / "sktime" / "utils"
    shutil.copy(utils / "profiling" / "_classifier.py", utils / "_profiling.py")
    shutil.rmtree(utils / "profiling")
    (utils / "_profiling.py").rename(utils / "profiling.py")
    _git("add", "-A", cwd=path)
    _git("commit", "--no-verify", "-m", "profiling as module", cwd=path)
    _git("switch", "-", cwd=path)

    naive = path / "sktime" / "forecasting" / "naive" / "__init__.py"
    with open(naive, "a") as f:
        f.write(
            "\n_old = NaiveForecaster._predict\n"
            "def _new(self, fh, X):\n"
            "    print('printed by estimator')\n"
            "    for _ in range(1000):\n"
            "        abs(0)\n"
            "    return _old(self, fh, X) + 0.5\n"
            "NaiveForecaster._predict = _new\n"
        )
    _git("commit", "--no-verify", "-am", "change naive", cwd=path)
    return path


def test_compare_refs(repo):
    """Test that changes of output and cost between refs are found."""
    res = compare_refs(
        "base",
        "HEAD",
        ["NaiveForecaster", "TrendForecaster()"],
        scenarios=["ForecasterFitPredictUnivariateNoXEarlyFh"],
        repeats=2,
        repo=repo,
    )
    assert res["method"].tolist() == ["fit", "predict"] * 2
    assert res["parity"].fillna("").tolist() == ["", "different", "", "equal"]
    assert res["max_abs_diff"][1] == pytest.approx(0.5)
    assert (res["speedup"] > 0).all()

    extra_calls = res["calls_total_cand"] - res["calls_total_ref"]
    assert extra_calls[1] >= 1000
    assert extra_calls[3] == 0

    worktrees = subprocess.run(
        ["git", "worktree", "list"], cwd=repo, capture_output=True, text=True
    )
    assert len(worktrees.stdout.splitlines()) == 1


def test_compare_refs_without_harness(repo):
    """Test comparing with a ref where profiling is a module, as before the harness."""
    res = compare_refs(
        "old",
        "base",
        "NaiveForecaster",
        scenarios=["ForecasterFitPredictUnivariateNoXEarlyFh"],
        repeats=1,
        repo=repo,
    )
    assert res["parity"].dropna().tolist() == ["equal"]


def test_compare_refs_custom_scenario(repo):
    """Test scenarios with custom data, which is the same for both refs."""
    y = _make_hierarchical(hierarchy_levels=(20,), random_state=0)
    args = {"fit": {"y": y, "fh": [1, 2]}, "predict": {}}
    scenarios = {"panel, 20": TestScenario(args, ["fit", "predict"])}
    res = compare_refs(
        "base", "base", "NaiveForecaster", scenarios, repeats=1, repo=repo
    )
    assert res["scenario"].tolist() == ["panel, 20"] * 2
    assert res["parity"][1] == "equal"
    assert res["clone_ref"][0] == 20
    assert (res["calls_total_ref"] == res["calls_total_cand"]).all()


def test_compare_refs_random_scenario(repo):
    """Test that a scenario without random seed has the same data for both refs."""
    res = compare_refs(
        "base",
        "base",
        "ExponentTransformer",
        ["TransformerFitTransformPanelUnivariateWithClassYOnlyFit"],
        repeats=2,
        repo=repo,
    )
    assert res["parity"][1] == "equal"


def test_cli(repo, monkeypatch, capsys):
    """Test report and exit code of the command line interface."""
    monkeypatch.chdir(repo)
    args = ["--estimator", "NaiveForecaster", "--repeats", "1"]
    args += ["--scenarios", "ForecasterFitPredictUnivariateNoXEarlyFh"]

    assert main(["compare", "base", ".", *args]) == 1
    report = capsys.readouterr().out
    assert "-> working tree" in report
    assert "values differ, max abs diff 0.5" in report

    assert main(["compare", "base", "base", *args, "--n-timepoints", "50"]) == 0
    report = capsys.readouterr().out
    assert "n_timepoints=50" in report
    assert "| equal | 0 |" in report

    assert main(["compare", "base", "base", *args, "--estimator", "NoEstimator"]) == 1
    assert "- NoEstimator: both error, NameError" in capsys.readouterr().out

    args = ["--estimator", "NaiveForecaster", "--scenarios", "NoScenario"]
    assert main(["compare", "base", "base", *args]) == 1
    assert "Unknown scenarios ['NoScenario']" in capsys.readouterr().out


def test_compare_refs_unknown_ref(repo):
    """Test that an unknown ref raises the error of git."""
    with pytest.raises(RuntimeError, match="no-such-ref"):
        compare_refs("no-such-ref", "HEAD", "NaiveForecaster", repo=repo)


def test_worker_errors(tmp_path):
    """Test that the log of a stopped worker and a wrong path are reported."""
    with pytest.raises(RuntimeError, match="Expected sktime from"):
        with _Worker(tmp_path):
            pass

    (tmp_path / "sktime").mkdir()
    (tmp_path / "sktime" / "__init__.py").write_text("raise ImportError('broken')")
    with pytest.raises(RuntimeError, match="ImportError: broken"):
        with _Worker(tmp_path):
            pass

    with pytest.raises(RuntimeError, match="stopped"):
        with _Worker(REPO) as worker:
            worker.process.kill()
            worker.process.wait()
            worker("info")


@pytest.mark.parametrize(
    "parity, expected",
    [
        ({"a": [None, "equal"]}, True),
        ({"a": ["equal", "reference error"]}, True),
        ({"a": ["equal", "both error"]}, True),
        ({"a": ["skipped"]}, True),
        ({"a": ["equal", "different"]}, False),
        ({"a": ["equal", "candidate error"]}, False),
        ({"a": ["equal"], "b": ["both error"]}, False),
        ({"a": [np.nan]}, False),
        ({}, False),
    ],
)
def test_parity_holds(parity, expected):
    """Test that parity holds only if outputs of all estimators were compared."""
    rows = [(est, value) for est, values in parity.items() for value in values]
    results = pd.DataFrame(rows, columns=["estimator", "parity"])
    assert _parity_holds(results) == expected
