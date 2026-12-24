"""Measurement of time, memory and call counts of estimator methods."""

import cProfile
import gc
import os
import pickle
import platform
import pstats
import time
import tracemalloc
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from inspect import isclass
from pathlib import Path

import numpy as np
import pandas as pd

# counter name -> (end of file path, function name)
_COUNTED = {
    "check_is_mtype": ("sktime/datatypes/_check.py", "check_is_mtype"),
    "convert_to": ("sktime/datatypes/_convert.py", "convert_to"),
    "clone": ("skbase/base/_base.py", "clone"),
}
COUNTERS = ["calls_total", *_COUNTED]


def _timed(func, kwargs):
    wall, cpu = time.perf_counter(), time.process_time()
    output = func(**kwargs)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    return {"wall": [wall], "cpu": [cpu], "output": output}


def _traced(func, kwargs):
    tracemalloc.start()
    try:
        func(**kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {"peak_mb": peak / 2**20}


def _counted(func, kwargs):
    profile = cProfile.Profile()
    gc.disable()
    try:
        profile.runcall(func, **kwargs)
    finally:
        gc.enable()
    stats = pstats.Stats(profile).stats
    counts = {"calls_total": sum(stat[1] for stat in stats.values())}
    for counter, (path, name) in _COUNTED.items():
        counts[counter] = sum(
            stat[1]
            for (file, _, func_name), stat in stats.items()
            if func_name == name and Path(file).as_posix().endswith(path)
        )
    return counts


def _merge_kwargs(calls):
    """Combine the arguments of all calls, to pass them to a single function."""
    from sktime.utils.deep_equals import deep_equals

    merged = {}
    for method, kwargs in calls:
        for key, value in kwargs.items():
            if key in merged and not deep_equals(merged[key], value):
                raise ValueError(
                    f"Scenario cannot be used with a function, as {key} in {method} "
                    "differs from an earlier method."
                )
            merged[key] = value
    return merged


def _run_once(est, calls, probe):
    """Run pickled calls on a clone of est, return dict method -> result.

    If est is a function, it is called once, with the arguments of all methods.
    """
    calls = pickle.loads(calls)  # noqa: S301
    if hasattr(est, "clone"):
        est = est.clone()
        steps, seen = {}, Counter()
        for method, kwargs in calls:
            seen[method] += 1
            name = method if seen[method] == 1 else f"{method}_{seen[method]}"
            steps[name] = (getattr(est, method), kwargs)
    else:
        steps = {"call": (est, _merge_kwargs(calls))}

    results = {}
    for method, (func, kwargs) in steps.items():
        gc.collect()
        results[method] = probe(func, kwargs)
        if results[method].get("output") is est:
            del results[method]["output"]
    return results


def _run_scenario(est, calls, repeats, warmup=True, memory=False, counters=False):
    """Run pickled calls repeatedly, return dict method -> raw measurements."""
    if warmup:
        _run_once(est, calls, _timed)
    results = {}
    for _ in range(repeats):
        _merge(results, _run_once(est, calls, _timed))
    if memory:
        _merge(results, _run_once(est, calls, _traced))
    if counters:
        _merge(results, _run_once(est, calls, _counted))
    return results


def _merge(results, new):
    """Add new raw measurements to results, in place."""
    for method, values in new.items():
        old = results.setdefault(method, {})
        for key, value in values.items():
            if key in ["wall", "cpu"]:
                old[key] = old.get(key, []) + value
            else:
                old[key] = value


def _summarize(raw):
    """Summarize raw measurements of one method to a flat dict."""
    summary = {}
    for key in ["wall", "cpu"]:
        q25, median, q75 = np.percentile(raw[key], [25, 50, 75])
        summary[f"{key}_min"] = min(raw[key])
        summary[f"{key}_median"] = median
        enough = len(raw[key]) > 1 and median > 0
        summary[f"{key}_riqr"] = (q75 - q25) / median if enough else np.nan
    summary.update({k: raw[k] for k in ["peak_mb", *COUNTERS] if k in raw})
    return summary


def _prepare(est):
    """Coerce est to an instance, with all random_state parameters set to 42."""
    if not hasattr(est, "clone"):
        return est
    if isclass(est):
        try:
            est = est()
        except TypeError:
            est = est.create_test_instance()
    est = est.clone()
    seeds = {
        key: 42
        for key in est.get_params(deep=True)
        if key == "random_state" or key.endswith("__random_state")
    }
    return est.set_params(**seeds) if seeds else est


def _pickle_calls(scenario, est):
    """Pickle list of (method, kwargs) of a scenario.

    Runs unpickle the calls, as copies would share cached properties of pandas indices.
    """
    methods = scenario.default_method_sequence or scenario.default_arg_sequence
    keys = scenario.default_arg_sequence or methods
    if methods is None:
        raise ValueError("Scenarios must have a default_method_sequence.")
    calls = [
        (method, scenario.get_args(key, obj=est))
        for method, key in zip(methods, keys, strict=True)
        # scenarios for regressors contain predict_proba, which they do not have
        if method != "predict_proba" or hasattr(est, method)
    ]
    return pickle.dumps(calls)


def _resize(scenario, **sizes):
    """Return scenario with the given sizes, ignoring sizes it does not support."""
    params = scenario.get_param_names()
    sizes = {k: v for k, v in sizes.items() if v and k in params}
    return type(scenario)(**sizes) if sizes else scenario


def _get_calls(est, scenarios=None, n_timepoints=None, n_instances=None):
    """Coerce arguments of ``measure`` to dict scenario name -> pickled calls."""
    from sktime.registry import scitype
    from sktime.utils._testing.scenarios_getter import retrieve_scenarios

    sizes = {"n_timepoints": n_timepoints, "n_instances": n_instances}
    if scenarios is None:
        scenarios = [_resize(s, **sizes) for s in retrieve_scenarios(est)]
        if len(scenarios) == 0:
            raise ValueError(f"No test scenarios are applicable to {est}.")
    if isinstance(scenarios, str):
        scenarios = [scenarios]
    if not isinstance(scenarios, dict):
        names = [s if isinstance(s, str) else type(s).__name__ for s in scenarios]
        if len(set(names)) < len(names):
            raise ValueError("Names of scenarios must be unique, pass a dict instead.")
        scenarios = dict(zip(names, scenarios))

    if any(isinstance(s, str) for s in scenarios.values()):
        known = retrieve_scenarios(scitype(est))
        known = {type(s).__name__: s for s in known}
        unknown = [s for s in scenarios.values() if isinstance(s, str)]
        unknown = [s for s in unknown if s not in known]
        if unknown:
            raise ValueError(f"Unknown scenarios {unknown}, choose from {list(known)}.")
        scenarios = {
            name: _resize(known[s], **sizes) if isinstance(s, str) else s
            for name, s in scenarios.items()
        }
    for size, value in sizes.items():
        used = [getattr(s, size, None) == value for s in scenarios.values()]
        if value is not None and len(used) > 0 and not any(used):
            raise ValueError(f"None of the scenarios supports {size}.")
    return {name: _pickle_calls(s, est) for name, s in scenarios.items()}


def _format_error(e):
    return f"{type(e).__name__}: {e}"


def _environment():
    """Versions and hardware that measurements depend on."""
    import sktime

    env = {"python": platform.python_version(), "sktime": sktime.__version__}
    for package in ["numpy", "pandas", "scikit-learn", "scikit-base", "polars"]:
        try:
            env[package] = version(package)
        except PackageNotFoundError:
            continue
    env["platform"] = platform.platform()
    env["cpu"] = platform.processor() or platform.machine()
    env["cpu_count"] = os.cpu_count()
    return env


def measure(
    estimator,
    scenarios=None,
    n_timepoints=None,
    n_instances=None,
    repeats=5,
    memory=True,
    counters=True,
):
    """Measure time, memory and call counts of an estimator's methods.

    Every scenario is run once for warm-up, then ``repeats`` times for timing.
    Memory and call counts are taken in one additional run each, as they slow down
    execution. Each run uses a new clone of ``estimator`` and new data.

    Parameters
    ----------
    estimator : sktime estimator, object or class
        Classes are constructed with default parameters if possible,
        otherwise via ``create_test_instance``.
        All ``random_state`` parameters are set to a fixed value.
    scenarios : list of TestScenario or str, or dict of these, optional
        Data and methods to run, from ``sktime.utils._testing``.
        Strings are class names of existing scenarios, and are used even if the scenario
        is not applicable to ``estimator`` by its tags.
        If dict, keys are used as names in the results, otherwise class names.
        default = all applicable scenarios, from ``retrieve_scenarios``
    n_timepoints, n_instances : int, optional, default = default size of each scenario
        Number of time points and number of series of default and named scenarios,
        ignored by scenarios that do not support them. Objects in ``scenarios`` are
        not changed.
    repeats : int, optional, default = 5
        number of timed runs per scenario
    memory : bool, optional, default = True
        whether to measure peak memory
    counters : bool, optional, default = True
        whether to count function calls

    Returns
    -------
    pd.DataFrame
        One row per scenario and method, with columns:

        * ``estimator``, ``scenario``, ``method``
        * ``wall_min``, ``wall_median``, ``cpu_min``, ``cpu_median``: seconds
        * ``wall_riqr``, ``cpu_riqr``: interquartile range relative to the median,
          as an indication of noise
        * ``peak_mb``: peak memory allocated in the method, as traced by
          ``tracemalloc``, i.e., without most allocations in compiled libraries
        * ``calls_total``: number of function calls in the calling thread
        * ``check_is_mtype``, ``convert_to``, ``clone``: number of calls to these
          functions. All counts are reproducible within one python environment.
        * ``error``: the error if the scenario failed, otherwise missing.
          Failed scenarios have a single row.

        ``attrs["environment"]`` contains package versions and hardware.

    Examples
    --------
    >>> from sktime.utils.profiling import measure
    >>> from sktime.forecasting.naive import NaiveForecaster
    >>> results = measure(NaiveForecaster(), repeats=2)

    Scaling with the number of series:

    >>> from sktime.utils._testing.scenarios_forecasting import (
    ...     ForecasterFitPredictPanelSimple,
    ... )
    >>> scenarios = {
    ...     f"panel, {n}": ForecasterFitPredictPanelSimple(n_instances=n)
    ...     for n in [10, 20]
    ... }
    >>> results = measure(NaiveForecaster(), scenarios, repeats=2)
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, found {repeats}.")
    est = _prepare(estimator)
    all_calls = _get_calls(est, scenarios, n_timepoints, n_instances)

    rows = []
    for name, calls in all_calls.items():
        key = {"estimator": str(est), "scenario": name}
        try:
            raw = _run_scenario(est, calls, repeats, memory=memory, counters=counters)
        except Exception as e:
            rows.append({**key, "method": None, "error": _format_error(e)})
            continue
        for method, values in raw.items():
            rows.append({**key, "method": method, **_summarize(values), "error": None})

    columns = ["estimator", "scenario", "method"]
    columns += [f"{k}_{s}" for k in ["wall", "cpu"] for s in ["min", "median", "riqr"]]
    columns += ["peak_mb"] * memory + COUNTERS * counters + ["error"]
    results = pd.DataFrame(rows, columns=columns)
    if counters:
        results = results.astype(dict.fromkeys(COUNTERS, "Int64"))
    results.attrs["environment"] = _environment()
    return results
