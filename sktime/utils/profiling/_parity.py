"""Parity checks, i.e., comparison of outputs of two implementations."""

import numpy as np
import pandas as pd

from sktime.utils.profiling._measure import (
    _format_error,
    _get_calls,
    _prepare,
    _run_scenario,
)


def _is_nested(df):
    return any(
        pd.api.types.is_object_dtype(dtype)
        and len(df) > 0
        and isinstance(df.iloc[0, i], pd.Series)
        for i, dtype in enumerate(df.dtypes)
    )


def _normalize(output):
    """Convert output to a tuple of pd.DataFrame and str name of the original type."""
    name = type(output).__name__
    if type(output).__module__.startswith("polars"):
        from sktime.datatypes._adapter.polars import convert_polars_to_pandas

        return convert_polars_to_pandas(output, infer_freq=False), f"polars.{name}"
    if isinstance(output, pd.DataFrame):
        if _is_nested(output):
            rows = [pd.DataFrame(dict(row)) for _, row in output.iterrows()]
            return pd.concat(rows, keys=output.index), "nested DataFrame"
        return output, name
    if isinstance(output, pd.Series):
        return output.to_frame(), name
    if isinstance(output, np.ndarray) and output.ndim > 0:
        if output.ndim == 1:
            return pd.DataFrame(output), "ndarray, 1D"
        columns = pd.MultiIndex.from_product([range(n) for n in output.shape[1:]])
        values = output.reshape(len(output), len(columns))
        return pd.DataFrame(values, columns=columns), f"ndarray, {output.ndim}D"
    if isinstance(output, list) and all(isinstance(x, pd.DataFrame) for x in output):
        if len(output) > 0:
            return pd.concat(output, keys=range(len(output))), "list of DataFrame"
    if np.isscalar(output):
        return pd.DataFrame([output]), "scalar"
    raise TypeError(f"Comparison of outputs of type {type(output)} is not supported.")


def _same_labels(a, b):
    return a.equals(b) and list(a.names) == list(b.names)


def _compare_columns(ref, cand, rtol, atol):
    """Compare two pd.Series by position, return (is close, max absolute diff)."""
    ref, cand = ref.infer_objects(), cand.infer_objects()
    if not all(pd.api.types.is_numeric_dtype(x) for x in [ref, cand]):
        a, b = ref.to_numpy(dtype=object), cand.to_numpy(dtype=object)
        both_na = np.asarray(pd.isna(a)) & np.asarray(pd.isna(b))
        close = all(na or bool(np.all(x == y)) for na, x, y in zip(both_na, a, b))
        return close, 0.0 if close else np.nan

    is_float = any(x.dtype.kind in "fc" for x in [ref, cand])
    dtype = complex if any(x.dtype.kind == "c" for x in [ref, cand]) else float
    a, b = (x.to_numpy(dtype=dtype, na_value=np.nan) for x in [ref, cand])
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    if same.all():
        return True, 0.0
    diff = np.abs(a[~same] - b[~same])
    diff = np.where(np.isnan(diff), np.inf, diff)
    close = is_float and np.isclose(b, a, rtol=rtol, atol=atol, equal_nan=True).all()
    return bool(close), float(diff.max())


def _compare_normalized(
    reference,
    candidate,
    rtol=1e-12,
    atol=1e-12,
    exact=False,
    check_type=True,
    check_index=True,
):
    """Compare two outputs of ``_normalize``, see ``compare_outputs``."""
    from sktime.utils.deep_equals import deep_equals

    (ref, ref_type), (cand, cand_type) = reference, candidate

    res = {"equal": False, "same_type": ref_type == cand_type}
    res["same_index"] = _same_labels(ref.index, cand.index)
    res["same_index"] &= _same_labels(ref.columns, cand.columns)
    res["close"], res["max_abs_diff"] = False, np.nan

    if ref.shape == cand.shape:
        res["same_type"] &= list(ref.dtypes) == list(cand.dtypes)
        columns = [
            _compare_columns(ref.iloc[:, i], cand.iloc[:, i], rtol, atol)
            for i in range(ref.shape[1])
        ]
        res["close"] = all(close for close, _ in columns)
        res["max_abs_diff"] = float(np.max([diff for _, diff in columns], initial=0))
    res["exact"] = bool(res["same_type"] and deep_equals(ref, cand))

    messages = []
    if check_type and not res["same_type"]:
        messages.append(
            f"type or dtypes differ: {ref_type} {sorted(set(map(str, ref.dtypes)))}, "
            f"{cand_type} {sorted(set(map(str, cand.dtypes)))}"
        )
    if ref.shape != cand.shape:
        messages.append(f"shapes differ: {ref.shape}, {cand.shape}")
    elif not res["close"]:
        messages.append(f"values differ, max abs diff {res['max_abs_diff']:.2g}")
    if check_index and ref.shape == cand.shape and not res["same_index"]:
        messages.append("index or columns differ")
    if exact and not res["exact"] and not messages:
        messages.append("not exactly equal")

    res["equal"] = not messages
    res["message"] = "; ".join(messages)
    return res


def compare_outputs(
    reference,
    candidate,
    rtol=1e-12,
    atol=1e-12,
    exact=False,
    check_type=True,
    check_index=True,
):
    """Compare two outputs of estimator methods, e.g., an output and a stored one.

    Outputs are converted to ``pd.DataFrame`` and compared by type, index, and values.

    Parameters
    ----------
    reference, candidate : pandas, polars or numpy object, list of pd.DataFrame, scalar
        outputs to compare
    rtol, atol : float, optional, default = 1e-12
        relative and absolute tolerance for float values, as in ``np.isclose``.
        All other values are compared exactly.
    exact : bool, optional, default = False
        whether outputs need to be equal without tolerance
    check_type : bool, optional, default = True
        whether container type and dtypes need to be the same.
        Set to False to compare, e.g., ``pandas`` with ``polars`` outputs.
    check_index : bool, optional, default = True
        whether index and columns need to be the same, including names.
        If False, values are compared by position.

    Returns
    -------
    dict with keys

        * ``equal`` : bool, whether all requested checks passed
        * ``same_type``, ``same_index``, ``close``, ``exact`` : bool, individual checks,
          including those that were not requested
        * ``max_abs_diff`` : float, inf if only one of two values is nan or infinite,
          nan if values cannot be subtracted
        * ``message`` : str, description of failed checks

    Examples
    --------
    >>> import numpy as np
    >>> from sktime.utils.profiling import compare_outputs
    >>> result = compare_outputs(np.array([1.0, 2.0]), np.array([1.0, 2.5]))
    >>> result["equal"], result["max_abs_diff"]
    (False, 0.5)
    """
    return _compare_normalized(
        _normalize(reference),
        _normalize(candidate),
        rtol=rtol,
        atol=atol,
        exact=exact,
        check_type=check_type,
        check_index=check_index,
    )


def _is_stochastic(est):
    if not hasattr(est, "get_tag"):
        return False
    return est.get_tag("property:randomness", None, raise_error=False) == "stochastic"


def _compare_runs(reference, candidate, stochastic, options):
    """Compare normalized outputs of two runs of a scenario.

    Parameters
    ----------
    reference, candidate : tuple of dict and str or None
        raw measurements by method, and error, as returned by ``_try_run``
    stochastic : bool, whether to skip the comparison
    options : dict, passed to ``_compare_normalized``

    Returns
    -------
    list of dict, one per method, or a single one with method None if a run failed
    """
    (ref_raw, ref_error), (cand_raw, cand_error) = reference, candidate
    if ref_error or cand_error:
        parity = "reference error" if ref_error else "candidate error"
        parity = "both error" if ref_error and cand_error else parity
        return [{"method": None, "parity": parity, "message": cand_error or ref_error}]

    rows = []
    for method, ref_step in ref_raw.items():
        outputs = [x["output"] for x in [ref_step, cand_raw[method]] if "output" in x]
        if len(outputs) == 0:
            res = {"parity": None}
        elif stochastic:
            res = {"parity": "skipped", "message": "estimator is stochastic"}
        elif len(outputs) == 1:
            res = {"parity": "different", "message": "only one has an output"}
        else:
            res = _compare_normalized(*outputs, **options)
            res["parity"] = "equal" if res.pop("equal") else "different"
        rows.append({"method": method, **res})
    return rows


def _as_single_step(raw):
    """Combine measurements of a method sequence, keeping the last output."""
    steps = list(raw.values())
    wall = [sum(x) for x in zip(*[step["wall"] for step in steps])]
    return {"call": {**steps[-1], "wall": wall}}


def _try_run(est, calls, repeats, **kwargs):
    """Run pickled calls, return raw measurements with normalized outputs, and error."""
    try:
        raw = _run_scenario(est, calls, repeats, **kwargs)
        for step in raw.values():
            if "output" in step:
                step["output"] = _normalize(step["output"])
        return raw, None
    except Exception as e:
        return {}, _format_error(e)


def check_parity(
    reference,
    candidate,
    scenarios=None,
    n_timepoints=None,
    n_instances=None,
    repeats=3,
    rtol=1e-12,
    atol=1e-12,
    exact=False,
    check_type=True,
    check_index=True,
    raise_exceptions=False,
):
    """Check that two implementations have the same outputs, and compare their speed.

    Parameters
    ----------
    reference, candidate : sktime estimator (object or class), or function
        Implementations to compare, e.g., an old class and its replacement,
        or the same estimator with two different configs.
        Functions are called once per scenario, with the arguments of all methods,
        e.g., ``f(y=y, fh=fh)``, and compared to the output of the last method.
        This requires scenarios where no argument differs between methods.
        All ``random_state`` parameters are set to a fixed value.
    scenarios : list of TestScenario or str, or dict of these, optional
        see ``measure``, default = all scenarios applicable to ``reference``,
        or to ``candidate`` if ``reference`` is a function
    n_timepoints, n_instances : int, optional, default = default size of each scenario
        see ``measure``
    repeats : int, optional, default = 3
        number of timed runs per scenario
    rtol, atol : float, optional, default = 1e-12
        see ``compare_outputs``
    exact, check_type, check_index : bool, optional
        see ``compare_outputs``
    raise_exceptions : bool, optional, default = False
        whether to raise an ``AssertionError`` unless parity is "equal" in all rows

    Returns
    -------
    pd.DataFrame
        One row per scenario and method with an output, with columns:

        * ``scenario``, ``method``
        * ``parity`` : "equal", "different", "reference error", "candidate error",
          "both error", or "skipped" for estimators that are tagged as stochastic
        * ``same_type``, ``same_index``, ``close``, ``exact``, ``max_abs_diff``,
          ``message``: see ``compare_outputs``
        * ``wall_reference``, ``wall_candidate`` : minimum run time, in seconds
        * ``speedup`` : ``wall_reference / wall_candidate``

    Examples
    --------
    >>> from sktime.utils.profiling import check_parity
    >>> from sktime.forecasting.naive import NaiveForecaster
    >>> from sktime.forecasting.trend import TrendForecaster
    >>> result = check_parity(NaiveForecaster(), TrendForecaster())
    >>> result["parity"].unique().tolist()
    ['different']
    """
    if repeats < 1:
        raise ValueError(f"repeats must be at least 1, found {repeats}.")
    ref, cand = _prepare(reference), _prepare(candidate)
    has_function = not all(hasattr(est, "clone") for est in [ref, cand])
    est = ref if hasattr(ref, "clone") else cand
    calls = _get_calls(est, scenarios, n_timepoints, n_instances)
    if len(calls) == 0:
        raise ValueError("scenarios must not be empty.")
    stochastic = _is_stochastic(ref) or _is_stochastic(cand)
    options = {
        "rtol": rtol,
        "atol": atol,
        "exact": exact,
        "check_type": check_type,
        "check_index": check_index,
    }

    rows = []
    for name, scenario_calls in calls.items():
        ref_raw, ref_error = _try_run(ref, scenario_calls, repeats)
        cand_raw, cand_error = _try_run(cand, scenario_calls, repeats)
        if has_function and not ref_error and not cand_error:
            ref_raw, cand_raw = _as_single_step(ref_raw), _as_single_step(cand_raw)

        runs = (ref_raw, ref_error), (cand_raw, cand_error)
        for row in _compare_runs(*runs, stochastic, options):
            if row["parity"] is None:
                continue
            row["scenario"] = name
            if row["method"] is not None:
                wall = [min(raw[row["method"]]["wall"]) for raw in [ref_raw, cand_raw]]
                row["wall_reference"], row["wall_candidate"] = wall
                row["speedup"] = wall[0] / wall[1]
            rows.append(row)

    columns = ["scenario", "method", "parity"]
    columns += ["same_type", "same_index", "close", "exact", "max_abs_diff", "message"]
    columns += ["wall_reference", "wall_candidate", "speedup"]
    results = pd.DataFrame(rows, columns=columns)

    if raise_exceptions:
        failed = results[results["parity"] != "equal"]
        if len(failed) > 0 or len(results) == 0:
            details = failed[["scenario", "method", "parity", "message"]]
            raise AssertionError(f"Parity check failed:\n{details.to_string()}")
    return results
