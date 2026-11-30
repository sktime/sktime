"""Tools offered to the agentic forecaster.

``ForecastingToolkit`` holds the data and the state shared between tool calls
(crafted objects, evaluation records, backtest forecasts). Each tool is
a plain function whose first argument is the toolkit. The ``agent_tool``
decorator builds the JSON schema the LLM sees from the signature, the type hints
and the numpy-style docstring, so the docstring is the single source of truth for
the tool.
"""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["benheid"]
__all__ = ["ForecastingToolkit", "ToolOutput", "is_valid"]

import base64
import inspect
import io
import json
import math
import re
import types
import warnings
from typing import Literal, NamedTuple, Union, get_args, get_origin, get_type_hints

import numpy as np
from skbase.base import BaseObject

from sktime.forecasting.model_evaluation import evaluate as sktime_evaluate
from sktime.performance_metrics.forecasting import MeanAbsolutePercentageError
from sktime.registry import all_estimators, craft
from sktime.utils.dependencies import _check_estimator_deps
from sktime.utils.plotting import plot_series as _plot_series

# matplotlib is a soft dependency, so it is imported inside the functions using it

_PRIMITIVE_TYPES = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    dict: "object",
}

_DETAILS = ("names", "summary", "signature", "docstring")
# plot_forecast with fold="all" shows at most this many (the last) folds
_MAX_PLOT_FOLDS = 4


class ToolOutput(NamedTuple):
    """Result of a tool call.

    Attributes
    ----------
    text : str
        Tool result for the LLM.
    image : str or None
        Base64 PNG to attach in a follow-up user message.
    finished : bool
        Whether the call ends the search.
    record : dict or None
        Selected record if the call ends the search.
    reason : str or None
        The agent's justification if the call ends the search.
    """

    text: str
    image: str | None = None
    finished: bool = False
    record: dict | None = None
    reason: str | None = None


# ---------------------------------------------------------------------------
# tool registration
# ---------------------------------------------------------------------------


def _parse_docstring(doc):
    """Split a numpy-style docstring into description and parameter docs."""
    lines = inspect.cleandoc(doc or "").splitlines()
    description, param_docs = [], {}
    section, current = None, None
    for i, line in enumerate(lines):
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if nxt and set(nxt) == {"-"}:
            section = line.strip()
            continue
        if line.strip() and set(line.strip()) == {"-"}:
            continue
        if section is None:
            description.append(line)
        elif section == "Parameters":
            if line and not line[0].isspace():
                current = line.split(":")[0].strip()
                param_docs[current] = []
            elif current and line.strip():
                param_docs[current].append(line.strip())
    return (
        " ".join(" ".join(description).split()),
        {k: " ".join(v) for k, v in param_docs.items()},
    )


def _json_schema(annotation):
    """JSON schema of a type annotation."""
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        return {"type": "string", "enum": list(args)}
    if origin in (Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        if len(options) == 1:
            return _json_schema(options[0])
        return {"anyOf": [_json_schema(a) for a in options]}
    if origin is list:
        return {"type": "array", "items": _json_schema(args[0]) if args else {}}
    if annotation in _PRIMITIVE_TYPES:
        return {"type": _PRIMITIVE_TYPES[annotation]}
    raise TypeError(f"unsupported type annotation for an agent tool: {annotation!r}")


def agent_tool(func):
    """Mark ``func`` as a tool an agent can call, by attaching its JSON schema.

    The first parameter is the toolkit and is not exposed to the LLM. The
    function docstring provides the tool description and the parameter
    descriptions. Parameters without a default are required. Which tools an
    agent offers is decided by the agent, e.g. ``AgenticForecaster._tools``.

    Parameters
    ----------
    func : callable
        Tool function taking ``toolkit`` as first argument and returning
        ``ToolOutput``.

    Returns
    -------
    func : callable
        The function itself, with a ``schema`` attribute.
    """
    description, param_docs = _parse_docstring(func.__doc__)
    hints = get_type_hints(func)
    params = list(inspect.signature(func).parameters.values())[1:]

    properties = {}
    required = []
    for param in params:
        prop = _json_schema(hints[param.name])
        if param.name in param_docs:
            prop["description"] = param_docs[param.name]
        properties[param.name] = prop
        if param.default is inspect.Parameter.empty:
            required.append(param.name)

    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required

    func.schema = {"description": description, "parameters": parameters}
    return func


def is_agentic(obj):
    """Whether an estimator instance or class is an agentic (LLM-driven) forecaster.

    True if ``"agentic"`` is in its ``category`` tag.
    """
    try:
        if inspect.isclass(obj):
            category = obj.get_class_tag("category", None)
        else:
            category = obj.get_tag("category", None, raise_error=False)
    except Exception:  # noqa: BLE001 - objects without sktime tags
        return False
    if isinstance(category, str):
        category = [category]
    return "agentic" in (category or [])


def find_agentic(obj):
    """Return the class name of the first agentic estimator in ``obj``, or None.

    Checks ``obj`` itself and all estimators nested in its parameters, e.g.
    steps of pipelines or wrapped forecasters, at any depth.
    """
    stack, seen = [obj], set()
    while stack:
        cur = stack.pop()
        if isinstance(cur, (list, tuple)):
            stack.extend(cur)
            continue
        if not isinstance(cur, BaseObject) or id(cur) in seen:
            continue
        seen.add(id(cur))
        if is_agentic(cur):
            return type(cur).__name__
        stack.extend(cur.get_params(deep=False).values())
    return None


def _registry(estimator_type, filter_tags=None):
    """Return list of (name, class) for an estimator type.

    ``filter_tags`` is passed to ``all_estimators``, see there for semantics.
    """
    # never offer agentic (LLM-driven) forecasters as candidates: nesting them
    # multiplies LLM calls and cost, and could recurse
    return tuple(
        (name, cls)
        for name, cls in all_estimators(
            estimator_types=estimator_type, filter_tags=filter_tags
        )
        if not is_agentic(cls) and _check_estimator_deps(cls, severity="none")
    )


def _signature(cls):
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError):
        return f"{cls.__name__}(...)"
    params = [
        p
        for p in sig.parameters.values()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    sig = sig.replace(parameters=params, return_annotation=sig.empty)
    return f"{cls.__name__}{sig}"


def format_estimators(estimators, detail="names"):
    """Format a list of (name, class) pairs at the requested level of detail."""
    if detail not in _DETAILS:
        raise ValueError(f"detail must be one of {_DETAILS}, got {detail!r}")
    parts = []
    for name, cls in estimators:
        if detail == "names":
            parts.append(name)
        elif detail == "summary":
            first_line = (inspect.getdoc(cls) or "").partition("\n")[0]
            parts.append(f"- {_signature(cls)}: {first_line}")
        elif detail == "signature":
            parts.append(f"- {_signature(cls)}")
        else:
            doc = inspect.getdoc(cls) or "(no docstring)"
            parts.append(f"### {_signature(cls)}\n{doc}")
    sep = "\n\n" if detail == "docstring" else "\n"
    return sep.join(parts)


def estimator_docs_from_spec(spec):
    """Return docstrings of all registered estimators mentioned in a spec."""
    registry = dict(_registry("forecaster") + _registry("transformer"))
    names = dict.fromkeys(re.findall(r"\b([A-Z][A-Za-z0-9]+)\b", spec))
    found = [(name, registry[name]) for name in names if name in registry]
    if not found:
        return "(no documentation found)"
    return format_estimators(found, "docstring")


def _outlier_line(y):
    """Describe outliers in a series, found by sktime's ``HampelDetector``."""
    from sktime.detection.hampel import HampelDetector

    # window of about two seasons, shorter windows flag regular seasonal peaks
    detector = HampelDetector(window_length=min(25, len(y)))
    try:
        ilocs = detector.fit_predict(y)["ilocs"].to_numpy()
    except Exception as e:  # noqa: BLE001 - may fail on degenerate series
        return f"- HampelDetector: unavailable ({type(e).__name__})"
    shown = ", ".join(str(y.index[i]) for i in ilocs[:5])
    return f"- outliers (HampelDetector): {len(ilocs)}" + (
        f", at {shown}" if len(ilocs) else ""
    )


def _param_est_lines(y):
    """Describe a series via sktime parameter estimators, one line per estimator.

    The estimators share the interface ``fit(y).get_fitted_params()``. Stationarity
    and variance tests are run on the series. Seasonality estimators are also run as
    ``Differencer() * estimator``, i.e. on the first differences, since a trend
    would otherwise dominate the autocorrelation.
    Estimators with missing dependencies or failing on the data are skipped.
    """
    lines = []
    for bp in (
        "StationarityADF()",
        "StationarityKPSS()",
        "BreakvarHeteroskedasticityTest()",
        "Differencer() * SeasonalityACF()",
        "Differencer() * SeasonalityPeriodogram()",
    ):
        try:
            est = craft(bp)
            params = est.fit(y).get_fitted_params()
            if "stationary" in params:
                # for the variance test, "stationary_" means constant variance
                yes, no = (
                    ("constant variance", "changing variance")
                    if bp.startswith("Breakvar")
                    else ("stationary", "not stationary")
                )
                verdict = yes if params["stationary"] else no
                result = f"{verdict} (p-value {params['pvalue']:.3f})"
            else:
                sp = int(params["sp"])
                significant = [int(k) for k in params["sp_significant"]][:5]
                result = f"seasonal period {sp}, significant: {significant}"
            lines.append(f"- {bp}: {result}")
        except Exception as e:  # noqa: BLE001 - test may fail on degenerate series
            lines.append(f"- {bp}: unavailable ({type(e).__name__})")
    return lines


def _fig_to_base64(fig):
    """Render a matplotlib figure to a base64-encoded PNG and close it."""
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def is_valid(record):
    """Whether an evaluation record may enter the selection.

    Failed evaluations, and candidates that evaluate without raising but score
    ``nan``, are excluded: ``min`` over a list containing ``nan`` is
    order-dependent, and ``nan < x`` is always False.
    """
    return (
        record is not None
        and record.get("score") is not None
        and math.isfinite(record["score"])
    )


class ForecastingToolkit:
    """Data-facing operations for LLM-driven forecaster search.

    Parameters
    ----------
    y : pd.Series
        Training series. All analysis and evaluation happens on this data only.
    X : pd.DataFrame or None, default=None
        Exogenous data aligned with ``y``.
    cv : sktime splitter
        Cross-validation splitter used by ``evaluate``. Fixed by the user, never
        chosen by the LLM.
    scoring : sktime metric or None, default=None
        Metric used by ``evaluate``. Defaults to ``MeanAbsolutePercentageError``.
    max_evaluations : int or None, default=None
        Maximum number of evaluations; every ``evaluate`` call counts, including
        repeated evaluations of the same forecaster. ``None`` means unlimited.
    forecasters : list of (str), or None, default=None
        Explicit list of allowed forecaster names that the agent can
        use. If None, all available forecasters in the environment can be used.
    transformers : list of (str), or None, default=None
        Explicit list of allowed transformer names that the agent can
        use in pipelines. If None, all available transformers in the environment
        can be used.
    """

    def __init__(
        self,
        y,
        X=None,
        cv=None,
        scoring=None,
        max_evaluations=None,
        forecasters=None,
        transformers=None,
    ):
        self.y = y
        self.X = X
        self.cv = cv
        self.scoring = scoring if scoring is not None else MeanAbsolutePercentageError()
        self.max_evaluations = max_evaluations
        self.forecasters = forecasters
        self.transformers = transformers

        self.objects = {}  # object_id -> {"id", "spec", "forecaster"}
        self.records = []  # one record per evaluation
        # object_id -> DataFrame with y_train/y_test/y_pred, one row per fold
        self._fold_data = {}

    # -- properties ---------------------------------------------------------

    @property
    def lower_is_better(self):
        """Whether lower scores are better for the configured metric."""
        return bool(self.scoring.get_tag("lower_is_better", True, raise_error=False))

    @property
    def metric_name(self):
        """Name of the configured metric."""
        return getattr(self.scoring, "name", type(self.scoring).__name__)

    @property
    def evaluations_left(self):
        """Remaining evaluation budget, or None if unlimited."""
        if self.max_evaluations is None:
            return None
        return max(self.max_evaluations - len(self.records), 0)

    def _sort_key(self, record):
        if not is_valid(record):
            return math.inf
        return record["score"] if self.lower_is_better else -record["score"]

    def best_record(self):
        """Best valid evaluation record, or None."""
        ranked = self.ranked_records()
        return ranked[0] if ranked and is_valid(ranked[0]) else None

    def ranked_records(self):
        """All records, valid ones ranked best first, failures last."""
        return sorted(self.records, key=self._sort_key)

    # -- estimator listing --------------------------------------------------

    def list_estimators(
        self,
        estimator_type,
        name=None,
        tags=None,
        detail="summary",
    ):
        """List available estimators of a type.

        Parameters
        ----------
        estimator_type : {"forecaster", "transformer"}
        name : str or None
            If given, only this estimator (exact class name) is shown.
        tags : dict or None
            Only estimators whose tags match all given values, with the
            semantics of ``filter_tags`` in ``all_estimators``.
        detail : {"names", "summary", "signature", "docstring"}

        Returns
        -------
        str
        """
        estimators = list(_registry(estimator_type, filter_tags=tags or None))
        allowed = (
            self.forecasters if estimator_type == "forecaster" else self.transformers
        )
        if allowed is not None:
            estimators = [(n, c) for n, c in estimators if n in allowed]

        if name is not None:
            estimators = [(n, c) for n, c in estimators if n == name]
            if not estimators:
                with_tags = " with the given tags" if tags else ""
                return (
                    f"No {estimator_type} named {name!r} is available{with_tags}. "
                    f"Call without 'name' to list all."
                )
        if not estimators:
            return f"No {estimator_type}s match the given filters."
        if detail == "docstring" and len(estimators) > 3:
            return (
                "detail='docstring' is only allowed for at most 3 estimators; "
                "pass 'name' or narrow down with 'tags'."
            )
        return format_estimators(estimators, detail)

    # -- series analysis ----------------------------------------------------

    def _slice(self, start_pct, end_pct):
        start_pct, end_pct = float(start_pct), float(end_pct)
        if not 0 <= start_pct < end_pct <= 100:
            raise ValueError(
                "require 0 <= start_pct < end_pct <= 100, "
                f"got start_pct={start_pct}, end_pct={end_pct}"
            )
        n = len(self.y)
        start = int(math.floor(n * start_pct / 100))
        end = max(int(math.ceil(n * end_pct / 100)), start + 1)
        return self.y.iloc[start:end]

    def describe(self, start_pct=0, end_pct=100):
        """Text description of a percentage cut-out of the training series.

        Parameters
        ----------
        start_pct, end_pct : float in [0, 100]
            Start and end of the cut-out, as percentage of the series length.

        Returns
        -------
        str
        """
        y = self._slice(start_pct, end_pct)
        values = y.to_numpy(dtype=float)
        n = len(values)
        lines = [
            f"Segment {start_pct:g}%-{end_pct:g}% of the training series "
            f"(total length {len(self.y)}):",
            f"- observations: {n}, from {y.index[0]} to {y.index[-1]}",
            f"- frequency: {getattr(self.y.index, 'freqstr', None) or 'unknown'}",
            f"- mean {np.nanmean(values):.4g}, std {np.nanstd(values):.4g}, "
            f"min {np.nanmin(values):.4g}, max {np.nanmax(values):.4g}",
            f"- missing values: {int(np.isnan(values).sum())}",
            f"- all values strictly positive: {bool(np.nanmin(values) > 0)}",
        ]

        if n >= 10:
            lines.append(_outlier_line(y.dropna()))
            lines.extend(_param_est_lines(y.dropna()))

        return "\n".join(lines)

    def plot_series(self, start_pct=0, end_pct=100):
        """Plot a percentage cut-out of the training series as base64 PNG."""
        y = self._slice(start_pct, end_pct)
        fig, _ = _plot_series(y, title=f"Training series, {start_pct:g}%-{end_pct:g}%")
        return _fig_to_base64(fig)

    # -- crafting and evaluation --------------------------------------------

    def craft(self, spec):
        """Construct a forecaster from a spec string and register it.

        Parameters
        ----------
        spec : str
            Python expression passed to ``sktime.registry.craft``.

        Returns
        -------
        dict
            ``{"id", "spec", "params"}`` of the registered forecaster.

        Raises
        ------
        ValueError
            If the spec cannot be constructed, is not a forecaster, or contains an
            agentic forecaster. The message includes the documentation of the
            estimators mentioned in the spec, if any.
        """

        def _fail(msg):
            docs = estimator_docs_from_spec(spec)
            if docs:
                msg += f"\n\nRelevant documentation:\n{docs}"
            return ValueError(msg)

        try:
            obj = craft(spec)
        except Exception as e:
            raise _fail(f"{type(e).__name__}: {e}") from e
        obj_type = obj.get_tag("object_type", None) if hasattr(obj, "get_tag") else None
        if obj_type != "forecaster":
            raise _fail(
                f"spec evaluates to a {obj_type or type(obj).__name__}, not a "
                "forecaster. Wrap transformers in a pipeline ending with a "
                "forecaster, e.g. TransformedTargetForecaster([T(), F()])."
            )
        agentic = find_agentic(obj)
        if agentic is not None:
            raise ValueError(
                f"{agentic} is an agentic forecaster and cannot be used as a "
                "candidate, neither directly nor inside a pipeline. Use "
                "non-agentic forecasters only."
            )

        object_id = f"obj_{len(self.objects) + 1}"
        self.objects[object_id] = {"id": object_id, "spec": spec, "forecaster": obj}
        params = obj.get_params(deep=False)
        return {
            "id": object_id,
            "spec": spec,
            "params": {k: repr(v) for k, v in params.items()},
        }

    def evaluate(self, object_id):
        """Evaluate a registered forecaster with the configured cv and metric.

        Returns
        -------
        dict
            Evaluation record with keys ``id``, ``spec``, ``score``,
            ``fold_scores``, ``fit_time``.

        Raises
        ------
        ValueError
            If ``object_id`` is not registered.
        RuntimeError
            If the evaluation budget is exhausted.
        Exception
            Any error raised by the backtest. The failed evaluation is still
            recorded, with ``score`` nan, and counts towards the budget.
        """
        if object_id not in self.objects:
            raise ValueError(
                f"unknown object_id {object_id!r}; create it with get_object"
            )
        if self.evaluations_left == 0:
            raise RuntimeError("evaluation budget exhausted")

        entry = self.objects[object_id]
        record = {
            "id": object_id,
            "spec": entry["spec"],
            "score": math.nan,
            "fold_scores": [],
            "fit_time": None,
        }
        # appended before the backtest, so that failed evaluations count too
        self.records.append(record)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = sktime_evaluate(
                forecaster=entry["forecaster"].clone(),
                y=self.y,
                X=self.X,
                cv=self.cv,
                scoring=self.scoring,
                return_data=True,
                error_score="raise",
            )

        # evaluate may append metric parameters to the column name,
        # e.g. test_MeanPinballLoss_0.5, so do not rely on the exact name
        col = f"test_{self.metric_name}"
        if col not in results.columns:
            col = next(c for c in results.columns if c.startswith(col))
        fold_scores = [float(s) for s in results[col]]
        record["fold_scores"] = fold_scores
        record["score"] = float(np.mean(fold_scores))
        record["fit_time"] = float(results["fit_time"].sum())
        self._fold_data[object_id] = results[
            ["y_train", "y_test", "y_pred"]
        ].reset_index(drop=True)
        return dict(record)

    # -- forecast inspection ------------------------------------------------

    def _folds(self, object_id, fold):
        data = self._fold_data.get(object_id)
        if data is None:
            raise ValueError(
                f"no backtest forecasts for {object_id!r}; call evaluate first "
                "(and check that evaluation succeeded)"
            )
        n = len(data)
        if fold == "all":
            return data, list(range(n))[-_MAX_PLOT_FOLDS:]
        fold = int(fold)
        if not -n <= fold < n:
            raise ValueError(f"fold must be in [{-n}, {n - 1}] or 'all'")
        # non-negative index, so that plot titles match positions in fold_scores
        return data, [fold % n]

    def plot_forecast(self, object_ids, fold=-1, context_pct=30.0):
        """Plot backtest forecasts against actuals as base64 PNG.

        Parameters
        ----------
        object_ids : list of str
            Up to 3 evaluated objects to overlay.
        fold : int or "all"
            Which cv fold to show; "all" shows up to the last 4 folds.
        context_pct : float in (0, 100]
            Share of each fold's training window shown before the forecast.
        """
        import matplotlib.pyplot as plt

        if not 1 <= len(object_ids) <= 3:
            # Avoid that too many series are plotted and the figure becomes unreadable
            raise ValueError("plot_forecast accepts between 1 and 3 object_ids")
        if not 0 < context_pct <= 100:
            raise ValueError("context_pct must be in (0, 100]")

        # _folds raises for objects without backtest forecasts
        folds = [self._folds(oid, fold) for oid in object_ids]
        data0, idx = folds[0]

        fig, axes = plt.subplots(len(idx), 1, figsize=(10, 3.2 * len(idx)))
        axes = np.atleast_1d(axes)
        for ax, i in zip(axes, idx, strict=True):
            y_train = data0["y_train"].iloc[i]
            n_ctx = max(int(len(y_train) * float(context_pct) / 100), 1)
            series = [y_train.iloc[-n_ctx:], data0["y_test"].iloc[i]]
            labels = ["train (context)", "actual"]
            for oid, (data, _) in zip(object_ids, folds):
                series.append(data["y_pred"].iloc[i])
                labels.append(oid)
            _plot_series(
                *series,
                labels=labels,
                ax=ax,
                title=f"fold {i}",
            )
        fig.tight_layout()
        return _fig_to_base64(fig)


def _fmt_score(x):
    return "nan" if x is None or not math.isfinite(x) else f"{x:.6g}"


def _format_evaluation(toolkit, object_id):
    rec = toolkit.evaluate(object_id)
    if not is_valid(rec):
        return (
            f"{object_id} evaluated but the score is not finite (e.g. the "
            "pipeline leaves NaNs in the forecast). It cannot be selected."
        )
    ranked = [r for r in toolkit.ranked_records() if is_valid(r)]
    rank = next((i + 1 for i, r in enumerate(ranked) if r["id"] == rec["id"]), None)
    best = ranked[0]
    lines = [
        f"{object_id}: mean {toolkit.metric_name} = {_fmt_score(rec['score'])}",
        "fold scores: " + ", ".join(_fmt_score(s) for s in rec["fold_scores"]),
        f"rank {rank} of {len(ranked)} successful evaluations; best so far: "
        f"{best['id']} = {_fmt_score(best['score'])}",
    ]
    return "\n".join(lines)


@agent_tool
def get_forecasters(
    toolkit: ForecastingToolkit,
    name: str | None = None,
    tags: dict | None = None,
    detail: Literal["names", "summary", "signature", "docstring"] = "summary",
) -> ToolOutput:
    """List the forecasters available in this environment.

    Parameters
    ----------
    name : str, optional
        Exact class name to show only this estimator.
    tags : dict, optional
        Only estimators whose tags equal the given values, e.g.
        {"capability:exogenous": true}.
    detail : {"names", "summary", "signature", "docstring"}
        names: class names only; summary: name and one-line description
        (default); signature: constructor parameters with defaults;
        docstring: full documentation (max 3 estimators).
    """
    return ToolOutput(
        toolkit.list_estimators("forecaster", name=name, tags=tags, detail=detail)
    )


@agent_tool
def get_transformers(
    toolkit: ForecastingToolkit,
    name: str | None = None,
    tags: dict | None = None,
    detail: Literal["names", "summary", "signature", "docstring"] = "summary",
) -> ToolOutput:
    """List the transformers available in this environment, for use inside pipelines.

    Parameters
    ----------
    name : str, optional
        Exact class name to show only this estimator.
    tags : dict, optional
        Only estimators whose tags equal the given values, e.g.
        {"capability:exogenous": true}.
    detail : {"names", "summary", "signature", "docstring"}
        names: class names only; summary: name and one-line description
        (default); signature: constructor parameters with defaults;
        docstring: full documentation (max 3 estimators).
    """
    return ToolOutput(
        toolkit.list_estimators("transformer", name=name, tags=tags, detail=detail)
    )


@agent_tool
def analyse_timeseries(
    toolkit: ForecastingToolkit,
    start_pct: float,
    end_pct: float,
    mode: Literal["description", "plot"] = "description",
) -> ToolOutput:
    """Inspect a percentage cut-out of the training series.

    The cut-out is described as text statistics (trend, variance,
    autocorrelation, stationarity, ...) or shown as a plot.

    Parameters
    ----------
    start_pct : float
        Start of the cut-out in percent (0-100).
    end_pct : float
        End of the cut-out in percent (0-100).
    mode : {"description", "plot"}
        "description" returns text statistics (default); "plot" attaches a plot
        of the segment to the next message.
    """
    if mode == "plot":
        image = toolkit.plot_series(start_pct, end_pct)
        return ToolOutput(
            f"Plot of the {start_pct}%-{end_pct}% segment is attached in the next "
            "message.",
            image,
        )
    return ToolOutput(toolkit.describe(start_pct, end_pct))


@agent_tool
def get_object(toolkit: ForecastingToolkit, spec: str) -> ToolOutput:
    """Construct a forecaster from a craft() spec and register it.

    Returns an object_id for evaluate, plot_forecast and finish, or the
    construction error with relevant documentation.

    Parameters
    ----------
    spec : str
        craft() spec: a Python expression that constructs the forecaster, e.g.
        NaiveForecaster(strategy="last", sp=12).
    """
    return ToolOutput(json.dumps(toolkit.craft(spec), indent=1))


@agent_tool
def evaluate(toolkit: ForecastingToolkit, object_id: str) -> ToolOutput:
    """Backtest a registered forecaster with the fixed cross-validation and metric.

    Costs one evaluation per call. Evaluating the same forecaster again reruns
    the backtest and uses budget, so evaluate each candidate only once.

    Parameters
    ----------
    object_id : str
        object_id of a forecaster registered with get_object.
    """
    return ToolOutput(_format_evaluation(toolkit, object_id))


@agent_tool
def plot_forecast(
    toolkit: ForecastingToolkit,
    object_ids: list[str],
    fold: int | str = -1,
    context_pct: float = 30.0,
) -> ToolOutput:
    """Inspect backtest forecasts of up to 3 evaluated forecasters against the actuals.

    The plot is attached to the next message.

    Parameters
    ----------
    object_ids : list of str
        1 to 3 evaluated object_ids.
    fold : int or "all", default=-1
        cv fold index (negative counts from the end) or "all".
    context_pct : float, default=30.0
        Percent of the fold's training window shown before the forecast.
    """
    ids = [object_ids] if isinstance(object_ids, str) else list(object_ids)
    image = toolkit.plot_forecast(ids, fold=fold, context_pct=context_pct)
    return ToolOutput(
        f"Backtest plot for {', '.join(ids)} is attached in the next message.",
        image,
    )


@agent_tool
def finish(toolkit: ForecastingToolkit, object_id: str, reason: str = "") -> ToolOutput:
    """End the search and select the final forecaster.

    The selected forecaster is refitted on the full training data.

    Parameters
    ----------
    object_id : str
        object_id of the forecaster to select. It must have a successful
        evaluation.
    reason : str, optional
        Short justification for the choice.
    """
    record = next((r for r in toolkit.records if r.get("id") == object_id), None)
    if record is None and object_id in toolkit.objects:
        record = toolkit.evaluate(object_id)
    if not is_valid(record):
        return ToolOutput(
            f"ERROR: {object_id} has no successful evaluation, so it cannot be "
            "selected. Evaluate it or choose another object."
        )
    return ToolOutput(
        f"Selected {object_id}.", finished=True, record=record, reason=reason
    )
