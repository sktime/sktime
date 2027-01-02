"""Tool-calling agent that searches for a forecasting pipeline."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["benheid"]
__all__ = ["AgenticForecaster"]

import copy
import json
import warnings
from time import sleep

import pandas as pd
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.forecasting.agentic import _agent_tools as tools
from sktime.forecasting.agentic._agent_tools import (
    ForecastingToolkit,
    ToolOutput,
    is_valid,
)
from sktime.forecasting.base import BaseForecaster

# litellm calls are retried this often on rate limit errors, waiting in between
_LLM_MAX_ATTEMPTS = 5
_RATE_LIMIT_WAIT_SECONDS = 10

_AGENT_SYSTEM_PROMPT = """\
You are an expert time-series forecasting engineer working autonomously with
sktime. Your goal is to find the forecaster with the best cross-validated
{metric} ({direction} is better) for the training series described below, then
call `finish` with its object_id.

Task setup:
- forecasting horizon: {fh}
- cross-validation: {cv}
- exogenous data X available: {exogenous}
- budget: at most {max_steps} steps (LLM turns) and {max_evaluations} evaluations

You decide which tools to call and in which order. Typical good practice:
inspect the series (whole and recent segments) before choosing models.  Start
from simple baselines.
When using models check the documentation (get_forecaster or get_transformer).
Create pipeline to include preprocessing steps (transformers) into your forecaster.
Look at backtest forecasts of promising candidates (plot_forecast) to
understand where they perform better and where they fail,
try to refine based on your observation. Do not stop after the first success.
You might also try to understand available parameters better by reading the docstrings.

Specs for `get_object` are Python expressions passed to sktime's craft():
- use sktime class names directly, no imports;
- only use forecasters returned by `get_forecasters` or transformers
  returned by `get_transformers`;
- you can built compositions (e.g. pipelines like TransformedTargetForecaster).
  Compositions consists of one or more forecasters and can also consist of
  transformers.
- you can use the tagging system to filter for specific forecasters.
  E.g. "category": ["composition"], to filter for compositions.
- constructor arguments must be Python literals.
"""


def normalise_llm_message(out):
    """Coerce an LLM response into an assistant message dict.

    Accepts a plain string (content only), a dict, or a litellm/OpenAI message
    object. Returns ``{"role": "assistant", "content": str or None}`` plus a
    ``"tool_calls"`` list of ``{"id", "type", "function": {"name",
    "arguments"}}`` dicts when the response contains tool calls.
    """
    if isinstance(out, str):
        return {"role": "assistant", "content": out}

    if isinstance(out, dict):
        msg = dict(out)
        msg.setdefault("role", "assistant")
        msg.setdefault("content", None)
        raw_calls = msg.pop("tool_calls", None) or []
    else:
        msg = {"role": "assistant", "content": getattr(out, "content", None)}
        raw_calls = getattr(out, "tool_calls", None) or []

    calls = []
    for i, call in enumerate(raw_calls):
        if isinstance(call, dict):
            fn = call.get("function", {})
            name, args = fn.get("name"), fn.get("arguments", "{}")
            call_id = call.get("id") or f"call_{i}"
        else:
            name, args = call.function.name, call.function.arguments
            call_id = call.id or f"call_{i}"
        if not isinstance(args, str):
            args = json.dumps(args)
        calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            }
        )
    if calls:
        msg["tool_calls"] = calls
    else:
        # providers reject assistant messages without content or tool calls
        msg["content"] = msg.get("content") or ""
    return msg


def image_content(text, base64_png):
    """Build multimodal message content with one text and one image part."""
    return [
        {"type": "text", "text": text},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{base64_png}"},
        },
    ]


def _tool_schemas(tool_funcs):
    """OpenAI-style function schemas of the given tool functions."""
    return [
        {"type": "function", "function": {"name": name, **copy.deepcopy(f.schema)}}
        for name, f in tool_funcs.items()
    ]


def _mock_agent_llm(messages, _model, _api_params, tools=None):
    """Scripted tool-calling LLM for testing, picks the step by turn count."""
    step = sum(1 for m in messages if m.get("role") == "assistant")
    script = [
        ("get_forecasters", {"detail": "names"}),
        ("analyse_timeseries", {"start_pct": 50, "end_pct": 100}),
        ("get_object", {"spec": 'NaiveForecaster(strategy="last")'}),
        ("evaluate", {"object_id": "obj_1"}),
        ("plot_forecast", {"object_ids": ["obj_1"]}),
        ("finish", {"object_id": "obj_1", "reason": "only candidate"}),
    ]
    name, args = script[min(step, len(script) - 1)]
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{step}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


class AgenticForecaster(BaseForecaster):
    """Forecaster whose pipeline is chosen by an autonomous tool-calling LLM agent.

    Unlike ``AutoResearchForecaster``, which runs a fixed propose-evaluate-refine
    workflow, this forecaster gives the LLM a set of tools and lets it decide
    what to inspect, what to try, and when to stop. During ``fit`` the agent
    can call:

    - ``get_forecasters`` / ``get_transformers``: list installed estimators,
      filterable by name and tags, at increasing levels of detail.
    - ``analyse_timeseries``: describe or plot a percentage cut-out of the
      training series.
    - ``get_object``: construct a forecaster from a ``craft`` spec.
    - ``evaluate``: backtest a constructed forecaster with the user-given ``cv``
      and ``scoring``.
    - ``plot_forecast``: plot backtest forecasts of up to three evaluated
      forecasters against the actuals.
    - ``finish``: select the final forecaster.

    The agent looks at plots, so ``model`` must be a vision-language model.
    The selected forecaster is refitted on the full training data and used for
    prediction. If the agent does not call ``finish`` within ``max_steps``, the
    best evaluated forecaster is used.

    Parameters
    ----------
    cv : sktime splitter
        Cross-validation splitter used by the ``evaluate`` tool. Fixed by the
        user so the agent cannot change the evaluation protocol.
    model : str, default="openai/gpt-4o-mini"
        LLM model identifier compatible with litellm. Must support tool calling
        and image input (vision-language model), since the agent inspects plots.
    scoring : sktime metric or None, default=None
        Metric used by ``evaluate``. Defaults to ``MeanAbsolutePercentageError``.
    forecasters : list of str, or None, default=None
        Explicit list of allowed forecaster names that the agent can
        use. If None, all available forecasters in the environment can be used.
    transformers : list of str, or None, default=None
        Explicit list of allowed transformer names that the agent can
        use in pipelines. If None, all available transformers in the environment
        can be used.
    max_steps : int, default=30
        Maximum number of LLM turns.
    max_evaluations : int or None, default=20
        Maximum number of distinct evaluations; ``None`` for unlimited.
    selection : {"agent", "best_score"}, default="agent"
        ``"agent"`` uses the forecaster passed to ``finish``; ``"best_score"``
        always uses the best evaluated forecaster.
    system_prompt : str or None, default=None
        Custom system prompt. May use the placeholders ``{metric}``,
        ``{direction}``, ``{fh}``, ``{cv}``, ``{exogenous}``, ``{max_steps}``,
        ``{max_evaluations}``.
    api_params : dict or None, default=None
        Additional keyword arguments for ``litellm.completion``.
    llm_func : callable or None, default=None
        Custom LLM callable with signature
        ``llm_func(messages, model, api_params, tools=None)``, returning a
        message dict with optional ``tool_calls`` in OpenAI format, or a litellm
        message object. If None, ``litellm.completion`` is used.
    verbose : bool, default=False
        Whether to print each tool call and a short result.

    Attributes
    ----------
    best_spec_ : str
        ``craft`` spec of the selected forecaster.
    best_score_ : float
        Cross-validated score of the selected forecaster.
    best_forecaster_ : BaseForecaster
        Selected forecaster refitted on the full training data.
    finish_reason_ : str
        Why the search ended, e.g. ``"finish"`` or ``"max_steps"``, followed by
        the agent's reason when available.
    trajectory_ : list of dict
        Full message history of the agent run.

    Examples
    --------
    >>> from sktime.forecasting.agentic import AgenticForecaster
    >>> from sktime.datasets import load_airline
    >>> from sktime.split import ExpandingWindowSplitter
    >>> y = load_airline()
    >>> cv = ExpandingWindowSplitter(fh=[1, 2, 3], initial_window=96, step_length=12)
    >>> forecaster = AgenticForecaster(cv=cv, model="openai/gpt-4o")  # doctest: +SKIP
    >>> forecaster.fit(y, fh=[1, 2, 3])  # doctest: +SKIP
    >>> y_pred = forecaster.predict()  # doctest: +SKIP
    >>> forecaster.summary()  # doctest: +SKIP
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["benheid"],
        "python_dependencies": ["litellm!=1.106.0", "matplotlib"],
        # estimator type
        # --------------
        "category": ["agentic"],
        "y_inner_mtype": "pd.Series",
        "X_inner_mtype": "pd.DataFrame",
        "capability:multivariate": False,
        "capability:exogenous": True,
        "capability:missing_values": False,
        "requires-fh-in-fit": True,
        # CI and test flags
        # -----------------
        "tests:skip_by_name": ["test_doctest_examples"],
    }

    _no_result_message = (
        "The agent did not produce a successfully evaluated forecaster. "
        "Try increasing max_steps or max_evaluations, or a stronger model."
    )

    # tools offered to the LLM by name, listed explicitly so that tools added for
    # other agents are not picked up; the system prompt refers to them by name
    _tools = {
        f.__name__: f
        for f in (
            tools.get_forecasters,
            tools.get_transformers,
            tools.analyse_timeseries,
            tools.get_object,
            tools.evaluate,
            tools.plot_forecast,
            tools.finish,
        )
    }

    def __init__(
        self,
        cv,
        model="openai/gpt-4o-mini",
        scoring=None,
        forecasters=None,
        transformers=None,
        max_steps=15,
        max_evaluations=8,
        selection="agent",
        system_prompt=None,
        api_params=None,
        llm_func=None,
        verbose=False,
    ):
        self.cv = cv
        self.model = model
        self.scoring = scoring
        self.forecasters = forecasters
        self.transformers = transformers
        self.max_steps = max_steps
        self.max_evaluations = max_evaluations
        self.selection = selection
        self.system_prompt = system_prompt
        self.api_params = api_params
        self.llm_func = llm_func
        self.verbose = verbose

        super().__init__()

    # -- lifecycle ----------------------------------------------------------

    def _check_vision(self):
        """Raise if litellm knows that the model cannot process images."""
        if self.llm_func is not None:
            return
        try:
            import litellm

            vision = litellm.supports_vision(model=self.model)
        except Exception:  # noqa: BLE001 - unknown models get the benefit of doubt
            return
        if not vision:
            raise ValueError(
                f"Model '{self.model}' is not vision-capable according to litellm. "
                "AgenticForecaster inspects plots and requires a vision-language "
                "model."
            )

    def _fit(self, y, X=None, fh=None):
        from sktime.registry import craft

        # validated here and not in __init__, so that set_params is also checked
        # and constructing the estimator does not need the soft dependencies
        if self.selection not in ("agent", "best_score"):
            raise ValueError(
                f"selection must be 'agent' or 'best_score', got {self.selection!r}"
            )
        _check_soft_dependencies("matplotlib", obj=self)
        self._check_vision()

        toolkit = ForecastingToolkit(
            y=y,
            X=X,
            cv=self.cv,
            scoring=self.scoring,
            max_evaluations=self.max_evaluations,
            forecasters=self.forecasters,
            transformers=self.transformers,
        )
        record = self._search(toolkit, y, X, fh)
        self._summary = pd.DataFrame(
            [
                {"id": r["id"], "score": r["score"], "spec": r["spec"]}
                for r in toolkit.ranked_records()
            ],
            columns=["id", "score", "spec"],
        )

        if not is_valid(record):
            raise RuntimeError(self._no_result_message)

        self.best_record_ = record
        self.best_spec_ = record["spec"]
        self.best_score_ = record["score"]

        registered = toolkit.objects.get(record.get("id"))
        if registered is not None:
            self.best_forecaster_ = registered["forecaster"].clone()
        else:
            self.best_forecaster_ = craft(self.best_spec_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.best_forecaster_.fit(y, X=X, fh=fh)
        return self

    def _predict(self, fh, X=None):
        return self.best_forecaster_.predict(fh=fh, X=X)

    def _update(self, y, X=None, update_params=True):
        self.best_forecaster_.update(y, X=X, update_params=update_params)
        return self

    # -- setup --------------------------------------------------------------

    def _system_message(self, toolkit, fh):
        prompt = self.system_prompt or _AGENT_SYSTEM_PROMPT
        max_eval = self.max_evaluations
        content = prompt.format(
            metric=toolkit.metric_name,
            direction="lower" if toolkit.lower_is_better else "higher",
            fh=list(fh.to_pandas()) if fh is not None else None,
            cv=repr(self.cv),
            exogenous=toolkit.X is not None,
            max_steps=self.max_steps,
            max_evaluations="unlimited" if max_eval is None else max_eval,
        )
        return {"role": "system", "content": content}

    def _first_user_message(self, toolkit):
        y = toolkit.y
        return {
            "role": "user",
            "content": (
                f"Find the best forecaster for this training series: "
                f"{len(y)} observations from {y.index[0]} to {y.index[-1]}, "
                f"frequency {getattr(y.index, 'freqstr', None) or 'unknown'}. "
                "Use the tools; call finish(object_id) when done."
            ),
        }

    # -- tool dispatch ------------------------------------------------------

    def _budget_note(self, toolkit):
        left = toolkit.evaluations_left
        evals = "unlimited" if left is None else left
        return f"\n[steps left: {self._steps_left}, evaluations left: {evals}]"

    def _log(self, msg):
        if self.verbose:
            print(msg)

    def _run_tool_calls(self, toolkit, calls):
        """Run the tool calls of one LLM turn.

        Returns
        -------
        new_messages : list of dict
            Tool results, followed by a user message with the plots, if any.
        finished : ToolOutput or None
            Output of the call that finished the search, in which case the
            remaining calls are not run. None if no call finished the search.
        """
        step = self.max_steps - self._steps_left - 1
        new_messages = []
        images = []
        for call in calls:
            name = call["function"]["name"]
            if name not in self._tools:
                out = ToolOutput(
                    f"ERROR: tool {name!r} is not available; "
                    f"available tools: {', '.join(sorted(self._tools))}"
                )
            else:
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                    out = self._tools[name](toolkit, **args)
                except Exception as e:
                    out = ToolOutput(f"ERROR: {type(e).__name__}: {e}")
            self._log(
                f"[{step}] {name}({call['function']['arguments']}) -> "
                f"{out.text.splitlines()[0][:120] if out.text else ''}"
            )
            if out.finished:
                return new_messages, out
            if out.image is not None:
                images.append((name, out.image))
            new_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": out.text + self._budget_note(toolkit),
                }
            )

        # tool messages may only contain text for most providers, so plots
        # are attached in a user message after all tool results of the turn,
        # merged into one message to avoid consecutive user messages
        if images:
            content = []
            for name, image in images:
                content.extend(image_content(f"Plot from {name}:", image))
            new_messages.append({"role": "user", "content": content})
        return new_messages, None

    # -- search -------------------------------------------------------------

    def _search(self, toolkit, y, X, fh):
        """Run the tool-calling loop and return the selected record."""
        schemas = _tool_schemas(self._tools)
        messages = [
            self._system_message(toolkit, fh),
            self._first_user_message(toolkit),
        ]
        self.trajectory_ = messages
        self.finish_reason_ = "max_steps"

        # decremented by every _call_llm
        self._steps_left = self.max_steps
        idle_turns = 0
        while self._steps_left > 0:
            msg = self._call_llm(messages, tools=schemas)
            messages.append(msg)
            calls = msg.get("tool_calls") or []

            if not calls:
                idle_turns += 1
                if idle_turns >= 2:
                    self.finish_reason_ = "no_tool_calls"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Continue using the tools. When you are done, call "
                            "finish with the object_id of your chosen forecaster."
                        ),
                    }
                )
                continue
            idle_turns = 0

            new_messages, finished = self._run_tool_calls(toolkit, calls)
            messages.extend(new_messages)
            if finished is not None:
                self.finish_reason_ = (
                    f"finish: {finished.reason}" if finished.reason else "finish"
                )
                if self.selection == "best_score":
                    return toolkit.best_record()
                return finished.record

        return toolkit.best_record()

    # -- LLM access ---------------------------------------------------------

    def _call_llm(self, messages, tools=None, response_format=None):
        """Call the LLM and return a normalised assistant message dict.

        If ``llm_func`` is set it is called as
        ``llm_func(messages, model, api_params)``, with an additional keyword
        argument ``tools=...`` only when tools are passed. It may return a
        string, a message dict or a litellm message object.
        Otherwise ``litellm.completion`` is used, retrying on rate limits.
        Every call uses up one of the ``max_steps`` steps of the search.
        """
        self._steps_left -= 1
        api_params = self.api_params or {}
        if self.llm_func is not None:
            out = self.llm_func(messages, self.model, api_params, tools=tools)
            return normalise_llm_message(out)

        import litellm

        litellm.suppress_debug_info = True
        kwargs = dict(api_params)
        kwargs["tools"] = tools
        if response_format is not None:
            kwargs["response_format"] = response_format
        for _ in range(_LLM_MAX_ATTEMPTS):
            try:
                response = litellm.completion(
                    model=self.model, messages=messages, **kwargs
                )
                return normalise_llm_message(response.choices[0].message)
            except litellm.RateLimitError:
                sleep(_RATE_LIMIT_WAIT_SECONDS)
        raise RuntimeError(
            f"LLM call failed after {_LLM_MAX_ATTEMPTS} attempts due to rate limits."
        )

    # -- reporting ----------------------------------------------------------

    def summary(self):
        """Return a summary DataFrame of all evaluated candidates.

        Returns
        -------
        summary : pd.DataFrame
            Columns ``id``, ``score``, ``spec``, best first. Failed or
            non-finite evaluations have score nan and come last.
        """
        self.check_is_fitted()
        return self._summary.copy()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"

        Returns
        -------
        params : dict or list of dict
        """
        from sktime.split import SingleWindowSplitter

        params1 = {
            "cv": SingleWindowSplitter(fh=[1]),
            "llm_func": _mock_agent_llm,
            "max_steps": 8,
        }
        params2 = {
            "cv": SingleWindowSplitter(fh=[1, 2]),
            "llm_func": _mock_agent_llm,
            "selection": "best_score",
            "max_evaluations": 3,
            "forecasters": ["NaiveForecaster"],
        }
        return [params1, params2]
