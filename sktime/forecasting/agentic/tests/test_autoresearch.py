"""Tests for AutoResearchForecaster.

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""

__author__ = ["OfficialAbhinavSingh"]

import json
import math

import pytest

from sktime.datasets import load_airline
from sktime.forecasting.agentic import AutoResearchForecaster
from sktime.split import SingleWindowSplitter
from sktime.tests.test_switch import run_test_for_class

# ``Deseasonalizer`` with a period close to the series length leaves NaNs in the
# target, so the blueprint evaluates without raising but scores nan.
NAN_BLUEPRINT = {
    "name": "nan_blueprint",
    "spec": "Deseasonalizer(sp=59)",
    "reason": "evaluates without error but scores nan",
}
GOOD_BLUEPRINT = {
    "name": "good_blueprint",
    "spec": 'NaiveForecaster(strategy="mean")',
    "reason": "scores a finite value",
}


def _llm_returning(blueprints):
    """Build an ``llm_func`` that always returns ``blueprints``."""

    def llm_func(_messages, _model, _api_params):
        return json.dumps({"blueprints": blueprints})

    return llm_func


def _make_forecaster(blueprints):
    return AutoResearchForecaster(
        cv=SingleWindowSplitter(fh=3),
        model="dummy",
        n_iterations=1,
        n_blueprints=len(blueprints),
        llm_func=_llm_returning(blueprints),
    )


@pytest.mark.skipif(
    not run_test_for_class(AutoResearchForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "blueprints",
    [
        [NAN_BLUEPRINT, GOOD_BLUEPRINT],
        [GOOD_BLUEPRINT, NAN_BLUEPRINT],
    ],
    ids=["nan_first", "nan_second"],
)
def test_nan_score_does_not_mask_finite_blueprint(blueprints):
    """A blueprint scoring nan must not discard one that scored finitely.

    ``min`` over a list containing nan is order-dependent, and ``nan < x`` is
    always False. Before the fix, a nan-scoring blueprint listed first won the
    selection and left ``best_overall_result`` unset, so ``fit`` raised
    "No blueprint succeeded" even though another blueprint had scored finitely.
    """
    y = load_airline()[:60]
    forecaster = _make_forecaster(blueprints)

    forecaster.fit(y, fh=3)

    assert forecaster.best_blueprint_["name"] == "good_blueprint"
    assert math.isfinite(forecaster.best_score_)


@pytest.mark.skipif(
    not run_test_for_class(AutoResearchForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_selection_is_order_independent():
    """The same blueprints must select the same winner in either order."""
    y = load_airline()[:60]

    scores = []
    orderings = (
        [NAN_BLUEPRINT, GOOD_BLUEPRINT],
        [GOOD_BLUEPRINT, NAN_BLUEPRINT],
    )
    for blueprints in orderings:
        forecaster = _make_forecaster(blueprints)
        forecaster.fit(y, fh=3)
        scores.append(forecaster.best_score_)

    assert scores[0] == scores[1]


@pytest.mark.skipif(
    not run_test_for_class(AutoResearchForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_all_nan_blueprints_still_raise():
    """If every blueprint scores nan, fit must still report failure."""
    y = load_airline()[:60]
    forecaster = _make_forecaster([NAN_BLUEPRINT])

    with pytest.raises(RuntimeError, match="No blueprint succeeded"):
        forecaster.fit(y, fh=3)


@pytest.mark.skipif(
    not run_test_for_class(AutoResearchForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_nan_score_is_reported_as_failed():
    """A nan score must be a failure in history, ranking and summary."""
    y = load_airline()[:60]
    forecaster = _make_forecaster([NAN_BLUEPRINT, GOOD_BLUEPRINT])
    forecaster.fit(y, fh=3)

    nan_result = next(
        r for r in forecaster.blueprint_history_ if r["name"] == "nan_blueprint"
    )
    assert nan_result["error"] is not None

    ranked = forecaster._build_ranked_history()
    assert "#1 Score=" in ranked
    assert "nan" not in ranked.split("FAILED")[0]
    assert "FAILED  nan_blueprint" in ranked

    summary = forecaster.summary()
    assert summary["name"].iloc[0] == "good_blueprint"
    assert summary.loc[summary["name"] == "nan_blueprint", "score"].isna().all()


@pytest.mark.skipif(
    not run_test_for_class(AutoResearchForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_prompt_example_is_a_valid_response():
    """The example response in the system prompt must be accepted by the parser.

    An LLM that answers in the format shown in the prompt must not fail parsing.
    """
    from sktime.forecasting.agentic._autoresearch import (
        _SYSTEM_PROMPT,
        _parse_blueprints,
    )

    prompt = _SYSTEM_PROMPT.format(
        n_blueprints=3, forecaster_names="", transformer_names=""
    )
    start = prompt.index("{", prompt.index("Few-shot example"))
    example, _ = json.JSONDecoder().raw_decode(prompt, start)

    blueprints = _parse_blueprints(json.dumps(example))
    assert len(blueprints) > 0
    for blueprint in blueprints:
        assert set(blueprint) == {"reason", "name", "spec"}


@pytest.mark.skipif(
    not run_test_for_class(AutoResearchForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "prompt_name", ["_SYSTEM_PROMPT", "_FIX_BLUEPRINT_PROMPT", "_REFINEMENT_PROMPT"]
)
def test_prompts_ask_for_the_parsed_format(prompt_name):
    """Each default prompt must ask for the object that the parser reads."""
    from sktime.forecasting.agentic import _autoresearch

    prompt = getattr(_autoresearch, prompt_name)
    assert '"blueprints"' in prompt
    assert "JSON array" not in prompt
