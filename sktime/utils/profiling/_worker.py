"""Worker process that runs scenarios with the version of sktime on its path.

Run as a script by ``_compare``. The harness is loaded from the directory of this file,
and not from ``sktime``, as the measured version of ``sktime`` may not contain it.
"""

import os
import pickle
import sys
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _load_harness():
    path = Path(__file__).parent
    spec = spec_from_file_location(
        "_sktime_profiling",
        path / "__init__.py",
        submodule_search_locations=[str(path)],
    )
    module = module_from_spec(spec)
    sys.modules["_sktime_profiling"] = module
    spec.loader.exec_module(module)


def main():
    """Answer pickled requests from stdin, until it is closed."""
    responses = os.fdopen(os.dup(1), "wb")
    # prints of estimators must not end up in the responses
    os.dup2(2, 1)

    _load_harness()
    from _sktime_profiling._measure import (
        _environment,
        _format_error,
        _prepare,
    )
    from _sktime_profiling._parity import _is_stochastic, _try_run

    import sktime
    from sktime.registry import craft

    @lru_cache
    def get_estimator(spec):
        return _prepare(craft(spec))

    def describe(spec):
        """Construct an estimator, get properties and error."""
        try:
            return {"error": None, "stochastic": _is_stochastic(get_estimator(spec))}
        except Exception as e:
            return {"error": _format_error(e)}

    def run(spec, calls, full):
        """Run pickled calls once, if full including warm-up, memory and counters."""
        return _try_run(
            get_estimator(spec),
            calls,
            repeats=1,
            warmup=full,
            memory=full,
            counters=full,
        )

    def info():
        return {"path": sktime.__file__, "environment": _environment()}

    commands = {"describe": describe, "run": run, "info": info}

    while True:
        try:
            command, kwargs = pickle.load(sys.stdin.buffer)
        except EOFError:
            return
        pickle.dump(commands[command](**kwargs), responses)
        responses.flush()


if __name__ == "__main__":
    main()
