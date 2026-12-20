"""Command line interface, see ``python -m sktime.utils.profiling --help``."""

import argparse
import sys

from sktime.utils.profiling._compare import _parity_holds, _to_markdown, compare_refs


def main(args=None):
    """Run the command line interface, return the exit code."""
    parser = argparse.ArgumentParser(prog="python -m sktime.utils.profiling")
    commands = parser.add_subparsers(dest="command", required=True)

    compare = commands.add_parser(
        "compare",
        help="compare performance and outputs of estimators between two git refs",
        description="Compare performance and outputs of estimators between two git "
        "refs, and print a markdown report. The exit code is 1 if outputs differ, "
        "or if no outputs could be compared for one of the estimators.",
    )
    compare.add_argument("ref1", help="reference, e.g., main")
    compare.add_argument("ref2", help="candidate, e.g., HEAD, or . for working tree")
    compare.add_argument(
        "--estimator",
        dest="estimators",
        action="append",
        required=True,
        help="name or specification, e.g., \"NaiveForecaster(strategy='mean')\", "
        "can be used multiple times",
    )
    compare.add_argument(
        "--scenarios",
        nargs="+",
        help="class names of test scenarios, default: all applicable ones",
    )
    compare.add_argument("--n-timepoints", type=int, help="default: size of scenario")
    compare.add_argument("--n-instances", type=int, help="default: size of scenario")
    compare.add_argument("--repeats", type=int, default=5)
    compare.add_argument("--rtol", type=float, default=1e-12)
    compare.add_argument("--atol", type=float, default=1e-12)
    compare.add_argument("--exact", action="store_true", help="ignore tolerances")

    kwargs = vars(parser.parse_args(args))
    del kwargs["command"]
    results = compare_refs(**kwargs)
    print(_to_markdown(results))  # noqa: T201
    return 0 if _parity_holds(results) else 1


if __name__ == "__main__":
    sys.exit(main())
