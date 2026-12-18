"""Register of estimator and object tags.

Note for extenders: new tags should be entered in ESTIMATOR_TAG_REGISTER.
No other place is necessary to add new tags.

This module exports the following:

---
ESTIMATOR_TAG_REGISTER - list of tuples

each tuple corresponds to a tag, elements as follows:
    0 : string - name of the tag as used in the _tags dictionary
    1 : string - name of the scitype this tag applies to
                 must be in _base_classes.BASE_CLASS_SCITYPE_LIST
    2 : string - expected type of the tag value
        should be one of:
            "bool" - valid values are True/False
            "int" - valid values are all integers
            "str" - valid values are all strings
            "list" - valid values are all lists of arbitrary elements
            ("str", list_of_string) - any string in list_of_string is valid
            ("list", list_of_string) - any individual string and sub-list is valid
            ("list", "str") - any individual string or list of strings is valid
        validity can be checked by check_tag_is_valid (see below)
    3 : string - plain English description of the tag

---

ESTIMATOR_TAG_TABLE - pd.DataFrame
    ESTIMATOR_TAG_REGISTER in table form, as pd.DataFrame
        rows of ESTIMATOR_TABLE correspond to elements in ESTIMATOR_TAG_REGISTER

ESTIMATOR_TAG_LIST - list of string
    elements are 0-th entries of ESTIMATOR_TAG_REGISTER, in same order

---

check_tag_is_valid(tag_name, tag_value) - checks whether tag_value is valid for tag_name
"""

import inspect
import sys

import pandas as pd

from sktime.base import BaseObject
from sktime.registry._base_classes import get_obj_scitype_list


class _BaseTag(BaseObject):
    """Base class for all tags."""

    _tags = {
        "object_type": "tag",
        "tag_name": "fill_this_in",  # name of the tag used in the _tags dictionary
        "parent_type": "object",  # scitype of the parent object, str or list of str
        "tag_type": "str",  # type of the tag value
        "short_descr": "describe the tag here",  # short tag description, max 80 chars
        "user_facing": True,  # whether the tag is user-facing
    }


# General tags, for all objects
# -----------------------------


class object_type(_BaseTag):
    """Scientific type of the object.

    Typing tag for all objects in ``sktime``.

    - String name: ``"object_type"``
    - Public metadata tag
    - Values:  string or list of strings
    - Example: ``"forecaster"``
    - Example 2: ``["transformer", "clusterer"]`` (polymorphic object)
    - Default: ``"object"``

    In ``sktime``, every object has a scientific type (scitype),
    determining the type of object and unified interface,
    e.g., forecaster, time series classifier, time series regressor.

    The ``object_type`` tag of an object is a string, or list of strings,
    specifying the scitpye of the object.
    For instance, a forecaster has scitype `"forecaster"`.

    In case of a list, the object is polymorphic, and can assume (class),
    or simultaneously satisfy different interfaces (object).

    Valid scitypes are defined in ``sktime.registry.BASE_CLASS_SCITYPE_LIST``,
    or ``sktime.registry.BASE_CLASS_REGISTER``.

    The full list of scitypes in the current version is:
    """

    _tags = {
        "tag_name": "object_type",
        "parent_type": "object",
        "tag_type": "str",
        "short_descr": "type of object: estimator, transformer, regressor, etc",
        "user_facing": True,
    }


# dynamically add a pretty printd list of scitypes to the docstring
for name, desc in get_obj_scitype_list(return_descriptions=True):
    object_type.__doc__ += f'\n    - ``"{name}"``: {desc}'


class serialization_native_artifacts(_BaseTag):
    """Attributes saved through native artifact backends.

    - String name: ``"serialization:native_artifacts"``
    - Private tag, developer and framework facing
    - Values: list or tuple of attribute names
    - Default: empty tuple

    This tag identifies estimator attributes that should be omitted from the
    pickled object state and saved in framework-native formats, such as
    ``transformers`` ``save_pretrained`` artifacts.
    """

    _tags = {
        "tag_name": "serialization:native_artifacts",
        "parent_type": "object",
        "tag_type": "list",
        "short_descr": "attribute names saved through native serialization backends",
        "user_facing": False,
    }


class serialization_skip(_BaseTag):
    """Attributes skipped by estimator serialization.

    - String name: ``"serialization:skip"``
    - Private tag, developer and framework facing
    - Values: list or tuple of attribute names
    - Default: empty tuple

    This tag identifies estimator attributes that should be omitted from the
    pickled object state because they are caches or can be reconstructed from
    other serialized estimator state.
    """

    _tags = {
        "tag_name": "serialization:skip",
        "parent_type": "object",
        "tag_type": "list",
        "short_descr": "attribute names skipped by estimator serialization",
        "user_facing": False,
    }


class maintainers(_BaseTag):
    """Current maintainers of the object, GitHub IDs.

    Part of packaging metadata for the object.

    - String name: ``"maintainers"``
    - Public metadata tag
    - Values:  string or list of strings
    - Example: ``["benheid", "fkiraly", "yarnabrina"]``
    - Example 2: ``"yarnabrina"``
    - Default: ``"sktime developers"``

    The ``maintainers`` tag of an object is a string or list of strings,
    each string being a GitHub handle of a maintainer of the object.

    Maintenance extends to the specific class in ``sktime`` only,
    and not interfaced packages or dependencies.

    Maintainers should be tagged on issues and PRs related to the object,
    and have rights and responsibilities in accordance with
    the ``sktime`` governance model, see :ref:`algorithm-maintainers`.

    To find an algorithm's maintainer, use ``get_tag("maintainers")`` on the object,
    or use the search function in the
    `estimator overview <https://www.sktime.net/en/stable/estimator_overview.html>`_.

    In case of classes not owned by specific algorithm maintainers,
    the tag defaults to the ``sktime`` core team.

    Maintainers are given prominent visibility in the object's metadata,
    and in automatically generated documentation.
    """

    _tags = {
        "tag_name": "maintainers",
        "parent_type": "object",
        "tag_type": ("list", "str"),
        "short_descr": "current maintainers of the object, each maintainer a GitHub handle",  # noqa: E501
        "user_facing": True,
    }


class authors(_BaseTag):
    """Authors of the object, GitHub IDs.

    Part of packaging metadata for the object.

    - String name: ``"authors"``
    - Public metadata tag
    - Values:  string or list of strings
    - Example: ``["benheid", "fkiraly", "yarnabrina"]``
    - Example 2: ``"fkiraly"``
    - Default: ``"sktime developers"``

    The ``authors`` tag of an object is a string or list of strings,
    each string being a GitHub handle of an author of the object.

    Authors are credited for the original implementation of the object,
    and contributions to the object.

    In case of light wrappers around third or second party packages,
    author credits should include authors of the wrapped object.

    Authors are not necessarily maintainers of the object,
    and do not need to be tagged on issues and PRs related to the object.

    Authors are given prominent visibility in the object's metadata,
    and in automatically generated documentation.

    To find an algorithm's authors, use ``get_tag("authors")`` on the object,
    or use the search function in the
    `estimator overview <https://www.sktime.net/en/stable/estimator_overview.html>`_.
    """

    _tags = {
        "tag_name": "authors",
        "parent_type": "object",
        "tag_type": ("list", "str"),
        "short_descr": "list of authors of the object, each author a GitHub handle",
        "user_facing": True,
    }


class sktime_version(_BaseTag):
    """Version of ``sktime`` from which the object originates.

    Part of packaging metadata for the object.

    - String name: ``"sktime_version"``
    - Private tag, developer and framework facing
    - Values: string, ``sktime`` version identifier
    - Example: ``"0.30.0"``
    - Default: no restriction

    The ``sktime_version`` tag of an object is a string specifying the
    ``sktime`` version from which the estimator class originates,
    i.e., the version in which the class was first added to ``sktime``.

    The tag is used for packaging metadata and provenance tracking
    of the object.

    IMPORTANT: this tag is automatically set by the base classes.
    It should not be manually set by developers.
    """

    _tags = {
        "tag_name": "sktime_version",
        "parent_type": "object",
        "tag_type": "str",
        "short_descr": "sktime version from which this estimator class originates",
        "user_facing": False,
    }


class python_version(_BaseTag):
    """Python version requirement specifier for the object (PEP 440).

    Part of packaging metadata for the object.

    - String name: ``"python_version"``
    - Private tag, developer and framework facing
    - Values: PEP 440 compliant version specifier
    - Example: ``">=3.10"``
    - Default: no restriction

    ``sktime`` manages objects and estimators like mini-packages,
    with their own dependencies and compatibility requirements.
    Dependencies are specified in the tags:

    - ``"python_version"``: Python version specifier (PEP 440) for the object,
    - ``"python_dependencies"``: list of required Python packages (PEP 440)
    - ``"env_marker"``: environment marker for the object (PEP 508)
    - ``"requires_cython"``: whether the object requires a C compiler present

    The ``python_version`` tag of an object is a PEP 440 compliant version specifier
    string, specifying python version compatibility of the object.

    The tag is used in packaging metadata for the object,
    and is used internally to check compatibility of the object with
    the build environment, to raise informative error messages.

    Developers can use ``_check_python_version`` from ``skbase.utils.dependencies``
    to check compatibility of the python constraint of the object
    with the current build environment, or
    ``_check_estimator_deps`` to check compatibility of the object
    (including further checks) with the current build environment.
    """

    _tags = {
        "tag_name": "python_version",
        "parent_type": "object",
        "tag_type": "str",
        "short_descr": "python version specifier (PEP 440) for estimator, or None = all versions ok",  # noqa: E501
        "user_facing": False,
    }


class python_dependencies(_BaseTag):
    """Python package dependency requirement specifiers for the object (PEP 440).

    Part of packaging metadata for the object.

    - String name: ``"python_dependencies"``
    - Private tag, developer and framework facing
    - Values: str or list of str, each str a PEP 440 compliant dependency specifier
    - Example: ``"numpy>=1.20.0"``
    - Example 2: ``["numpy>=1.20.0", "pandas>=1.3.0"]``
    - Default: no requirements beyond ``sktime`` core dependencies (``None``)

    ``sktime`` manages objects and estimators like mini-packages,
    with their own dependencies and compatibility requirements.
    Dependencies are specified in the tags:

    - ``"python_version"``: Python version specifier (PEP 440) for the object,
    - ``"python_dependencies"``: list of required Python packages (PEP 440)
    - ``"env_marker"``: environment marker for the object (PEP 508)
    - ``"requires_cython"``: whether the object requires a C compiler present

    The ``python_dependencies`` tag of an object is string or list of strings,
    each string a PEP 440 compliant version specifier,
    specifying python dependency requirements of the object.

    If passed as a list, conditions are combined with logical AND.
    Optionally, lists within a list can be used to combine conditions with logical OR.

    The tag is used in packaging metadata for the object,
    and is used internally to check compatibility of the object with
    the build environment, to raise informative error messages.

    Valid dependency specifications with plain English descriptions:

    * ``"numba"``: ``numba`` must be present
    * ``"numpy>=1.20.0"``: ``numpy`` must be version 1.20.0 or higher
    * ``["numpy>=1.20.0", "pandas>=1.3.0"]``: ``numpy`` must be version 1.20.0 or
      higher, and ``pandas`` must be version 1.3.0 or higher
    * ``[["numpy>=1.20.0", "pandas>=1.3.0"], "scikit-learn>=0.24.0"]``:
      ``scikit-learn`` must be version 0.24.0 or higher, and at least one of the
      following should be true> ``numpy`` must be
      version 1.20.0 or higher, or ``pandas`` must be version 1.3.0 or higher

    Developers should note that package names in the PEP 440 specifier strings
    that should be provided
    are identical with the package names used in ``pip install`` commands or on PyPI,
    which in general is not the same as the import name of the package,
    e.g., ``"scikit-learn"`` as in ``pip install scikit-learn``,
    and not ``"sklearn"``, as in ``import sklearn``.

    Developers can use ``_check_soft_dependencies`` from ``skbase.utils.dependencies``
    to check compatibility of the python constraint of the object
    with the current build environment, or
    ``_check_estimator_deps`` to check compatibility of the object
    (including further checks) with the current build environment.
    """

    _tags = {
        "tag_name": "python_dependencies",
        "parent_type": "object",
        "tag_type": ("list", "str"),
        "short_descr": "python dependencies of estimator as str or list of str (PEP 440)",  # noqa: E501
        "user_facing": False,
    }


class env_marker(_BaseTag):
    """Environment marker requirement for the object (PEP 508).

    Part of packaging metadata for the object.

    - String name: ``"env_marker"``
    - Private tag, developer and framework facing
    - Values: str, PEP 508 compliant environment marker
    - Example: ``"platform_system == 'Linux'"``
    - Default: no environment marker (``None``)

    ``sktime`` manages objects and estimators like mini-packages,
    with their own dependencies and compatibility requirements.
    Dependencies are specified in the tags:

    - ``"python_version"``: Python version specifier (PEP 440) for the object,
    - ``"python_dependencies"``: list of required Python packages (PEP 440)
    - ``"env_marker"``: environment marker for the object (PEP 508)
    - ``"requires_cython"``: whether the object requires a C compiler present

    The ``env_marker`` tag of an object is a string,
    specifying a PEP 508 compliant environment marker for the object.

        The tag is used in packaging metadata for the object,
    and is used internally to check compatibility of the object with
    the build environment, to raise informative error messages.

    Developers can use ``_check_env_marker`` from ``skbase.utils.dependencies``
    to check compatibility of the python constraint of the object
    with the current build environment, or
    ``_check_estimator_deps`` to check compatibility of the object
    (including further checks) with the current build environment.
    """

    _tags = {
        "tag_name": "env_marker",
        "parent_type": "object",
        "tag_type": "str",
        "short_descr": "environment marker (PEP 508) requirement for estimator, or None = no marker",  # noqa: E501
        "user_facing": False,
    }


class requires_cython(_BaseTag):
    """Whether the object requires a C compiler present, such as libomp, gcc.

    Part of packaging metadata for the object.

    - String name: ``"requires_cython"``
    - Private tag, developer and framework facing
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    ``sktime`` manages objects and estimators like mini-packages,
    with their own dependencies and compatibility requirements.
    Dependencies are specified in the tags:

    - ``"python_version"``: Python version specifier (PEP 440) for the object,
    - ``"python_dependencies"``: list of required Python packages (PEP 440)
    - ``"env_marker"``: environment marker for the object (PEP 508)
    - ``"requires_cython"``: whether the object requires a C compiler present

    The ``requires_cython`` tag of an object is a boolean,
    specifying whether the object requires a C compiler present.
    True means that a C compiler is required, False means it is not required.

    The tag is used in packaging metadata for the object,
    and primarily in the continuous integration and testing setup of the ``sktime``
    package, which ensures that objects with this tag are
    tested in specific environments with a C compiler present.

    It is not used in user facing checks, error messages,
    or recommended build processes otherwise.
    """

    _tags = {
        "tag_name": "requires_cython",
        "parent_type": "object",
        "tag_type": "bool",
        "short_descr": "whether the object requires a C compiler present such as libomp, gcc",  # noqa: E501
        "user_facing": False,
    }


class r_dependencies(_BaseTag):
    """R package dependency requirement specifiers, only for estimators from R.

    - String name: ``"r_dependencies"``
    - Private tag, developer and framework facing
    - Values: None, or list of str, each str an R package name
    - Example: ``["Rcpp"]``
    - Example 2: ``["Rcpp", "dplyr"]``
    - Default: no R requirements (``None``)

    Experimental tag for objects that interface to R packages via ``rpy2``.

    Should be set only for objects that interface R packages.

    Currently no inequalities or version specifiers are supported,
    only package names as strings.
    """

    _tags = {
        "tag_name": "r_dependencies",
        "parent_type": "object",
        "tag_type": ("list", "str"),
        "short_descr": "R dependencies of estimator as list of str",  # noqa: E501
        "user_facing": False,
    }


class tests__core(_BaseTag):
    """Whether tests for this estimator are triggered by framework changes.

    Part of packaging metadata for the object, used only in ``sktime`` CI.

    - String name: ``"tests:core"``
    - Private tag, developer and framework facing
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    ``sktime``'s CI framework regularly tests estimators in pull requests,
    usually only estimators that have changed, via ``run_test_for_class``.

    The ``tests:core`` tag of an object is a boolean,
    it specifies whether changes to the framework or base classes
    trigger tests for the estimator.

    Only a core selection of estimators should have the ``tests:core``
    tag set to true, to avoid that all estimators in ``sktime`` are triggered
    by a framework change.

    The ``tests:core`` tag is not used in user facing checks, error messages,
    or recommended build processes otherwise.
    """

    _tags = {
        "tag_name": "tests:core",
        "parent_type": "object",
        "tag_type": "bool",
        "short_descr": "whether framework changes trigger estimator tests",
        "user_facing": False,
    }


class tests__vm(_BaseTag):
    """Whether to spin up a separate VM to test the estimator.

    Part of packaging metadata for the object, used only in ``sktime`` CI.

    - String name: ``"tests:vm"``
    - Private tag, developer and framework facing
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    ``sktime``'s CI framework regularly tests estimators in pull requests,
    usually only estimators that have changed, via ``run_test_for_class``.

    The ``tests:vm`` tag of an object is a boolean,
    it specifies whether the estimator should be tested in a separate VM,
    with a fresh environment set up using the ``python_dependencies`` tag,
    with version/OS matrix defined by ``python_version`` and ``env_marker`` tags.

    This tag should be set to ``True`` for estimators that have a complex
    dependency setup, or that are known to have issues with the default
    ``sktime`` CI environment.
    It can also be used for estimators with soft dependencies that occur
    only in one or few specific estimators.
    Otherwise, it should be used sparingly.

    The ``tests:vm`` tag is not used in user facing checks, error messages,
    or recommended build processes otherwise.
    """

    _tags = {
        "tag_name": "tests:vm",
        "parent_type": "object",
        "tag_type": "bool",
        "short_descr": "whether to test the object in its own VM",
        "user_facing": False,
    }


class tests__libs(_BaseTag):
    """Important library dependencies of the object, for test triggers.

    Part of packaging metadata for the object, used only in ``sktime`` CI.

    - String name: ``"tests:libs"``
    - Private tag, developer and framework facing
    - Values: list of str, or None
    - Example: ``["sktime.libs.chronos"]``
    - Default: ``None``

    ``sktime``'s CI framework regularly tests estimators in pull requests,
    usually only estimators that have changed.

    The ``tests:libs`` tag of an object is a list of strings,
    it specifies important library dependencies of the object within ``sktime``.

    Setting this tag triggers testing the estimator whenever any of the modules
    in the ``tests:libs`` tags have changed, in additional to the other
    test trigger conditions such as a direct change to the object class.

    Developers should not specify framework imports here, e.g., ``sktime.base``,
    but any modules that contain estimator specific logic, which are not
    identical with the location of the class.

    The ``tests:libs`` tag is not used in user facing checks, error messages,
    or recommended build processes otherwise.
    """

    _tags = {
        "tag_name": "tests:libs",
        "parent_type": "object",
        "tag_type": "list",
        "short_descr": "Core libraries used by the estimator, to trigger tests.",
        "user_facing": False,
    }


class tests__specific(_BaseTag):
    """Modules containing estimator specific tests, for test triggers and execution.

    Part of packaging metadata for the object, used only in ``sktime`` CI.

    - String name: ``"tests:specific"``
    - Private tag, developer and framework facing
    - Values: list of str, or None
    - Example: ``["sktime.forecasting.tests.test_croston"]``
    - Default: ``None``

    ``sktime``'s CI framework regularly tests estimators in pull requests,
    usually only estimators that have changed.

    The ``tests:specific`` tag of an object is a list of strings,
    it specifies modules that contain estimator specific pytest tests.

    Setting this tag has two effects:

    * testing the estimator is triggered whenever any listed module has changed,
      in addition to the other test trigger conditions, e.g., via ``tests:libs``.
    * ``test_est`` CI VM runs execute the listed pytest test modules for that estimator
      (see ``sktime.tests._test_vm._get_estimator_specific_test_modules``)

    The ``tests:specific`` tag is not used in user facing checks, error messages,
    or recommended build processes otherwise.
    """

    _tags = {
        "tag_name": "tests:specific",
        "parent_type": "object",
        "tag_type": "list",
        "short_descr": "Estimator specific pytest modules for trigger and execution.",
        "user_facing": False,
    }


class tests__skip_all(_BaseTag):
    """Whether all tests for this estimator should be skipped.

    Part of packaging metadata for the object, used only in ``sktime`` CI.

    - String name: ``"tests:skip_all"``
    - Private tag, developer and framework facing
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    ``sktime``'s CI framework regularly tests estimators in pull requests,
    usually only estimators that have changed, via ``run_test_for_class``.

    The ``tests:skip_all`` tag of an object is a boolean.
    If set to ``True``, all tests for the estimator are skipped.

    WARNING: this tag should be used with caution,
    as it will skip all tests for the estimator,
    including those that are necessary for the estimator to be considered
    a valid estimator in ``sktime``.

    The ``tests:skip_all`` tag is not used in user facing checks, error messages,
    or recommended build processes otherwise.
    """

    _tags = {
        "tag_name": "tests:skip_all",
        "parent_type": "object",
        "tag_type": "bool",
        "short_descr": "whether to skip all tests for the object",
        "user_facing": False,
    }


class tests__skip_by_name(_BaseTag):
    """A list of test names that should be skipped for this object.

    Part of packaging metadata for the object, used only in ``sktime`` CI.

    - String name: ``"tests:skip_by_name``
    - Private tag, developer and framework facing
    - Values: list of str, or None
    - Example: ["test_fit_idempotent", "test_persistence_via_pickle"]
    - Default: None

    ``sktime``'s CI framework regularly tests estimators in pull requests,
    usually only estimators that have changed, via ``run_test_for_class``.

    The ``tests:skip_by_name`` tag of an object is list of strings,
    with strings being names of tests that should be skipped for the object.
    The names should be the same as names of test functions in the "test all"
    suite, and will be the same as test names in ``check_estimator`` returns.
    If set to ``None`` (default), no tests are skipped.

    WARNING: this tag should be used with caution.
    When it is set, developers should leave a comment
    next to the tag, explaining why the tests are skipped,
    and optimally link from the comment to an open issue with the purpose to resolving
    the skipped test(s).

    The ``tests:skip_by_name`` tag is not used in user facing checks, error messages,
    or recommended build processes otherwise.
    """

    _tags = {
        "tag_name": "tests:skip_by_name",
        "parent_type": "object",
        "tag_type": "list",
        "short_descr": "list of names of tests that should be skipped for this object",
        "user_facing": False,
    }


class tests__python_dependencies(_BaseTag):
    """Python package dependency requirement specifiers for tests (PEP 440).

    Part of packaging metadata for the object.

    - String name: ``"tests:python_dependencies"``
    - Private tag, developer and framework facing
    - Values: str or list of str, each str a PEP 440 compliant dependency specifier
    - Example: ``"numpy>=1.20.0"``
    - Example 2: ``["numpy>=1.20.0", "pandas>=1.3.0"]``
    - Default: no requirements beyond ``sktime`` core dependencies (``None``)

    ``sktime``'s CI framework regularly tests estimators in pull request.

    The ``tests:python_dependencies`` tag specifies additional environment dependencies
    required for testing the object, in a VM setup, via the ``tests:vm`` tag.

    These dependencies will not be highlighted to the user when using the
    estimator, and are used only in the CI testing setup.

    This tag should be used, for example, if the tests instances in ``get_test_params``
    requre additional packages not required for the main functionality of the object.

    The ``tests:python_dependencies`` tag of an object is a string,
    a list of strings, or a nested list of strings, with same format, convention,
    and meaning as ``python_dependencies``.

    It is developer facing only, and is not used in user facing checks, error messages,
    or recommended build processes otherwise.
    """

    _tags = {
        "tag_name": "tests:python_dependencies",
        "parent_type": "object",
        "tag_type": ("list", "str"),
        "short_descr": "additional python dependencies for testing the estimator, as str or list of str (PEP 440)",  # noqa: E501
        "user_facing": False,
    }


class shorthands(_BaseTag):
    """Alphanumeric shorthands involving the object.

    - String name: ``"shorthands"``
    - Private tag, developer and framework facing
    - Values: dict with str key and str value, or None.
      str keys must be valid python variable names; values must be valid sktime
      craft strings, not involving shorthands.
    - Example: {"foobar": "NaiveForecaster(strategy='mean')"}
    - Default: None

    - Example: ``{"foobar": "NaiveForecaster(strategy='mean')"}``
    - Default: None

    ``shorthands`` records alphanumeric shorthand aliases for the object.

    The value is a dict, so an estimator can carry multiple shorthand entries.

    Valid key and value pairs of the dict of shorthands are:

    * str key: valid python variable name.
    * str value: valid sktime craft string, not involving shorthands.
    """

    _tags = {
        "tag_name": "shorthands",
        "parent_type": "object",
        "tag_type": "dict",
        "short_descr": "alphanumeric shorthand aliases for the object",
        "user_facing": True,
    }


# Estimator tags
# --------------

# These tags are applicable to a wide range of objects,
# most tags in this group apply to estimators


class category(_BaseTag):
    """Algorithm category of an estimator, by fitting principle.

    - String name: ``"category"``
    - Public information tag
    - Applies to: estimators.
    - Values: list of strings, each from the list below
    - Example: ``["statistical"]``
    - Example 2: ``["deep_learning", "foundation_model"]``
    - Default: ``["statistical"]`` on forecasters.

    ``category`` records how an estimator produces its result.
    This is the fitting principle, not the scientific type
    such as ``"forecaster"`` or ``"classifier"``.

    The value is a list, so an estimator can carry more than one entry.

    Valid values are:

    * ``"statistical"``: classical statistical method. For forecasters this
      includes naive baselines, exponential smoothing, ARIMA-type models,
      structural models, intermittent-demand methods, and parametric curves.
    * ``"naive"``: naive baseline, such as last value, mean, or a prescribed
      playback. Naive models are also tagged ``"statistical"``.
    * ``"machine_learning"``: machine learning method that is not a neural
      network, such as a tree ensemble or a support vector machine.
    * ``"deep_learning"``: neural network trained for the task.
    * ``"foundation_model"``: deep learning model pretrained on a large
      corpus. Also tagged ``"deep_learning"``.
    * ``"reduction"``: reduction to another learning task. The inner
      estimator determines the fitting principle of a fitted instance.
    * ``"composition"``: pipeline, ensemble, wrapper, or other compositor.
      The wrapped estimator carries its own ``category``.
    * ``"adapter"``: adapter to an API from another library, not a specific estimator.
      The wrapped model determines the fitting principle.
    * ``"tuning"``: hyperparameter search over an estimator. Also tagged
      ``"composition"``, but not all compositions are tuning.
      The tuned estimator carries its own ``category``.
    * ``"agentic"``: a language model constructs or revises an estimator
      pipeline. The generated estimator carries its own ``category``.
    """

    _tags = {
        "tag_name": "category",
        "parent_type": "estimator",
        "tag_type": (
            "list",
            [
                "statistical",
                "naive",
                "machine_learning",
                "deep_learning",
                "foundation_model",
                "reduction",
                "composition",
                "adapter",
                "tuning",
                "agentic",
            ],
        ),
        "short_descr": "algorithm category of the estimator, by fitting principle",
        "user_facing": True,
    }


class capability__missing_values(_BaseTag):
    """Capability: the estimator can handle missing data, e.g,, NaNs.

    - String name: ``"capability:missing_values"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``
    - Alias: ``handles-missing-data``  (forecasters, transformations)

    If the tag is ``True``, the estimator can handle missing data,
    e.g., NaNs in input data.

    This applies to main and secondary input data where applicable,
    e.g., ``X`` in ``fit`` of transformations and classifieres, or ``y`` in forecasters,
    but not to target labels
    in the case of labelling of entire time series, such as in
    classification or regression.

    If the tag is ``False``, the estimator cannot handle missing data,
    and will raise an error if missing data is encountered.
    """

    _tags = {
        "tag_name": "capability:missing_values",
        "parent_type": "object",
        "tag_type": "bool",
        "short_descr": "can the estimator handle missing data (NA, np.nan) in inputs?",  # noqa: E501
        "user_facing": True,
    }


class capability__feature_importance(_BaseTag):
    """Capability: the estimator can provide feature importance.

    - String name: ``"capability:feature_importance"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the estimator can produce feature importances.

    Feature importances are queryable by the fitted parameter interface
    via ``get_fitted_params``, after calling ``fit`` of the respective estimator.

    If the tag is ``False``, the estimator does not produce feature importances.
    The method ``get_fitted_params`` can be called,
    but the list of fitted parameters will not contain feature importances.
    """

    _tags = {
        "tag_name": "capability:feature_importance",
        "parent_type": "estimator",
        "tag_type": "bool",
        "short_descr": "Can the estimator provide feature importance?",
        "user_facing": True,
    }


class capability__sample_weight(_BaseTag):
    """Capability: whether the estimator can handle sample weights.

    - String name: ``"capability:sample_weight"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the estimator can handle sample weights.
    If the tag is ``False``, the estimator cannot handle sample weights,
    """

    _tags = {
        "tag_name": "capability:sample_weight",
        "parent_type": "object",
        "tag_type": "bool",
        "short_descr": "can the estimator handle sample weights?",
        "user_facing": True,
    }


class capability__contractable(_BaseTag):
    """Capability: the estimator can be asked to satisfy a maximum time contract.

    To avoid confusion, users should note that the literature term "contractable"
    unusually derives its meaning from "contract", i.e., a time contract,
    and not from "contraction", i.e., reducing the size of something.

    - String name: ``"capability:contractable"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the estimator can be contracted in time,
    by using some of its parameters, to limit the maximum time spent in fitting.

    Currently, there is no unified naming or selection of parameters controlling
    the contract time setting, as this can apply to different parts of the algorithm.
    Users should consult the documentation of the specific estimator for details.

    If the tag is ``False``, the estimator does not support a contract time setting.
    """

    _tags = {
        "tag_name": "capability:contractable",
        "parent_type": "estimator",
        "tag_type": "bool",
        "short_descr": "contract time setting, does the estimator support limiting max fit time?",  # noqa: E501
        "user_facing": True,
    }


class capability__train_estimate(_BaseTag):
    """Capability: the algorithm can estimate its performance on the training set.

    - String name: ``"capability:train_estimate"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the estimator can estimate its performance on
    the training set.

    More precisely, this tag describes algorithms that, when calling ``fit``,
    produce and store an estimate of their own statistical performance,
    e.g., via out-of-bag estimates, or cross-validation.

    Training performance estimates are queryable by the fitted parameter interface
    via ``get_fitted_params``, after calling ``fit`` of the respective estimator.

    If the tag is ``False``, the estimator does not produce
    training performance estimates.
    The method ``get_fitted_params`` can be called,
    but the list of fitted parameters will not contain training performance estimates.
    """

    _tags = {
        "tag_name": "capability:train_estimate",
        "parent_type": "estimator",
        "tag_type": "bool",
        "short_descr": "can the estimator estimate its performance on the training set?",  # noqa: E501
        "user_facing": True,
    }


class capability__multithreading(_BaseTag):
    """Capability: the classifier can use multiple threads.

    - String name: ``"capability:multithreading"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to classifiers and early classifiers.

    If the tag is ``True``, the classifier exposes an ``n_jobs`` parameter that
    can be used to run supported operations with multiple threads.

    If the tag is ``False``, the classifier does not expose this standard
    multithreading configuration.
    """

    _tags = {
        "tag_name": "capability:multithreading",
        "parent_type": ["classifier", "early_classifier"],
        "tag_type": "bool",
        "short_descr": "can the classifier set n_jobs to use multiple threads?",
        "user_facing": True,
    }


class capability__random_state(_BaseTag):
    """Capability: the estimator can be derandomized using a random_state.

    - String name: ``"capability:random_state"``
    - Public capability tag
    - Values: bool, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the estimator can be derandomized using a ``random_state``
    parameter. If the ``random_state`` parameter is set, then the estimator will produce
    the same results on every run,
    up to minimal numerical precision discrepancies (1e-5 relative error).
    If the tag is ``False``, the estimator does not have a ``random_state``
    parameter and cannot be derandomized.

    The tag may be inspected by the user to find estimators
    that can be derandomized.

    The tag is also used internally in tests of ``sktime`` to verify
    the behaviour of estimators.
    """

    _tags = {
        "tag_name": "capability:random_state",
        "parent_type": "object",
        "tag_type": "bool",
        "short_descr": (
            "does the object have a random_state parameter for derandomization?"
        ),
        "user_facing": True,
    }


class fit_is_empty(_BaseTag):
    """Property: Whether the estimator has an empty fit method.

    - String name: ``"fit_is_empty"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True`` (transformations), ``False`` (other estimators)

    If the tag is ``True``, the estimator has an empty ``fit`` method,
    i.e., the method does not perform any calculations or learning.
    If the tag is ``False``, the estimator has a non-empty ``fit`` method.

    In both cases, calling ``fit`` is necessary for calling further methods
    such as ``predict`` or ``transform``, for API consistency.

    The tag may be inspected by the user to distinguish between estimators
    that do not learn from data from those that do.

    The tag is also used internally by ``sktime`` to short cut boilerplate
    code, e.g., in the ``fit`` methods.
    """

    _tags = {
        "tag_name": "fit_is_empty",
        "parent_type": "estimator",
        "tag_type": "bool",
        "short_descr": "does the estimator have an empty fit method?",
        "user_facing": True,
    }


class property__randomness(_BaseTag):
    """Property: Degree of randomness vs determinism of the estimator.

    - String name: ``"property:randomness"``
    - Public property tag
    - Values: str, ``"stochastic"``, ``"deterministic"``, ``"derandomized"``
    - Example: ``"deterministic"``
    - Default: ``"deterministic"``

    * If the tag is ``"stochastic"``, the estimator is stochastic and
      may produce different results on different runs.
    * If the tag is ``"deterministic"``, the estimator is
      deterministic and will produce the same results on every run,
      up to minimal numerical precision discrepancies (1e-5 relative error).
    * If the tag is ``"derandomized"``, the estimator can be derandomized
      using a ``random_state`` parameter. It behaves as ``"stochastic"``
      if the ``random_state`` parameter is not set, and it behaves as
      ``"deterministic"`` if the ``random_state`` parameter is set.

    This tag applies to instances with a given set of parameters,
    and all computational methods of the estimator.

    If at least one of the methods has stochastic behaviour, the tag should
    be set to ``"stochastic"``, even if other methods are deterministic.

    The tag may be inspected by the user to distinguish between
    estimators with deterministic and stochastic behaviour.

    The tag is also used internally in tests of ``sktime`` to verify
    the behaviour of estimators.
    """

    _tags = {
        "tag_name": "property:randomness",
        "parent_type": "object",
        "tag_type": "str",
        "short_descr": "does the object behave deterministically or stochastically?",
        "user_facing": True,
    }


class remember_data(_BaseTag):
    """Behaviour flag: whether the estimator remembers all data seen.

    - String name: ``"remember_data"``
    - Public behaviour flag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False`` (transformers), ``True`` (forecasters)

    Developer tag that modifies behaviour of the boilerplate layer.

    If set to ``True``, the estimator will remember all data seen, and store it
    internally in the ``self._X`` and/or ``self._y`` attributes, in ``pd.DataFrame``
    resp hierarchical ``DataFrame`` formats ``pd-multiindex`` or
    ``pd_multiindex_hier``, if hierarchical data is passed.

    This behaviour can be useful for models with incremental learning capabilities
    that require access to all previously seen data in their internal logic.
    Alternatively, the tag can also be useful for debugging.

    If no ``X`` or ``y`` is passed to the estimator,
    ``self._X`` and ``self._y`` will be set to ``None``.

    Calls to ``update`` will update the data stored in the internal attributes as well,
    using ``pandas`` update operations.

    If the ``remember_data`` tag is set to ``True``, the ``fit_is_empty`` tag
    must be ``False``, even if ``_fit`` is empty, because boilerplate
    writes to ``self._X`` in ``fit``.
    """

    _tags = {
        "tag_name": "remember_data",
        "parent_type": ["forecaster", "transformer", "detector"],
        "tag_type": "bool",
        "short_descr": (
            "whether estimator remembers all data seen as self._X, self._y, etc"
        ),
        "user_facing": False,
    }


# Forecasters
# -----------


class capability__exogenous(_BaseTag):
    """Capability: the forecaster can use exogenous data.

    ``True`` = does use exogenous data, ``False`` = does not use exogenous data.

    - String name: ``"capability:exogenous"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    Exogenous data are additional time series,
    that can be used to improve forecasting accuracy.

    If the forecaster uses exogenous data (``capability:exogenous=True``),
    the ``X`` parameter in ``fit``, ``predict``, and other methods
    can be used to pass exogenous data to the forecaster.

    If the ``X-y-must-have-same-index`` tag is ``True``,
    then such data must always have an index that contains that of the target series,
    i.e., ``y`` in ``fit``, or the indices specified by ``fh`` in ``predict``.

    If the tag is ``False``, the forecaster does not make use of exogenous data.
    ``X`` parameters can still be passed to methods, to ensure a uniform interface,
    but the data will be ignored,
    i.e., not used in the internal logic of the forecaster.
    """

    _tags = {
        "tag_name": "capability:exogenous",
        "parent_type": "forecaster",
        "tag_type": "bool",
        "short_descr": "does forecaster make use of exogenous data?",
        "user_facing": True,
    }


class capability__insample(_BaseTag):
    """Capability: the forecaster can make in-sample predictions.

    - String name: ``"capability:insample"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    If the tag is ``True``, the forecaster can make in-sample predictions,
    i.e., predict the target series for time points that are part of the training set.

    In-sample predictions are useful for model evaluation,
    and for making predictions for the training set itself.

    Mechanically, in-sample predictions are made by calling the ``predict`` method
    and specifying a forecasting horizon ``fh`` such that at least one index
    is queried that is equal or earlier to the latest index in the training set,
    i.e., any data previously passed in ``fit`` or ``update``.

    If the tag is ``False``, the forecaster cannot make in-sample predictions,
    and will raise an error if an in-sample prediction is attempted.
    """

    _tags = {
        "tag_name": "capability:insample",
        "parent_type": "forecaster",
        "tag_type": "bool",
        "short_descr": "can the forecaster make in-sample predictions?",
        "user_facing": True,
    }


class capability__pred_int(_BaseTag):
    """Capability: the forecaster can make probabilistic or interval forecasts.

    - String name: ``"capability:pred_int"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    ``sktime`` supports a range of ways to make probabilistic type forecasts,
    via the following methods of any forecaster:

    * ``predict_interval``: prediction intervals
    * ``predict_quantiles``: quantile forecasts
    * ``predict_var``: variance forecasts
    * ``predict_proba``: distribution forecasts

    If the ``capability:pred_int`` tag is ``True``, the forecaster can make
    probabilistic type forecasts using all of the above methods.

    Even if the forecaster natively implements only one of the above methods,
    all are available to the user:

    * interval and quantile forecasts are of equivalent information,
      with intervals of a coverage assumed symmetric
    * a forecaster with available distribution forecasts obtains
      prediction intervals and quantile forecasts from the distribution
    * a forecaster with available variance forecasts assumes a normal distribution
      around the ``predict`` output as mean,
      and derives prediction intervals and quantiles
      from that normal distribution
    * a forecaster with available interval or quantile uses the IQR to
      to derive variance forecasts under normality assumptions.
      Users should note that this may lead to a distribution forecast which
      is not consistent with interval or quantile forecasts.

    If the tag is ``False``, the forecaster cannot make probabilistic forecasts,
    and will raise an error if a probabilistic forecast is attempted.
    """

    _tags = {
        "tag_name": "capability:pred_int",
        "parent_type": "forecaster",
        "tag_type": "bool",
        "short_descr": "does the forecaster implement predict_interval or predict_quantiles?",  # noqa: E501
        "user_facing": True,
    }


class capability__pred_int__insample(_BaseTag):
    """Capability: the forecaster can make in-sample probabilistic forecasts.

    Only relevant if the ``capability:pred_int`` tag is ``True``,
    i.e., the forecaster can make probabilistic forecasts.

    - String name: ``"capability:pred_int:insample"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``False``
    - Default: ``True``

    If the tag is ``True``, the forecaster can make
    its probabilistic forecasts in-sample, i.e.,
    ``predict_interval``, ``predict_quantiles``, ``predict_var``,
    or ``predict_proba`` can be called with a forecasting horizon ``fh``
    that includes in-sample indices, i.e., indices that are not later than
    the latest index in the training set.

    If the tag ``capability:pred_int`` is ``False``,
    then the tag ``capability:pred_int:insample`` is irrelevant,
    as the forecaster cannot make probabilistic forecasts at all.
    In such a case, the tag ``capability:pred_int:insample`` should be ignored.

    If the tag ``capability:pred_int`` is ``True``,
    and is the tag ``capability:pred_int:insample`` is ``False``,
    the forecaster can make probabilistic forecasts that are out-of-sample,
    but cannot make in-sample probabilistic forecasts,
    and will raise an error if an in-sample probabilistic forecast is attempted.
    """

    _tags = {
        "tag_name": "capability:pred_int:insample",
        "parent_type": "forecaster",
        "tag_type": "bool",
        "short_descr": "can the forecaster make in-sample predictions in predict_interval/quantiles?",  # noqa: E501
        "user_facing": True,
    }


class capability__pretrain(_BaseTag):
    """Capability: the estimator can use pretraining for global learning.

    - String name: ``"capability:pretrain"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    The ``capability:pretrain`` tag indicates whether a forecaster supports
    pretraining on global/panel data before being fit to specific time series.

    If the tag is ``True``, the forecaster implements the ``pretrain`` method
    and can be used in the following workflow:

    1. ``forecaster.pretrain(y_panel)`` - learn from panel/global data
    2. ``forecaster.fit(y_series)`` - set context or fine-tune on specific series
    3. ``forecaster.predict(fh)`` - make predictions

    The ``pretrain`` method sets the forecaster state to ``"pretrained"``,
    and subsequent calls to ``fit`` will preserve the pretrained weights
    (enabling fine-tuning) rather than resetting the estimator.

    For detectors, the workflow is ``detector.pretrain(X_panel)``,
    then ``detector.fit(X_series)``, then ``detector.predict(X_series)``.

    For classifiers and regressors, the workflow is
    ``estimator.pretrain(X_pretrain, y_pretrain)``, where ``y_pretrain`` is
    optional and need not have the same labels as in ``fit``,
    then ``estimator.fit(X, y)``, then ``estimator.predict(X_new)``.

    If the tag is ``False``, the estimator does not support pretraining.
    Calling ``pretrain`` does not learn from the data,
    it only sets the state to ``"pretrained"``.
    """

    _tags = {
        "tag_name": "capability:pretrain",
        "parent_type": ["forecaster", "detector", "classifier", "regressor"],
        "tag_type": "bool",
        "short_descr": "can use pretrain for global learning",
        "user_facing": True,
    }


class pretrain__fitted_params(_BaseTag):
    """Property: named attributes that carry pretrained state.

    - String name: ``"pretrain:fitted_params"``
    - Public property tag
    - Values: list of str, names of estimator attributes
    - Example: ``["model_", "network_"]``
    - Default: ``[]`` (empty list)

    The ``pretrain:fitted_params`` tag lists the names of instance attributes
    that store state learned by ``pretrain``. State-aware operations such as
    the private ``_reset_at("pretrained")`` preserve exactly these attributes,
    while task-fitted attributes are removed.

    If the tag is empty, state-aware operations fall back to the runtime list
    ``_pretrained_attrs``, which ``pretrain`` populates automatically with
    attributes created during the ``pretrain`` call.

    The tag is only inspected for estimators with ``capability:pretrain=True``.
    """

    _tags = {
        "tag_name": "pretrain:fitted_params",
        "parent_type": ["forecaster", "classifier", "regressor"],
        "tag_type": ("list", "str"),
        "short_descr": "attributes carrying pretrained state",
        "user_facing": True,
    }


class capability__non_contiguous_X(_BaseTag):
    """Capability: the forecaster can handle non-contiguous exogenous data.

    - String name: ``"capability:non_contiguous_X"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    Exogenous data are additional time series that can be used to improve
    forecasting accuracy. When using `temporal_train_test_split` with a
    non-contiguous forecasting horizon `fh` (e.g., `fh=[2, 5]`), the resulting
    `X_test` will only contain observations corresponding to the specific time
    points in `fh`, rather than a complete contiguous range.


    If the ``capability:non_contiguous_X`` tag is ``True``, the forecaster
    can handle non-contiguous exogenous data and will make predictions
    correctly even when ``X`` contains only the requested time points.

    If the tag is ``False``, the forecaster requires contiguous exogenous data
    covering all time points from the first to the last element of ``fh``.
    For example, if ``fh=[2, 5]``, the forecaster requires ``X`` to contain
    data for time points 1, 2, 3, 4, and 5, not just 2 and 5.

    Forecasters with ``capability:non_contiguous_X=False`` include those that:

    * Use underlying libraries (e.g., statsmodels, statsforecast) that
      internally generate predictions for all intermediate time steps
    * Require contiguous data for their recursive prediction algorithms

    If a forecaster has this tag set to ``False`` and receives non-contiguous
    exogenous data, it will raise an error during prediction.

    The ``ForecastX`` compositor directly addresses the ``capability:non_contiguous_X``
    tag by providing a solution for forecasters that cannot handle non-contiguous
    exogenous data. Instead of requiring contiguous exogenous data covering all
    time points from the first to the last element of fh, ForecastX forecasts
    the missing exogenous values internally.
    """

    _tags = {
        "tag_name": "capability:non_contiguous_X",
        "parent_type": "forecaster",
        "tag_type": "bool",
        "short_descr": "can the forecaster handle non-contiguous exogenous data?",
        "user_facing": True,
    }


class requires_fh_in_fit(_BaseTag):
    """Behaviour flag: forecaster requires forecasting horizon in fit.

    - String name: ``"requires-fh-in-fit"``
    - Public behaviour flag
    - Values: boolean, ``True`` / ``False``
    - Example: ``False``
    - Default: ``True``

    If the tag is ``True``, the forecaster requires the forecasting horizon
    to be passed in the ``fit`` method, i.e., the ``fh`` argument must be non-``None``.

    If the tag is ``False``, the forecasting horizon can be passed in the ``fit``
    method, but this is not required. In this case, it must be passed later,
    whenever ``predict`` or other prediction methods are called.

    Whether the ``fh`` is required in ``fit`` is an intrinsic property of the
    forecasting algorithm and not a user setting.

    For instance, direct reduction to tabular regression
    requires the ``fh`` as it is used by the fitting algorithm to lag the endogeneous
    against the exogenous data. In contrast, recursive reduction to tabular regression
    does not require the ``fh`` in ``fit``, as only the prediction step
    requires the forecasting horizon, when applying the fitted tabular regression model
    by sliding it forward over the ``fh`` steps.
    """

    _tags = {
        "tag_name": "requires-fh-in-fit",
        "parent_type": "forecaster",
        "tag_type": "bool",
        "short_descr": "does the forecaster require the forecasting horizon in fit?",  # noqa: E501
        "user_facing": True,
    }


class capability__categorical_in_X(_BaseTag):
    """Capability: the estimator can handle categorical variables in the X argument.

    - String name: ``"capability:categorical_in_X"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    This tag applies to the ``X`` argument of forecasters (exogenous data),
    transformers, classifiers, and regressors.

    A column of ``X`` is categorical if its ``feature_kind``, as inferred by
    ``sktime.datatypes.check_is_scitype``, is ``DtypeKind.CATEGORICAL``.
    This is determined by the column dtype, e.g., for ``pandas`` inputs,
    dtypes ``object``, ``string``, ``category``, and datetime-like are categorical,
    while numeric and boolean dtypes are not.

    If the tag is ``True``, ``X`` is passed to the estimator unchanged,
    and the estimator is expected to handle categorical columns natively.

    If the tag is ``False``, the estimator cannot handle categorical columns,
    and will raise a ``TypeError`` if ``X`` contains one.
    For forecasters, this applies only if ``capability:exogenous`` is ``True``.
    """

    _tags = {
        "tag_name": "capability:categorical_in_X",
        "parent_type": ["forecaster", "transformer", "regressor", "classifier"],
        "tag_type": "bool",
        "short_descr": "can the estimator handle categorical data in X arguments?",  # noqa: E501
        "user_facing": True,
    }


class capability__categorical_in_y(_BaseTag):
    """Capability: the estimator can handle categorical variables in the y argument.

    - String name: ``"capability:categorical_in_y"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True`` (transformers)

    This tag applies to the ``y`` argument of transformers.

    A column of ``y`` is categorical if its ``feature_kind``, as inferred by
    ``sktime.datatypes.check_is_scitype``, is ``DtypeKind.CATEGORICAL``.
    This is determined by the column dtype, e.g., for ``pandas`` inputs,
    dtypes ``object``, ``string``, ``category``, and datetime-like are categorical,
    while numeric and boolean dtypes are not.
    See also the tag ``capability:categorical_in_X``, which uses
    the same identification for the ``X`` argument.

    If the tag is ``True``, ``y`` is passed to the transformer unchanged,
    and the transformer is expected to handle categorical columns natively.

    If the tag is ``False``, the transformer cannot handle categorical columns,
    and will raise a ``TypeError`` if ``y`` contains one.

    Forecasters do not support categorical ``y`` (the endogenous target)
    and always raise a ``TypeError`` in this case, irrespective of the tag.
    """

    _tags = {
        "tag_name": "capability:categorical_in_y",
        "parent_type": ["forecaster", "transformer", "regressor", "classifier"],
        "tag_type": "bool",
        "short_descr": "can the estimator handle categorical data in y arguments?",
        "user_facing": True,
    }


# Panel data related tags
# -----------------------

# tags related to panel data, typically:
# classification, regression, clustering, and transformations


class capability__multivariate(_BaseTag):
    """Capability: the estimator can handle multivariate time series.

    - String name: ``"capability:multivariate"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True`` (transformers, pairwise transformers), ``False`` (otherwise)

    If the tag is ``True``, the estimator can handle multivariate time series,
    for its main input data, i.e., the ``X`` parameter in ``fit`` of classifiers,
    regressors, clusterers, ordinary transformers, and pairwise transformers.

    If the tag is ``False``, the estimator can only handle univariate time series
    natively. Depending on the type of object, multivariate time series may be valid
    inputs, in this case the estimator will broadcast to variables
    (transformers, forecasters), or raise an error (others).

    This condition is specific to the main input data representation,
    target data (e.g., classifier or transformation ``y``) are not considered.

    The condition is also specific to the data type used, in terms of how
    being "multivariate" is represented.
    For instance, a ``pandas`` based time series specification is considered
    multivariate if it has more than one column.
    """

    _tags = {
        "tag_name": "capability:multivariate",
        "parent_type": [
            "classifier",
            "clusterer",
            "early_classifier",
            "metric",
            "param_est",
            "regressor",
            "transformer",
            "transformer-pairwise",
            "transformer-pairwise-panel",
        ],
        "tag_type": "bool",
        "short_descr": "does the object natively support time series with 2 or more variables?",  # noqa: E501
        "user_facing": True,
    }


class capability__unequal_length(_BaseTag):
    """Capability: the estimator can handle unequal length time series.

    - String name: ``"capability:unequal_length"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True`` (forecasters, transformers, aligners), ``False`` (otherwise)

    Tag applicable to estimators which can accept panel data,
    i.e., collections of time series.

    If the tag is ``True``, the estimator can handle panels of time series
    with unequal index set, including panels of time series with
    unequal length.

    It should be noted that the capability implied by the tag is
    strictly more general than the capability implied by the name of the tag,
    as panels of time series of equal length can have unequal index sets.

    If the tag is ``False``, the estimator requires all time series in the panel
    to have equal length and index set, and will otherwise raise an error.
    """

    _tags = {
        "tag_name": "capability:unequal_length",
        "parent_type": [
            "aligner",
            "classifier",
            "clusterer",
            "early_classifier",
            "forecaster",
            "regressor",
            "transformer",
            "transformer-pairwise-panel",
        ],
        "tag_type": "bool",
        "short_descr": "can the estimator handle unequal length time series?",
        "user_facing": True,
    }


class capability__multioutput(_BaseTag):
    """Capability: the estimator can handle multi-output time series.

    - String name: ``"capability:multioutput"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to classifiers and regressors.

    If the tag is ``True``, the estimator can handle multivariate target time series,
    i.e., time series with multiple variables in the target argument ``y``.

    If the tag is ``False``, the estimator can only handle univariate targets natively,
    and will broadcast to variables (ordinary transformers), or raise an error (others).

    This condition is specific to target data (e.g., classifier or regressor ``y``),
    primary input data (``X``) is not considered.

    The capability for primary input data is controlled by the tag
    ``capability:multivariate``.

    The condition is also specific to the data type used, in terms of how
    being "multivariate" is represented.
    For instance, a ``pandas`` based time series specification is considered
    multivariate if it has more than one column.
    """

    _tags = {
        "tag_name": "capability:multioutput",
        "parent_type": ["classifier", "regressor"],
        "tag_type": "bool",
        "short_descr": "can the estimator handle multi-output time series?",
        "user_facing": True,
    }


class capability__predict(_BaseTag):
    """Capability: the clusterer can predict cluster assignments.

    - String name: ``"capability:predict"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``False``
    - Default: ``True``

    This tag applies to clusterers only.

    If the tag is ``True``, the clusterer implements a ``predict``
    method, which can be used to obtain cluster assignments.

    If the tag is ``False``, the clusterer will raise an exception on
    ``predict`` call.
    """

    _tags = {
        "tag_name": "capability:predict",
        "parent_type": "clusterer",
        "tag_type": "bool",
        "short_descr": (
            "can the clusterer predict cluster assignments for new data points?"
        ),
        "user_facing": True,
    }


class capability__predict_proba(_BaseTag):
    """Capability: the estimator can make probabilistic predictions.

    - String name: ``"capability:predict_proba"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False`` (classifiers), ``True`` (clusterers)

    This tag applies to classifiers and clusterers.

    If the tag is ``True``, the estimator implements a non-default ``predict_proba``
    method, which can be used to predict class probabilities (classifier),
    or probabilistic cluster assignments (clusterer)

    If the tag is ``False``, the estimator's ``predict_proba`` defaults to
    predicting zero/one probabilities, equivalent to the ``predict`` output.
    """

    _tags = {
        "tag_name": "capability:predict_proba",
        "parent_type": ["classifier", "clusterer"],
        "tag_type": "bool",
        "short_descr": (
            "does the estimator implement a non-default predict_proba method? "
            "i.e., not just 0/1 probabilities obtained from predict?"
        ),
        "user_facing": True,
    }


class capability__class_weight(_BaseTag):
    """Capability: the classifier can use class weights to handle imbalanced data.

    - String name: ``"capability:class_weight"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to classifiers only.

    If the tag is ``True``, the classifier supports class weighting functionality,
    through a ``class_weight`` parameter that allows users to assign
    different weights to different classes during training. This is commonly used
    to handle imbalanced datasets where some classes are underrepresented.

    Class weights can usually be provided as:

    - A dictionary mapping class labels to weights
    - None for uniform class weights (default behavior)

    If the tag is ``False``, the classifier does not support class weighting,
    and any class_weight parameter will be ignored or may raise an error.
    """

    _tags = {
        "tag_name": "capability:class_weight",
        "parent_type": "classifier",
        "tag_type": "bool",
        "short_descr": "can the classifier use class weights to handle imbalanced data",
        "user_facing": True,
    }


class capability__out_of_sample(_BaseTag):
    """Capability: the estimator can make out-of-sample predictions.

    - String name: ``"capability:out_of_sample"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``False``
    - Default: ``True``

    This tag applies to clusterers only.

    If the tag is ``True``, the estimator can make cluster assignments
    out-of-sample, i.e., the indices in ``predict`` need not be equal to those
    seen in ``fit``.

    If the tag is ``False``, the estimator will refit a clone
    when ``predict`` is called, on the pooled data seen in ``fit`` and ``predict``,
    if there is ad least one index value in ``predict`` that has not been seen in
    ``fit``. For index-less data mtypes, identity of the data object is used to check
    whether indices are equal.
    """

    _tags = {
        "tag_name": "capability:out_of_sample",
        "parent_type": "clusterer",
        "tag_type": "bool",
        "short_descr": (
            "can the clusterer make out-of-sample predictions, "
            "i.e., compute cluster assignments on new data?"
        ),
        "user_facing": True,
    }


# Transformations
# ---------------


class scitype__transform_input(_BaseTag):
    """The scitype of the input data for the transformer.

    - String name: ``"scitype:transform-input"``
    - Public scitype tag
    - Values: string, one of ``"Series"`` or ``"Panel"``
    - Example: ``"Series"``
    - Default: ``"Series"``

    Transformations in ``sktime`` are polymorphic and can have one of multiple
    input/output behaviours, depending on the scitype of the input data.

    The following tags specify input/output behaviour:

    - ``"scitype:transform-input"``: the scitype of the input data ``X``.
    - ``"scitype:transform-output"``: the scitype of the output data, given the input.
    - ``"scitype:instancewise"``: whether the transformation is instance-wise.
    - ``"scitype:transform-labels"``: the scitype of the target labels ``y``, if used
    - ``"requires_X"``: whether ``X`` is mandatory in ``fit`` and ``transform``
    - ``"requires_y"``: whether ``y`` is mandatory in ``fit`` and ``transform``

    The tags ``"scitype:transform-input"`` and ``"scitype:transform-output"``
    together specify the input/output typing of the transformation.

    The possible values for both are from a list of :term:`scitype` strings, which are:

    * ``"Series"``: a single time series.
    * ``"Panel"``: a panel of time series, i.e., a collection of time series.
    * ``"Primitives"``: a collection of primitive types, e.g., a collection of scalars.
      This is an alias for the scitype ``"Table"`` used in the `datatypes` module.

    The combination of the two tags is to be read as:

    * if ``"scitype:transform-input"`` has value ``input_type``,
      and ``"scitype:transform-output"`` has value ``output_type``,
    * then, if I pass input data of scitype ``input_type`` to ``transform``
      of the transformer, I will get output data of scitype ``output_type``.
    * further input types are handled by broadcasting over instances or indices,
      where possible.

    For instance, if a transformer has ``"scitype:transform-input"`` being ``"Series"``,
    and ``"scitype:transform-output"`` being ``"Series"``, then ``transform`` will
    produce a single time series as output, given a single time series as input.

    Other input types are handled by broadcasting over instances or indices.
    For instance, in the same case, if the input a panel of time series
    (of scitype ``"Panel"``), then the transformer will transform each time series
    and produce an output panel of time series (of scipy ``"Panel"``).

    It should be noted that this is in the case where both tags have value
    ``"Series"``, the behaviour for ``"Panel"`` is implied by broadcasting.

    The value ``"Panel"`` is used only if the transformation adds index levels,
    or removes index levels, or changes the number or indices of series in the panel.

    Writing shorthand "Series-to-Series" for the type pair ``"Series"`` to ``"Series"``,
    and similarly for other types, the possible type pairs are listed below.

    For illustration, it is recommended to try out the transformations mentioned,
    on the respective input types, to understand the behaviour.

    * Series-to-Series, this transforms individual series to individual series.
      Panels are transformed to Panel, and Hierarchical series to Hierarchical series.
      Examples are lagging, ``Lag``, or differencing, ``Differencer``.
    * Series-to-Primitives, this transforms individual series to a collection of
      primitives, a single time series is transformed to a single row of a
      ``pd.DataFrame``. A panel is transformed to a ``pd.DataFrame``, with
      as many rows as time series in the panel.
      A hierarchical series is transformed to a ``pd.DataFrame`` with the hierarchy
      indices retained, one row corresponding to a non-temporal leaf node.
      Examples are feature extraction or summarization (mean, quantiles, etc), see
      ``SummaryTransformer``.
    * Series-to-Panel, this transforms individual series to a panel of time series.
      Panels are transformed to hierarchical series with added index levels.
      Examples are time series bootstrapping, where multiple bootstrap samples are
      produced per input series, see ``STLBootstrapTransformer``,
      or ``TSBootstrapAdapter``.
    * Panel-to-Series, this transforms a panel of time series to a single time series.
      Examples are aggregation with time index retained, e.g., mean per index or bin,
      see ``Merger``.

    The relationship between input and output types of ``transform`` is
    summarized in the following table,
    for the case where ``"scitype:transform-input"`` is ``"Series"``.

    The first column is the type of ``X``, which need not be ``"Series"``,
    the second column is the value of the ``"scitype:transform-output"`` tag,
    the third column is the type of the output of ``transform``.

    The output type is obtained from the input type of ``transform``, from
    broadcasting of the types defined by the tag values.

    .. list-table::
        :widths: 35 35 40
        :header-rows: 2

        * -
          - `transform`
          -
        * - `X`
          - `-output`
          - type of return
        * - `Series`
          - `Primitives`
          - `pd.DataFrame` (1-row)
        * - `Panel`
          - `Primitives`
          - `pd.DataFrame`
        * - `Series`
          - `Series`
          - `Series`
        * - `Panel`
          - `Series`
          - `Panel`
        * - `Series`
          - `Panel`
          - `Panel`

    The instance indices in the in return correspond to instances in the input ``X``.
    """

    _tags = {
        "tag_name": "scitype:transform-input",
        "parent_type": "transformer",
        "tag_type": ("str", ["Series", "Panel"]),
        "short_descr": "what is the scitype of the transformer input X?",
        "user_facing": True,
    }


class scitype__transform_output(_BaseTag):
    """The scitype of the input data for the transformer.

    - String name: ``"scitype:transform-output"``
    - Public scitype tag
    - Values: string, one of ``"Series"``, ``"Panel"``, ``"Primitives"``
    - Example: ``"Series"``
    - Default: ``"Series"``

    Transformations in ``sktime`` are polymorphic and can have one of multiple
    input/output behaviours, depending on the scitype of the input data.

    The following tags specify input/output behaviour:

    - ``"scitype:transform-input"``: the scitype of the input data ``X``.
    - ``"scitype:transform-output"``: the scitype of the output data, given the input.
    - ``"scitype:instancewise"``: whether the transformation is instance-wise.
    - ``"scitype:transform-labels"``: the scitype of the target labels ``y``, if used
    - ``"requires_X"``: whether ``X`` is mandatory in ``fit`` and ``transform``
    - ``"requires_y"``: whether ``y`` is mandatory in ``fit`` and ``transform``

    The tags ``"scitype:transform-input"`` and ``"scitype:transform-output"``
    together specify the input/output typing of the transformation.

    The possible values for both are from a list of :term:`scitype` strings, which are:

    * ``"Series"``: a single time series.
    * ``"Panel"``: a panel of time series, i.e., a collection of time series.
    * ``"Primitives"``: a collection of primitive types, e.g., a collection of scalars.
      This is an alias for the scitype ``"Table"`` used in the `datatypes` module.

    The combination of the two tags is to be read as:

    * if ``"scitype:transform-input"`` has value ``input_type``,
      and ``"scitype:transform-output"`` has value ``output_type``,
    * then, if I pass input data of scitype ``input_type`` to ``transform``
      of the transformer, I will get output data of scitype ``output_type``.
    * further input types are handled by broadcasting over instances or indices,
      where possible.

    For instance, if a transformer has ``"scitype:transform-input"`` being ``"Series"``,
    and ``"scitype:transform-output"`` being ``"Series"``, then ``transform`` will
    produce a single time series as output, given a single time series as input.

    Other input types are handled by broadcasting over instances or indices.
    For instance, in the same case, if the input a panel of time series
    (of scitype ``"Panel"``), then the transformer will transform each time series
    and produce an output panel of time series (of scipy ``"Panel"``).

    It should be noted that this is in the case where both tags have value
    ``"Series"``, the behaviour for ``"Panel"`` is implied by broadcasting.

    The value ``"Panel"`` is used only if the transformation adds index levels,
    or removes index levels, or changes the number or indices of series in the panel.

    Writing shorthand "Series-to-Series" for the type pair ``"Series"`` to ``"Series"``,
    and similarly for other types, the possible type pairs are listed below.

    For illustration, it is recommended to try out the transformations mentioned,
    on the respective input types, to understand the behaviour.

    * Series-to-Series, this transforms individual series to individual series.
      Panels are transformed to Panel, and Hierarchical series to Hierarchical series.
      Examples are lagging, ``Lag``, or differencing, ``Differencer``.
    * Series-to-Primitives, this transforms individual series to a collection of
      primitives, a single time series is transformed to a single row of a
      ``pd.DataFrame``. A panel is transformed to a ``pd.DataFrame``, with
      as many rows as time series in the panel.
      A hierarchical series is transformed to a ``pd.DataFrame`` with the hierarchy
      indices retained, one row corresponding to a non-temporal leaf node.
      Examples are feature extraction or summarization (mean, quantiles, etc), see
      ``SummaryTransformer``.
    * Series-to-Panel, this transforms individual series to a panel of time series.
      Panels are transformed to hierarchical series with added index levels.
      Examples are time series bootstrapping, where multiple bootstrap samples are
      produced per input series, see ``STLBootstrapTransformer``,
      or ``TSBootstrapAdapter``.
    * Panel-to-Series, this transforms a panel of time series to a single time series.
      Examples are aggregation with time index retained, e.g., mean per index or bin,
      see ``Merger``.

    The relationship between input and output types of ``transform`` is
    summarized in the following table,
    for the case where ``"scitype:transform-input"`` is ``"Series"``.

    The first column is the type of ``X``, which need not be ``"Series"``,
    the second column is the value of the ``"scitype:transform-output"`` tag,
    the third column is the type of the output of ``transform``.

    The output type is obtained from the input type of ``transform``, from
    broadcasting of the types defined by the tag values.

    .. list-table::
        :widths: 35 35 40
        :header-rows: 2

        * -
            - `transform`
            -
        * - `X`
            - `-output`
            - type of return
        * - `Series`
            - `Primitives`
            - `pd.DataFrame` (1-row)
        * - `Panel`
            - `Primitives`
            - `pd.DataFrame`
        * - `Series`
            - `Series`
            - `Series`
        * - `Panel`
            - `Series`
            - `Panel`
        * - `Series`
            - `Panel`
            - `Panel`

    The instance indices in the in return correspond to instances in the input ``X``.
    """

    _tags = {
        "tag_name": "scitype:transform-output",
        "parent_type": "transformer",
        "tag_type": ("str", ["Series", "Panel", "Primitives"]),
        "short_descr": "what is the scitype of the transformer output, the transformed X",  # noqa: E501
        "user_facing": True,
    }


class scitype__instancewise(_BaseTag):
    """Whether the transformer transforms instances independently.

    - String name: ``"scitype:instancewise"``
    - Public scitype tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    This tag applies to transformations.

    If the tag is ``True``, ``fit`` and ``transform`` of the transformer are
    statistically independent by time series instance, i.e., the transform of one
    time series instance does not depend on any other instance.

    If the tag is ``False``, ``fit`` and/or ``transform`` of the transformer
    are not independent by time series instance.
    """

    _tags = {
        "tag_name": "scitype:instancewise",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does the transformer transform instances independently?",
        "user_facing": True,
    }


class requires_x(_BaseTag):
    """Behaviour flag: transformer requires X in fit and transform.

    - String name: ``"requires_X"``
    - Public behaviour flag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    This tag applies to transformations.

    If the tag is ``True``, the transformer requires the input data argument ``X``
    to be passed in both the ``fit`` and ``transform`` methods, as well as in
    other methods that require input data, if available.

    If the tag is ``False``, the transformer does not require the
    input data argument ``X`` to be passed in any method.
    """

    _tags = {
        "tag_name": "requires_X",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does the transformer require X to be passed in fit and transform?",  # noqa: E501
        "user_facing": True,
    }


class requires_y(_BaseTag):
    """Behaviour flag: transformer requires y in fit.

    - String name: ``"requires_y"``
    - Public behaviour flag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to transformations.

    If the tag is ``True``, the transformer requires the target data argument ``y``
    to be passed in the ``fit`` method, as well as in the ``update`` method.
    The type of ``y`` required is specified by the tag ``scitype:transform-labels``.
    The requirement to pass ``y`` is usually in addition to passing ``X``.

    If the tag is ``True``, it does not necessarily imply that ``y`` is also
    required in the ``transform`` or ``inverse_transform`` methods. This may
    be the case, but is not implied by this tag.
    Usually, ``y`` is not required in ``transform`` or ``inverse_transform``.
    There is currently no tag to specify this requirement, users should
    consult the documentation of the transformer.

    If the tag is ``False``, the transformer does not require the
    target data argument ``y`` to be passed in any method.
    """

    _tags = {
        "tag_name": "requires_y",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does the transformer require y to be passed in fit and transform?",  # noqa: E501
        "user_facing": True,
    }


class scitype__transform_labels(_BaseTag):
    """The scitype of the target data for the transformer, if required.

    - String name: ``"scitype:transform-labels"``
    - Public scitype tag
    - Values: string, one of ``"None"``, ``"Series"``, ``"Primitives"``, ``"Panel"``
    - Example: ``"Series"``
    - Default: ``"None"``
    - Alias: ``"scitype:y"``

    This tag applies to transformations.

    The tag specifies the scitype of the target data ``y`` that is required,
    in a case where the transformer requires target data, i.e., the
    tag ``requires_y`` is ``True``.

    The possible values are:

    * ``"None"``: no target data is required. This value is used if and only if
      the transformer does not require target data, i.e., the tag ``requires_y``
      is ``False``.
    * ``"Series"``: a single time series, in ``Series`` :term:`scitype`.
      If the tag ``X-y-must-have-same-index`` is ``True``, then the index, or implied
      index, of the target series must be the same as the index of the
      input series ``X``.
    * ``"Primitives"``: a collection of primitive types, e.g., a collection of scalars,
      in ``Table`` :term:`scitype`. In this case, the number of rows (=instances)
      in ``y`` must always equal the number of instances in ``X``, which typically
      will be of :term:`scitype` ``Panel`` in this case.
    * ``"Panel"``: a panel of time series, in ``Panel`` :term:`scitype`.

    The tag ``scitype:transform-labels`` is used in conjunction with the tag
    ``requires_y``, which specifies whether target data is required by the transformer.

    If the tag ``requires_y`` is ``False``, then the tag ``scitype:transform-labels``
    will be ``"None"``.
    """

    _tags = {
        "tag_name": "scitype:transform-labels",
        "parent_type": "transformer",
        "tag_type": ("str", ["None", "Series", "Primitives", "Panel"]),
        "short_descr": "what is the scitype of the target labels y, if required?",
        "user_facing": True,
    }


class capability__inverse_transform(_BaseTag):
    """Capability: the transformer can carry out an inverse transform.

    - String name: ``"capability:inverse_transform"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``
    - Alias: ``"inverse-transform"``

    This tag applies to transformations.

    If the tag is ``True``, the transformer can carry out an inverse transform,
    i.e., the transformer can carry out the operation that is an inverse,
    pseudo-inverse, or approximate inverse (such as denoising inverse) of
    the operation carried out by the ``transform`` method.

    The inverse transform is available via the method ``inverse_transform``.

    If ``inverse_transform`` is available, the
    following tags specify additional properties and behaviour of the inverse transform:

    * ``"capability:inverse_transform:range"``: the domain of invertibility of
      the transform.
    * ``"capability:inverse_transform:exact"``: whether the inverse transform is
      expected to be an exact inverse to the transform.
    * ``"skip-inverse-transform"``: if used in a pipeline, the transformer will
      skip the inverse transform, if the tag is ``True``.

    If the ``capability:inverse_transform`` tag is ``False``,
    the transformer cannot carry out an inverse transform,
    and will raise an error if an inverse transform is attempted.
    """

    _tags = {
        "tag_name": "capability:inverse_transform",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "is the transformer capable of carrying out an inverse transform?",  # noqa: E501
        "user_facing": True,
    }


class capability__inverse_transform__range(_BaseTag):
    """Capability: the domain of invertibility of the transform.

    - String name: ``"capability:inverse_transform:range"``
    - Public capability tag
    - Values: list, [lower, upper], of float
    - Example: [0.0, 1.0]
    - Default: ``None``

    This tag applies to transformations that possess an ``inverse_transform`` method,
    as specified by the tag ``capability:inverse_transform``.
    It is one of the tags that specify the properties of the inverse transform.

    The tag specifies the domain of invertibility of the transform, i.e.,
    the range of values for which the inverse transform is mathematically defined.

    This is the same as the subset of the domain of the transform for which
    the transform is invertible. In general, the domain of invertibility
    will be smaller than the domain of the transform, but may be equal.

    The tag value is a list of two floats, [lower, upper], where:

    * ``lower``: the lower bound of the domain of invertibility.
    * ``upper``: the upper bound of the domain of invertibility.

    These two values may depend on hyper-parameters of the transformer,
    as well as the data seen in the ``fit`` method.

    If the tag value is ``None``, the domain of invertibility is assumed to be
    the entire domain of the transform.

    If ``"capability:inverse_transform"`` is ``False``, this tag is irrelevant
    and will also have value ``None``.
    """

    _tags = {
        "tag_name": "capability:inverse_transform:range",
        "parent_type": "transformer",
        "tag_type": "list",
        "short_descr": "domain of invertibility of transform, must be list [lower, upper] of float",  # noqa: E501
        "user_facing": True,
    }


class capability__inverse_transform__exact(_BaseTag):
    """Capability: whether the inverse transform is an exact inverse to the transform.

    - String name: ``"capability:inverse_transform:exact"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    This tag applies to transformations that possess an ``inverse_transform`` method,
    as specified by the tag ``capability:inverse_transform``.
    It is one of the tags that specify the properties of the inverse transform.

    The tag specifies whether the inverse transform is expected to be an exact inverse
    to the transform, i.e., whether the inverse transform is mathematically defined
    as the exact inverse of the transform.

    If the tag is ``True``, applying ``inverse_transform`` to the
    output of ``transform`` should yield the original input data,
    up to numerical precision.

    If the tag is ``False``, the inverse transform is not expected to be an exact
    inverse of the transform, and may be an approximate inverse, pseudo-inverse,
    or denoising inverse.
    While there is a general expectation that the inverse transform should be
    close to a reasonable inverse, if it is well-defined,
    this is not a strict requirement of the interface.
    """

    _tags = {
        "tag_name": "capability:inverse_transform:exact",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "whether inverse_transform is expected to be an exact inverse to transform",  # noqa: E501
        "user_facing": True,
    }


class skip_inverse_transform(_BaseTag):
    """Behaviour flag: skips inverse transform when called.

    - String name: ``"skip-inverse-transform"``
    - Public behaviour flag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to transformations.

    If the tag is ``True``, the transformer skips the inverse transform
    when used in a pipeline.

    This tag specifies whether the inverse transform should be skipped
    when the transformer is used in a pipeline.

    If the tag is ``False``, the inverse transform is carried out normally,
    provided that the transformer supports inverse transformation.
    """

    _tags = {
        "tag_name": "skip-inverse-transform",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "behaviour flag: skips inverse_transform when called yes/no",
        "user_facing": True,
    }


class transform_returns_same_time_index(_BaseTag):
    """Property: transformer returns same time index as input.

    - String name: ``"transform-returns-same-time-index"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to transformations.

    If the tag is ``True``, the transformer returns a transformed series
    with the same time index as the input series ``X``.

    This tag applies only to transformers that return time series as output, i.e.,
    the tag ``scitype:transform-output`` is ``"Series"`` or ``"Panel"``.

    In cases where input and output :term:`mtype` do not have explicit time index,
    the tag applies to the implicit time index, i.e., the index of the abstract series
    representation, for instance, integer index in case of ``numpy`` arrays,
    in which case the implication is that an an array is returned with
    equal length in the dimension corresponding to the time index.

    If the tag is ``False``, the returned series will in general have a different
    time index than the input series.

    If ``scitype:transform-output`` is ``"Primitives"``, this tag is irrelevant
    and will have value ``False``.

    Besides being informative to the user, this tag is also used internally
    by the framework to track guarantees on the data index.
    """

    _tags = {
        "tag_name": "transform-returns-same-time-index",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does transform return same time index as input?",
        "user_facing": True,
    }


class capability__hierarchical_reconciliation(_BaseTag):
    """Property: transformer reconciles hierarchical series.

    - String name: ``"capability:hierarchical_reconciliation"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to transformations that reconcile hierarchical series.
    """

    _tags = {
        "tag_name": "capability:hierarchical_reconciliation",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does the transformer reconcile hierarchical series?",
        "user_facing": True,
    }


class capability__bootstrap_index(_BaseTag):
    """Capability: the transformer is a bootstrap that can return bootstrap idx.

    - String name: ``"capability:bootstrap_index"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    The tag specifies whether the transformer is a bootstrap transformer.
    In this case, it should have the parameter ``return_indices``,
    and ``return_indices=True`` will ensure that ``transform`` returns
     ``iloc`` indices
    of the bootstrapped time series, in reference to the input data ``X``,
    as an additional column.

    If the tag is ``False``, the transformer is not a bootstrap transformer,
    and a parameter ``return_indices``, as described above,
    is not available.
    """

    _tags = {
        "tag_name": "capability:bootstrap_index",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "can the bootstrap return the index of bootstraped time series?",
        "user_facing": True,
    }


class capability__missing_values__removes(_BaseTag):
    """Capability: transformer output is guaranteed to have no missing values.

    - String name: ``"capability:missing_values:removes"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag specifies whether the transformer result is guaranteed to have
    no missing values.
    """

    _tags = {
        "tag_name": "capability:missing_values:removes",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": (
            "is the transformer result guaranteed to have no missing values?"
        ),
        "user_facing": True,
    }


class capability__unequal_length__removes(_BaseTag):
    """Capability: the transformer produces equal length series on unequal length input.

    - String name: ``"capability:unequal_length:removes"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag is only meaningful for transformers that return time series as output,
    i.e., the tag ``scitype:transform-output`` is ``"Series"`` or ``"Panel"``.

    The tag specifies whether the transformer returns equal length time series,
    when given unequal length time series as input.
    This is the case for example for truncation or padding transformers,
    that is, transformations that are specifically designed to remove
    unequal length.
    However, the tag may also be ``True`` for other transformers,
    that are not specifically designed for this purpose.

    If the tag is ``True``, the transformer will return equal length time series,
    when given unequal length time series as input.

    If the tag is ``False``, the transformer may return unequal length time series,
    when given unequal length time series as input.

    Also see the tag ``capability:unequal_length:adds``.
    The typical transformer with series output will have both tags being ``False``.
    """

    _tags = {
        "tag_name": "capability:unequal_length:removes",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "does the transformer output have equal length time series?",
        "user_facing": True,
    }


class capability__unequal_length__adds(_BaseTag):
    """Capability: transformer may produce unequal length series on equal length input.

    - String name: ``"capability:unequal_length:adds"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag is only meaningful for transformers that return time series as output,
    i.e., the tag ``scitype:transform-output`` is ``"Series"`` or ``"Panel"``.

    The tag specifies whether the transformer can return unequal length time series
    on equal length time series as input.

    If the tag is ``True``, the transformer may return unequal length time series,
    when given equal length time series as input.

    If the tag is ``False``, the transformer will
    always return equal length time series,
    when given equal length time series as input.

    Note that even if the tag is ``False``, the transformer may still return
    unequal length time series, when given unequal length time series as input.

    Also see the tag ``capability:unequal_length:removes``.
    The typical transformer with series output will have both tags being ``False``.
    """

    _tags = {
        "tag_name": "capability:unequal_length:adds",
        "parent_type": "transformer",
        "tag_type": "bool",
        "short_descr": "can outputs be unequal length even if inputs are equal length?",
        "user_facing": True,
    }


class symmetric(_BaseTag):
    """Property: pairwise transformer is symmetric.

    - String name: ``"symmetric"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to pairwise transformers.

    The tag specifies whether the pairwise transformer is symmetric,
    i.e., whether the transformation is the same when the two input series
    are swapped: ``t(x, y) = t(y, x)`` for all pairs ``(x, y)``.
    """

    _tags = {
        "tag_name": "symmetric",
        "parent_type": ["transformer-pairwise", "transformer-pairwise-panel"],
        "tag_type": "bool",
        "short_descr": "is the transformer symmetric, i.e., t(x,y)=t(y,x) always?",
        "user_facing": True,
    }


# Detector tags
# --------------


class capability__update(_BaseTag):
    """Capability: whether the estimator can be run in stream or on-line mode.

    - String name: ``"capability:update"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    The tag specifies whether the estimator can be run in stream or on-line mode,
    with an ``update`` method. Depending on the estimator type, literature
    may refer to this as on-line learning, incremental learning, or stream learning.

    If the tag is ``True``, the ``update`` method is implemented and can be used
    to update the estimator with new data, without re-fitting the entire model.

    If the tag is ``False``, behaviour depends on the estimator type,
    two common cases are:

    * ``update`` will raise an exception. Compositors may be available
      to add on-line learning capabilities, these are typically listed in the
      exception message.
    * ``update`` will not raise an exception but carry out a reasonable default,
      such as a full re-fit, or discard the new data.

    For the exact behaviour, users should consult the documentation of the
    respective ``update`` method.
    """

    _tags = {
        "tag_name": "capability:update",
        "parent_type": ["transformer", "detector", "forecaster"],
        "tag_type": "bool",
        "short_descr": "does the estimator provided stream/on-line capabilities via the update method?",  # noqa: E501
        "user_facing": True,
    }


class task(_BaseTag):
    """Subtype tag for detectors: type of detection task.

    - String name: ``"task"``
    - Public property tag
    - Values: string, one of ``"change_point_detection"``,
      ``"anomaly_detection"``, ``"segmentation"``
    - Example: ``"anomaly_detection"``
    - Default: ``"None"``

    The ``task`` tag of an object indicates the category of the detection task.
    This ensures compatibility with task-specific operations and return types.

    The possible values are:

    * ``"segmentation"``: Divides the time series into discrete chunks based on
      certain criteria. The same label can be applied to multiple disconnected regions
      of the time series.
    * ``"change_point_detection"``: Identifies points where the statistical
      properties of the time series change significantly.
    * ``"anomaly_detection"``: Detects points that deviate significantly from
      the normal statistical properties of the time series.
    """

    _tags = {
        "tag_name": "task",
        "parent_type": "detector",
        "tag_type": (
            "str",
            ["change_point_detection", "anomaly_detection", "segmentation"],
        ),
        "short_descr": "what is the category of the detection task?",
        "user_facing": True,
    }


class learning_type(_BaseTag):
    """Learning type of the detection task.

    - String name: ``"learning_type"``
    - Public property tag
    - Values: string, one of ``"supervised"``, ``"unsupervised"``, ``"semi_supervised"``
    - Example: ``"unsupervised"``
    - Default: ``"None"`` (placeholder, concrete detectors must set the tag)

    The tag specifies the type of learning the estimator employs for the detection task.

    The possible values are:

    * ``"supervised"``: The detector learns from labelled data.
    * ``"unsupervised"``: The detector learns from unlabelled data.
    * If ``semi_supervised``, the detector learns from a combination of labelled and
      unlabelled data.
    """

    _tags = {
        "tag_name": "learning_type",
        "parent_type": "detector",
        "tag_type": ("str", ["supervised", "unsupervised"]),
        "short_descr": "What is the learning type used by the detector?",
        "user_facing": True,
    }


class distribution_type(_BaseTag):
    """Distribution of the data.

    - String name: ``"distribution_type"``
    - Public property tag
    - Values: string, specifying the type of distribution
    - Example: ``"Poisson"``
    - Default: ``"None"``

    This tag specifies the type of observation probability distribution that the
    estimator operates on.

    Possible values include, but are not limited to:

    * ``"Poisson"``: Assumes the data follows a Poisson distribution
    * ``"Gaussian"``: Assumes the data follows a Gaussian (normal) distribution
    * Other distributions may be specified depending on the algorithm's design.
    """

    _tags = {
        "tag_name": "distribution_type",
        "parent_type": "detector",
        "tag_type": "str",
        "short_descr": "what data distribution type is assumed by the detector",
        "user_facing": True,
    }


class capability__variable_identification(_BaseTag):
    """Capability: can the detector identify the variables causing each detection.

    - String name: ``"capability:variable_identification"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag specifies whether the detector can identify the variables responsible for
    a detected event, like a change point or anomaly.

    If the tag is ``True``, the output of the detector will include information
    about the variables that are responsible for the detected event.

    The `predict` method will contain an additional column named `"icolumns"`, where
    each cell contains a list of integers representing the indices of the
    variables/columns responsible for the detected event.

    The `transform` method will contain the same number of columns as the input data
    with the column naming format `"labels_<input_column_name>"`.
    """

    _tags = {
        "tag_name": "capability:variable_identification",
        "parent_type": "detector",
        "tag_type": "bool",
        "short_descr": "Can the detector identify the variables causing each detection?",  # noqa: E501
        "user_facing": True,
    }


# Time series aligner tags
# ------------------------


class capability__multiple_alignment(_BaseTag):
    """Capability: aligner can align multiple series.

    - String name: ``"capability:multiple-alignment"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to time series aligners.

    If the tag is ``True``, the aligner can align multiple time series
    in a single alignment operation.
    If the tag is ``False``, the aligner can only align two time series
    in a single alignment operation.

    If the tag is ``True``, the aligner's ``fit`` method can take as input
    a collection of more than two time series.

    Otherwise, the aligner's ``fit`` method can only take as input two time series.
    """

    _tags = {
        "tag_name": "capability:multiple-alignment",
        "parent_type": "aligner",
        "tag_type": "bool",
        "short_descr": "is aligner capable of aligning multiple series (True) or only two (False)?",  # noqa: E501
        "user_facing": True,
    }


class capability__distance(_BaseTag):
    """Capability: aligner can return overall distance between aligned series.

    - String name: ``"capability:distance"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to time series aligners.

    If the tag is ``True``, the aligner is capable of returning an overall distance
    between the aligned time series via the ``get_distance`` method.

    If the tag is ``False``, the aligner cannot return an overall distance
    between the aligned time series, and calling ``get_distance`` will raise an error.
    """

    _tags = {
        "tag_name": "capability:distance",
        "parent_type": "aligner",
        "tag_type": "bool",
        "short_descr": "can aligner return overall distance between aligned series?",
        "user_facing": True,
    }


class capability__distance_matrix(_BaseTag):
    """Capability: aligner can return a distance matrix between aligned series.

    - String name: ``"capability:distance-matrix"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to time series aligners.

    If the tag is ``True``, the aligner is capable of returning a pairwise
    distance matrix
    between the aligned time series via the ``get_distance_matrix`` method.

    If the tag is ``False``, the aligner cannot return a pairwise distance matrix
    between the aligned time series,
    and calling ``get_distance_matrix`` will raise an error.
    """

    _tags = {
        "tag_name": "capability:distance-matrix",
        "parent_type": "aligner",
        "tag_type": "bool",
        "short_descr": "can aligner return pairwise distance matrix between aligned series?",  # noqa: E501
        "user_facing": True,
    }


class property__alignment_type(_BaseTag):
    """Property: type of alignment produced by the aligner.

    - String name: ``"alignment_type"``
    - Public property tag
    - Values: string, one of ``"full"``, ``"partial"``
    - Example: ``"full"``
    - Default: ``"full"``

    This tag applies to time series aligners.

    The tag specifies whether the aligner produces a full alignment,
    where the entire time series are aligned,
    or a partial alignment, where only subsequences of the time series are aligned.

    The possible values are:

    * ``"full"``: the aligner produces a full alignment of the time series.
      In this case, ``get_alignment`` will return alignments where indices
      cover the entire length of the input time series.
    * ``"partial"``: the aligner produces a partial alignment of the time series.
      In this case, ``get_alignment`` returned alignments do not necessarily
      cover the entire length of the input time series.
    """

    _tags = {
        "tag_name": "alignment_type",
        "parent_type": "aligner",
        "tag_type": ("str", ["full", "partial"]),
        "short_descr": "does aligner produce a full or partial alignment?",
        "user_facing": True,
    }


# Parameter estimator tags
# ------------------------


class capability__pairwise(_BaseTag):
    """Capability: parameter estimator supports pairwise parameter estimation.

    - String name: ``"capability:pairwise"``
    - Public capability tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    This tag applies to parameter estimators.

    If the tag is ``True``, the estimator supports pairwise parameter estimation,
    i.e., estimating parameters for a pair of time series.

    If the tag is ``False``, the estimator does not support
    pairwise parameter estimation.
    """

    _tags = {
        "tag_name": "capability:pairwise",
        "parent_type": "param_est",
        "tag_type": "bool",
        "short_descr": "does the estimator support pairwise parameter estimation?",
        "user_facing": True,
    }


class scitype__X(_BaseTag):
    """Scitypes internally supported by parameter estimator input X.

    - String name: ``"scitype:X"``
    - Public scitype tag
    - Values: string, name(s) of scitype(s) supported
    - Example: ``"Series"``

    This tag applies to parameter estimators.

    The tag specifies which scitype(s) of ``X`` the parameter estimator
    internally supports, e.g. ``"Series"``, ``"Panel"`` or ``"Hierarchical"``.
    """

    _tags = {
        "tag_name": "scitype:X",
        "parent_type": "param_est",
        "tag_type": "str",
        "short_descr": "which scitypes does X internally support?",
        "user_facing": True,
    }


class scitype__y(_BaseTag):
    """Scitype of the target data ``y`` supported by the object.

    - String name: ``"scitype:y"``
    - Public scitype tag
    - Values: string, name of the supported scitype
    - Example: ``"Series"``
    - Example 2: ``"points"`` (detection metrics)

    This tag applies to parameter estimators and detection metrics
    (not forecasting metrics).

    For parameter estimators, it specifies which scitype of ``y`` is supported
    natively, typically ``"Series"``.

    For metrics, it specifies the scientific type of the labels ``y`` that
    the metric consumes. Detection metrics use values such as ``"points"``
    (event locations) or ``"segments"`` (interval labels). Other metrics
    may use the same tag for the scitype of the target series.
    """

    _tags = {
        "tag_name": "scitype:y",
        "parent_type": ["param_est", "metric"],
        "tag_type": "str",
        "short_descr": "what scitype of y does the object support? must be scitype string",  # noqa: E501
        "user_facing": True,
    }


# Benchmark analyzer tags
# -----------------------


class property__analyzer_type(_BaseTag):
    """Property: type of analysis a benchmark analyzer performs.

    - String name: ``"property:analyzer_type"``
    - Public property tag
    - Values: str, one of ``"omnibus"``, ``"pairwise"``, ``"plot"``, ``"ranking"``
    - Example: ``"pairwise"``
    - Default: ``None``

    This tag applies to benchmark analyzers. It describes what the
    analyzer *is* (its kind of analysis), which also fixes the shape of the output of
    its ``evaluate`` method.

    - ``"omnibus"``: ``evaluate()`` returns a single overall statistic and
      p-value.
    - ``"pairwise"``: ``evaluate()`` returns a comparative table/matrix between
      ``estimator_1`` and ``estimator_2``.
    - ``"plot"``: the primary modality is plotting (e.g. returning a matplotlib
      ``(fig, ax)``).
    - ``"ranking"``: ``evaluate()`` returns a per-model ranking table.
    """

    _tags = {
        "tag_name": "property:analyzer_type",
        "parent_type": "object",
        "tag_type": ("str", ["omnibus", "pairwise", "plot", "ranking"]),
        "short_descr": "type of analysis the benchmark analyzer performs",
        "user_facing": True,
    }


# Metrics tags
# ------------


class requires_y_true(_BaseTag):
    """Behaviour flag: metric requires y_true in evaluate.

    If ``y_true`` is not required, the metric is an unsupervised metric.

    - String name: ``"requires_y_true"``
    - Public behaviour flag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    This tag applies to metrics.

    If the tag is ``True``, the metric requires the true target data argument
    ``y_true`` to be passed in the ``evaluate`` and ``evaluate_by_index`` methods.
    If the tag is ``False``, the metric does not require the true target data argument
    ``y_true`` to be passed in the ``evaluate`` and ``evaluate_by_index`` methods.
    """

    _tags = {
        "tag_name": "requires_y_true",
        "parent_type": "metric",
        "tag_type": "bool",
        "short_descr": "does the metric require y_true to be passed in evaluate?",
        "user_facing": True,
    }


class requires_y_pred_benchmark(_BaseTag):
    """Behaviour flag: metric requires y_pred in evaluate.

    - String name: ``"requires-y-pred-benchmark"``
    - Public behaviour flag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``
    - Alias: ``"requires_y_pred_benchmark"``

    This tag applies to metrics.

    If the tag is ``True``, the metric requires the benchmark prediction argument
    ``y_pred_benchmark`` to be passed in the ``evaluate`` and ``evaluate_by_index``
    methods.
    If the tag is ``False``, the metric does not require the benchmark prediction
    argument ``y_pred_benchmark`` to be passed in the ``evaluate`` and
    ``evaluate_by_index`` methods.
    """

    _tags = {
        "tag_name": "requires-y-pred-benchmark",
        "parent_type": "metric",
        "tag_type": "bool",
        "short_descr": (
            "does the metric require y_pred_benchmark to be passed in evaluate?"
        ),
        "user_facing": True,
    }


class requires_y_train(_BaseTag):
    """Behaviour flag: metric requires y_train in evaluate.

    - String name: ``"requires-y-train"``
    - Public behaviour flag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``
    - Alias: ``"requires_y_train"``

    This tag applies to metrics.

    If the tag is ``True``, the metric requires the training target data argument
    ``y_train`` to be passed in the ``evaluate`` and ``evaluate_by_index`` methods.
    If the tag is ``False``, the metric does not require the training target data
    argument ``y_train`` to be passed in the ``evaluate`` and ``evaluate_by_index``
    methods.
    """

    _tags = {
        "tag_name": "requires-y-train",
        "parent_type": "metric",
        "tag_type": "bool",
        "short_descr": "does the metric require y_train to be passed in evaluate?",
        "user_facing": True,
    }


class lower_is_better(_BaseTag):
    """Property: whether lower metric values are better.

    - String name: ``"lower_is_better"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``True``

    This tag applies to metrics.

    If the tag is ``True``, lower values of the metric are considered better.
    If the tag is ``False``, higher values of the metric are considered better.
    """

    _tags = {
        "tag_name": "lower_is_better",
        "parent_type": "metric",
        "tag_type": "bool",
        "short_descr": "is lower value of the metric better?",
        "user_facing": True,
    }


class scitype__y_pred(_BaseTag):
    """The scitype of the predicted target data, for probabilistic metrics.

    - String name: ``"scitype:y_pred"``
    - Public property tag
    - Values: string, one of ``"pred_quantiles"``, ``pred_interval``, ``pred_proba``
    - Example: ``"pred_quantiles"``
    - Default: ``"None"``

    This tag applies to metrics.

    The tag specifies the scitype of the predicted target data ``y_pred``
    for probabilistic metrics:

    * ``"pred_quantiles"``: predictive quantiles in ``predict_quantiles`` format
    * ``"pred_interval"``: predictive intervals in ``predict_interval`` format
    * ``"pred_proba"``: predictive probabilities in ``predict_proba`` format
    """

    _tags = {
        "tag_name": "scitype:y_pred",
        "parent_type": "metric",
        "tag_type": "str",
        "short_descr": "what is the scitype of the predicted target data y_pred?",
        "user_facing": True,
    }


class inner_implements_multilevel(_BaseTag):
    """Extension tag: whether the metric implements multilevel evaluation.

    - String name: ``"inner_implements_multilevel"``
    - Extension developer tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    Metrics broadcast by default over time series hierarchy indices.
    If the tag is ``False``, the inner ``_evaluate`` and ``_evaluate_by_index``
    methods are written for individual time series only, and the
    boilerplate machinery is expected to handle hierarchy indices.

    By setting this tag to ``False``, developers can force the hierarchical
    time series to be passed to ``_evaluate`` and ``_evaluate_by_index``,
    to treat the hierarchy index in deviation from the default.
    """

    _tags = {
        "tag_name": "inner_implements_multilevel",
        "parent_type": "metric",
        "tag_type": "bool",
        "short_descr": "does the metric implement multilevel evaluation internally?",
        "user_facing": False,
    }


# Splitters
# ---------


class split_series_uses(_BaseTag):
    """Whether split_series dispatches to integer- or label-based location splitting.

    - String name: ``"split_series_uses"``
    - Developer property tag
    - Values: str, subset of ``"iloc"``, ``"loc"``, ``"custom"``
    - Example: ``"iloc"``
    - Default: ``"iloc"``

    This tag applies to time series splitters (``"splitter"`` type) only.

    The tag controls internal dispatch in the high-level ``split_series`` method:

    * ``"iloc"``: ``split_series`` dispatches to positional index
      splitting (``_split``).
    * ``"loc"``: ``split_series`` dispatches to label-based index
      splitting (``_split_loc``).
    * ``"custom"``: ``split_series`` uses a custom internal splitting routine.

    Developer tag, not user-facing, used to control internal dispatch.
    """

    _tags = {
        "tag_name": "split_series_uses",
        "parent_type": "splitter",
        "tag_type": ("str", ["iloc", "loc", "custom"]),
        "short_descr": (
            "whether split_series uses split (iloc) or split_loc (loc) to split series"
        ),
        "user_facing": False,
    }


class split_hierarchical(_BaseTag):
    """Whether the splitter natively implements splitting for hierarchical data.

    - String name: ``"split_hierarchical"``
    - Public capability tag
    - Values: bool (True / False)
    - Example: True
    - Default: False

    This tag applies to time series splitters (``"splitter"`` type) only.

    The tag specifies whether the splitter natively supports and implements
    splitting for hierarchical time series data structures (e.g., pandas MultiIndex
    hierarchies). If False, the base class will use a generic fallback by iterating
    over individual hierarchy levels or instances.

    Developer tag, not user-facing, used to control internal dispatch.
    """

    _tags = {
        "tag_name": "split_hierarchical",
        "parent_type": "splitter",
        "tag_type": "bool",
        "short_descr": (
            "whether _split is natively implemented for hierarchical y types"
        ),
        "user_facing": False,
    }


class split_type(_BaseTag):
    """The splitting axis/strategy used by the time series splitter.

    - String name: ``"split_type"``
    - Public property tag
    - Values: str, subset of ``"temporal"``, ``"instance"``
    - Example: ``"temporal"``
    - Default: ``"temporal"``

    This tag applies to time series splitters (``"splitter"`` type) only.

    The tag describes the fundamental axis along which the splitter operates:

    * ``"temporal"``: the splitter splits observations along the time dimension,
      for instance in expanding window or rolling window time series splits.
    * ``"instance"``: the splitter splits by individual series or instance identity
      in panel and hierarchical time series datasets.
    """

    _tags = {
        "tag_name": "split_type",
        "parent_type": "splitter",
        "tag_type": ("str", ["temporal", "instance"]),
        "short_descr": (
            "whether the splitter splits by time or by instance (panel/hierarchy index)"
        ),
        "user_facing": True,
    }


# Developer tags
# --------------


class x_inner_mtype(_BaseTag):
    """The machine type(s) the estimator can deal with internally for X.

    - String name: ``"X_inner_mtype"``
    - Extension developer tag
    - Values: str or list of string, from the list of :term:`mtype` strings
    - Example: ``"pd.DataFrame"``
    - Default: specific to estimator type, see extension template

    Estimators in ``sktime`` support a variety of input data types, following
    one of many possible machine types, short: :term:`mtype` specifications.

    Internally, the estimator may support only a subset of these types,
    for instance due to the implementation of the estimator, or due to
    interfacing with external libraries that use a specific data format.

    The ``sktime`` extension contracts allow the extender to specify the
    internal :term:`mtype` support, in this case the methods the extender
    needs to implement guarantee that the arguments are of the correct type,
    by carrying out the necessary conversions and coercions.

    For instance, an extender implementing ``_fit`` with an ``X`` argument
    and ``X_inner_mtype`` set to ``"pd.DataFrame"`` can assume that the ``X``
    argument follows the ``pd.DataFrame`` :term:`mtype` specification - while
    users can pass any supported mtype to the public ``fit`` method.

    Tags named ``X_inner_mtype``, ``y_inner_mtype``, etc, apply this
    specification to the respective arguments in the method signature.

    The four main patterns in using the "inner mtype" tag are as follows:

    * specifying a single string. In this case, internal methods will provide
      the extender with inputs in the specified machine type.
    * specifying a list of strings, of the same :term:`scitype`.
      In this case, the boilerplate layer will
      first attempt to find the first :term:`mtype` in the list.
    * specifying a list of strings, all of different :term:`scitype`.
      This will convert the input to the mtype of the same scitype. This is especially
      useful if the implementer wants to deal with scitype broadcasting internally,
      in this case it is recommended to specify similar mtypes, such as
      ``"pd.DataFrame"``, ``"pd-multiindex"``, ``"pd_multiindex_hier``,
      which allow dealing with the different types simultaneously.
    * specifying all possible mtypes, by setting the default to a list such as
      ``ALL_TIME_SERIES_MTYPES`` from the ``datatypes`` module.
      As all mtypes are supported, inputs will be passed through to ``_fit`` etc,
      without any conversion and coercion. This is useful for composites,
      where the extender wants to ensure that components should carry out
      the necessary conversions and coercions.

    More generally, for an arbitrary list of mtypes, the boilerplate logic will:

    * first checks whether the mtype of the input is on the list. If yes,
      the input will be passed through as is.
    * if the mtype of the input is not on the list, the boilerplate will attempt to
      identify the first mtype of the same scitype as the input, and coerce to that.
    * if no mtype of same scitype is found, it will attempt to coerce to the
      "simplest" adjacent scitype, e.g., from ``"pd.DataFrame"`` to ``"pd-multiindex"``.

    In all cases, ordering is important, as the first mtype in the list is the
    one that will be used as target type for conversions.
    """

    _tags = {
        "tag_name": "X_inner_mtype",
        "parent_type": "estimator",
        "tag_type": ("list", "str"),
        "short_descr": "which machine type(s) is the internal _fit/_predict able to deal with?",  # noqa: E501
        "user_facing": False,
    }


class y_inner_mtype(_BaseTag):
    """The machine type(s) the estimator can deal with internally for y.

    - String name: ``"y_inner_mtype"``
    - Extension developer tag
    - Values: str or list of string, from the list of :term:`mtype` strings
    - Example: ``"pd.DataFrame"``
    - Default: specific to estimator type, see extension template

    Estimators in ``sktime`` support a variety of input data types, following
    one of many possible machine types, short: :term:`mtype` specifications.

    Internally, the estimator may support only a subset of these types,
    for instance due to the implementation of the estimator, or due to
    interfacing with external libraries that use a specific data format.

    The ``sktime`` extension contracts allow the extender to specify the
    internal :term:`mtype` support, in this case the methods the extender
    needs to implement guarantee that the arguments are of the correct type,
    by carrying out the necessary conversions and coercions.

    For instance, an extender implementing ``_fit`` with an ``X`` argument
    and ``X_inner_mtype`` set to ``"pd.DataFrame"`` can assume that the ``X``
    argument follows the ``pd.DataFrame`` :term:`mtype` specification - while
    users can pass any supported mtype to the public ``fit`` method.

    Tags named ``X_inner_mtype``, ``y_inner_mtype``, etc, apply this
    specification to the respective arguments in the method signature.

    The four main patterns in using the "inner mtype" tag are as follows:

    * specifying a single string. In this case, internal methods will provide
      the extender with inputs in the specified machine type.
    * specifying a list of strings, of the same :term:`scitype`.
      In this case, the boilerplate layer will
      first attempt to find the first :term:`mtype` in the list.
    * specifying a list of strings, all of different :term:`scitype`.
      This will convert the input to the mtype of the same scitype. This is especially
      useful if the implementer wants to deal with scitype broadcasting internally,
      in this case it is recommended to specify similar mtypes, such as
      ``"pd.DataFrame"``, ``"pd-multiindex"``, ``"pd_multiindex_hier``,
      which allow dealing with the different types simultaneously.
    * specifying all possible mtypes, by setting the default to a list such as
      ``ALL_TIME_SERIES_MTYPES`` from the ``datatypes`` module.
      As all mtypes are supported, inputs will be passed through to ``_fit`` etc,
      without any conversion and coercion. This is useful for composites,
      where the extender wants to ensure that components should carry out
      the necessary conversions and coercions.

    More generally, for an arbitrary list of mtypes, the boilerplate logic will:

    * first checks whether the mtype of the input is on the list. If yes,
      the input will be passed through as is.
    * if the mtype of the input is not on the list, the boilerplate will attempt to
      identify the first mtype of the same scitype as the input, and coerce to that.
    * if no mtype of same scitype is found, it will attempt to coerce to the
      "simplest" adjacent scitype, e.g., from ``"pd.DataFrame"`` to ``"pd-multiindex"``.

    In all cases, ordering is important, as the first mtype in the list is the
    one that will be used as target type for conversions.
    """

    _tags = {
        "tag_name": "y_inner_mtype",
        "parent_type": "estimator",
        "tag_type": ("list", "str"),
        "short_descr": "which machine type(s) is the internal _fit/_predict able to deal with?",  # noqa: E501
        "user_facing": False,
    }


class is_univariate(_BaseTag):
    """Property: Whether the dataset is univariate.

    - String name: ``"is_univariate"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the dataset consists of univariate time series,
    i.e., each time series has only one variable.

    If the tag is ``False``, the dataset consists of multivariate time series,
    i.e., each time series has more than one variable.
    """

    _tags = {
        "tag_name": "is_univariate",
        "parent_type": "dataset",
        "tag_type": "bool",
        "short_descr": "is the dataset univariate?",
        "user_facing": True,
    }


class is_one_series(_BaseTag):
    """Property: Whether the data consists of a single series.

    - String name: ``"is_one_series"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the data consists of a single time series.

    If the tag is ``False``, the data consists of multiple time series.
    """

    _tags = {
        "tag_name": "is_one_series",
        "parent_type": "dataset",
        "tag_type": "bool",
        "short_descr": "does the data consist of a single series?",
        "user_facing": True,
    }


class n_panels(_BaseTag):
    """Property: Number of panels in the dataset.

    - String name: ``"n_panels"``
    - Public property tag
    - Values: integer
    - Example: ``5``
    - Default: ``1``

    If the tag is set, it specifies the number of panels in the dataset.
    """

    _tags = {
        "tag_name": "n_panels",
        "parent_type": "dataset",
        "tag_type": "int",
        "short_descr": "number of panels in the dataset",
        "user_facing": True,
    }


class is_one_panel(_BaseTag):
    """Property: Whether the dataset consists of a single panel.

    - String name: ``"is_one_panel"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the dataset consists of a single panel.

    If the tag is ``False``, the dataset consists of multiple panels.
    """

    _tags = {
        "tag_name": "is_one_panel",
        "parent_type": "dataset",
        "tag_type": "bool",
        "short_descr": "does the dataset consist of a single panel?",
        "user_facing": True,
    }


class is_equally_spaced(_BaseTag):
    """Property: Whether the series in the dataset are equally spaced.

    - String name: ``"is_equally_spaced"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the series in the dataset are equally spaced.

    If the tag is ``False``, the series in the dataset are not equally spaced.
    """

    _tags = {
        "tag_name": "is_equally_spaced",
        "parent_type": "dataset",
        "tag_type": "bool",
        "short_descr": "are the series in the dataset equally spaced?",
        "user_facing": True,
    }


class is_equal_length(_BaseTag):
    """Property: Whether the series in the dataset are of equal length.

    - String name: ``"is_equal_length"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the series in the dataset are of equal length.

    If the tag is ``False``, the series in the dataset are of unequal length.
    """

    _tags = {
        "tag_name": "is_equal_length",
        "parent_type": "dataset",
        "tag_type": "bool",
        "short_descr": "are the series in the dataset of equal length?",
        "user_facing": True,
    }


class is_equal_index(_BaseTag):
    """Property: Whether the series in the dataset have equal index set.

    - String name: ``"is_equal_index"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the series in the dataset have equal index set.

    If the tag is ``False``, the series in the dataset have unequal index set.
    """

    _tags = {
        "tag_name": "is_equal_index",
        "parent_type": "dataset",
        "tag_type": "bool",
        "short_descr": "do the series in the dataset have equal index set?",
        "user_facing": True,
    }


class is_empty(_BaseTag):
    """Property: Whether the dataset is empty.

    - String name: ``"is_empty"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the dataset is empty.

    If the tag is ``False``, the dataset is not empty.
    """

    _tags = {
        "tag_name": "is_empty",
        "parent_type": "dataset",
        "tag_type": "bool",
        "short_descr": "is the dataset empty?",
        "user_facing": True,
    }


class has_nans(_BaseTag):
    """Property: Whether the dataset contains NaNs.

    - String name: ``"has_nans"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the dataset contains NaNs.

    If the tag is ``False``, the dataset does not contain NaNs.
    """

    _tags = {
        "tag_name": "has_nans",
        "parent_type": "dataset",
        "tag_type": "bool",
        "short_descr": "does the dataset contain nans?",
        "user_facing": True,
    }


class n_instances(_BaseTag):
    """Property: Number of instances in the dataset.

    - String name: ``"n_instances"``
    - Public property tag
    - Values: integer
    - Example: ``100``
    - Default: ``0``

    If the tag is set, it specifies the number of instances in the dataset.
    """

    _tags = {
        "tag_name": "n_instances",
        "parent_type": "dataset",
        "tag_type": "int",
        "short_descr": "number of instances in the dataset",
        "user_facing": True,
    }


class n_instances_train(_BaseTag):
    """Property: Number of training instances in the dataset.

    - String name: ``"n_instances_train"``
    - Public property tag
    - Values: integer
    - Example: ``80``
    - Default: ``0``

    If the tag is set, it specifies the number of training instances in the dataset.
    """

    _tags = {
        "tag_name": "n_instances_train",
        "parent_type": "dataset",
        "tag_type": "int",
        "short_descr": "number of training instances in the dataset",
        "user_facing": True,
    }


class n_instances_test(_BaseTag):
    """Property: Number of test instances in the dataset.

    - String name: ``"n_instances_test"``
    - Public property tag
    - Values: integer
    - Example: ``20``
    - Default: ``0``

    If the tag is set, it specifies the number of test instances in the dataset.
    """

    _tags = {
        "tag_name": "n_instances_test",
        "parent_type": "dataset",
        "tag_type": "int",
        "short_descr": "number of test instances in the dataset",
        "user_facing": True,
    }


class n_classes(_BaseTag):
    """Property: Number of classes in the dataset.

    - String name: ``"n_classes"``
    - Public property tag
    - Values: integer
    - Example: ``3``
    - Default: ``2``

    If the tag is set, it specifies the number of classes in the dataset.
    """

    _tags = {
        "tag_name": "n_classes",
        "parent_type": "dataset_classification",
        "tag_type": "int",
        "short_descr": "number of classes in the dataset",
        "user_facing": True,
    }


class frequency(_BaseTag):
    """Property: Frequency of the time series in the dataset.

    - String name: ``"frequency"``
    - Public property tag
    - Values: string
    - Example: ``"D"``
    - Default: ``"M"``

    The frequency of the timeseries in the dataset. The frequency is a string,
    which can be one of the following values:

    * ``"Y"``: yearly
    * ``"M"``: monthly
    * ``"W"``: weekly
    * ``"D"``: daily
    * ``"H"``: hourly

    Similar to frequencies in `pandas` library.
    """

    _tags = {
        "tag_name": "frequency",
        "parent_type": "dataset",
        "tag_type": "str",
        "short_descr": "frequency of the time series in the dataset",
        "user_facing": True,
    }


class has_exogenous(_BaseTag):
    """Property: Whether the dataset contains exogenous variables.

    - String name: ``"has_exogenous"``
    - Public property tag
    - Values: boolean, ``True`` / ``False``
    - Example: ``True``
    - Default: ``False``

    If the tag is ``True``, the dataset contains exogenous variables.

    If the tag is ``False``, the dataset does not contain exogenous variables.
    """

    _tags = {
        "tag_name": "has_exogenous",
        "parent_type": "dataset_forecasting",
        "tag_type": "bool",
        "short_descr": "does the dataset contain exogenous variables?",
        "user_facing": True,
    }


class n_hierarchy_levels(_BaseTag):
    """Property: Number of hierarchy levels in the dataset.

    - String name: ``"n_hierarchy_levels"``
    - Public property tag
    - Values: integer
    - Example: ``3``
    - Default: ``0``

    If the tag is set, it specifies the number of hierarchy levels in the dataset.
    This number is equivalent to the number of indexes in timeseries forecasting
    dataframe structure minus 1 (the time index).
    """

    _tags = {
        "tag_name": "n_hierarchy_levels",
        "parent_type": "dataset",
        "tag_type": "int",
        "short_descr": "number of hierarchy levels in the dataset",
        "user_facing": True,
    }


class n_splits(_BaseTag):
    """
    Property: number of CV splits of a dataset.

    - String name: ``"n_splits"``
    - Public property tag
    - Values: positive integers
    - Example: ``1``
    - Default: ``0``
    """

    _tags = {
        "tag_name": "n_splits",
        "parent_type": "dataset",
        "tag_type": "int",
        "short_descr": "number of cross validation splits of the dataset",
        "user_facing": True,
    }


class name(_BaseTag):
    """
    Property: name of the dataset.

    - String name: ``"name"``
    - Public property tag
    - Values: string
    - Example: ``"GunPoint"``
    - Default: ``None``
    """

    _tags = {
        "tag_name": "name",
        "parent_type": "dataset",
        "tag_type": "str",
        "short_descr": "name of the dataset",
        "user_facing": True,
    }


class n_timepoints(_BaseTag):
    """
    Property: number of timepoints in the dataset.

    - String name: ``"n_timepoints"``
    - Public property tag
    - Values: positive integers
    - Example: ``100``
    - Default: ``None``
    """

    _tags = {
        "tag_name": "n_timepoints",
        "parent_type": "dataset_forecasting",
        "tag_type": "int",
        "short_descr": "number of timepoints in the dataset",
        "user_facing": True,
    }


class n_timepoints_train(_BaseTag):
    """
    Property: number of timepoints in the training set of the dataset.

    - String name: ``"n_timepoints_train"``
    - Public property tag
    - Values: positive integers
    - Example: ``80``
    - Default: ``None``
    """

    _tags = {
        "tag_name": "n_timepoints_train",
        "parent_type": "dataset_forecasting",
        "tag_type": "int",
        "short_descr": "number of timepoints in the training set of the dataset",
        "user_facing": True,
    }


class n_timepoints_test(_BaseTag):
    """
    Property: number of timepoints in the test set of the dataset.

    - String name: ``"n_timepoints_test"``
    - Public property tag
    - Values: positive integers
    - Example: ``20``
    - Default: ``None``
    """

    _tags = {
        "tag_name": "n_timepoints_test",
        "parent_type": "dataset_forecasting",
        "tag_type": "int",
        "short_descr": "number of timepoints in the test set of the dataset",
        "user_facing": True,
    }


class n_dimensions(_BaseTag):
    """Property: Number of dimensions in the dataset.

    - String name: ``"n_dimensions"``
    - Public property tag
    - Values: integer
    - Example: ``3``
    - Default: ``1``
    """

    _tags = {
        "tag_name": "n_dimensions",
        "parent_type": "dataset_forecasting",
        "tag_type": "int",
        "short_descr": "Equivalent to number of columns in `y`",
        "user_facing": True,
    }


class task_type(_BaseTag):
    """Dataset property: the task type of the dataset.

    - String name: ``"task_type"``
    - Public property tag
    - Values: string, one of ``"classifier"``, ``"regressor"``, ``"forecaster"``
    - Example: ``"classifier"``
    - Default: ``None``

    This tag specifies the task type of the dataset, that can be used to
    query applicable estimators.
    """

    _tags = {
        "tag_name": "task_type",
        "parent_type": "dataset",
        "tag_type": "str",
        "short_descr": "task type of the dataset",
        "user_facing": True,
    }


class visual_block_kind(_BaseTag):
    """How to display html representation of a meta-estimator in a jupyter notebook.

    - String name: ``"visual_block_kind"``
    - Extension developer tag
    - Values: string, one of ``"single"``, ``"serial"``, ``"parallel"``
    - Example: ``"single"``
    - Default: ``"single"``

    This tag specifies how to display the html representation of a meta-estimator
    in a jupyter notebook.

    Meta-estimators are composites with a variable number of sub-estimators,
    such as ``ForecastingPipeline`` or ``ColumnEnsembleTransformer``,
    inheriting from ``_HeterogenousMetaEstimator``.

    The html display is triggered by calling the ``_repr_html_`` method on any
    ``scikit-base`` estimator, which returns a html representation of the estimator,
    used by default in jupyter notebooks, or also other html display environments.

    Possible values are:

    * ``"single"``: the meta-estimator is displayed as a single block in the notebook.
    * ``"serial"``: the meta-estimator is displayed as a series of blocks, one for
      each sub-estimator, in a serial layout, i.e., as a vertical stack.
    * ``"parallel"``: the meta-estimator is displayed as a series of blocks, one for
      each sub-estimator, in a parallel layout, i.e., as a horizontal stack.
    """

    _tags = {
        "tag_name": "visual_block_kind",
        "parent_type": "estimator",
        "tag_type": ("str", ["single", "serial", "parallel"]),
        "short_descr": "how to display html representation of a meta-estimator in jupyter notebook",  # noqa: E501
        "user_facing": False,
    }


# Catalogue tags
# --------------


class catalogue_type(_BaseTag):
    """Catalogue subtype: what kind of catalogue this is.

    - String name: ``"catalogue_type"``
    - Public tag
    - Values: string (e.g., ``"mixed"``, ``"datasets"``, ``"estimators"``)
    - Example: ``"mixed"``
    - Default: ``None``
    """

    _tags = {
        "tag_name": "catalogue_type",
        "parent_type": "catalogue",
        "tag_type": "str",
        "short_descr": "Subtype of the catalogue (e.g., mixed, datasets, estimators).",
        "user_facing": True,
    }


class n_items(_BaseTag):
    """Number of total items in the catalogue.

    - String name: ``"n_items"``
    - Values: integer
    - Example: ``5``
    - Default: ``None``
    """

    _tags = {
        "tag_name": "n_items",
        "parent_type": "catalogue",
        "tag_type": "int",
        "short_descr": "Total number of items in the catalogue.",
        "user_facing": True,
    }


class n_datasets(_BaseTag):
    """Number of dataset entries in the catalogue.

    - String name: ``"n_datasets"``
    - Values: integer
    - Example: ``2``
    - Default: ``0``
    """

    _tags = {
        "tag_name": "n_datasets",
        "parent_type": "catalogue",
        "tag_type": "int",
        "short_descr": "Total number of datasets in the catalogue.",
        "user_facing": True,
    }


class n_metrics(_BaseTag):
    """Number of metric objects in the catalogue.

    - String name: ``"n_metrics"``
    - Values: integer
    - Example: ``1``
    - Default: ``0``
    """

    _tags = {
        "tag_name": "n_metrics",
        "parent_type": "catalogue",
        "tag_type": "int",
        "short_descr": "Total number of metrics in the catalogue.",
        "user_facing": True,
    }


class n_cv_splitters(_BaseTag):
    """Number of cross-validation splitters in the catalogue.

    - String name: ``"n_cv_splitters"``
    - Values: integer
    - Example: ``1``
    - Default: ``0``
    """

    _tags = {
        "tag_name": "n_cv_splitters",
        "parent_type": "catalogue",
        "tag_type": "int",
        "short_descr": "Total number of CV splitters in the catalogue.",
        "user_facing": True,
    }


class n_classifiers(_BaseTag):
    """Number of classifier estimators in the catalogue.

    - String name: ``"n_classifiers"``
    - Values: integer
    - Example: ``1``
    - Default: ``0``
    """

    _tags = {
        "tag_name": "n_classifiers",
        "parent_type": "catalogue",
        "tag_type": "int",
        "short_descr": "Total number of classifiers in the catalogue.",
        "user_facing": True,
    }


class n_forecasters(_BaseTag):
    """Number of forecaster estimators in the catalogue.

    - String name: ``"n_forecasters"``
    - Values: integer
    - Example: ``1``
    - Default: ``0``
    """

    _tags = {
        "tag_name": "n_forecasters",
        "parent_type": "catalogue",
        "tag_type": "int",
        "short_descr": "Total number of forecasters in the catalogue.",
        "user_facing": True,
    }


class info__name(_BaseTag):
    """Information tag: human-readable name of the catalogue.

    - String name: ``"info:name"``
    - Public information tag
    - Values: string (e.g., ``"TSC Bake Off Catalogue"``)
    - Example: ``"My Catalogue"``
    - Default: empty string

    This tag should contain a short, human-readable name that describes
    the catalogue.
    """

    _tags = {
        "tag_name": "info:name",
        "parent_type": "catalogue",
        "tag_type": "str",
        "short_descr": "Human-readable name for this catalogue.",
        "user_facing": True,
    }


class info__description(_BaseTag):
    """Information tag: short textual description of the catalogue.

    - String name: ``"info:description"``
    - Public information tag
    - Values: string
    - Example: ``"A M4 catalogue containing datasets, metrics, and models."``
    - Default: empty string

    This tag provides a concise description of the catalogue's purpose
    or contents. Suitable for documentation or rendered UI text.
    """

    _tags = {
        "tag_name": "info:description",
        "parent_type": "catalogue",
        "tag_type": "str",
        "short_descr": "Short description of the catalogue.",
        "user_facing": True,
    }


class info__source(_BaseTag):
    """Information tag: source or reference for the catalogue.

    - String name: ``"info:source"``
    - Public information tag
    - Values: string (e.g., a DOI)
    - Example: ``"10.1016/j.ijforecast.2019.04.014"``
    - Default: empty string

    This tag should contain the source or origin of the catalogue,
    typically a DOI, citation string, URL, or dataset repository reference.
    """

    _tags = {
        "tag_name": "info:source",
        "parent_type": "catalogue",
        "tag_type": "str",
        "short_descr": "Source reference for this catalogue (e.g., DOI).",
        "user_facing": True,
    }


class X_y_must_have_same_index(_BaseTag):
    """Do X/y in fit/update and X/fh in predict have to be same indices.

    - String name: ``"X-y-must-have-same-index"``
    - Values: bool
    - Example: ``True``
    """

    _tags = {
        "tag_name": "X-y-must-have-same-index",
        "parent_type": ["forecaster", "regressor", "transformer"],
        "tag_type": "bool",
        "short_descr": """do X/y in fit/update and X/fh in predict
                        have to be same indices?""",
        "user_facing": True,
    }


ESTIMATOR_TAG_REGISTER = [
    (
        "enforce_index_type",
        ["forecaster", "regressor"],
        "type",
        "passed to input checks, input conversion index type to enforce",
    ),
    (
        "pwtrafo_type",
        ["transformer-pairwise", "transformer-pairwise-panel"],
        ("str", ["distance", "kernel", "other"]),
        "mathematical type of pairwise transformer - distance, kernel, or other",
    ),
    (
        "classifier_type",
        "classifier",
        (
            "list",
            [
                "dictionary",
                "distance",
                "feature",
                "hybrid",
                "interval",
                "kernel",
                "shapelet",
            ],
        ),
        "which type the classifier falls under in the taxonomy of time series "
        "classification algorithms.",
    ),
    (
        "reserved_params",
        "estimator",
        ("list", "str"),
        "parameters reserved by the base class and present in all child estimators",
    ),
    # -------------------------
    # tags to be moved to skpro
    # -------------------------
    # these tags will be moved to skpro
    # some to be converted to configs, see skpro issue #269
    (
        "capabilities:exact",
        "distribution",
        ("list", "str"),
        "methods provided by the distribution that return numerically exact results",
    ),
    (
        "capabilities:approx",
        "distribution",
        ("list", "str"),
        "methods provided by the distribution that return approximate results",
    ),
    (
        "distr:measuretype",
        "distribution",
        ("str", ["continuous", "discrete", "mixed"]),
        "class the distribution measure belongs to - abs.continuous, discrete, mixed",
    ),
    (
        "approx_mean_spl",
        "distribution",
        "int",
        "sample size used in approximating generative mean if not available",
    ),
    (
        "approx_var_spl",
        "distribution",
        "int",
        "sample size used in approximating generative variance if not available",
    ),
    (
        "approx_energy_spl",
        "distribution",
        "int",
        "sample size used in approximating generative energy if not available",
    ),
    (
        "approx_spl",
        "distribution",
        "int",
        "sample size used in approximating other statistics if not available",
    ),
    (
        "bisect_iter",
        "distribution",
        "int",
        "max iters for bisection method in ppf",
    ),
]

# construct the tag register from all classes in this module
tag_clses = inspect.getmembers(sys.modules[__name__], inspect.isclass)
for _, cl in tag_clses:
    # skip the base class
    if cl.__name__ == "_BaseTag" or not issubclass(cl, _BaseTag):
        continue

    cl_tags = cl.get_class_tags()

    tag_name = cl_tags["tag_name"]
    parent_type = cl_tags["parent_type"]
    tag_type = cl_tags["tag_type"]
    short_descr = cl_tags["short_descr"]

    ESTIMATOR_TAG_REGISTER.append((tag_name, parent_type, tag_type, short_descr))

ESTIMATOR_TAG_TABLE = pd.DataFrame(ESTIMATOR_TAG_REGISTER)
ESTIMATOR_TAG_LIST = ESTIMATOR_TAG_TABLE[0].tolist()


def check_tag_is_valid(tag_name, tag_value):
    """Check validity of a tag value.

    Parameters
    ----------
    tag_name : string, name of the tag
    tag_value : object, value of the tag

    Raises
    ------
    KeyError - if tag_name is not a valid tag in ESTIMATOR_TAG_LIST
    ValueError - if the tag_valid is not a valid for the tag with name tag_name
    """
    if tag_name not in ESTIMATOR_TAG_LIST:
        raise KeyError(tag_name + " is not a valid tag")

    tag_type = ESTIMATOR_TAG_TABLE[2][ESTIMATOR_TAG_TABLE[0] == "tag_name"]

    if tag_type == "bool" and not isinstance(tag_value, bool):
        raise ValueError(tag_name + " must be True/False, found " + tag_value)

    if tag_type == "int" and not isinstance(tag_value, int):
        raise ValueError(tag_name + " must be integer, found " + tag_value)

    if tag_type == "str" and not isinstance(tag_value, str):
        raise ValueError(tag_name + " must be string, found " + tag_value)

    if tag_type == "list" and not isinstance(tag_value, list):
        raise ValueError(tag_name + " must be list, found " + tag_value)

    if tag_type[0] == "str" and tag_value not in tag_type[1]:
        raise ValueError(
            tag_name + " must be one of " + tag_type[1] + " found " + tag_value
        )

    if tag_type[0] == "list" and not set(tag_value).issubset(tag_type[1]):
        raise ValueError(
            tag_name + " must be subest of " + tag_type[1] + " found " + tag_value
        )

    if tag_type[0] == "list" and tag_type[1] == "str":
        msg = f"{tag_name} must be str or list of str, found {tag_value}"
        if not isinstance(tag_value, (str, list)):
            raise ValueError(msg)
        if isinstance(tag_value, list):
            if not all(isinstance(x, str) for x in tag_value):
                raise ValueError(msg)
