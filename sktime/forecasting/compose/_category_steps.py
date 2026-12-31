# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Parameter handling for compositors with forecasters keyed by category."""

from sktime.base._meta import _HeterogenousMetaEstimator

__all__ = ["_CategoryForecasterSteps"]

# step names reserved for the fixed components of the compositors
_RESERVED_STEP_NAMES = ("transformer", "fallback_forecaster")


class _CategoryForecasterSteps(_HeterogenousMetaEstimator):
    """Mixin for compositors that store forecasters in a dict keyed by category.

    Categories may be of any hashable type, e.g., ``int`` for cluster labels or
    ``str`` for class labels, as returned by the ``transformer`` of the compositor.

    ``get_params`` and ``set_params`` require ``str`` step names, so categories are
    mapped to unique ``str`` names. The step name of a forecaster is the ``str``
    name of its category, so deep parameters can be read via ``<name>__<parameter>``
    and set via ``<name>__<parameter>`` or ``forecasters__<name>__<parameter>``.
    When a step is replaced, its name is mapped back to the category.

    The names of the constructor parameters, e.g., ``forecasters``, and the names of
    the fixed components, ``transformer`` and ``fallback_forecaster``, are reserved.
    A step name equal to a parameter name would shadow that parameter in
    ``get_params``, and ``set_params`` would replace the single category forecaster
    instead of the parameter, so such a category is disambiguated, e.g., a category
    named ``"forecasters"`` is exposed as ``"forecasters_1"``.

    Names are assigned in a deterministic order, sorted by the string form of the
    category and then by its type name, so the name of a category does not depend
    on the insertion order of the ``forecasters`` dict. If two categories have the
    same string form, e.g., ``1`` and ``"1"``, the first in that order keeps the
    plain name and the later one is suffixed with ``_1``, ``_2``, and so on.

    Classes using this mixin must have a ``forecasters`` parameter, a dict of
    forecasters keyed by category, and may have a ``fallback_forecaster``.
    They should also implement ``steps_``, a list of ``(str, estimator)`` tuples
    of fitted components, which this mixin uses for ``get_fitted_params``.
    """

    # _HeterogenousMetaEstimator reads the steps from this attribute,
    # a property with getter and setter, so steps can also be replaced
    _steps_attr = "_forecasters"
    # fitted components are exposed via the steps_ property of the compositor
    _steps_fitted_attr = "steps_"

    def _reserved_step_names(self):
        """Return the names a category step name must not take.

        These are the names of the fixed components of the compositors and the names
        of their constructor parameters, e.g., ``forecasters``. A step name equal to
        a constructor parameter name would shadow the parameter in ``get_params``,
        and ``set_params`` would replace the single category forecaster instead of
        the parameter.

        Returns
        -------
        reserved : set of str
            names that a category step name must not take
        """
        reserved = set(_RESERVED_STEP_NAMES)
        reserved.update(self.get_param_names())
        return reserved

    def _step_name(self, category, taken):
        """Return a unique str step name for a category, avoiding taken names.

        Parameters
        ----------
        category : any hashable
            category of the forecaster, e.g., a cluster label
        taken : set of str
            step names already in use, the returned name is not in this set

        Returns
        -------
        name : str
            unique str name for the category
        """
        # "__" is the nesting separator in parameter names, so it cannot be used
        name = str(category).replace("__", "_")
        reserved = self._reserved_step_names()
        if name in taken or name in reserved:
            base = name
            counter = 1
            while name in taken or name in reserved:
                name = f"{base}_{counter}"
                counter += 1
        return name

    def _category_step_names(self):
        """Return dict mapping category to its str step name.

        Returns
        -------
        names : dict
            dict with keys the categories in ``self.forecasters``,
            and values the str step name of the category
        """
        taken = set()
        names = {}
        # deterministic order, so that step names do not depend on dict order
        categories = sorted(
            self.forecasters,
            key=lambda category: (str(category), type(category).__name__),
        )
        for category in categories:
            name = self._step_name(category, taken)
            taken.add(name)
            names[category] = name
        return names

    def _fitted_step_name(self, category):
        """Return str step name for a category, also for unseen categories.

        Categories not present in ``self.forecasters`` can be produced at fit time,
        when the ``fallback_forecaster`` is used, they are named consistently with
        the categories in ``self.forecasters``.

        Parameters
        ----------
        category : any hashable
            category of the fitted forecaster

        Returns
        -------
        name : str
            str step name for the category
        """
        names = self._category_step_names()
        if category in names:
            return names[category]
        return self._step_name(category, set(names.values()))

    def _fitted_forecaster_steps(self, forecasters, names=None):
        """Return list of (str, forecaster) tuples from a dict of fitted forecasters.

        Parameters
        ----------
        forecasters : dict
            dict of fitted forecasters, keyed by category
        names : dict or None, optional
            dict mapping category to str step name, as returned by
            ``_category_step_names``, computed if not passed

        Returns
        -------
        steps : list of tuple (str, forecaster)
            list of (step name, fitted forecaster) tuples
        """
        names = names if names is not None else self._category_step_names()
        taken = set(names.values())
        steps = []
        for category, forecaster in forecasters.items():
            if category in names:
                name = names[category]
            else:
                name = self._step_name(category, taken)
                taken.add(name)
            steps.append((name, forecaster))
        return steps

    @property
    def _forecasters(self):
        """Internal list of the forecasters, as (str name, forecaster) tuples.

        The step name of a forecaster is the str name of its category, see
        ``_category_step_names``. The fallback forecaster is named
        ``"fallback_forecaster"``.

        Returns
        -------
        forecasters : list of tuple (str, sktime forecaster)
            list of (step name, forecaster) tuples, excluding the fallback
            forecaster if it is not set
        """
        names = self._category_step_names()
        forecasters = [(names[cat], est) for cat, est in self.forecasters.items()]
        fallback_forecaster = getattr(self, "fallback_forecaster", None)
        if fallback_forecaster is not None:
            forecasters.append(("fallback_forecaster", fallback_forecaster))
        return forecasters

    @_forecasters.setter
    def _forecasters(self, new_forecasters):
        """Set the forecasters from (str name, forecaster) tuples.

        Parameters
        ----------
        new_forecasters : list of tuple (str, sktime forecaster)
            list of (step name, forecaster) tuples, step names are mapped back
            to the categories in ``self.forecasters``, the entry named
            ``"fallback_forecaster"`` is set as ``fallback_forecaster``
        """
        names = self._category_step_names()
        name_to_category = {name: cat for cat, name in names.items()}
        forecasters = {}
        fallback_forecaster = getattr(self, "fallback_forecaster", None)
        for name, forecaster in new_forecasters:
            if name == "fallback_forecaster":
                fallback_forecaster = forecaster
            else:
                forecasters[name_to_category[name]] = forecaster
        self.forecasters = forecasters
        if hasattr(self, "fallback_forecaster"):
            self.fallback_forecaster = fallback_forecaster

    def set_params(self, **params):
        """Set the parameters of this estimator.

        Valid parameter keys can be listed with ``get_params()``. Deep parameters
        of the category forecasters can be addressed as ``<name>__<parameter>``,
        where ``<name>`` is the step name of the forecaster, or equivalently as
        ``forecasters__<name>__<parameter>``.

        Parameters
        ----------
        **params : dict of str to any
            parameters to set, as in ``BaseObject.set_params``

        Returns
        -------
        self : reference to self
        """
        prefix = f"{self._steps_attr.lstrip('_')}__"
        params = {
            key[len(prefix) :] if key.startswith(prefix) else key: value
            for key, value in params.items()
        }
        # nothing to set: keep the fitted state, as BaseObject.set_params does
        if not params:
            return self
        # replace the mapping before any named-step update is resolved, so that a
        # combined call applies the named update to the forecaster that is kept
        steps_key = self._steps_attr.lstrip("_")
        if steps_key in params:
            setattr(self, steps_key, params.pop(steps_key))
        if params:
            self._set_params(self._steps_attr, **params)
        # reset to a clean post-init state, so that tags and dynamic attributes
        # are updated if a forecaster has been replaced
        self.reset()
        return self
