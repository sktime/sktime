.. _llm_prompts:

==========================
LLM Prompts for Custom Estimators
==========================

This page provides copy-to-clipboard prompts for creating custom sktime estimators using LLMs (Large Language Models).
These prompts leverage sktime's extension templates to generate sktime-compatible forecasters, classifiers, transformers, and more.

.. contents::
   :local:
   :depth: 2

.. _llm_prompts_how_it_works:

How It Works
============

sktime provides `extension templates <https://github.com/sktime/sktime/tree/main/extension_templates>`_ — starter Python files
with ``todo`` markers that guide you through implementing custom estimators. By feeding these templates to an LLM along with
your requirements, you can rapidly prototype sktime-compatible estimators.

**Workflow:**

1. Copy the relevant prompt below
2. Paste into your preferred LLM (Claude, ChatGPT, Gemini, etc.)
3. Fill in the ``[BRACKETED PLACEHOLDERS]`` with your specific requirements
4. Copy the generated code into a new file (e.g., ``my_forecaster.py``)
5. Run ``check_estimator`` to validate: ``sktime.utils.estimator_checks.check_estimator(MyForecaster)``
6. Iterate with the LLM to fix any issues

.. _llm_prompts_forecaster:

Custom Forecaster Prompt
========================

Copy and paste this prompt, then replace the bracketed sections:

.. code-block:: text

   You are an expert sktime developer. Create a custom sktime forecaster using the extension template below.

   **Requirements:**
   - Forecaster name: [MyForecaster]
   - Forecasting task: [e.g., univariate time series forecasting / multivariate with exogenous variables / probabilistic forecasting]
   - Key algorithm/approach: [e.g., ARIMA / ETS / Prophet / custom statistical method / ML model]
   - Parameters: [list your hyperparameters with types and defaults]
   - Exogenous variables (X) support: [yes/no]
   - Prediction intervals/quantiles: [yes/no]
   - Tags to set: [see template for options, e.g., "capability:multivariate", "capability:pred_int"]

   **Extension Template (forecaster):**
   ```python
   # copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
   """Extension template for forecasters.

   Purpose of this implementation template:
       quick implementation of new estimators following the template
       NOT a concrete class to import! This is NOT a base class or concrete class!
       This is to be used as a "fill-in" coding template.

   How to use this implementation template to implement a new estimator:
   - make a copy of the template in a suitable location, give it a descriptive name.
   - work through all the "todo" comments below
   - fill in code for mandatory methods, and optionally for optional methods
   - do not write to reserved variables: is_fitted, _is_fitted, _state,
       _pretrained_attrs, _X, _y, cutoff, _fh, _cutoff, _converter_store_y,
       forecasters_, _tags, _tags_dynamic, _is_vectorized
   - you can add more private methods, but do not override BaseEstimator's private methods
       an easy way to be safe is to prefix your methods with "_custom"
   - change docstrings for functions and the file
   - ensure interface compatibility by sktime.utils.estimator_checks.check_estimator
   - once complete: use as a local library, or contribute to sktime via PR
   - more details:
     https://www.sktime.net/en/stable/developer_guide/add_estimators.html

   Mandatory methods to implement:
       fitting         - _fit(self, y, X=None, fh=None)
       forecasting     - _predict(self, fh=None, X=None)

   Optional methods to implement:
       updating                    - _update(self, y, X=None, update_params=True):
       predicting quantiles        - _predict_quantiles(self, fh, X=None, alpha=None)
       OR predicting intervals     - _predict_interval(self, fh, X=None, coverage=None)
       predicting variance         - _predict_var(self, fh, X=None, cov=False)
       distribution forecast       - _predict_proba(self, fh, X=None)
       fitted parameter inspection - _get_fitted_params()
       pretraining (1st batch)     - _pretrain(self, y, X=None, fh=None)
       pretraining (update)        - _pretrain_update(self, y, X=None, fh=None)

   Testing - required for sktime test framework and check_estimator usage:
       get default parameters for test instance(s) - get_test_params()
   """
   # todo: write an informative docstring for the file or module, remove the above
   # todo: add an appropriate copyright notice for your estimator
   #       estimators contributed to sktime should have the copyright notice at the top
   #       estimators of your own do not need to have permissive or BSD-3 copyright

   # todo: uncomment the following line, enter authors' GitHub IDs
   # __author__ = [authorGitHubID, anotherAuthorGitHubID]

   from sktime.forecasting.base import BaseForecaster

   # todo: add any necessary imports here

   # todo: for imports of sktime soft dependencies:
   # make sure to fill in the "python_dependencies" tag with the package import name
   # import soft dependencies only inside methods of the class, not at the top of the file


   # todo: change class name and write docstring
   class MyForecaster(BaseForecaster):
       """Custom forecaster. todo: write docstring.

       todo: describe your custom forecaster here

       Parameters
       ----------
       parama : int
           descriptive explanation of parama
       paramb : string, optional (default='default')
           descriptive explanation of paramb
       paramc : boolean, optional (default=MyOtherEstimator(foo=42))
           descriptive explanation of paramc
       and so on
       """

       # todo: fill out estimator tags here
       #  tags are inherited from parent class if they are not set
       # todo: define the forecaster scitype by setting the tags
       #  the "forecaster scitype" is determined by the tags
       #   capability:multivariate controls whether internal y can be multivariate
       # other tags are "safe defaults" which can usually be left as-is
       _tags = {
           # tags and full specifications are available in the tag API reference
           # https://www.sktime.net/en/stable/api_reference/tags.html
           # to list all valid tags with description, use sktime.registry.all_tags
           #   all_tags(estimator_types="forecaster", as_dataframe=True)
           #
           # category = fitting principle of the estimator
           # see sktime.registry._tags.category
           # valid values: list of strings, subset of
           #   "statistical", "naive", "machine_learning", "deep_learning",
           #   "foundation_model", "reduction", "composition", "adapter",
           #   "tuning", "agentic"
           "category": ["statistical"],
           #
           # behavioural tags: internal type
           # -------------------------------
           #
           # y_inner_mtype, X_inner_mtype control which format X/y appears in
           # in the inner functions _fit, _predict, etc
           "y_inner_mtype": "pd.DataFrame",
           "X_inner_mtype": "pd.DataFrame",
           #
           # capability tags
           # ---------------
           # "capability:multivariate": True,
           # "capability:exogenous": True,
           # "capability:missing_values": True,
           # "capability:pred_int": True,
           # "capability:pred_int:insample": True,
           #
           # packaging info
           # --------------
           "authors": ["your_github_handle"],
           "maintainers": ["your_github_handle"],
           # "python_dependencies": "your_package_name",
       }

       def __init__(self, parama=1, paramb="default", paramc=None):
           self.parama = parama
           self.paramb = paramb
           self.paramc = paramc
           super().__init__()

       def _fit(self, y, X=None, fh=None):
           """Fit to training data.

           Parameters
           ----------
           y : pd.Series or pd.DataFrame
               Target time series to which to fit the forecaster.
           X : pd.DataFrame, optional (default=None)
               Exogenous variables (ignored if not supported).
           fh : ForecastingHorizon, optional (default=None)
               The forecasting horizon with the steps ahead to predict.

           Returns
           -------
           self : reference to self
           """
           # todo: implement fitting logic
           # Note: Do not assign to reserved attributes _y, _X
           # Store any needed data under non-reserved names (e.g., self._custom_y)
           return self

       def _predict(self, fh, X=None):
           """Forecast time series at future horizon.

           Parameters
           ----------
           fh : ForecastingHorizon
               The forecasting horizon with the steps ahead to predict.
           X : pd.DataFrame, optional (default=None)
               Exogenous variables (ignored if not supported).

           Returns
           -------
           y_pred : pd.Series or pd.DataFrame
               Point predictions at fh, with same index as fh.
           """
           # todo: implement prediction logic using stored data (e.g., self._custom_y)
           return self._custom_y.iloc[-fh.to_relative(self._custom_y.index)[-1]:]

       @classmethod
       def get_test_params(cls, parameter_set="default"):
           """Return testing parameter settings for the estimator.

           Parameters
           ----------
           parameter_set : str, default="default"
               Name of the set of test parameters to return, for use in tests.

           Returns
           -------
           params : dict or list of dict, default = {}
               Parameters to create testing instances of the class
           """
           # todo: return parameters for testing
           return {"parama": 1}


   ```

   **Instructions for the LLM:**
   1. Replace ``MyForecaster`` with the name specified above
   2. Fill in all ``todo`` comments
   3. Implement ``_fit`` and ``_predict`` with the specified algorithm
   4. Implement optional methods if prediction intervals/quantiles are needed
   5. Set appropriate tags (especially ``capability:multivariate``, ``capability:exogenous``, ``capability:pred_int``)
   6. Add ``get_test_params`` with realistic parameter sets
   7. Ensure numpydoc-compliant docstrings
   8. Do NOT write to reserved variables (see template comments)
   9. Prefix any custom private methods with ``_custom``
   10. Import soft dependencies inside methods, not at module level

   **Output:** Return only the complete, ready-to-use Python file.

.. _llm_prompts_classifier:

Custom Classifier Prompt
========================

Copy and paste this prompt, then replace the bracketed sections:

.. code-block:: text

   You are an expert sktime developer. Create a custom sktime time series classifier using the extension template below.

   **Requirements:**
   - Classifier name: [MyTimeSeriesClassifier]
   - Classification task: [e.g., univariate / multivariate time series classification]
   - Key algorithm/approach: [e.g., ROCKET / TimeSeriesForest / custom ML model / deep learning]
   - Parameters: [list your hyperparameters with types and defaults]
   - Prediction probabilities: [yes/no - if yes, implement _predict_proba]

   **Extension Template (classifier):**
   ```python
   """Extension template for time series classifiers.

   Purpose of this implementation template:
       quick implementation of new estimators following the template
       NOT a concrete class to import! This is NOT a base class or concrete class!
       This is to be used as a "fill-in" coding template.

   How to use this implementation template to implement a new estimator:
   - make a copy of the template in a suitable location, give it a descriptive name.
   - work through all the "todo" comments below
   - fill in code for mandatory methods, and optionally for optional methods
   - do not write to reserved variables: is_fitted, _is_fitted, _X, _y, classes_,
       n_classes_, fit_time_, _class_dictionary, _threads_to_use, _tags, _tags_dynamic
   - you can add more private methods, but do not override BaseEstimator's private methods
       an easy way to be safe is to prefix your methods with "_custom"
   - change docstrings for functions and the file
   - ensure interface compatibility by sktime.utils.estimator_checks.check_estimator
   - once complete: use as a local library, or contribute to sktime via PR
   - more details:
     https://www.sktime.net/en/stable/developer_guide/add_estimators.html

   Mandatory methods to implement:
       fitting                 - _fit(self, X, y)
       predicting classes      - _predict(self, X)

   Optional methods to implement:
       data conversion and capabilities tags - _tags
       fitted parameter inspection           - _get_fitted_params()
       predicting class probabilities        - _predict_proba(self, X)

   Testing - required for sktime test framework and check_estimator usage:
       get default parameters for test instance(s) - get_test_params()

   copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
   """

   # todo: write an informative docstring for the file or module, remove the above
   # todo: add an appropriate copyright notice for your estimator
   #       estimators contributed to sktime should have the copyright notice at the top
   #       estimators of your own do not need to have permissive or BSD-3 copyright

   # todo: uncomment the following line, enter authors' GitHub IDs
   # __author__ = [authorGitHubID, anotherAuthorGitHubID]

   from sktime.classification.base import BaseClassifier

   # todo: add any necessary imports here
   import numpy as np

   # todo: for imports of sktime soft dependencies:
   # make sure to fill in the "python_dependencies" tag with the package import name
   # import soft dependencies only inside methods of the class, not at the top of the file


   # todo: change class name and write docstring
   class MyTimeSeriesClassifier(BaseClassifier):
       """Custom time series classifier. todo: write docstring.

       todo: describe your custom time series classifier here

       Parameters
       ----------
       parama : int
           descriptive explanation of parama
       paramb : string, optional (default='default')
           descriptive explanation of paramb
       paramc : boolean, optional (default=MyOtherEstimator(foo=42))
           descriptive explanation of paramc
       and so on
       """

       # optional todo: override base class estimator default tags here if necessary
       # these are the default values, only add if different to these.
       _tags = {
           # tags and full specifications are available in the tag API reference
           # https://www.sktime.net/en/stable/api_reference/tags.html
           #
           # packaging info
           # --------------
           "authors": ["author1", "author2"],  # authors, GitHub handles
           "maintainers": ["maintainer1", "maintainer2"],  # maintainers, GitHub handles
           # "python_dependencies": "your_package_name",
           #
           # capability tags
           # ---------------
           # "capability:multivariate": True,
           # "capability:multithreading": True,
           # "capability:missing_values": True,
           # "capability:predict_proba": True,
           #
           # estimator type
           # --------------
           "classifier_type": "interval",  # or "feature", "kernel", "distance", "ensemble", etc.
       }

       def __init__(self, parama=1, paramb="default", paramc=None):
           self.parama = parama
           self.paramb = paramb
           self.paramc = paramc
           super().__init__()

       def _fit(self, X, y):
           """Fit to training data.

           Parameters
           ----------
           X : 3D np.array of shape [n_instances, n_dimensions, n_timepoints]
               Training time series.
           y : array-like of shape [n_instances]
               Training class labels.

           Returns
           -------
           self : reference to self
           """
           # todo: implement fitting logic
           # Note: BaseClassifier.fit sets self.classes_ before calling _fit
           # Do not assign to reserved attributes: _X, _y, classes_
           # Store any needed data under non-reserved names (e.g., self._custom_X)
           return self

       def _predict(self, X):
           """Predict class labels for time series in X.

           Parameters
           ----------
           X : 3D np.array of shape [n_instances, n_dimensions, n_timepoints]
               Time series to classify.

           Returns
           -------
           y_pred : array-like of shape [n_instances]
               Predicted class labels.
           """
           # todo: implement prediction logic
           return np.array([self.classes_[0]] * X.shape[0])

       def _predict_proba(self, X):
           """Predict class probabilities for time series in X.

           Parameters
           ----------
           X : 3D np.array of shape [n_instances, n_dimensions, n_timepoints]
               Time series to classify.

           Returns
           -------
           y_proba : 2D np.array of shape [n_instances, n_classes]
               Predicted class probabilities.
           """
           # todo: implement probability prediction (optional)
           n_instances = X.shape[0]
           n_classes = len(self.classes_)
           return np.ones((n_instances, n_classes)) / n_classes

       @classmethod
       def get_test_params(cls, parameter_set="default"):
           """Return testing parameter settings for the estimator."""
           return {"parama": 1}


   ```

   **Instructions for the LLM:** (Same as forecaster — replace name, fill todos, implement methods, set tags, add tests)

.. _llm_prompts_transformer:

Custom Transformer Prompt
=========================

Copy and paste this prompt, then replace the bracketed sections:

.. code-block:: text

   You are an expert sktime developer. Create a custom sktime transformer using the extension template below.

   **Requirements:**
   - Transformer name: [MyTransformer]
   - Transformation type: [e.g., feature extraction / differencing / scaling / windowing / custom]
   - Input scitype: [Series / Panel]  (Hierarchical handled via vectorization)
   - Output scitype: [Series / Panel / Primitives]  (use Primitives, not Tabular)
   - Instance-wise or batch: [instancewise=True/False]
   - Parameters: [list your hyperparameters with types and defaults]
   - Inverse transform needed: [yes/no]
   - Update/online learning: [yes/no]

   **Extension Template (transformer):**
   ```python
   # copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
   """Extension template for transformers.

   Purpose of this implementation template:
       quick implementation of new estimators following the template
       NOT a concrete class to import! This is NOT a base class or concrete class!
       This is to be used as a "fill-in" coding template.

   How to use this implementation template to implement a new estimator:
   - make a copy of the template in a suitable location, give it a descriptive name.
   - work through all the "todo" comments below
   - fill in code for mandatory methods, and optionally for optional methods
   - do not write to reserved variables: is_fitted, _is_fitted, _X, _y,
       _converter_store_X, transformers_, _tags, _tags_dynamic
   - you can add more private methods, but do not override BaseEstimator's private methods
       an easy way to be safe is to prefix your methods with "_custom"
   - change docstrings for functions and the file
   - ensure interface compatibility by sktime.utils.estimator_checks.check_estimator
   - once complete: use as a local library, or contribute to sktime via PR
   - more details:
     https://www.sktime.net/en/stable/developer_guide/add_estimators.html

   Mandatory methods to implement:
       fitting         - _fit(self, X, y=None)
       transformation  - _transform(self, X, y=None)

   Optional methods to implement:
       inverse transformation      - _inverse_transform(self, X, y=None)
       update                      - _update(self, X, y=None)
       fitted parameter inspection - _get_fitted_params()

   Testing - required for sktime test framework and check_estimator usage:
       get default parameters for test instance(s) - get_test_params()
   """
   # todo: write an informative docstring for the file or module, remove the above
   # todo: add an appropriate copyright notice for your estimator
   #       estimators contributed to sktime should have the copyright notice at the top
   #       estimators of your own do not need to have permissive or BSD-3 copyright

   # todo: uncomment the following line, enter authors' GitHub IDs
   # __author__ = [authorGitHubID, anotherAuthorGitHubID]

   # todo: add any necessary sktime external imports here

   from sktime.transformations.base import BaseTransformer

   # todo: add any necessary sktime internal imports here

   # todo: for imports of sktime soft dependencies:
   # make sure to fill in the "python_dependencies" tag with the package import name
   # import soft dependencies only inside methods of the class, not at the top of the file


   # todo: change class name and write docstring
   class MyTransformer(BaseTransformer):
       """Custom transformer. todo: write docstring.

       todo: describe your custom transformer here
           fill in sections appropriately
           docstring must be numpydoc compliant

       Parameters
       ----------
       parama : int
           descriptive explanation of parama
       paramb : string, optional (default='default')
           descriptive explanation of paramb
       paramc : boolean, optional (default=MyOtherEstimator(foo=42))
           descriptive explanation of paramc
       and so on
       """

       # todo: fill out estimator tags here
       #  tags are inherited from parent class if they are not set
       #
       # todo: define the transformer scitype by setting the tags
       #   scitype:transform-input - the expected input scitype of X
       #   scitype:transform-output - the output scitype that transform produces
       #   scitype:transform-labels - whether y is used and if yes which scitype
       #   scitype:instancewise - whether transform uses all samples or acts by instance
       #
       # todo: define internal types for X, y in _fit/_transform by setting the tags
       #   X_inner_mtype - the internal mtype used for X in _fit and _transform
       #   y_inner_mtype - if y is used, the internal mtype used for y; usually "None"
       #   setting this guarantees that X, y passed to _fit, _transform are of above types
       #   for possible mtypes see datatypes.MTYPE_REGISTER, or the datatypes tutorial
       #
       #  when scitype:transform-input is set to Panel:
       #   X_inner_mtype must be changed to one or a list of sktime Panel mtypes
       #  when scitype:transform-labels is set to Series or Panel:
       #   y_inner_mtype must be changed to one or a list of compatible sktime mtypes
       #  the other tags are "safe defaults" which can usually be left as-is
       _tags = {
           # tags and full specifications are available in the tag API reference
           # https://www.sktime.net/en/stable/api_reference/tags.html
           # to list all valid tags with description, use sktime.registry.all_tags
           #   all_tags(estimator_types="transformer", as_dataframe=True)
           #
           #
           # behavioural tags: transformer type
           # ----------------------------------
           "scitype:transform-input": "Series",  # or "Panel" (Hierarchical handled via vectorization)
           "scitype:transform-output": "Series",  # or "Panel", "Primitives" (not Tabular)
           "scitype:transform-labels": "None",    # or "Series", "Panel"
           "scitype:instancewise": True,          # True = instance-wise, False = batch
           # "X_inner_mtype": "pd.DataFrame",      # internal mtype for X
           # "y_inner_mtype": "None",              # internal mtype for y
           #
           # capability tags
           # ---------------
           # "capability:multivariate": True,
           # "capability:missing_values": True,
           # "capability:unequal_length": True,
           # "fit_is_empty": False,  # set to False if _fit learns state; default is True (skips _fit)
           #
           # packaging info
           # --------------
           "authors": ["your_github_handle"],
           "maintainers": ["your_github_handle"],
           # "python_dependencies": "your_package_name",
       }

       def __init__(self, parama=1, paramb="default", paramc=None):
           self.parama = parama
           self.paramb = paramb
           self.paramc = paramc
           super().__init__()

       def _fit(self, X, y=None):
           """Fit transformer to X, optionally y.

           Parameters
           ----------
           X : time series in sktime compatible format
               Data to fit transform to.
           y : time series in sktime compatible format, optional (default=None)
               Additional data, e.g., labels for transformation.

           Returns
           -------
           self : reference to self
           """
           # todo: implement fitting logic
           return self

       def _transform(self, X, y=None):
           """Transform X and return transformed version.

           Parameters
           ----------
           X : time series in sktime compatible format
               Data to transform.
           y : time series in sktime compatible format, optional (default=None)
               Additional data, e.g., labels for transformation.

           Returns
           -------
           Xt : transformed version of X
               Transformed data, format depends on scitype:transform-output tag.
           """
           # todo: implement transformation logic
           return X

       def _inverse_transform(self, X, y=None):
           """Inverse transform X and return original version (optional).

           Parameters
           ----------
           X : time series in sktime compatible format
               Data to inverse transform.
           y : time series in sktime compatible format, optional (default=None)
               Additional data, e.g., labels for transformation.

           Returns
           -------
           Xit : inverse transformed version of X
               Original data format.
           """
           # todo: implement inverse transformation if needed
           # Note: If implementing _inverse_transform, also set
           # "capability:inverse_transform": True in _tags (default is False)
           return X

       @classmethod
       def get_test_params(cls, parameter_set="default"):
           """Return testing parameter settings for the estimator."""
           return {"parama": 1}


   ```

   **Instructions for the LLM:** (Same pattern — replace name, fill todos, implement methods, set tags carefully especially scitype tags)

.. _llm_prompts_other_templates:

Other Estimator Types
=====================

The same pattern applies to other estimator types. Find templates in the `extension_templates/` directory:

.. list-table:: Extension Templates by Task
   :header-rows: 1
   :widths: 30 30 40

   * - Task
     - Template File
     - Base Class
   * - Forecasting (simple)
     - ``forecasting_simple.py``
     - ``BaseForecaster``
   * - Forecasting (super-simple)
     - ``forecasting_supersimple.py``
     - ``BaseForecaster``
   * - Classification
     - ``classification.py``
     - ``BaseClassifier``
   * - Regression
     - ``regression.py``
     - ``BaseRegressor``
   * - Clustering
     - ``clustering.py``
     - ``BaseClusterer``
   * - Anomaly Detection
     - ``detection.py``
     - ``BaseDetector``
   * - Change Point Detection
     - ``detection.py``
     - ``BaseDetector``
   * - Distance/Kernel (Panel)
     - ``dist_kern_panel.py``
     - ``BasePairwiseTransformerPanel``
   * - Distance/Kernel (Tabular)
     - ``dist_kern_tab.py``
     - ``BasePairwiseTransformer``
   * - Alignment
     - ``alignment.py``
     - ``BaseAligner``
   * - Splitters (CV)
     - ``split.py``
     - ``BaseSplitter``
   * - Parameter Estimation
     - ``param_est.py``
     - ``BaseParamFitter``
   * - Metric Forecasting
     - ``metric_forecasting.py``
     - ``BaseForecastingErrorMetric``
   * - Transformer (simple)
     - ``transformer_simple.py``
     - ``BaseTransformer``
   * - Transformer (super-simple)
     - ``transformer_supersimple.py``
     - ``BaseTransformer``

To create a prompt for any of these, use the same structure: provide the template, your requirements, and the instruction pattern.

.. _llm_prompts_tips:

Tips for Better Results
=======================

1. **Be specific about your algorithm** — The more detail you give about the mathematical/statistical approach, the better the implementation.

2. **Specify tags explicitly** — Tags determine estimator capabilities. Key tags:

   - ``capability:multivariate`` — handles multivariate series
   - ``capability:exogenous`` — accepts exogenous variables (forecasters)
   - ``capability:pred_int`` — supports prediction intervals
   - ``capability:predict_proba`` — supports probability predictions (classifiers)
   - ``scitype:transform-input/output`` — critical for transformers

3. **Request ``get_test_params``** — Always ask for multiple parameter sets (``"default"``, ``"params_set_1"``, etc.)

4. **Ask for numpydoc docstrings** — sktime requires numpydoc format for API documentation generation.

5. **Iterate with check_estimator** — After first generation, run:

   .. code-block:: python

      from sktime.utils.estimator_checks import check_estimator
      check_estimator(MyEstimator)

   Feed any failures back to the LLM for fixes.

6. **Soft dependencies** — If your estimator needs optional packages (e.g., ``statsmodels``, ``torch``), ask the LLM to:

   - Add ``"python_dependencies": "package_name"`` to tags
   - Import inside methods, not at module level
   - Handle ``ImportError`` gracefully

7. **Reserved variables** — Remind the LLM not to write to: ``is_fitted``, ``_is_fitted``, ``_X``, ``_y``, ``_tags``, etc.

.. _llm_prompts_validation:

Validation Checklist
====================

After generating code, verify:

- [ ] Class inherits from correct base class
- [ ] All ``todo`` comments addressed
- [ ] Mandatory methods implemented (``_fit``, ``_predict``/``_transform``)
- [ ] Tags set appropriately for your use case
- [ ] ``get_test_params`` returns valid parameter dict(s)
- [ ] Docstrings are numpydoc-compliant
- [ ] No reserved variables overwritten
- [ ] Soft dependencies imported inside methods
- [ ] Custom methods prefixed with ``_custom``
- [ ] ``check_estimator`` passes

.. _llm_prompts_contributing:

Contributing Your Estimator
===========================

If you create an estimator you'd like to contribute to sktime:

1. Ensure ``check_estimator`` passes completely
2. Add to API reference (see :ref:`developer_guide_documentation`)
3. Set ``authors`` and ``maintainers`` tags with GitHub handles
4. Handle soft dependencies properly
5. Submit PR following :ref:`git_workflow`
6. Join the `Discord <https://discord.gg/sktime>`_ for review coordination

---

*These prompts are maintained by the sktime community. If you improve them, please contribute back via PR!*

.. _extension_templates: https://github.com/sktime/sktime/tree/main/extension_templates
.. _add_estimators_guide: https://www.sktime.net/en/stable/developer_guide/add_estimators.html
.. _tag_reference: https://www.sktime.net/en/stable/api_reference/tags.html
.. _check_estimator: https://www.sktime.net/en/stable/api_reference/estimator_checks.html#sktime.utils.estimator_checks.check_estimator