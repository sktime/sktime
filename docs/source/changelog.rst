.. _changelog:

Changelog
=========

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_, and
we adhere to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

The source code for all `releases <https://github.com/sktime/sktime/releases>`_ is
available on GitHub.

.. note::

    To stay up-to-date with sktime releases, subscribe to sktime `here
    <https://libraries.io/pypi/sktime>`_ or follow us on `LinkedIn <https://www.linkedin.com/company/scikit-time/>`_.

For our long-term plan, see our :ref:`roadmap`.


Version 1.3.0 - 2026-11-09
--------------------------

Highlights
~~~~~~~~~~

* Python 3.15 compatibility, ``pandas`` 3.1.X compatibility (:pr:`11649`)
  :user:`fkiraly`, :user:`yash-sangwan`
* further reduction of estimator memory usage and stored model sizes (:pr:`10802`) :user:`Faakhir30`
* ``category`` tag for estimator categorization, e.g.,
  ``"machine_learning"``, ``"foundation_model"`` (:pr:`11417`) :user:`jgyasu`
* TimeH2O forecasting foundation model (:pr:`11694`) :user:`KrishChadha001`
* Tabby forecasting foundation model (:pr:`11691`) :user:`saptadeep12`
* TimerS1 forecasting foundation model compatibility with ``transformers 5`` (:pr:`11237`) :user:`yftx293`
* New forecasting metrics: MeanAbsoluteErrorPercentage (MAE%)
  and mean forecast bias (:pr:`11637`, :pr:`11582`) :user:`Nischal1425`, :user:`Utkarshhs`


Dependency changes
~~~~~~~~~~~~~~~~~~

* Python 3.15 is now supported by the ``sktime`` framework.
* Python 3.10 is no longer supported by the ``sktime`` framework, as Python 3.10
  reached end-of-life.
* ``pandas 3.1.X`` is now supported by the ``sktime`` framework.
  The ``pandas`` upper bound has been raised to ``<3.2``.
* ``polars`` (data container soft dependency) upper bound has been updated to ``<3.0``.
* ``numba`` (computation soft dependency) upper bound has been updated to ``<0.69``


Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* All objects now can have a ``category`` tag for categorization, e.g.,
  ``"machine_learning"``, ``"foundation_model"``.
  This allows to search for models in a specific category via ``all_estimators``.
* All objects now can have a ``shorthands`` tag, which can specify short names or
  aliases for specific instances of the object. These shorthands can be accessed
  via the ``craft`` utility.

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Benchmark analyzers are now first-class citizens, and inspectable via the registry,
or craftable via ``craft``. The type shorthand is ``benchmark_analyzer``.

Time series detection, classification, regression
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Time series detectors (``BaseDetector``), classifiers (``BaseClassifier``),
  and regressors (``BaseRegressor``) now have an extensible ``pretrain`` mechanism for handling pretrained models.

  The pretraining API for detectors, classifiers, and regressors is not fully mature;
  model capabilities will be expanded in future releases.


Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

From version 1.3.0, forecasters no longer universally provide "refitting " ``update`` capability by default
and as a consequence no longer store all data seen so far in ``self._y`` and/or ``self._X``.
Forecasters with an available "update" mode can now be queried via the ``capability:update`` tag.
To replicate the former default behaviour of "memorize all data and refit" in an upwards compatible way,
users can use the ``UpdateRefitsEvery`` compositor from ``sktime.forecasting.stream``.
In order to test future post-1.3.0 behaviour, users can set the config ``remember_data`` to ``False``,
via the ``.set_config(remember_data=False)`` (prior to forecaster use).

Time series classification and regression
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In tuners ``TSCGridSearchCV`` and ``TSRGridSearchCV``,
deprecated parameters ``n_jobs`` and ``pre_dispatch`` have been removed.

Configuration parameters for the parallelization backend should be passed via
``backend_params`` in the future.


Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``all_estimators`` to allow list-of-str for ``filter_tags``; improve docstring (:pr:`8252`) :user:`nahcol10`
* [ENH] Environment Managers for Isolating Runtime Environments (:pr:`11021`) :user:`jgyasu`
* [ENH] dedicated namespace hook in registry (:pr:`11316`) :user:`fkiraly`
* [ENH] ``category`` tag for object categorization (:pr:`11417`) :user:`jgyasu`
* [ENH] namespace plugin for ``craft`` utility (:pr:`11232`) :user:`fkiraly`
* [ENH] Refactor ``_PretrainedCloner`` and ``_StateAtMixin`` to a common base for reuse with other estimator types, along with a ``_PretrainMixin`` for common pretrain operations (:pr:`11534`) :user:`srupat`
* [ENH] Merge ``_PretrainMixin`` and ``_StateAtMixin`` and delete ``_StateAtMixin`` (:pr:`11629`) :user:`srupat`
* [ENH] shorthands in ``craft`` (:pr:`11627`) :user:`fkiraly`
* [ENH] Add benchmark analyzers to the registry (:pr:`11720`) :user:`jgyasu`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] MeanAbsoluteErrorPercentage (MAE%) forecasting metric (:pr:`11637`) :user:`Nischal1425`
* [ENH] Mean Forecast Bias metric (:pr:`11582`) :user:`Utkarshhs`
* [ENH] Add benchmark analyzers to the registry (:pr:`11720`) :user:`jgyasu`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Fix pandas 3.1.0 compatibility issues in forecasting and tests (:pr:`11649`) :user:`yash-sangwan`

Datatypes, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Make ``VectorizedDF`` stateless (:pr:`10802`) :user:`Faakhir30`
* [ENH] test that check and convert do not mutate inputs (:pr:`11609`) :user:`Harshdeep-creator`
* [ENH] class-based ``convert_dict`` registry, migrate Hierarchical and Proba conversions to ``BaseConverter`` (:pr:`11581`) :user:`Ayushagrawal-cse`, :user:`PragnyaKhandelwal`

Forecasting
^^^^^^^^^^^

* [ENH] golden output tests for ``TafsutForecaster`` (:pr:`11351`) :user:`AbdulAliMamnun`
* [ENH] ``category`` tag for object categorization (:pr:`11417`) :user:`jgyasu`
* [ENH] Add golden output regression test and fix router dtype for FalconTSTForecaster (:pr:`11337`) :user:`shivamkumxr`
* [ENH] minor fixes to tags (:pr:`11529`) :user:`fkiraly`
* [ENH] Support transformers 5 generation in TimerS1 (:pr:`11237`) :user:`yftx293`
* [ENH] Fix pandas 3.1.0 compatibility issues in forecasting and tests (:pr:`11649`) :user:`yash-sangwan`
* [ENH] TimeH2O forecasting foundation model (:pr:`11694`) :user:`KrishChadha001`
* [ENH] Tabby forecasting foundation model (:pr:`11691`) :user:`saptadeep12`
* [ENH] golden output tests for MIRAForecaster (:pr:`11751`) :user:`PragnyaKhandelwal`
* [ENH] Fix false-positive StatsForecastMSTL forecasting-horizon test (:pr:`11479`) :user:`PiyushKumar74110`
* [ENH] replace ``SARIMAX`` in an unrelated test by ``YfromX`` to reduce soft dependencies (:pr:`11758`) :user:`fkiraly`
* [ENH] Refactor: remove duplicate PyTorch base class (:pr:`11706`) :user:`srupat`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``BaseDetector`` ``pretrain`` API (:pr:`11206`) :user:`yash-sangwan`
* [ENH] ``DummyPretrainedAnomalies`` with strategy=rate|pattern|timefreq text (:pr:`11302`) :user:`yash-sangwan`
* [ENH] Add test parameter coverage for MLPNetwork (:pr:`11578`) :user:`S-h-u-b-h-1`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] allow arbitrary str from ``torch.optim``, ``torch.nn`` and ``torch.optim.lr_scheduler`` in the pytorch base classes (:pr:`11151`) :user:`srupat`
* [ENH] Unify ``BaseDeepClassifierPyTorch`` and ``BaseDeepRegressorTorch`` to a common mixin adapter (:pr:`11171`) :user:`srupat`
* [ENH] Migrate gru & grufcn classifier from old ``_pytorch.py`` to new ``_base_torch.py`` interface (:pr:`11426`) :user:`srupat`
* [ENH] Migrate ConvTimeNet estimators to new PyTorch base interface (:pr:`11325`) :user:`srupat`
* [ENH] Migrate mvts_transformer classifier from old ``_pytorch.py`` to new ``_base_torch.py`` interface  (:pr:`11360`) :user:`srupat`
* [ENH] in classifiers and regressors, restrict ``pyts`` version to last working (:pr:`11674`) :user:`fkiraly`
* [ENH] Pretrain capability for ``BaseClassifier`` and ``BaseRegressor`` (:pr:`11596`) :user:`srupat`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add golden output regression test and fix router dtype for ``FalconTSTForecaster`` (:pr:`11337`) :user:`shivamkumxr`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] allow arbitrary str from ``torch.optim``, ``torch.nn`` and ``torch.optim.lr_scheduler`` in the pytorch base classes (:pr:`11151`) :user:`srupat`
* [ENH] fix ``_build_network`` signature in deep learning torch base classes (:pr:`10955`) :user:`srupat`
* [ENH] in ``DummyRegressor`` replace ``nested_univ`` with ``df-list`` / ``numpy3D`` (:pr:`11436`) :user:`shubham5080`
* [ENH] Unify ``BaseDeepClassifierPyTorch`` and ``BaseDeepRegressorTorch`` to a common mixin adapter (:pr:`11171`) :user:`srupat`
* [ENH] Migrate ConvTimeNet estimators to new PyTorch base interface (:pr:`11325`) :user:`srupat`
* [ENH] Pretrain capability for ``BaseClassifier`` and ``BaseRegressor`` (:pr:`11596`) :user:`srupat`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Add second parameter configuration for ``SupervisedIntervals`` (:pr:`11381`) :user:`amarjaleelbanbhan`
* [ENH] temporarily skip failing tests from 11495 (:pr:`11496`) :user:`fkiraly`
* [ENH] xfail ``test_catch22_wrapper_on_basic_motions`` due to change in feature calculation (:pr:`11669`) :user:`fkiraly`
* [ENH] Speed up ``KinematicFeatures`` row reductions (:pr:`11707`) :user:`dhruvgupta2109`

Test framework
^^^^^^^^^^^^^^

* [ENH] test that ``__all__`` of all sktime modules lists names of module attributes (:pr:`11418`) :user:`Me-Priyank`
* [ENH] remove stale test skips for eight estimators whose skipped tests pass (:pr:`11562`) :user:`shrohan2003`
* [ENH] soft dependency free second test parameter sets, remove ``test_get_test_params_coverage`` skips for 14 estimators (:pr:`11624`) :user:`shrohan2003`

Documentation
~~~~~~~~~~~~~
* [DOC] Fix links on "Community Showcase" page (:pr:`11268`) :user:`amotl`
* [DOC] make roadmap link also list closed roadmap issues (:pr:`11279`) :user:`fkiraly`
* [DOC] Add ``TimeSeriesAgglomerativeClustering`` usage example (:pr:`11380`) :user:`amarjaleelbanbhan`
* [DOC] minimal fix to docstring of ``run_test_module_changes`` (:pr:`11394`) :user:`fkiraly`
* [DOC] Fix typo in ``SFAFast`` docstring: "feature selectiona" → "feature selection" (:pr:`9585`) :user:`MayankSharma-2812`
* [DOC] Use integer ``fh`` shorthand in user guide and serialization docs (:pr:`11445`) :user:`aakash1552005`
* [DOC] minor improvements to ``load_basic_motions`` docstring (:pr:`11465`) :user:`fkiraly`
* [DOC] example in docstring of test transformer ``_TransformChangeNInstances`` (:pr:`11498`) :user:`fkiraly`
* [DOC] improve description of some values in ``category`` tag API reference (:pr:`11530`) :user:`fkiraly`
* [DOC] miscellaneous documentation improvements and changes (:pr:`11446`) :user:`fkiraly`
* [DOC] minor improvements for metrics API docs (:pr:`11642`) :user:`fkiraly`
* [DOC] Link developer installation card to contributor setup (:pr:`11664`) :user:`gthay`
* [DOC] CutoffSplitter - fix test window formula, add fold diagram (:pr:`11464`) :user:`7524yash7524`
* [DOC] Add usage example for ShapeletLearningClassifierPyts (:pr:`11678`) :user:`dhruvgupta2109`
* [DOC] fix dead links in docs, notebooks and docstrings (:pr:`11726`) :user:`markksantos`
* [DOC] use integer fh in transformations module docstrings (:pr:`11747`) :user:`kritikhatri`
* [DOC] use integer fh in utils, param_est, base and pipeline docstrings (:pr:`11760`) :user:`kritikhatri`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps-dev): Update sphinx-gallery requirement from ``<0.22.0`` to ``<0.23.0`` (:pr:`11266`) :user:`dependabot[bot]`
* [MNT] all-contributors update (:pr:`11303`) :user:`github-actions[bot]`
* [MNT] Update core dependency upper bounds - ``scikit-base<1.3.0`` and ``numba<0.69`` (:pr:`11391`) :user:`aryamanDutta`
* [MNT] raise ``skpro`` bound to ``skpro<2.17`` (:pr:`11396`) :user:`fkiraly`
* [MNT] add PragnyaKhandelwal to all-contributors (:pr:`10036`) :user:`PragnyaKhandelwal`
* [MNT] Bump ``github/codeql-action`` from ``4.38.1`` to ``4.38.3`` (:pr:`11466`) :user:`dependabot[bot]`
* [MNT] 1.3.0 deprecations - remove legacy benchmarking framework (:pr:`11545`) :user:`fkiraly`
* [MNT] Bump ``github/codeql-action`` from ``4.38.3`` to ``4.39.0`` (:pr:`11567`) :user:`dependabot[bot]`
* [MNT] all-contributors update (:pr:`11620`) :user:`github-actions[bot]`
* [MNT] updated the polars upper bound to ``<3.0`` to unblock CI (:pr:`11602`) :user:`Utkarshhs`
* [MNT] Bump ``github/codeql-action`` from ``4.39.0`` to ``4.39.1`` (:pr:`11641`) :user:`dependabot[bot]`
* [MNT] 1.3.0 deprecations - flip ``remember_data`` config to ``False`` in all objects (:pr:`11634`) :user:`fkiraly`
* [MNT] 1.3.0 deprecations - remove deprecated fixture aliases and test_fixture_deprecation_module (:pr:`11461`) :user:`Utkarshhs`
* [MNT] Remove legacy 1.3.0 coverage name-swapping hack in Pipeline (:pr:`11586`) :user:`Utkarshhs`
* [MNT] raise ``pandas`` bound to ``pandas<3.2.0`` (:pr:`11633`) :user:`fkiraly`
* [MNT] enable ``python 3.15`` and newest ``scikit-base``, ``skpro`` versions (:pr:`11373`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`11670`) :user:`github-actions[bot]`
* [MNT] migrate project.license to SPDX expression (PEP 639) (:pr:`11705`) :user:`kritikhatri`
* [MNT] add kritikhatri to all-contributors (:pr:`11724`) :user:`kritikhatri`
* [MNT] all-contributors update (:pr:`11741`) :user:`github-actions[bot]`
* [MNT] all-contributors update (:pr:`11433`) :user:`github-actions[bot]`
* [MNT] all-contributors update (:pr:`11515`) :user:`github-actions[bot]`
* [MNT] Add KrishChadha001 to all-contributors (:pr:`11744`) :user:`KrishChadha001`
* [MNT] Bump ``github/codeql-action`` from ``4.39.1`` to ``4.39.2`` (:pr:`11721`) :user:`dependabot[bot]`
* [MNT] Register Shubhaang Kataruka as sktime code contributor (:pr:`11612`) :user:`S-h-u-b-h-1`
* [MNT] remove outdated ``_contrib`` module (:pr:`11757`) :user:`fkiraly`
* [MNT] bump python lower bound to 3.11 (:pr:`11450`) :user:`yarnabrina`
* [MNT] 1.3.0 deprecations - Remove deprecated parallel parameters and bridge functions in GridSearch    (:pr:`11431`) :user:`Utkarshhs`
* [MNT] 1.3.0 deprecations and change actions (:pr:`11762`) :user:`fkiraly`

Fixes
~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix median metrics failing with list or tuple ``horizon_weight`` (:pr:`11370`) :user:`VividhDesign`
* [BUG] Fix ``TypeError`` in ``sktime.catalogues.classification`` star import (:pr:`11411`) :user:`KrishChadha001`
* [BUG] fix recently merged ``MeanBias`` (:pr:`11667`) :user:`fkiraly`
* [BUG] fix default ``evaluate_by_index`` of forecasting metrics crashing with ``sample_weight`` (:pr:`11702`) :user:`PragnyaKhandelwal`
* [BUG] Fix ``MeanSquaredError.evaluate_by_index`` returning wrong values for RMSE (:pr:`9575`) :user:`PredictiveManish`
* [BUG] Fix TheilU2 confusing broadcast error when len(y_train) < sp (:pr:`11731`) :user:`Dhruv-Kumar-Singh`
* [BUG] fix ``SquaredDistrLoss`` using ``log_pdf`` instead of ``pdf`` (:pr:`11750`) :user:`PragnyaKhandelwal`

Datatypes, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``nested_univ`` target dtype with ``pandas 3`` (:pr:`11444`) :user:`SumanGouda`
* [BUG] fix index levels in ``convert_Hierarchical_to_Panel`` (:pr:`11523`) :user:`PragnyaKhandelwal`

Forecasting
^^^^^^^^^^^

* [ENH] fix ``MCRecursiveProbaReductionForecaster`` use of ``self._cur_y`` and make its use in ``_get_expected_pred_idx`` explicit (:pr:`11386`) :user:`fkiraly`
* [BUG] fix ``predict_quantiles`` default from ``predict_interval`` mixing up variables for multivariate ``y`` (:pr:`11424`) :user:`VividhDesign`
* [BUG] fix compatibility of ``BaseProbaForecaster`` with new ``VectorizedDF`` (:pr:`11524`) :user:`fkiraly`
* [BUG] fit trend forecasters on time since the series start (:pr:`11520`) :user:`chetana1410`
* [BUG] fix ``T0Forecaster`` contract test failures (:pr:`11539`) :user:`KrishChadha001`
* [BUG] In ``ReconcilerForecaster``, fix residual calculation before forecaster update (:pr:`11644`) :user:`SumanGouda`
* [BUG] fix numerical instability of ``PolynomialTrendForecaster`` for large time stamps (:pr:`11472`) :user:`shrohan2003`
* [BUG] replace ``eval`` with ``getattr`` in vendored Chronos ``create_tokenizer`` (:pr:`11645`) :user:`Me-Priyank`
* [BUG] fix ``NormalHedgeEnsemble`` crash when no estimator has positive regret (:pr:`11428`) :user:`Viranshul-P`
* [BUG] treat non-finite scores as failed blueprints in AutoResearchForecaster (:pr:`11682`) :user:`RobKuebler`
* [BUG] fix ``AutoResearchForecaster`` update not updating ``best_forecaster_`` (:pr:`11686`) :user:`Vivek1106-04`
* [BUG] fix ``FlowStateForecaster`` fails estimator suite tests on MacOS (:pr:`11532`) :user:`KrishChadha001`
* [BUG] fix hypertrees forecaster with pandas3 (:pr:`11560`) :user:`RugvedBane`, :user:`PiyushKumar74110`
* [BUG] fix NaN and Inf detection logic in global pooling reduction forecasters (#11521) (:pr:`11701`) :user:`aakash1552005`
* [BUG] Preserve the MPS availability wrapper in PatchTST test parameters (:pr:`11723`) :user:`aryamanDutta`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``SyntaxError`` in ``BaseDetector.segments_to_change_points`` doctest (:pr:`9925`) :user:`direkkakkar319-ops`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``_build_network`` signature in deep learning torch base classes (:pr:`10955`) :user:`srupat`
* [BUG] fix ``CNTCClassifier`` custom objects method name for save/load (:pr:`10971`) :user:`srupat`
* [BUG] ``BaggingClassifier``: stop reseeding the process-global numpy RNG (:pr:`11307`) :user:`nikolas-sapa`
* [BUG] fix ``TEASER`` by replacing ``sklearn`` cross-validation with ``sktime``-native ``fit_predict_proba`` call (:pr:`11440`) :user:`fkiraly`
* [BUG] fix early classifier ``_state`` handling and add some missing doctest test skips (:pr:`11753`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] remove spurious ``decision_function`` from classification and clustering scenarios (:pr:`11442`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``SeasonalDummiesOneHot`` for quarterly, weekly and hourly data (:pr:`11183`) :user:`yash-sangwan`
* [BUG] fix multirocket first-order features computation (:pr:`11292`) :user:`leandrepi`
* [BUG] Fix ``Imputer._init_`` method in "forecaster" equality check (:pr:`11690`) :user:`Dhruv-Kumar-Singh`
* [BUG] Fix timestamp midpoints in ``TimeBinAggregate`` on ``pd.DateTimeIndex`` (:pr:`11737`) :user:`KrishChadha001`

Test framework
^^^^^^^^^^^^^^

* [BUG] remove spurious ``decision_function`` from classification and clustering scenarios (:pr:`11442`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`7524yash7524`,
:user:`aakash1552005`,
:user:`AbdulAliMamnun`,
:user:`amarjaleelbanbhan`,
:user:`amotl`,
:user:`aryamanDutta`,
:user:`chetana1410`,
:user:`Dhruv-Kumar-Singh`,
:user:`dhruvgupta2109`,
:user:`direkkakkar319-ops`,
:user:`Faakhir30`,
:user:`fkiraly`,
:user:`gthay`,
:user:`Harshdeep-creator`,
:user:`jgyasu`,
:user:`KrishChadha001`,
:user:`kritikhatri`,
:user:`leandrepi`,
:user:`markksantos`,
:user:`MayankSharma-2812`,
:user:`Me-Priyank`,
:user:`nahcol10`,
:user:`nikolas-sapa`,
:user:`Nischal1425`,
:user:`PiyushKumar74110`,
:user:`PragnyaKhandelwal`,
:user:`PredictiveManish`,
:user:`RobKuebler`,
:user:`S-h-u-b-h-1`,
:user:`saptadeep12`,
:user:`shivamkumxr`,
:user:`shrohan2003`,
:user:`shubham5080`,
:user:`srupat`,
:user:`SumanGouda`,
:user:`Utkarshhs`,
:user:`Viranshul-P`,
:user:`Vivek1106-04`,
:user:`VividhDesign`,
:user:`yarnabrina`,
:user:`yash-sangwan`,
:user:`yftx293`


Version 1.2.0 - 2026-09-22
--------------------------

Highlights
~~~~~~~~~~

* better memory management: smaller ``sktime`` package size, smaller estimator memory footprint (:pr:`10459`, :pr:`10892`) :user:`faakhir30`, :user:`fkiraly`
* ``pandas 3`` support (:pr:`11056`, :pr:`11153`) :user:`yash-sangwan`
* New foundation model forecasters: Tafsut, TimesFM3, TiRex-2, TFC-T0 (:pr:`10447`, :pr:`10786`, :pr:`10976`, :pr:`11053`) :user:`aryamanDutta`, :user:`hasanfaesal`, :user:`siddharth7113`, :user:`yash-sangwan`
* Recursive reduction using Monte-Carlo to probabilistic tabular regressors, ``MCRecursiveProbaReductionForecaster`` (:pr:`9242`) :user:`marrov`
* CRAN ``fable::ARIMA`` forecaster (via ``rpy2``) (:pr:`8641`) :user:`ericjb`
* interface to ``hypertrees-forecasting``: ``HyperTreeARForecaster`` (:pr:`11076`) :user:`oberoir080`
* forecasting ``evaluate`` utility now can run benchmarks for ``pretrain``-able forecasters (:pr:`10560`) :user:`jgyasu`
* new transformations: ``SavitzkyGolayTransformer``, ``HilbertTransformer``, and ``WaveletPacketTransformer`` (:pr:`10810`) :user:`ved197338`
* ``EventTPR``, ``MeanDetectionOffset`` and ``FalseAlarmRate`` for live event detection (:pr:`11197`) :user:`yash-sangwan`
* Hierarchical/agglomerative clustering for time series (:pr:`9187`) :user:`Muhammad-Rebaal`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``pandas 3.0.X`` is now supported by the ``sktime`` framework.
  The upper bound has been raised to ``<3.1``.
* ``numpy`` upper bounds have been updated to ``<2.6``.
* ``scikit-learn`` upper bounds have been updated to ``<1.10``.
* ``joblib`` upper bounds have been updated to ``<1.7``.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Registry and tags
^^^^^^^^^^^^^^^^^

* The ``craft`` utility for deserializing estimator specifications now has a ``safe`` argument which
  prevents arbitrary serialized code in the estimator definition.
  Only a restricted syntax with estimator names in ``sktime`` is allowed.

Forecasting
^^^^^^^^^^^

* From version 1.3.0, forecasters will no longer universally provide "refitting " ``update`` capability by default
  and as a consequence no longer store all data seen so far in ``self._y`` and/or ``self._X``.
  Forecasters with an available "update" mode can now be queried via the ``capability:update`` tag.
  To replicate the former default behaviour of "memorize all data and refit" in an upwards compatible way,
  users can use the ``UpdateRefitsEvery`` compositor from ``sktime.forecasting.stream``.
* In line with the forecaster update default change, from version 1.3.0, ``self._y`` and ``self._X`` will no longer store all data seen so far by default.
  Users who wish to retain the previous behavior in an upwards compatible way
  can set the config ``remember_data`` to ``True`` via the ``.set_config(remember_data=True)`` (prior to forecaster use).

On-board libraries
^^^^^^^^^^^^^^^^^^

* The ``tbats`` package is no longer maintained and has been vendored into ``sktime.libs``.
  The ``sktime`` vendor is also updated for compatibility with newest ``numpy`` and ``scikit-learn``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* From version 1.3.0, forecasters will no longer universally provide "refitting " ``update`` capability by default
  and as a consequence no longer store all data seen so far in ``self._y`` and/or ``self._X``.
  Forecasters with an available "update" mode can now be queried via the ``capability:update`` tag.
  To replicate the former default behaviour of "memorize all data and refit" in an upwards compatible way,
  users can use the ``UpdateRefitsEvery`` compositor from ``sktime.forecasting.stream``.
  In order to test future post-1.3.0 behaviour, users can set the config ``remember_data`` to ``False``,
  via the ``.set_config(remember_data=False)`` (prior to forecaster use).
* Deprecation of the ``capability:global_forecasting`` tag is complete, it has been removed entirely.
  Users should use the ``capability:pretrain`` tag instead.


Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] migrate ``sktime_version`` tag to ``_BaseTag`` class (:pr:`10805`, :pr:`10812`) :user:`Spicy-source`, :user:`Partharsid`
* [ENH] ensure ``sktime_version`` tag is set dynamically to ensure inclusion in object serialization (:pr:`10831`) :user:`fkiraly`
* [ENH] migrate ``skip-inverse-transform`` tag to ``_BaseTag`` class (:pr:`10811`) :user:`DebojitNath`
* [ENH] remove task and duplicate distribution_type from ESTIMATOR_TAG_REGISTER (:pr:`10859`) :user:`AanchalGupta1162`
* [ENH] migrate ``scitype:X`` tag to ``_BaseTag`` class (:pr:`10876`) :user:`AanchalGupta1162`
* [ENH] migrate ``symmetric`` tag to ``BaseTag`` class (:pr:`10847`) :user:`aryamanDutta`
* [ENH] migrate ``scitype:instancewise`` tag to ``_BaseTag`` class (:pr:`10886`) :user:`anupamkr1708`
* [ENH] migrate ``capability:multithreading`` tag to ``_BaseTag`` class (:pr:`10848`) :user:`wunianze666-netizen`
* [ENH] migrate ``split_type`` tag to ``_BaseTag`` class (:pr:`10937`) :user:`Valentino-source-dev`
* [ENH] migrate ``X-y-must-have-same-index`` from tuple to class based registry (:pr:`10981`) :user:`PiyushKumar74110`
* [ENH] "safe" mode in ``craft`` utility (:pr:`11086`) :user:`fkiraly`
* [ENH] migrate ``scitype:y`` tag from tuple to ``_BaseTag`` class (:pr:`10985`) :user:`gabrielemidulla`
* [ENH] make string coercion in ``scikit-learn`` adapter ``pandas 3`` compatible (:pr:`11137`) :user:`fkiraly`
* [ENH] remove leftover ``X-y-must-have-same-index`` tuple from ``ESTIMATOR_TAG_REGISTER`` (:pr:`11149`) :user:`shubham5080`
* [ENH] migrate ``test_get_test_params_coverage`` skips from ``_config`` to class tags (:pr:`11193`) :user:`Keykyrios`
* [ENH] migrate test skip lists to estimator tags (Task 2) (:pr:`10663`) :user:`sudo-muneeb`
* [ENH] centralize lookup module skip configs in ``registry``, and fix ``libs`` not skipped in ``sklearn`` estimator lookup (:pr:`11222`) :user:`fkiraly`
* [ENH] migrate ``test_doctest_examples`` skips from ``_config`` to class tags (:pr:`11221`) :user:`Me-Priyank`
* [ENH] use ``ME`` for monthly ``date_range`` in tests on ``pandas 2.2+`` (:pr:`11122`) :user:`yash-sangwan`
* [ENH] migrate ``remember_data`` tag to ``_BaseTag`` class (:pr:`11115`) :user:`KingLizard1020`
* [ENH] update ``scikit-learn`` ``_version_bridge`` to also deal with ``force_all_finite`` / ``ensure_all_finite`` rename (:pr:`11181`) :user:`fkiraly`
* [ENH] migrate ``learning_type`` tag to ``_BaseTag`` class (:pr:`10806`) :user:`Nikunjsaini07`
* [ENH] migrate ``split_hierarchical`` tag to ``_BaseTag`` class (:pr:`10935`) :user:`Valentino-source-dev`
* [ENH] migrate capability:missing_values:removes tag to class (:pr:`10909`) :user:`luziyi123448-gif`
* [ENH] migrate ``split_series_uses`` tag to ``_BaseTag`` class (:pr:`10938`) :user:`Valentino-source-dev`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] raise on incomplete benchmark spec instead of returning empty results (:pr:`10764`) :user:`yash-sangwan`
* [ENH] Adapt forecasting ``evaluate`` to the new ``pretrain`` API (global benchmarking) (:pr:`10560`) :user:`jgyasu`
* [ENH] Make ``BenchmarkingResults`` public (:pr:`10873`) :user:`jgyasu`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] use modern frequency aliases in dataset loaders (:pr:`11070`) :user:`yash-sangwan`

Datatypes, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] replace ``MTYPE_SOFT_DEPS`` and ``SCITYPE_REGISTER`` by programmatic lookup (:pr:`9812`) :user:`goyaladitya05`

Forecasting
^^^^^^^^^^^

* [ENH] golden output tests for ``MomentFMForecaster`` (:pr:`10685`) :user:`geetu040`
* [ENH] golden output tests for ``TotoForecaster`` (:pr:`10684`) :user:`geetu040`
* [ENH] golden output tests for ``Toto2Forecaster`` (:pr:`10683`) :user:`geetu040`
* [ENH] golden output tests for ``MOIRAIForecaster`` (:pr:`10686`) :user:`geetu040`
* [ENH] ``LagLlamaForecaster`` - add test registry reference to vendor library (:pr:`10719`) :user:`fkiraly`
* [ENH] golden output tests for ``HFTransformersForecaster`` (:pr:`10751`) :user:`geetu040`
* [ENH] ``MOIRAI`` Forecaster caching fixes (:pr:`10460`) :user:`vedantag17`
* [ENH] ``Toto`` forecaster: Pretrain addition and lazy load fixes (:pr:`10462`) :user:`vedantag17`
* [ENH] interface T0 forecaster from The Forecasting Company (:pr:`10447`) :user:`siddharth7113`
* [ENH] golden output tests for ``MantisForecaster`` (:pr:`10736`) :user:`geetu040`
* [ENH] Add ``padding_mask`` param to ``TinyTimeMixerForecaster`` to select padding-mask semantics (:pr:`10735`) :user:`geetu040`
* [ENH] Add second test parameter sets for  ``RandomIntervalClassifier``, ``DummyRegressor``, and ``StackingForecaster`` (:pr:`10785`) :user:`NAME-ASHWANIYADAV`
* [ENH] Add second test parameter sets for reduction forecasters (:pr:`10679`) :user:`NAME-ASHWANIYADAV`
* [ENH] add golden-output regression test for ``TimesFM2Forecaster`` (:pr:`10674`) :user:`Nischal1425`
* [ENH] Add dedicated ``_update`` method to ``Croston`` forecaster (:pr:`10819`) :user:`DebD-max`
* [ENH] CRAN ``fable::ARIMA`` forecaster (via ``rpy2``) (:pr:`8641`) :user:`ericjb`
* [ENH] Move ``DynamicFactor`` test skip to estimator tag (:pr:`10861`) :user:`LunarScoop`
* [ENH] Adapt forecasting ``evaluate`` to the new ``pretrain`` API (global benchmarking) (:pr:`10560`) :user:`jgyasu`
* [ENH] Add test parameter sets to estimators (:pr:`9527`) :user:`maarcosrmz`
* [ENH] ``ForecastingHorizon`` pandas 3 compatibility (:pr:`10868`) :user:`yash-sangwan`
* [ENH] golden output tests for ``LagLlamaForecaster`` (:pr:`10682`) :user:`geetu040`
* [ENH] minor fixes: replace deprecated internal import path, remove stray newlines in docstring (:pr:`10960`) :user:`fkiraly`
* [ENH] better isolation of ``CINNForecaster`` imports (:pr:`11001`) :user:`fkiraly`
* [ENH] better isolation of ``MomentFMForecaster`` imports (:pr:`11000`) :user:`fkiraly`
* [ENH] better isolation of ``PykanForecaster`` imports (:pr:`11039`) :user:`fkiraly`
* [ENH] better isolation of ``HFTransformersForecaster`` imports (:pr:`11038`) :user:`fkiraly`
* [ENH] golden output tests for ``WindFMForecaster`` (:pr:`11043`) :user:`AbdulAliMamnun`
* [ENH] ``TiRex2Forecaster`` interfacing the TiRex-2 foundation model (:pr:`10786`) :user:`yash-sangwan`
* [ENH] update deprecated frequency aliases in ``test_fh`` for ``pandas 3`` (:pr:`11056`) :user:`yash-sangwan`
* [ENH] Recursive reduction using Monte-Carlo to probabilistic tabular regressors, ``MCRecursiveProbaReductionForecaster`` (:pr:`9242`) :user:`marrov`
* [ENH] move ``HypertreeNetARForecaster`` to module and adds API reference (:pr:`11103`) :user:`fkiraly`
* [ENH] interface to ``hypertrees-forecasting``: ``HyperTreeARForecaster`` (:pr:`11076`) :user:`oberoir080`
* [ENH] use modern frequency aliases in tests (:pr:`11121`) :user:`yash-sangwan`
* [ENH] add ``scikit-learn`` bound to ``tbats`` forecasters, remove ``tbats`` from tutorials (:pr:`11113`) :user:`fkiraly`
* [ENH] Vendor ``tbats`` into ``sktime.libs`` and fix incompatibilities with newer ``numpy``, ``scipy``, ``scikit-learn`` (:pr:`11150`) :user:`DebojitNath`
* [ENH] ``pandas 3`` compatibility patches to estimators (:pr:`11153`) :user:`yash-sangwan`
* [ENH] replace no longer compatible ``scikit-learn`` ``make_pipeline`` with ``sktime`` ``make_pipeline`` in reducer tests (:pr:`11155`) :user:`fkiraly`
* [ENH] fix compatibility failures in ``test_reduce`` (:pr:`11189`) :user:`Ayushagrawal-cse`
* [ENH] remove cross-module imports in ``classification``, ``regression``, ``transformation``, and ``clustering`` modules (:pr:`11213`) :user:`fkiraly`
* [ENH] Removal of ``self._X`` and ``self._y`` from ``BaseForecaster`` (:pr:`10459`) :user:`Faakhir30`
* [ENH] remove ``tests:skip_all`` from ``SARIMAX`` and ``FreshPRINCE`` (:pr:`11233`) :user:`8rulerstar`
* [ENH] better isolation of soft dependencies in TimerS1 vendor module (:pr:`11224`) :user:`fkiraly`
* [ENH] TimesFM 3 multivariate foundation model forecaster (:pr:`10976`) :user:`hasanfaesal`
* [ENH] forecaster ``capability:update`` tag and dedicated API tests (:pr:`11247`) :user:`fkiraly`
* [ENH] ``pretrain`` support for ``TimeMoE`` foundation model (:pr:`11729`) :user:`faakhir30`
* [ENH] add missing license statement to ``libs.tbats`` vendor (:pr:`11157`) :user:`fkiraly`
* [ENH] fix ``tbats`` incompatibility with latest ``scikit-learn`` (:pr:`11165`) :user:`fathirramadhan-web`
* [ENH] add TBATS vendor tests (:pr:`11170`) :user:`PiyushKumar74110`
* [ENH] golden output tests for ``ChronosForecaster`` (:pr:`10692`) :user:`geetu040`
* [ENH] golden output tests for ``Moirai2Forecaster`` (:pr:`10687`) :user:`geetu040`
* [ENH] golden output tests for ``Chronos2Forecaster`` (:pr:`10677`) :user:`geetu040`
* [ENH] golden output tests for ``KronosForecaster`` (:pr:`10997`) :user:`dongwonmoon`
* [ENH] golden output tests for ``FlowStateForecaster`` (:pr:`11048`) :user:`AbdulAliMamnun`
* [ENH] golden output tests for ``PatchTSTForecaster`` (:pr:`10941`) :user:`Nischal1425`
* [ENH] consistent automatic CPU/GPU placement for foundation-model forecasters (:pr:`11167`) :user:`geetu040`
* [ENH] Tafsut foundation model forecaster (:pr:`11053`) :user:`aryamanDutta`
* [ENH] in ``AutoTS``, make silent ``verbose=-2`` parameter the default (:pr:`11263`) :user:`fkiraly`
* [ENH] add ``NeuralProphet`` soft dependency bound for ``pandas<3`` (:pr:`11259`) :user:`amarjaleelbanbhan`

Neural network layers and components
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] clean up soft dependency isolation patterns in ``networks`` module (:pr:`11088`) :user:`fkiraly`
* [ENH] Revert #11088 soft dependency isolation as it compromises pickleability, use ``_safe_import`` instead (:pr:`11231`) :user:`fkiraly`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Split ``param_est.stationarity._arch`` into separate estimator submodules (:pr:`10552`) :user:`NAME-ASHWANIYADAV`
* [ENH] Fix Singular matrix in ``ImpulseResponseFunction`` VECM tests (:pr:`10977`) :user:`DebojitNath`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add second test param sets for ``ElasticEnsemble``, ``DistFromAligner`` (:pr:`10815`) :user:`NAME-ASHWANIYADAV`
* [ENH] replace ``SubLOF`` in tests with dummy detectors (:pr:`11152`) :user:`fkiraly`
* [ENH] make ``SubLOF`` ``pandas 3`` compatible (:pr:`11136`, :pr:`11141`) :user:`fkiraly`, :user:`TayfurYldz`
* [ENH] ``EventTPR``, ``MeanDetectionOffset`` and ``FalseAlarmRate`` for live detection (:pr:`11197`) :user:`yash-sangwan`
* [ENH] remove ``detection.all`` based aliasing in ``detection`` root imports (:pr:`11261`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``FreshPRINCE`` classifier - unskip tests, fix tags (:pr:`10711`) :user:`fkiraly`
* [ENH] Add second test param sets for ``ElasticEnsemble``, ``DistFromAligner`` (:pr:`10815`) :user:`NAME-ASHWANIYADAV`
* [ENH] Add second test parameter sets for RandomIntervalClassifier, DummyRegressor, and StackingForecaster (:pr:`10785`) :user:`NAME-ASHWANIYADAV`
* [ENH] Add ``_get_keras_custom_objects`` method to base classifier classes for loading deep learning models involving custom layers (:pr:`10637`) :user:`srupat`
* [ENH] Torch-based FCN time series classifier and regressor (:pr:`9489`) :user:`kajal-jotwani`
* [ENH] Fix mutable default arguments in ``ConvTimeNet`` backbone (:pr:`10835`) :user:`Boubker10`
* [ENH] add testing tags to deep learning base classes so changes in them trigger tests in child classes (:pr:`10944`) :user:`fkiraly`
* [ENH] ``torch``-based CNTC time-series classifier and regressor (:pr:`10920`) :user:`srupat`
* [ENH] torch based ``cntc`` time series classifier and regressor (:pr:`9397`) :user:`fnhirwa`
* [ENH] Migrate WEASEL test skip config from ``tests._config`` to estimator tags (:pr:`10904`) :user:`JamesBoardman27`
* [ENH] Move ``MACNNClassifier`` test skip config to tags (:pr:`9814`) :user:`archittmittal`
* [ENH] Add doctest examples to deep learning classes (:pr:`10956`) :user:`srupat`
* [ENH] Add second test parameter set for ``SummaryClassifier``, ``SupervisedTimeSeriesForest`` (:pr:`10871`) :user:`Keykyrios`
* [ENH] clean up tags for deep learning classifiers and regressors (:pr:`10953`) :user:`fkiraly`
* [ENH] Add second test parameter sets for ``ContractableBOSS``, ``MUSE``, and ``WEASEL`` (:pr:`10934`) :user:`NAME-ASHWANIYADAV`
* [ENH] skip ``ConvTimeNetClassifier`` test failures on main until resolved (:pr:`11032`) :user:`fkiraly`
* [ENH] Add second test parameter sets for ``TSFreshClassifier`` (:pr:`10999`) :user:`oberoir080`
* [ENH] native grid search for ``TSCGridSearchCV`` and ``TSRGridSearchCV`` (:pr:`10818`) :user:`yash-sangwan`
* [ENH] Make LSTMFCN TensorFlow conv layers dynamic via filter_sizes and kernel_sizes (:pr:`11078`) :user:`nicolasdmolina`
* [ENH] ``pandas 3`` compatibility patches to estimators (:pr:`11153`) :user:`yash-sangwan`
* [ENH] add upper ``scikit-learn`` bound to ``ElasticEnsemble`` (:pr:`11154`) :user:`fkiraly`
* [ENH] add ``scikit-learn`` compatibility bound to ``TimeSeriesForestClassifier``, remove as test case (:pr:`11176`) :user:`fkiraly`
* [ENH] register ``TimeSeriesForestClassifier`` tests in tag (:pr:`11179`) :user:`fkiraly`
* [ENH] replace ``TimeSeriesForestClassifier`` in more second party tests (:pr:`11182`) :user:`fkiraly`
* [ENH] remove scikit-learn inheritance from ``TimeSeriesForestClassifier`` and ``TimeSeriesForestRegressor`` (:pr:`11178`) :user:`InnoxCodes`
* [ENH] further ``scikit-learn 1.8.X`` compatibility fixes (:pr:`11185`) :user:`fkiraly`
* [ENH] skip ``sktime`` in ``scikit-learn`` compatibility tests (:pr:`11186`) :user:`fkiraly`
* [ENH] add ``scikit-learn<1.8`` bounds to ``pyts`` estimators (:pr:`11210`) :user:`fkiraly`
* [ENH] remove cross-module imports in ``classification``, ``regression``, ``transformation``, and ``clustering`` modules (:pr:`11213`) :user:`fkiraly`
* [ENH] remove ``tests:skip_all`` from ``SARIMAX`` and ``FreshPRINCE`` (:pr:`11233`) :user:`8rulerstar`
* [ENH] ResNet network migration from tf to torch (:pr:`10762`) :user:`srupat`
* [ENH] Add ``_get_keras_custom_objects`` method to base classifier classes for loading deep learning models involving custom layers (:pr:`10637`) :user:`srupat`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Hierarchical/Agglomerative Clustering for Time Series (:pr:`9187`) :user:`Muhammad-Rebaal`
* [ENH] Add second test parameter set for ``TimeSeriesKMedoids`` (:pr:`10870`) :user:`Harshavardhan-28`
* [ENH] remove cross-module imports in ``classification``, ``regression``, ``transformation``, and ``clustering`` modules (:pr:`11213`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add second test parameter sets for RandomIntervalClassifier, DummyRegressor, and StackingForecaster (:pr:`10785`) :user:`NAME-ASHWANIYADAV`
* [BUG] Add ``_get_keras_custom_objects`` method to base classifier classes for loading deep learning models involving custom layers (:pr:`10637`) :user:`srupat`
* [ENH] restore test skips in ``CntcRegressor`` (:pr:`10875`) :user:`fkiraly`
* [ENH] Torch-based FCN time series classifier and regressor (:pr:`9489`) :user:`kajal-jotwani`
* [ENH] add testing tags to deep learning base classes so changes in them trigger tests in child classes (:pr:`10944`) :user:`fkiraly`
* [ENH] ``torch``-based CNTC time-series classifier and regressor (:pr:`10920`) :user:`srupat`
* [ENH] torch based ``cntc`` time series classifier and regressor (:pr:`9397`) :user:`fnhirwa`
* [ENH] Add doctest examples to deep learning classes (:pr:`10956`) :user:`srupat`
* [ENH] clean up tags for deep learning classifiers and regressors (:pr:`10953`) :user:`fkiraly`
* [ENH] native grid search for ``TSCGridSearchCV`` and ``TSRGridSearchCV`` (:pr:`10818`) :user:`yash-sangwan`
* [ENH] Make LSTMFCN TensorFlow conv layers dynamic via filter_sizes and kernel_sizes (:pr:`11078`) :user:`nicolasdmolina`
* [ENH] remove scikit-learn inheritance from ``TimeSeriesForestClassifier`` and ``TimeSeriesForestRegressor`` (:pr:`11178`) :user:`InnoxCodes`
* [ENH] remove cross-module imports in ``classification``, ``regression``, ``transformation``, and ``clustering`` modules (:pr:`11213`) :user:`fkiraly`
* [ENH] ResNet network migration from tf to torch (:pr:`10762`) :user:`srupat`

Transformations
^^^^^^^^^^^^^^^

* [ENH] ``ClaSPTransformer`` second test parameter set (:pr:`8868`) :user:`Udayan853`
* [ENH] address ``numpy.trapz`` deprecation and fix test tags in related estimators (:pr:`10727`) :user:`fkiraly`
* [ENH] Add second test parameter set for ``ClearSky`` (:pr:`10788`) :user:`coding-cosmos`
* [ENH] Migrate ``skip-inverse-transform`` tag to ``_BaseTag`` class (:pr:`10811`) :user:`DebojitNath`
* [ENH] Add second ``FeatureSelection`` test parameter set (:pr:`10232`) :user:`snoopuppy582`
* [ENH] Add ``SavitzkyGolayTransformer``, ``HilbertTransformer``, and ``WaveletPacketTransformer`` (:pr:`10810`) :user:`ved197338`
* [ENH] make ``FourierFeatures`` transformation compatible with ``pandas 3`` frequency aliases (:pr:`10895`) :user:`yash-sangwan`
* [ENH] make ``Imputer`` mean/median compatible with pandas 3 (:pr:`10924`) :user:`yash-sangwan`
* [ENH] Add unconditional ``HolidayFeatures`` test parameters (:pr:`11045`) :user:`Sharon-study`
* [ENH] make ``TimeSince`` tests ``pandas 3`` compatible (:pr:`11134`) :user:`fkiraly`
* [ENH] ``pandas 3`` compatibility patches to estimators (:pr:`11153`) :user:`yash-sangwan`
* [ENH] add ``scikit-learn<1.8`` bounds to ``pyts`` estimators (:pr:`11210`) :user:`fkiraly`
* [ENH] remove cross-module imports in ``classification``, ``regression``, ``transformation``, and ``clustering`` modules (:pr:`11213`) :user:`fkiraly`
* [ENH] Add second test parameter set for ``DilationMappingTransformer`` (:pr:`10657`) :user:`OfficialAbhinavSingh`
* [ENH] Add second test parameter sets for ``PAAlegacy``, ``SAXlegacy``, and ``Hidalgo`` (:pr:`10732`) :user:`NAME-ASHWANIYADAV`

Test framework
^^^^^^^^^^^^^^

* [ENH] Refactor test framework step 1: behaviour-preserving fixture rename (#10647) (:pr:`10661`) :user:`Faareh-Ahmed`, :user:`yash-sangwan`
* [ENH] Refactor test framework step 2: ``PackageConfig`` mixin and attribute alignment (#10647) (:pr:`10807`) :user:`yash-sangwan`
* [ENH] Refactor test framework step 3: inherit fixture engine from ``skbase`` (#10647) (:pr:`10862`) :user:`yash-sangwan`
* [ENH] Refactor test framework step 4: Inherit ``TestAllObjects`` and remove redundant test bodies (:pr:`11079`) :user:`yash-sangwan`
* [ENH] add test that all classes have docstrings and at least one doctest example (:pr:`10776`) :user:`fkiraly`
* [ENH] remove legacy ``EXCLUDE_ESTIMATORS`` mechanism from ``tests._config`` (:pr:`11208`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] fix links for pytorch-forecasting (:pr:`10689`) :user:`CloseChoice`
* [DOC] remove ARM troubleshooting section which is no longer applicable (:pr:`10694`) :user:`fkiraly`
* [DOC] fix minor formatting issue in the ``mlflow`` integration docstrings (:pr:`10777`) :user:`fkiraly`
* [DOC] add doctest example for ``DegreeDayFeatures`` (:pr:`10817`) :user:`chintam-dhanush`
* [DOC] Add doctest example for TimeSeriesDBSCAN (:pr:`10801`) :user:`Nikunjsaini07`
* [DOC] add usage example for Id transformer (:pr:`10787`) :user:`baremetaldevx86`
* [DOC] Add doctest example for Catch22Wrapper #10795 (:pr:`10799`) :user:`Nikunjsaini07`
* [DOC] add Python 3.14 to supported versions in get started guide (:pr:`10830`) :user:`AH64-dll`
* [DOC] add doctest examples for five classes (:pr:`10796`) :user:`baremetaldevx86`
* [DOC] fix ``DontUpdate`` docstring (:pr:`10834`) :user:`fkiraly`
* [DOC] add doctest examples for SlidingWindowSegmenter (:pr:`10836`) :user:`chintam-dhanush`
* [DOC] complete ``VAR`` docstring for ``method``, ``missing``, ``freq``, ``dates`` (:pr:`10698`) :user:`shivamlalakiya`
* [DOC] fix undocumented configs in various foundation models (:pr:`10630`) :user:`Faakhir30`
* [DOC] Fix broken links and typos in ``ConditionalDeseasonalizer`` docs (:pr:`10864`) :user:`CloseChoice`
* [DOC] Fix Outdated Dockerfile Example and Table in continuous_integration.rst (:pr:`10877`) :user:`JamesBoardman27`
* [DOC] fix broken links (:pr:`10865`) :user:`CloseChoice`
* [DOC] adds docstring example to PCATransformer (:pr:`10869`) :user:`pruthvipatill`
* [DOC] add doctest example for DirectedChamfer (#10782) (:pr:`10858`) :user:`Pragati5-DEBUG`
* [DOC] add doctest examples for DerivativeSlopeTransformer (:pr:`10827`) :user:`chintam-dhanush`
* [DOC] Move network parameter docs to class docstrings (LSTMFCN, InceptionTime) (:pr:`9521`) :user:`sabasiddique1`
* [DOC] Update links to contributor emoji key (:pr:`10884`) :user:`JamesBoardman27`
* [DOC] Fix FABBA docstring parameter names to match the actual signature (:pr:`10942`) :user:`godarrenw`
* [DOC] add doctest example for ``CutoffFhSplitter`` (:pr:`10939`) :user:`Valentino-source-dev`
* [DOC] Add missing randomness tags to forecasting template (:pr:`10889`) :user:`Siddhartha23i`
* [DOC] document ``property:randomness`` and ``capability:random_state`` in extension templates (:pr:`10908`) :user:`chala2001`
* [DOC] document estimator serialization format (:pr:`10596`) :user:`dannymaaz`
* [DOC] Update governance guidelines link in bug reporting documentation (:pr:`10913`) :user:`JamesBoardman27`
* [DOC] add doctest example for ``FittedParamExtractor`` (:pr:`10963`) :user:`OfficialAbhinavSingh`
* [DOC] fix capability:categorical_in_X tag description and incorrect tag defaults in tag registry (:pr:`10854`) :user:`siddharth7113`
* [DOC] add doctest example for ``SqueezeHierarchy`` (:pr:`11013`) :user:`chrisprown902-wq`
* [DOC] add doctest example for ``IgnoreX`` (:pr:`11034`) :user:`oberoir080`
* [DOC] Fix broken links in vendored fracdiff README (:pr:`11052`) :user:`blackorange-mega`
* [DOC] Add doctest example to ``SAXlegacy`` (:pr:`11066`) :user:`adan-shahid`
* [DOC] add doctest example for ``DistFromAligner`` (:pr:`11090`) :user:`LouisDeconinck`
* [DOC] add doctest example for ``MatrixProfileFeatures`` (:pr:`11109`) :user:`shubham5080`
* [DOC] update README in ``sktime.libs`` (:pr:`11160`) :user:`Ayushagrawal-cse`
* [DOC] add doctest example for ``SignatureKernel`` (:pr:`11130`) :user:`shubham5080`
* [DOC] add doctest examples for dummy catalogues (:pr:`11077`) :user:`HuzaifaAbdulRehman`
* [DOC] Add usage example to ``BoxCoxBiasAdjustedForecaster`` (:pr:`9429`) :user:`YadavAkash96`
* [DOC] add doctest example for ``SupervisedIntervals`` (:pr:`11205`) :user:`zelihaguven`
* [DOC] add docstring example to ``RBFForecaster`` (:pr:`11235`) :user:`fkiraly`
* [DOC] add doctest examples for ``TimeBinAggregate`` (:pr:`10826`) :user:`chintam-dhanush`
* [DOC] add doctest example for ``WindowSegmenter`` (:pr:`10863`) :user:`chintam-dhanush`
* [DOC] add ``capability:multivariate`` and ``capability:pairwise`` to docs (:pr:`10880`) :user:`AanchalGupta1162`
* [DOC] add docstring example for ``AutoTS`` forecaster (:pr:`11262`) :user:`fkiraly`
* [DOC] add doctest examples for detection cost functions (:pr:`10982`) :user:`jvsch`

Maintenance
~~~~~~~~~~~

* [MNT] Add CodeQL Analysis Workflow (:pr:`8406`) :user:`fkiraly`, :user:`andoriyaprashant`
* [MNT] add name to release tag check step for readability (:pr:`10708`) :user:`MGPOCKY`
* [MNT] all-contributors update (:pr:`10700`) :user:`github-actions[bot]`
* [MNT] version upgrade for upper bounds of deps: ``numpy<2.6``, ``scikit-base<1.2.0``, ``numba<0.67``, and some soft deps (:pr:`10723`) :user:`fkiraly`
* [MNT] deprecate the v1 benchmarking framework (#10464) (:pr:`10636`) :user:`yash-sangwan`
* [MNT] all-contributors update (:pr:`10820`) :user:`github-actions[bot]`
* [MNT] refactor test for compatibility with historical dependencies to matrix, add 2025 (:pr:`10823`) :user:`fkiraly`
* [MNT] fix minor bugs in the ``test.yml`` CI file (:pr:`10824`) :user:`fkiraly`
* [MNT] Update ``numba`` requirement from ``<0.67,>=0.53`` to ``>=0.53,<0.68`` (:pr:`10860`) :user:`dependabot[bot]`
* [MNT] all-contributors update (:pr:`10878`) :user:`github-actions[bot]`
* [MNT] remove extraneous material from package wheel (:pr:`10892`) :user:`fkiraly`
* [MNT] Trigger website docs on stable releases (:pr:`10638`) :user:`gthay`
* [MNT] all-contributors update (:pr:`10946`) :user:`github-actions[bot]`
* [MNT] remove unnecessary ``from future`` imports for defunct python 3.9 and lower versions (:pr:`11033`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`11042`) :user:`github-actions[bot]`
* [MNT] Dummy ``__init__.py`` to avoid test fails in the CI (:pr:`11075`) :user:`jgyasu`
* [MNT] Ensure ``skpro>=2`` in CI (:pr:`11081`) :user:`fkiraly`
* [MNT] fix ``skpro>=2`` in notebook dependencies (:pr:`11084`) :user:`PiyushKumar74110`
* [MNT] raise ``joblib`` bound to ``joblib<1.7`` (:pr:`11096`) :user:`fkiraly`
* [MNT] add historical 2026 snapshot for testing (:pr:`11114`) :user:`fkiraly`
* [MNT] core dependency upper bound monitor (:pr:`11095`) :user:`fkiraly`
* [MNT] Update ``skpro`` requirement from ``<2.15.0,>=2`` to ``>=2,<2.16.0`` (:pr:`11132`) :user:`dependabot[bot]`
* [MNT] do not cancel ``test-historical-deps`` all runs if one run fails (:pr:`11135`) :user:`fkiraly`
* [MNT] allow ``pandas 3`` (:pr:`9279`) :user:`fkiraly`
* [MNT] remove upper bounds from ``notebooks`` depset (:pr:`11158`) :user:`fkiraly`
* [MNT] Update ``pytest-randomly`` requirement from ``<4.2,>=3.15`` to ``>=3.15,<5.1`` (:pr:`11174`) :user:`dependabot[bot]`
* [MNT] raise ``scikit-learn`` bound to ``scikit-learn<1.10.0`` (:pr:`10726`) :user:`fkiraly`
* [MNT] update ``statsmodels`` upper bounds in ``pyproject.toml`` to ``statsmodels<0.16`` (:pr:`11112`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`11094`) :user:`github-actions[bot]`
* [MNT] all-contributors update (:pr:`11199`) :user:`github-actions[bot]`
* [MNT] Bump ``github/codeql-action`` from ``4.37.3`` to ``4.38.1`` (:pr:`10747`, :pr:`10775`, :pr:`10849`, :pr:`10890`, :pr:`11133`, :pr:`11241`) :user:`dependabot[bot]`
* [MNT] Preserve MPS wrapper metadata for PyTorch 2.14 (:pr:`11047`) :user:`PiyushKumar74110`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix unraised exceptions, minor logic and docstring issues (:pr:`9373`) :user:`Ashish-Kumar-Dash`
* [BUG] ignore ``scikit-learn`` / ``sktime`` conftest modules in ``scikit-learn`` estimator registry lookup (:pr:`11004`) :user:`geetu040`
* [BUG] in ``Pipeline``, fix ``Step._fetch_input_data`` leaking ``transformer_names`` across edge groups (``pandas 3``) (:pr:`11142`) :user:`felipebridge`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] make ``BaseObject.__eq__`` check the class, not just the params (:pr:`10781`) :user:`yash-sangwan`
* [BUG] ``mean_squared_log_error``: remove leftover debug print and stack trace (:pr:`10816`) :user:`AlejandroCoronadoN`

Forecasting
^^^^^^^^^^^

* [BUG] Pin ``scipy`` version for ``neuralprophet`` (:pr:`10738`) :user:`Faakhir30`
* [BUG] ``CiscoTSMForecaster`` ``predict_proba`` uses ``HistogramQPD`` (:pr:`10554`) :user:`Saswatsusmoy`
* [BUG] Fix ``CiscoTSMForecaster._predict_proba`` inconsistency using ``HistogramQPD`` (:pr:`10559`) :user:`AbiramiR-27`
* [BUG] Fix mutable default arguments in vendored LagLlama code (:pr:`10733`) :user:`Ridadata`
* [BUG] Fix ``SCINetForecaster`` test failure in ``test_predict_series_name_preserved`` (:pr:`10289`) :user:`dhairya-motta`
* [BUG] Fix unraised exceptions, minor logic and docstring issues (:pr:`9373`) :user:`Ashish-Kumar-Dash`
* [BUG] set ``capability:categorical_in_X`` to False for forecasters whose backend requires numeric X (:pr:`10855`) :user:`siddharth7113`
* [BUG] Fix ``NaiveVariance`` with forecasters raising ``NotImplementedError``, such as ``ExponentialSmoothing`` on ``statsmodels 0.15+`` (:pr:`10958`) :user:`aryamanDutta`
* [BUG] exclude non-finite scores from ``AutoResearchForecaster`` blueprint selection (:pr:`10965`) :user:`OfficialAbhinavSingh`
* [BUG] Fix ``random_state`` handling in ``statsmodels`` adapter (:pr:`10972`) :user:`aryamanDutta`
* [BUG] fix ``VARMAX`` and ``DynamicFactor`` failing with integer index on ``statsmodels 0.15`` (:pr:`11119`) :user:`Belagum`
* [BUG] fix Chronos-Bolt long prediction length (:pr:`11172`) :user:`Ayushagrawal-cse`
* [BUG] Greykite API conformance fixes (:pr:`10755`) :user:`Faakhir30`
* [BUG] Fix ``SquaringResiduals`` breaking on multi-step ``fh`` (:pr:`10740`) :user:`Faakhir30`
* [BUG] fix ``ARIMA`` and ``AutoARIMA`` out-of-sample prediction with ``statsmodels 0.15`` for unsupported indices (:pr:`11236`) :user:`mccool1010`
* [BUG] Mutable default argument in ``WindowWarp`` for LagLLama (:pr:`10097`) :user:`direkkakkar319-ops`
* [BUG] Disable ``capability:non_contiguous_X`` for ``SARIMAX`` (:pr:`10741`) :user:`Faakhir30`
* [BUG] Fix mutable defaults in LagLlama estimator (:pr:`10879`) :user:`tarundb2005-create`
* [BUG] Preserve pretrained ``PatchTSMixer`` configuration (:pr:`10921`) :user:`dhruvb2028`
* [BUG] fix off-by-one in ``PatchTST`` ``prediction_length`` derived from ``fh`` (:pr:`10940`) :user:`Nischal1425`
* [BUG] fix incorrect ``pd.Series`` ``_predict`` return name in ``_PytorchForecastingAdapter`` (:pr:`11253`) :user:`fkiraly`

Neural network layers and components
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix B006 mutable default args in convtimenet backbones (:pr:`10730`) :user:`WAHIB-EL-KHADIRI`
* [BUG] Fix mutable default arguments in ``ConvTimeNet`` backbone (:pr:`10835`) :user:`Boubker10`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] in ``DistFromAligner``, correct ``symmetric`` tag (:pr:`11110`) :user:`fkiraly`
* [BUG] ensure ``DistFromAligner`` treats ``symmetric`` property directly (:pr:`11108`) :user:`webzuweb`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Resolve bugs in the TapNet Tensorflow implementation (:pr:`9447`) :user:`srupat`
* [BUG] fix ``deepcopy`` of estimators using ``SeqSelfAttentionTorch`` (:pr:`10929`) :user:`srupat`
* [BUG] fix optimizer passed as an instance not being bound to the network in BaseDeepClassifierPytorch (:pr:`11035`) :user:`srupat`
* [BUG] remove moved ensemble classifiers from ``classification.compose.__all__`` (:pr:`11104`) :user:`Anai-Guo`
* [BUG] fix ``ConvTimeNetClassifier`` deepcopy and pickling failures (:pr:`11099`) :user:`adity1raut`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix typo in ``DistFromAligner._transform`` causing ``TypeError`` when ``X2`` is ``None`` (:pr:`10841`) :user:`NAME-ASHWANIYADAV`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix missing boolean negation in ``test_multioutput`` for TSR (:pr:`10809`) :user:`atikulmunna`, :user:`fkiraly`
* [BUG] Resolve bugs in the TapNet Tensorflow implementation (:pr:`9447`) :user:`srupat`
* [BUG] fix ``deepcopy`` of estimators using ``SeqSelfAttentionTorch`` (:pr:`10929`) :user:`srupat`
* [BUG] fix ``(batch, 1)`` output handling in ``BaseDeepRegressorTorch`` (:pr:`10932`) :user:`srupat`
* [BUG] fix ``ResNetRegressor`` broken ``__init__`` (:pr:`10949`) :user:`fkiraly`
* [BUG] Fix ``optimizer_kwargs`` silently ignored in ``BaseDeepRegressorTorch`` due to wrong guard condition (:pr:`10926`) :user:`srupat`

Transformations
^^^^^^^^^^^^^^^

* [BUG] reenable tests and fix tags for ``TSFreshFeatureExtractor`` (:pr:`10715`) :user:`fkiraly`
* [BUG] fix off-by-one in ``TimeBinAggregate`` ``bin_mid`` index (#10173) (:pr:`10214`) :user:`jbbqqf`
* [BUG] fix ``"bin_mid"`` index in ``TimeBinAggregate`` in integer case, add test coverage (:pr:`10175`) :user:`fkiraly`, :user:`Tharun-10Dragneel`
* [BUG] Fix: raise ``ValueError`` with correct message in ``RandomSamplesAugmenter`` (use f-string) (:pr:`11026`) :user:`PiyushKumar74110`
* [BUG] fix ``PeakTimeFeature`` on panel and hierarchical input (:pr:`10919`) :user:`Chetansahney`

Contributors
~~~~~~~~~~~~

:user:`8rulerstar`,
:user:`AanchalGupta1162`,
:user:`AbdulAliMamnun`,
:user:`AbiramiR-27`,
:user:`adan-shahid`,
:user:`adity1raut`,
:user:`AH64-dll`,
:user:`AlejandroCoronadoN`,
:user:`AlvaroBalbin`,
:user:`amarjaleelbanbhan`,
:user:`Anai-Guo`,
:user:`andoriyaprashant`,
:user:`anupamkr1708`,
:user:`archittmittal`,
:user:`aryamanDutta`,
:user:`Ashish-Kumar-Dash`,
:user:`Ayushagrawal-cse`,
:user:`baremetaldevx86`,
:user:`Belagum`,
:user:`blackorange-mega`,
:user:`Boubker10`,
:user:`chala2001`,
:user:`Chetansahney`,
:user:`chintam-dhanush`,
:user:`chrisprown902-wq`,
:user:`CloseChoice`,
:user:`coding-cosmos`,
:user:`dannymaaz`,
:user:`DebD-max`,
:user:`DebojitNath`,
:user:`dhairya-motta`,
:user:`dhruvb2028`,
:user:`direkkakkar319-ops`,
:user:`dongwonmoon`,
:user:`ericjb`,
:user:`Faakhir30`,
:user:`fathirramadhan-web`,
:user:`felipebridge`,
:user:`fkiraly`,
:user:`fnhirwa`,
:user:`gabrielemidulla`,
:user:`geetu040`,
:user:`godarrenw`,
:user:`goyaladitya05`,
:user:`gthay`,
:user:`Harshavardhan-28`,
:user:`hasanfaesal`,
:user:`hdimer`,
:user:`HuzaifaAbdulRehman`,
:user:`InnoxCodes`,
:user:`JamesBoardman27`,
:user:`jbbqqf`,
:user:`jgyasu`,
:user:`jvsch`,
:user:`kajal-jotwani`,
:user:`Keykyrios`,
:user:`KingLizard1020`,
:user:`LouisDeconinck`,
:user:`LunarScoop`,
:user:`luziyi123448-gif`,
:user:`maarcosrmz`,
:user:`marrov`,
:user:`mccool1010`,
:user:`Me-Priyank`,
:user:`MGPOCKY`,
:user:`Muhammad-Rebaal`,
:user:`NAME-ASHWANIYADAV`,
:user:`nicolasdmolina`,
:user:`Nikunjsaini07`,
:user:`Nischal1425`,
:user:`oberoir080`,
:user:`OfficialAbhinavSingh`,
:user:`Partharsid`,
:user:`PiyushKumar74110`,
:user:`Pragati5-DEBUG`,
:user:`pruthvipatill`,
:user:`Ridadata`,
:user:`RobKuebler`,
:user:`sabasiddique1`,
:user:`Saswatsusmoy`,
:user:`Sharon-study`,
:user:`shivamlalakiya`,
:user:`shubham5080`,
:user:`siddharth7113`,
:user:`Siddhartha23i`,
:user:`snoopuppy582`,
:user:`Spicy-source`,
:user:`srupat`,
:user:`sudo-muneeb`,
:user:`tarundb2005-create`,
:user:`TayfurYldz`,
:user:`Tharun-10Dragneel`,
:user:`Udayan853`,
:user:`Valentino-source-dev`,
:user:`ved197338`,
:user:`vedantag17`,
:user:`WAHIB-EL-KHADIRI`,
:user:`webzuweb`,
:user:`wunianze666-netizen`,
:user:`YadavAkash96`,
:user:`yash-sangwan`,
:user:`zelihaguven`


Version 1.1.0 - 2026-07-28
--------------------------

Minor release with scheduled deprecations and changes.

Users should note completed deprecations and consult notes below.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Estimator Tags for multiple estimator types
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* The deprecated ``ignores-exogeneous-X`` tag for forecasters has been removed.
  It has been replaced by ``capability:exogenous``.
  The logic of the tag is flipped, i.e., if ``capability:exogenous=True``,
  the estimator can handle exogenous variables.
  Users and maintainers of third party estimators should update their
  code and estimators to use the new tag.

* The deprecated ``univariate-only`` tag present in multiple estimator types has been removed.
  It has been renamed to ``capability:multivariate``,
  with boolean flip. If ``capability:multivariate=True``, the estimator
  can handle multivariate data.
  Users and maintainers of third party estimators
  should update their code and estimators to use the new tag.

* forecaster and transformation capability tags for exogenous variables and
  multivariate data,
  ``capability:exogenous`` and ``capability:multivariate``, replace the
  ``ignores-exogeneous-X`` and ``univariate-only`` tags, respectively.
  Values ``False`` and ``True`` map to ``True`` and ``False``, respectively.

Forecasters
^^^^^^^^^^^

* The deprecated ``scitype:y`` tag present in forecasters has been removed.
  It is renamed to ``capability:multivariate``.
  If ``capability:multivariate=True``, the estimator
  can handle multivariate data, if ``False``, it cannot.
  Values of the old tag map as follows onto the new tag:
  ``"univariate"`` maps onto ``False``, ``"multivariate"`` and ``"both"``
  map onto ``True``.

* The deprecated legacy API for global forecasting (``y`` in ``predict``) has been removed.
  Users should use the new global forecasting API through ``pretrain``.
  The ``capability:global_forecasting`` tag is deprecated and will be removed entirely
  in version 1.2.0; until then, access will raise a warning.
  Users should use the ``capability:pretrain`` tag instead.
  Tag queries will not be redirected due to simultaneous presence of both tags in versions prior.


Version 1.0.2 - 2026-07-26
--------------------------

Highlights
~~~~~~~~~~

* multiple foundation models for forecasting added:

  * Aurora multimodal foundation model forecaster (:pr:`10417`) :user:`Faakhir30`
  * Cisco TSFM forecaster (:pr:`10444`) :user:`vedantag17`
  * Falcon-X forecaster (:pr:`10430`) :user:`vedantag17`
  * MIRA medical time series foundation model (:pr:`10398`) :user:`Faakhir30`
  * Moirai 2.0 foundation model forecasters (:pr:`9678`, :pr:`10333`) :user:`ubermensch19`, :user:`vedantag17`
  * Thuml Sundial forecasting foundation model (:pr:`10428`) :user:`geetu040`
  * Toto-2.0 forecasting foundation model (:pr:`10385`) :user:`siddharth7113`
  * WindFM forecasting foundation model (:pr:`10384`) :user:`geetu040`

* Arps Decline Curve Analysis forecasters (:pr:`10258`) :user:`scuervo91`
* ``EvoForestTSWM`` transformer (frozen closed-form feature extractor) (:pr:`10458`) :user:`kayuksel`
* time series regression ``model_evaluation`` and ``RegressionBenchmark`` (:pr:`10409`) :user:`NAME-ASHWANIYADAV`
* results analyzers for v2 benchmarking (:pr:`10482`) :user:`yash-sangwan`
* ``MiniRocketMultivariateCython``, a Cython (numba-free) implementation of
  ``MiniRocketMultivariate`` with no JIT warmup, faster transform, and optional
  thread parallelism via ``n_jobs`` (:pr:`10425`)  :user:`sssilvar`
* ``HyperTreeNetARForecaster`` from ``hypertrees-forecasting`` (:pr:`10544`) :user:`aminehd`
* Chen & Yang (2004) forecast accuracy metrics (:pr:`9364`) :user:`michaelellis003`

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] point duplicative ``sktime.dependencies`` imports to ``scikit-base`` (:pr:`10405`) :user:`fkiraly`
* [ENH] exclude sktime.libs from estimator discovery (:pr:`10401`) :user:`Nischal1425`
* [ENH] remove cross-module imports - part 1 (:pr:`10512`) :user:`fkiraly`
* [ENH] replace generic raise Exception with specific ValueError in 9 locations (:pr:`10514`) :user:`vedhakoushik`
* [ENH] Add estimator checks for deepcopy support (:pr:`10497`) :user:`pyarchana`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Fault-tolerant benchmark runs (:pr:`10461`) :user:`jgyasu`
* [ENH] Crash-safe result storage and resuming for benchmarking experiments (:pr:`10297`) :user:`jgyasu`
* [ENH] results analzyers for v2 benchmarking (strategy pattern) (:pr:`10482`) :user:`yash-sangwan`
* [ENH] temporarily skip ``test_forecastingbenchmark_global_mode`` until fixed (:pr:`10570`) :user:`fkiraly`
* [ENH] regression ``model_evaluation`` and ``RegressionBenchmark`` (:pr:`10409`) :user:`NAME-ASHWANIYADAV`
* [ENH] remove ``benchmarking.test_base`` prior to deprecation of old framework (:pr:`10655`) :user:`fkiraly`
* [ENH] Chen & Yang (2004) forecast accuracy metrics (#8681) (:pr:`9364`) :user:`michaelellis003`

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [ENH] centralize supported distance-string registry in distances (:pr:`9555`) :user:`ziad-ashraf7`

Forecasting
^^^^^^^^^^^

* [ENH] Moirai 2.0 foundation model forecasters (:pr:`9678`) :user:`ubermensch19`
* [ENH] Moirai 2 foundation model forecasters (:pr:`10333`) :user:`vedantag17`
* [ENH] WindFM forecasting foundation model (:pr:`10384`) :user:`geetu040`
* [ENH] TimeLLM: remove ``trust_remote_code`` and other fixes (:pr:`10328`) :user:`geetu040`
* [ENH] update ``TinyTimeMixerForecaster`` with new model support, pretraining, and compatibility improvements (:pr:`10395`) :user:`geetu040`
* [ENH] preserve pretrain state during reset, without override of public methods (:pr:`10410`) :user:`SimonBlanke`
* [ENH] remove cross-module imports - part 2 (:pr:`10526`) :user:`fkiraly`
* [ENH] Toto-2.0 forecasting foundation model (Toto2Forecaster) (:pr:`10385`) :user:`siddharth7113`
* [ENH] ``Aurora`` multimodal foundation model forecaster (:pr:`10417`) :user:`Faakhir30`
* [ENH] ``Cisco TSFM`` forecaster  (:pr:`10444`) :user:`vedantag17`
* [ENH] ``MIRA`` medical time series foundation model for forecasting by Microsoft (:pr:`10398`) :user:`Faakhir30`
* [ENH] ``Momentfm`` caching and lazy load addition (:pr:`10494`) :user:`vedantag17`
* [ENH] rename ``timesfm2_forecaster`` module to ``timesfm2`` (:pr:`10539`) :user:`fkiraly`
* [ENH] minor improvements to ``DummyGlobalForecaster`` code (:pr:`10562`) :user:`fkiraly`
* [ENH] in ``test_forecastingbenchmark_global_mode``, replace soft dependent estimator with ``DummyGlobalForecaster`` (:pr:`10561`) :user:`fkiraly`
* [ENH] ``GreyKiteForecaster`` - clean up tags (:pr:`10571`) :user:`fkiraly`
* [ENH] Arps Decline Curve Analysis forecasters (:pr:`10258`) :user:`scuervo91`
* [ENH] ``Falcon-X`` Forecaster (:pr:`10430`) :user:`vedantag17`
* [ENH] interface to ``hypertrees-forecasting``: ``HyperTreeNetARForecaster`` (:pr:`10544`) :user:`aminehd`
* [ENH] add ``_predict_proba`` to Arps DCA forecasters via ``Empirical`` distribution (:pr:`10611`) :user:`Nischal1425`
* [ENH] second test parameter sets for ``OptionalPassthrough`` and ``DontUpdate`` (#3429) (:pr:`9816`) :user:`archittmittal`
* [ENH] expose exogenous variable support in ``TotoForecaster`` (:pr:`10421`) :user:`siddharth7113`
* [ENH] ``FlowState`` ``predict_proba`` using ``HistogramQPD`` (:pr:`10558`) :user:`loulanyue`
* [ENH] ``TimerS1Forecaster``: consistent ``predict_proba`` via ``HistogramQPD`` (:pr:`10577`) :user:`Solaris-star`
* [ENH] Moved ``SquaringResiduals`` skipped test from ``tests._config`` to estimator tags (:pr:`8907`) :user:`Abelarm`
* [ENH] temporarily skip faulty part of ``test_pred_int_tag`` (:pr:`9034`) :user:`fkiraly`
* [ENH] Thuml Sundial forecasting foundation model (:pr:`10428`) :user:`geetu040`
* [ENH] Deprecate global forecasting in ``flowstate`` forecaster (:pr:`10424`) :user:`Faakhir30`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Split ``param_est.seasonality`` module into one-estimator-per-file submodules (:pr:`10509`) :user:`fkiraly`
* [ENH] Move ``ARLagOrderSelector`` test skip config to estimator tags (:pr:`10443`) :user:`vortex-wq`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] remove cross-module imports - part 3 (:pr:`10524`) :user:`NAME-ASHWANIYADAV`
* [ENH] Move ``ClusterSegmenter`` test skip rule to estimator tag (:pr:`10199`) :user:`Kevin23-design`
* [ENH] Improve plotting change points (:pr:`9831`) :user:`stephanielees`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] add tests and proper documentation for refactored activation inputs in TSC and TSR (:pr:`10362`) :user:`Faakhir30`
* [ENH] ``TSPulse`` caching addition  (:pr:`10507`) :user:`vedantag17`
* [ENH] Added second test parameter to ``ColumnEnsembleClassifier`` (:pr:`7685`) :user:`AYUSH27112021`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Move ``MLPRegressor`` test skip config from ``tests._config`` to estimator tags (:pr:`10438`) :user:`gnanadeep256`
* [ENH] add tests and proper documentation for refactored activation inputs in TSC and TSR (:pr:`10362`) :user:`Faakhir30`
* [ENH] regression ``model_evaluation`` and ``RegressionBenchmark`` (:pr:`10409`) :user:`NAME-ASHWANIYADAV`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Add tests for dilation mapping transformer (:pr:`10423`) :user:`kumarshobhit`
* [ENH] ``MiniRocketMultivariateCython``, a numba-free Cython ``MiniRocket`` transform (:pr:`10425`) :user:`sssilvar`
* [ENH] ``EvoForestTSWM`` transformer (frozen closed-form feature extractor) (:pr:`10458`) :user:`kayuksel`
* [ENH] Add second test parameter set for ``PCATransformer`` (:pr:`10492`) :user:`narges-aibi`
* [ENH] Add second test parameter set for ``PAA`` (:pr:`10489`) :user:`narges-aibi`
* [ENH] add Test params to shapelet transform (:pr:`10470`) :user:`julian-fong`
* [ENH] Add second PAA test parameter set (:pr:`10231`) :user:`snoopuppy582`
* [ENH] Add second test parameter set for ``PlateauFinder`` (:pr:`10490`) :user:`narges-aibi`
* [ENH] Add second test parameter set for SlopeTransformer (:pr:`10575`) :user:`NAME-ASHWANIYADAV`
* [ENH] second test parameter sets for OptionalPassthrough and DontUpdate (#3429) (:pr:`9816`) :user:`archittmittal`
* [ENH] Add second test parameter set for MovingWindow (:pr:`9396`) :user:`Vbhatt03`
* [ENH] Add second test parameter set for PaddingTransformer (:pr:`10656`) :user:`OfficialAbhinavSingh`

Test framework
^^^^^^^^^^^^^^

* [ENH] add pytest check for cross-module imports between type-specific modules (:pr:`10479`) :user:`Nischal1425`
* [ENH] ``tests:specific`` tag and CI and run estimator-specific pytest modules from ``TestAllObjects`` in virtual machines (:pr:`10649`) :user:`fkiraly`
* [ENH] Add some ``tests:specific`` tags for VM-tested estimators with dedicated test modules (:pr:`10651`) :user:`Copilot`
* [ENH] Weekly spot test for forecasters integrity (:pr:`10365`) :user:`jgyasu`
* [ENH] Weekly spot test for classifiers integrity (:pr:`10367`) :user:`jgyasu`
* [ENH] Weekly spot test for transformers integrity (:pr:`10368`) :user:`jgyasu`

Documentation
~~~~~~~~~~~~~

* [DOC] Fix typo: forecasters horizon → forecasting horizon (:pr:`10406`) :user:`wali-reheman`
* [DOC] fix a number of broken links in API reference (:pr:`10436`) :user:`fkiraly`
* [DOC] fix make_forecasting_scorer func docstring (:pr:`9382`) :user:`adan-shahid`
* [DOC] clarify make_forecasting_scorer signature (:pr:`10435`) :user:`adrynalean`
* [DOC] fix incorrect data type in ``PanelGluontsPandas`` docstring (:pr:`10408`) :user:`harish885`
* [DOC] fix minor typo in ``AcorrLjungbox`` docstring (:pr:`10473`) :user:`fkiraly`
* [DOC] update developer documentation for estimators with cython dependency (:pr:`10471`) :user:`fkiraly`
* [DOC] update soft dependency management guide for developers to 1.0 patterns (:pr:`10472`) :user:`fkiraly`
* [DOC] add missing ``TiRexForeaster`` to API reference (:pr:`10505`) :user:`fkiraly`
* [DOC] fix docstrings of ``__post_init__`` (:pr:`10506`) :user:`fkiraly`
* [DOC] fix broken contributors hall of fame badge in README (:pr:`10547`) :user:`Nischal1425`
* [DOC] Document ``HierarchicalPolarsEager`` mtype (:pr:`10318`) :user:`AMBRA7592`
* [DOC] fix typo in ``fracdiff`` README (imcorporate → incorporate) (:pr:`9424`) :user:`Si-ra-kri`
* [DOC] document the cov parameter in BaseForecaster.predict_var (:pr:`10587`) :user:`SAY-5`
* [DOC] fix stale ``no-update_params`` description in add_task and evaluate (:pr:`10593`) :user:`Nischal1425`
* [DOC] fix formatting in augmenter docstrings (:pr:`10643`) :user:`fkiraly`
* [DOC] fix minor typos in tag registry (:pr:`10653`) :user:`fkiraly`
* [DOC] Add docstring examples to ``statsforecast`` forecasters (:pr:`9568`) :user:`Krishna21435`
* [DOC] Add missing import to WeightedEnsembleClassifier docstring example (:pr:`9453`) :user:`VenkateshHJoshi`
* [DOC] Fix docstring typos and formatting in igts.py and boxcox.py (:pr:`10079`) :user:`onkar717`
* [DOC] improve CNNClassifier parameter docstring formatting (:pr:`9427`) :user:`Si-ra-kri`
* [DOC] Add ``XAheli`` (Aheli Poddar) to all-contributors (:pr:`10521`) :user:`XAheli`
* [DOC] Fix docstrings and typos in benchmarking module (:pr:`10501`) :user:`NAME-ASHWANIYADAV`
* [DOC] Add Examples to StatsForecast adapter docstrings (:pr:`9567`) :user:`Krishna21435`

Maintenance
~~~~~~~~~~~

* [MNT] Fix pytest failures due to skip with fixture removal in 9.0 release (:pr:`10407`) :user:`jgyasu`
* [MNT] Update ``pytest`` requirement from ``<9.1,>=7.4`` to ``>=7.4,<9.2`` (:pr:`10414`) :user:`dependabot[bot]`
* [MNT] testing for R based estimators (:pr:`8909`) :user:`ericjb`, :user:`fkiraly`
* [MNT] Bump ``actions/checkout`` from ``6`` to ``7`` (:pr:`10431`) :user:`dependabot[bot]`
* [MNT] lint deprecated ``_contrib`` module (:pr:`10441`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`10499`) :user:`github-actions[bot]`
* [MNT] Update ``skpro`` requirement from ``<2.14.0,>=2`` to ``>=2,<2.15.0`` (:pr:`10513`) :user:`dependabot[bot]`
* [MNT] Update ``lightning`` requirement from ``<2.6,>=2.0`` to ``>=2.0,<2.7`` (:pr:`10257`) :user:`dependabot[bot]`
* [MNT] Update ``lightning`` requirement from ``<2.6,>=2.0`` to ``>=2.0,<2.7`` (:pr:`10525`) :user:`dependabot[bot]`
* [MNT] all-contributors update (:pr:`10527`) :user:`github-actions[bot]`
* [MNT] isolate ``torch`` in ``huggingface-hub`` ``PyTorchModelHubMixin`` imports (:pr:`10530`) :user:`fkiraly`
* [MNT] Bump ``actions/setup-node`` from ``6`` to ``7`` (:pr:`10546`) :user:`dependabot[bot]`
* [MNT] add ``numba`` dependency to ``notebooks`` test depset (:pr:`10553`) :user:`fkiraly`
* [MNT] Remove ``dorny`` 3rd party GHA and dead GHA workflows (:pr:`10556`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`10567`) :user:`github-actions[bot]`
* [MNT] Remove redundant test causing sporadic data download failures (:pr:`10565`) :user:`jgyasu`
* [MNT] Bump ``actions/setup-python`` from ``6`` to ``7`` (:pr:`10595`) :user:`dependabot[bot]`
* [MNT] add ``skpro`` to VM test depsets, remove ``skchange`` from ``binder`` depset (:pr:`10639`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`10646`) :user:`github-actions[bot]`
* [MNT] all-contributors update (:pr:`10437`) :user:`github-actions[bot]`
* [MNT] Enable ``HF_TOKEN`` in CI (:pr:`10465`) :user:`geetu040`

Fixes
~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Correct ``benchmark.add()``'s inconsistent API (:pr:`10463`) :user:`jgyasu`
* [BUG] Fix missing f-string in _SktimeRegistry.register warning (:pr:`10467`) :user:`NAME-ASHWANIYADAV`
* [BUG] Change per-forecast-step metric computation to aggregate over horizon in OWA (:pr:`10548`) :user:`jgyasu`
* [BUG] Fix ``BaseResults.save`` missing ``NotImplementedError`` raise (:pr:`10171`) :user:`Rishav23av`

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix invalid ``LTSFLinearForecaster`` spec in ``test_craft`` (:pr:`10515`) :user:`kumarshobhit`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix wrong converter registered for ``pd-long`` to ``nested_univ`` Panel conversion (:pr:`10181`) :user:`onkar717`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``pytorch-forecasting`` adapter ``predict`` with exogenous ``X`` (:pr:`10383`) :user:`Nischal1425`
* [BUG] Fix test errors for ``pytorch-forecasting`` estimators (:pr:`10415`) :user:`CloseChoice`
* [BUG] Solve the multiple failures in ``pytorch-forecasting`` forecasters (:pr:`10412`) :user:`Nischal1425`,  :user:`phoeenniixx`, :user:`CloseChoice`
* [BUG] fix parameter-dependent tags discarded before super().__init__() in foundation model forecasters (:pr:`10528`) :user:`kerimkarakan`
* [BUG] Preserve pretrained state across repeated ``fit`` calls (:pr:`10529`) :user:`SimonBlanke`
* [BUG] preliminary fix for incorrect setting of ``_pretrained_attrs`` in case ``__init__`` already sets fitted attrs (:pr:`10535`) :user:`fkiraly`
* [BUG] in ``ARCH``, fix constructor tag setting: move ``set_tags`` to after super call and add tests (:pr:`10613`) :user:`joshdunnlime`
* [BUG] fix context_length lookup for use_source_package Chronos-Bolt (:pr:`10594`) :user:`Nischal1425`
* [BUG] Align TinyTimeMixer padding masks with Granite-TSFM (:pr:`10627`) :user:`geetu040`
* [BUG] Guard ``MOIRAIForecaster`` vendored imports lazily (:pr:`10495`) :user:`kiwoongyoon`
* [BUG] fix ``SCINetForecaster`` pretrain test failures via smaller test params (:pr:`10496`) :user:`Nischal1425`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``KNeighborsTimeSeriesClassifier.neighbor`` failures (:pr:`8093`) :user:`Ankit-1204`

Transformations
^^^^^^^^^^^^^^^

* [BUG] Replace bitwise & with logical and in boolean validation logic (:pr:`10180`) :user:`onkar717`

Contributors
~~~~~~~~~~~~

:user:`Abelarm`,
:user:`adan-shahid`,
:user:`adrynalean`,
:user:`AMBRA7592`,
:user:`aminehd`,
:user:`Ankit-1204`,
:user:`archittmittal`,
:user:`AYUSH27112021`,
:user:`CloseChoice`,
:user:`Faakhir30`,
:user:`fkiraly`,
:user:`geetu040`,
:user:`gnanadeep256`,
:user:`harish885`,
:user:`jgyasu`,
:user:`joshdunnlime`,
:user:`julian-fong`,
:user:`kayuksel`,
:user:`kerimkarakan`,
:user:`Kevin23-design`,
:user:`kiwoongyoon`,
:user:`Krishna21435`,
:user:`kumarshobhit`,
:user:`loulanyue`,
:user:`michaelellis003`,
:user:`NAME-ASHWANIYADAV`,
:user:`narges-aibi`,
:user:`Nischal1425`,
:user:`OfficialAbhinavSingh`,
:user:`onkar717`,
:user:`phoeenniixx`,
:user:`pyarchana`,
:user:`Rishav23av`,
:user:`SAY-5`,
:user:`scuervo91`,
:user:`Si-ra-kri`,
:user:`siddharth7113`,
:user:`SimonBlanke`,
:user:`snoopuppy582`,
:user:`Solaris-star`,
:user:`sssilvar`,
:user:`stephanielees`,
:user:`ubermensch19`,
:user:`Vbhatt03`,
:user:`vedantag17`,
:user:`vedhakoushik`,
:user:`VenkateshHJoshi`,
:user:`vortex-wq`,
:user:`wali-reheman`,
:user:`XAheli`,
:user:`yash-sangwan`,
:user:`ziad-ashraf7`


Version 1.0.1 - 2026-06-11
--------------------------

Mini-release fixing readthedocs documentation build errors.


Version 1.0.0 - 2026-06-11
--------------------------

Major release with some breaking API improvements. Users and developers should consult
the changelog below for API changes.

Highlights
~~~~~~~~~~

* pretraining and global forecasting API for forecasters (:pr:`9056`) :user:`SimonBlanke`
* ``AutoResearchForecaster`` for agentic, data-driven improvement of forecasting pipelines
  (:pr:`9855`) :user:`benHeid`
* a large selection of additional state-of-art foundation models is now supported:
  Chronos2, FalconTST, Flowstate, Kronos, Lagllama, Mantis, MomentFM variants, PatchTSMixer,
  Timer, TSpulse, Bytedance Timer-S1, TimesFM 2
* API consistency and memory usage for foundation models has been substantially improved;
  compatible dependency ranges have been widened for many forecasters
* Time series classifiers and regressors have been migrated to full ``torch`` native implementations, :user:`Faakhir30` and others
* Benchmark catalogues, M-Forecasting Competition and TSC bakeoff Catalogues (:pr:`9246`, :pr:`9138`) :user:`jgyasu`
* Johansen cointegration and impulse-response functions for ARIMA class models
  (:pr:`9040`, :pr:`9217`) :user:`OldPatrick`
* ``tsfeatures`` and ``tsfel`` feature extraction transformers (:pr:`9082`, :pr:`9107`) :user:`Faakhir30`
* ``DegreeDayFeatures`` transformer for heating and cooling degree days (:pr:`9231`) :user:`zstinnett3`


Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sktime`` now requires ``scikit-base 1.0`` or higher.
* The dependency set ``all_extras`` has been substantially reduced. This no longer
  contains any estimator specific optional dependencies,
  only optional framework dependencies.
  Estimator specific dependencies are tracked in the ``python_dependencies`` tag,
  and should be installed from there on a by-estimator basis.
* ``numpy`` (core dependency) bounds have been updated to ``<2.5``
* ``pandas`` (core dependency) bounds have been updated to ``<3.0``
* ``scipy`` (core dependency) bounds have been updated to ``<2.0``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* the extension template for all estimators has been refined by adding methods
  ``__dynamic_tags__`` and ``__post_init__``. The constructor ``__init__`` is now
  reserved for setting ``__init__`` args to self only. Dynamic tags should be set in
  ``__dynamic_tags__`` only, and any other light initialization logic should be
  carried out in ``__post_init__`` or at the start of ``_fit``.
  For more details, extenders should consult the updated extension templates.

* new object type: ``"catalogue"``, with base class ``BaseCatalogue``. Catalogues
  contain collections of estimators, metrics, datasets, and/or any other type of
  object. They can be natively passed to the ``sktime`` benchmarking framework
  to set up pre-defined benchmarks with ease, e.g., estimators from the M4
  forecasting competition.

Forecasters
^^^^^^^^^^^

* passing an integer ``fh`` to forecasters is now interpreted as ``range(1, fh+1)``.
  For example, passing ``fh=3`` will forecast the next 3 periods, and is equivalent
  to passing ``fh=[1, 2, 3]``, or ``fh=range(1, 4)``.

* forecasters now possess a programmatic API point for pre-training, the ``pretrain``
  method. Global forecasters, indicated by the ``capability:pretrain`` tag,
  can be pre-trained via ``pretrain`` on global training data on which later no
  forecast is queried via ``predict``.
  All forecasters have ``pretrain``, but it is a no-op for those with
  ``capability:pretrain`` tag value ``False``.

* a new tag ``capability:non_contiguous_X`` has been introduced. This boolean tag
  describes whether a forecaster can handle non-contiguous future-known
  exogenous data ``X`` in ``predict``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

On-board libraries
^^^^^^^^^^^^^^^^^^

* The ``sktime.libs.pykalman`` module has been removed in favour of the ``pykalman``
  package, also maintained by GC.OS and the ``sktime`` team.
  Users of ``pykalman`` based estimators in ``sktime`` can continue to use them,
  and the estimator API itself will not change. However, users will need
  to install ``pykalman`` separately, as it is no longer included in ``sktime``.

Estimator Tags for multiple estimator types
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* The ``ignores-exogeneous-X`` tag for forecasters is replaced
  by ``capability:exogenous``.
  The logic of the tag is flipped, i.e., if ``capability:exogenous=True``,
  the estimator can handle exogenous variables.
  Users and maintainers of third party estimators should update their
  code and estimators to use the new tag.

* the ``univariate-only`` tag present in multiple estimator types is
  renamed to ``capability:multivariate``,
  with boolean flip. If ``capability:multivariate=True``, the estimator
  can handle multivariate data.
  Users and maintainers of third party estimators
  should update their code and estimators to use the new tag.

* forecaster and transformation capability tags for exogenous variables and
  multivariate data,
  ``capability:exogenous`` and ``capability:multivariate``, replace the
  ``ignores-exogeneous-X`` and ``univariate-only`` tags, respectively.
  Values ``False`` and ``True`` map to ``True`` and ``False``, respectively.
  The old tags are still aliased until 1.1.0, and a warning will be raised
  when accessing the old tags. From 1.1.0 onwards, an exception will be raised.

* Deprecated tags ``python_dependencies_alias`` and ``univariate-metric`` have now been removed.

Forecasters
^^^^^^^^^^^

* the ``scitype:y`` tag present in forecasters is
  renamed to ``capability:multivariate``.
  If ``capability:multivariate=True``, the estimator
  can handle multivariate data, if ``False``, it cannot.
  Values of the old tag map as follows onto the new tag:
  ``"univariate"`` maps onto ``False``, ``"multivariate"`` and ``"both"``
  map onto ``True``.
  Until 1.1.0, the old tag, ``scitype:y``, can still be used,
  but will emit a warning. From 1.1.0 onwards, an exception will be raised.
  Users and maintainers of third party estimators
  should update their code and estimators to use the new tag.

* the deprecated tag ``capability:pred_var`` has been removed.

Detectors
^^^^^^^^^

* the old estimator type ``series-annotator`` for specific detectors has been removed
  after deprecation period, and replaced by the umbrella tag ``detector``.

* all ``sktime`` estimators from the ``skchange`` package have been merged into
  ``sktime.detection`` proper, after cessation of maintenance by ``skchange`` as part of
  a separate package.

Module structure
^^^^^^^^^^^^^^^^

* ``detection`` and ``transformations`` module folder structure has been flattened,
  most estimators are now directly in a submodule of ``sktime.detection`` or
  ``sktime.transformations``. In particular, the modules
  ``sktime.transformations.series`` and ``sktime.transformations.panel`` no longer
  exist, instead users should import ``sktime.transformations.series.[module]`` directly
  from ``sktime.transformations.[module]``.
  The old import paths will still continue to work for until the last 1.X version.


Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``catalogues`` in sktime (:pr:`8749`) :user:`jgyasu`
* [ENH] make ``_safe_import`` robust against package import errors (:pr:`9193`) :user:`fkiraly`
* [ENH] ``craft`` deserialization utility can now also index ``scikit-learn`` estimators (:pr:`9228`) :user:`fkiraly`
* [ENH] Removed series-as-features module (:pr:`9519`) :user:`RecreationalMath`
* [ENH] Clean up exogenous capability tag references (:pr:`9254`) :user:`junaidaslam2006`
* [ENH] change dependency error in estimator ``__init__`` to warning (:pr:`9962`) :user:`fkiraly`
* [ENH] move dynamic tag setting to dedicated ``__dynamic_tags__`` method (:pr:`10140`) :user:`fkiraly`
* [ENH] remove old deprecated tag ``python_dependencies_alias`` (:pr:`10298`) :user:`fkiraly`
* [ENH] Add ``_check_estimator_deps`` to base classes missing soft dependency enforcement (:pr:`9805`) :user:`Deep-Axe`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``MeanSquaredLogarithmicError`` (MSLE) metric (:pr:`9140`) :user:`alphaleporus`
* [ENH] add extension templates for forecasting metrics (:pr:`9844`) :user:`NestroyMusoke`
* [ENH] Allow ``list``, and ``dict`` of estimators in ``benchmark.add`` (:pr:`9916`) :user:`jgyasu`
* [ENH] Overall Weighted Average (OWA) Score (:pr:`9111`) :user:`jgyasu`
* [ENH] moved ``PresplitFilesCV`` and ``SingleSplit`` to ``split`` module (:pr:`9519`) :user:`RecreationalMath`
* [ENH] Fix constructor dependency handling in catalogues (:pr:`10295`) :user:`fkiraly`
* [ENH] remove old deprecated tag ``univariate-metric`` (:pr:`10298`) :user:`fkiraly`
* [ENH] M4 Forecasting Competition Catalogue (:pr:`9246`) :user:`jgyasu`
* [ENH] TSC Bake Off 2017 Catalogue (:pr:`9138`) :user:`jgyasu`
* [ENH] Prevent dataset downloads in catalogue tests (:pr:`10324`) :user:`jgyasu`
* [ENH] Refactor ``BaseCatalogue`` (:pr:`10320`) :user:`jgyasu`

Forecasting
^^^^^^^^^^^

* [ENH] Fix ``capability:exogenous`` tags for FM forecasters (#8523) (:pr:`9163`) :user:`jdhruv555`
* [ENH] ``capability:non_contiguous_X`` tag and skip non-contiguous X tests for affected estimators (:pr:`9091`) :user:`EmanAbdelhaleem`
* [ENH] reduce forecaster coupling to ``self._y`` attribute - part 1 (:pr:`9195`) :user:`fkiraly`
* [ENH] ensure test data in ``test_update_with_exogenous`` is nonsingular (:pr:`9204`) :user:`fkiraly`
* [ENH] support for ``neuralforecast`` new versions (:pr:`8750`) :user:`thisisrick25`
* [ENH] Enable prediction intervals for ``AutoTS`` (:pr:`9203`) :user:`TenFinges`
* [ENH] remove "only multivariate" forecaster property (:pr:`8343`) :user:`fkiraly`
* [ENH] add missing ``capability:non_contiguous_X`` tags (:pr:`9213`) :user:`fkiraly`
* [ENH] Enable exogenous support for ``AutoTS`` (:pr:`9210`) :user:`TenFinges`
* [ENH] Make ``ForecastingOptunaSearchCV`` tests compatible without ``CmaEsSampler`` (:pr:`9269`) :user:`junaidaslam2006`
* [ENH] ``TransformedTargetForecaster.predict_proba``, via transformed distribution (#9287) (:pr:`9346`) :user:`xenonnn4w`
* [ENH] pretraining and global forecasting API for forecasters (:pr:`9056`) :user:`SimonBlanke`
* [ENH] ``xLSTM`` forecaster (:pr:`8575`) :user:`vedantag17`
* [ENH] add pretraining feature for pytorch-based forecasters (:pr:`9541`) :user:`SimonBlanke`
* [ENH] deprecate forecaster ``scitype:y`` tag in favour of ``capability:multivariate`` (:pr:`9212`) :user:`fkiraly`
* [ENH] skip ``StatsForecastMSTL`` testing on negative data with multiplicative seasonality (:pr:`9807`) :user:`fkiraly`
* [ENH] in forecasting tutorial, make ``pandas`` calls upwards compatible (:pr:`9820`) :user:`fkiraly`
* [ENH] Add second test param sets for Prophet forecaster (:pr:`8855`) :user:`piyushbiraje`
* [ENH] Chronos 2 foundation model forecaster (:pr:`9823`) :user:`priyanshuharshbodhi1`
* [ENH] update ``DummyGlobalForecaster`` tags to 1.0 (:pr:`9868`) :user:`fkiraly`
* [ENH] Lagllama forecaster (:pr:`9194`) :user:`pranavvp16`
* [ENH] fix ``optuna`` sampler fixtures in tests (:pr:`9771`) :user:`fkiraly`
* [ENH] Move ``StackingForecaster`` test skip from ``_config`` to estimator tags (:pr:`9975`) :user:`paramsureliya`
* [ENH] Move ``SquaringResiduals`` test skip rule to estimator tag (:pr:`9866`) :user:`Kevin23-design`
* [ENH] simplify ``IgnoreX`` ``__init__`` logic (:pr:`10094`) :user:`fkiraly`
* [ENH] remove deprecated cmaes sampler from ``optuna`` facing tests (:pr:`9216`) :user:`fkiraly`
* [ENH] ``TimerForecaster`` for zero-shot time series forecasting (:pr:`9744`) :user:`PewterZz`
* [ENH] use ``BaseForecaster`` direct inheritance for foundation model forecasters (:pr:`9276`) :user:`SimonBlanke`
* [ENH] move more forecaster code to ``__post_init__`` and ``__dynamic_tags__``. (:pr:`10146`) :user:`fkiraly`
* [ENH] reduce forecaster coupling to ``self._y`` attribute - part 2 (:pr:`9202`) :user:`fkiraly`
* [ENH] Allow FMs to handle unequal length hierarchical data (:pr:`10125`) :user:`jgyasu`
* [ENH] Timer: vendor architecture code into ``sktime.libs`` and fix deps (:pr:`10327`) :user:`geetu040`
* [ENH] declare ``statsmodels`` as soft dep of ``HCrystalBallAdapter`` (:pr:`10104`) :user:`kpal002`
* [ENH] add ``tests:vm`` tag to ``HCrystalBallAdapter`` (:pr:`10243`) :user:`fkiraly`
* [ENH] Unequal length TS test and tag for forecasters (:pr:`10078`) :user:`jgyasu`
* [ENH] ``pandas 3`` compatibility fixes (:pr:`9821`) :user:`fkiraly`
* [ENH] ``mantis`` forecaster (:pr:`10266`) :user:`vedantag17`
* [ENH] Add params count in ``_fit`` for ``_NeuralForecastAdapter`` (:pr:`8428`) :user:`Faakhir30`
* [ENH] Interface TSPulse for classification (:pr:`10278`) :user:`Faakhir30`
* [ENH] remove old deprecated tags ``univariate-metric`` (:pr:`10298`) :user:`fkiraly`
* [ENH] ``neuralprophet`` forecaster (:pr:`8348`) :user:`vedantag17`
* [ENH] uniformize forecasting tuner parameters and docstrings (:pr:`10247`) :user:`fkiraly`
* [ENH] TimesFM 2.x forecasting foundation models (:pr:`10291`) :user:`geetu040`
* [ENH] Bytedance Timer-S1 forecasting foundation model (:pr:`10315`) :user:`geetu040`
* [ENH] temporarily skip failing test for ``BoxCoxBiasAdjustedForecaster`` (:pr:`10338`) :user:`fkiraly`
* [ENH] remove ``_forecaster`` suffixes in ``forecasting`` submodules (:pr:`10337`) :user:`fkiraly`
* [ENH] Update ``HFTransformersForecaster`` tags and docstring (:pr:`10355`) :user:`fkiraly`
* [ENH] fix deprecated import in ``test_hf_transformers_forecaster.py`` (:pr:`10369`) :user:`fkiraly`
* [ENH] ``AutoResearchForecaster`` - agentic improvement of forecaster blueprint (:pr:`9855`) :user:`benHeid`
* [ENH] FalconTST forecasting foundation model (:pr:`10361`) :user:`geetu040`
* [ENH] Kronos forecasting foundation model (:pr:`10347`) :user:`geetu040`
* [ENH] deduplicate ``ARIMA`` test skips (:pr:`10372`) :user:`fkiraly`
* [ENH] Flowstate forecasting foundation model by IBM (:pr:`10329`) :user:`Faakhir30`
* [ENH] PatchTSMixer Forecaster by IBM (:pr:`10330`) :user:`Faakhir30`
* [ENH] passing ``fh: int`` to forecast ``range(1, fh + 1)`` (:pr:`10378`) :user:`fkiraly`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Johansen cointegration (:pr:`9040`) :user:`OldPatrick`
* [ENH] Impulse Response Function/Parameters for Uni/Multivariate Time-Series (:pr:`9217`) :user:`OldPatrick`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] in ``AlignerDTW`` and ``AlignerDTWfromDist``, add check for incorrect ``dtw`` package installation (:pr:`9214`) :user:`DCchoudhury15`
* [ENH] ``momentfm`` time series anomaly detection foundation model (:pr:`9500`) :user:`Faakhir30`
* [ENH] remove redundant code in ``BaseDetector.__init__`` (:pr:`9963`) :user:`fkiraly`
* [ENH] Offline univariate Hampel filter detector (:pr:`9888`) :user:`SpitFire19`
* [ENH] remove deprecated ``scipy`` Kulsinski distance from tests (:pr:`10191`, :pr:`10252`) :user:`direkkakkar319-ops`
* [ENH] Natively merge ``skchange`` core detection algorithms (#9636) (:pr:`9719`) :user:`yash-sangwan`
* [ENH] add change conditional test skips to new tests in ``detection`` module (:pr:`10359`) :user:`fkiraly`
* [ENH] ``tspulse`` for anomaly detection (:pr:`10308`) :user:`Faakhir30`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Hidden layer droput uniformization in the deep learning models (:pr:`9109`) :user:`abhimanyudalal1`
* [ENH] Expose dropout parameters in ``CNTCNetwork`` and ``TapNetNetwork`` (:pr:`9208`) :user:`xenonnn4w`
* [ENH] torch based MCDCNN regressor and classifier  (:pr:`9232`) :user:`Faakhir30`
* [ENH] torch based MLP classifier (:pr:`9042`) :user:`RecreationalMath`
* [ENH] torch based LSTMFCN regressor and classifier (:pr:`9298`) :user:`Faakhir30`
* [ENH] torch based ``InceptionTime`` regressor and classifier#9305 (:pr:`9314`) :user:`Faakhir30`
* [ENH] Implement torch based tapnet time series classifier and regressor (:pr:`9412`) :user:`srupat`
* [ENH] Make conv layers dynamic in ``MCDCNNClassifierTorch`` and ``MCDCNNRegressorTorch`` (:pr:`9342`) :user:`Faakhir30`
* [ENH] Make MLP TensorFlow layers dynamic via ``n_layers`` and ``hidden_dim`` params (:pr:`9607`) :user:`varun-kht`
* [ENH] Make FCN TensorFlow layers dynamic via ``n_layers``, ``filter_sizes``, and ``kernel_sizes`` (:pr:`9618`) :user:`varun-kht`
* [ENH] Implement ConvTran deep learning estimator for classification and regression in PyTorch (:pr:`9550`) :user:`srupat`
* [ENH] replace 1 bare except clauses with except Exception (:pr:`9502`) :user:`haosenwang1018`
* [ENH] torch based ``InceptionTime`` regressor and classifier#9305 (:pr:`9314`) :user:`Faakhir30`
* [ENH] Remove ``X.shape`` checking, single labeled data warnings from TSC and TSR end estimators. (:pr:`9450`) :user:`Faakhir30`
* [ENH] Refactor instantiation and validation of activations in torch models (:pr:`9622`) :user:`Faakhir30`
* [ENH] in ``torch`` based TSC and TSR, add support for evaluation metrics from ``torchmetrics`` (:pr:`9390`) :user:`Faakhir30`
* [ENH] Move SimpleRNNClassifier test skip config to tags (:pr:`9559`) :user:`Spandan-Mishra`
* [ENH] Move MCDCNNClassifier test skip config to estimator tags (:pr:`9813`) :user:`archittmittal`
* [ENH] torch based ``MACNN`` regressor and classifier (:pr:`9305`) :user:`Faakhir30`
* [ENH] torch based CNN regressor and classifier (:pr:`9330`) :user:`Faakhir30`
* [ENH] ``mantis`` classifier foundational model  (:pr:`10282`) :user:`vedantag17`
* [ENH] TSC Bake Off 2017 Catalogue (:pr:`9138`) :user:`jgyasu`
* [ENH] in ``torch`` based TSC and TSR, add support for evaluation metrics from ``torchmetrics`` (:pr:`9390`) :user:`Faakhir30`
* [ENH] Complete stale 0.41.0 deprecations for CNN/RNN activation defaults (:pr:`10207`) :user:`onkar717`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] add second parameter set for ``TimeSeriesKernelKMeans`` (:pr:`9960`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] torch based RNN regressor (:pr:`9013`) :user:`RecreationalMath`
* [ENH] Hidden layer droput uniformization in the deep learning models (:pr:`9109`) :user:`abhimanyudalal1`
* [ENH] Expose dropout parameters in CNTCNetwork and TapNetNetwork  (:pr:`9208`) :user:`xenonnn4w`
* [ENH] torch based MCDCNN regressor and classifier  (:pr:`9232`) :user:`Faakhir30`
* [ENH] torch based LSTMFCN regressor and classifier (:pr:`9298`) :user:`Faakhir30`
* [ENH] torch based ``InceptionTime`` regressor and classifier#9305 (:pr:`9314`) :user:`Faakhir30`
* [ENH] torch based MLP regressor (:pr:`9223`) :user:`Faakhir30`
* [ENH] Make conv layers dynamic in ``MCDCNNClassifierTorch`` and ``MCDCNNRegressorTorch`` (:pr:`9342`) :user:`Faakhir30`
* [ENH] Make MLP TensorFlow layers dynamic via ``n_layers`` and ``hidden_dim`` params (:pr:`9607`) :user:`varun-kht`
* [ENH] Make FCN TensorFlow layers dynamic via ``n_layers``, ``filter_sizes``, and ``kernel_sizes`` (:pr:`9618`) :user:`varun-kht`
* [ENH] Implement ConvTran deep learning estimator for classification and regression in PyTorch (:pr:`9550`) :user:`srupat`
* [ENH] replace 1 bare except clauses with except Exception (:pr:`9502`) :user:`haosenwang1018`
* [ENH] torch based ``InceptionTime`` regressor and classifier#9305 (:pr:`9314`) :user:`Faakhir30`
* [ENH] Remove ``X.shape`` checking, single labeled data warnings from TSC and TSR end estimators. (:pr:`9450`) :user:`Faakhir30`
* [ENH] Refactor instantiation and validation of activations in torch models (:pr:`9622`) :user:`Faakhir30`
* [ENH] in ``torch`` based TSC and TSR, add support for evaluation metrics from ``torchmetrics`` (:pr:`9390`) :user:`Faakhir30`
* [ENH] Implement torch based tapnet time series classifier and regressor (:pr:`9412`) :user:`srupat`
* [ENH] torch based ``MACNN`` regressor and classifier (:pr:`9305`) :user:`Faakhir30`
* [ENH] torch based CNN regressor and classifier (:pr:`9330`) :user:`Faakhir30`
* [ENH] in ``torch`` based TSC and TSR, add support for evaluation metrics from ``torchmetrics`` (:pr:`9390`) :user:`Faakhir30`
* [ENH] Complete stale 0.41.0 deprecations for CNN/RNN activation defaults (:pr:`10207`) :user:`onkar717`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Allow ColumnwiseTransformer to work directly with sklearn transformers using TabularToSeriesAdaptor (:pr:`9132`) :user:`crocmons`
* [ENH] ``tsfel`` feature extraction transformer (:pr:`9082`) :user:`Faakhir30`
* [ENH] ``tsfeatures`` feature extraction transformer (:pr:`9107`) :user:`Faakhir30`
* [ENH] ``DegreeDayFeatures`` transformer for heating and cooling degree days (:pr:`9231`) :user:`zstinnett3`
* [ENH] Move  ``RandomIntervalSegmenter`` test skip config to tags (:pr:`9313`) :user:`Mohit25f101`
* [ENH] In ``WindowSummarizer``, replaced deprecated ``pandas`` ``grouper`` with keys (:pr:`9367`) :user:`marrov`, :user:`adan-shahid`
* [ENH] Remove deprecated ``ColumnTransformer`` (:pr:`9979`) :user:`fkiraly`
* [ENH] remove stale ``RowTransformer`` entries from test config (:pr:`10129`) :user:`Giggitycountless`
* [ENH] remove upper ``numpy`` bound in ``MatrixProfileTransformer`` and address segmentation faults (:pr:`10339`) :user:`CloseChoice`
* [ENH] Flatten ``transformations`` module (:pr:`10371`, :pr:`10168`) :user:`fkiraly`, :user:`CloseChoice`

Test framework
^^^^^^^^^^^^^^

* [ENH] estimator tag for extra testing dependencies (:pr:`9207`) :user:`fkiraly`
* [ENH] Prevent shell injection in ``sktime/utils/git_diff.py`` (:pr:`9616`) :user:`Ironankit525`
* [ENH] update ``test_run_test_for_class`` to take into account VM-only tests (:pr:`9836`) :user:`fkiraly`
* [ENH] update ``test_run_test_for_class`` to take into account VM-only tests - part 2 (:pr:`9865`) :user:`fkiraly`
* [ENH] Add ``tests:vm`` to pytorch estimators base layer (:pr:`9542`) :user:`Faakhir30`

Utilities and plotting
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] simplify ``show_versions`` by removing alias handling (:pr:`10356`) :user:`fkiraly`
* [ENH] make ``show_versions`` normalization proof, e.g., for ``huggingface-hub`` (:pr:`10364`) :user:`fkiraly`

On-board libraries - ``fracdiff``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] complete deprecation of ``fdiff(mode="full")`` - replace ``DeprecationWarning`` with ``ValueError`` (:pr:`9662`) :user:`PewterZz`

Documentation
~~~~~~~~~~~~~

* [DOC] Fix broken ``pytorch_forecasting`` documentation references (:pr:`8923`) :user:`G26karthik`
* [DOC] callbacks missing in the docstring of some deep learning models (:pr:`9160`) :user:`Aniketsy`
* [DOC] add missing callbacks to ``FCNClassifier`` docstring (:pr:`9183`) :user:`12jaspreetsingh`
* [DOC] correct typo 'occurence' to 'occurrence' (:pr:`9339`) :user:`thecaptain789`
* [DOC] correct typo 'neccessary' to 'necessary' (:pr:`9349`) :user:`thecaptain789`
* [DOC] Typo fixes and docstring cleanup in clustering and distances (:pr:`9670`) :user:`Gautam-Bharadwaj`
* [DOC] fix typo: remove duplicate 'to' in docstring (:pr:`9683`) :user:`AyushI7G`
* [DOC] Programmatic list of estimator types in the documentation (:pr:`9647`) :user:`purvanshjoshi`
* [DOC] Added an explanatory note before deprecation examples (:pr:`9061`) :user:`RecreationalMath`
* [DOC] Fixed Docs and broken hyperlinks  (:pr:`9445`) :user:`gun29may`
* [DOC] improve programmatic list of estimator types in API reference (:pr:`9774`) :user:`neharoy3`
* [DOC] Fix np.darray typo to np.ndarray in docs and comments (:pr:`9826`) :user:`Saloni-0465`
* [DOC] Fix typos in docstrings and comments (:pr:`9673`) :user:`Ask-812`
* [DOC] Fix typo in forecasting notebook (choic → choice) (:pr:`9987`) :user:`R2-STAR`
* [DOC] improve formatting in ``BaseForecaster`` docstrings (:pr:`10047`) :user:`fkiraly`
* [DOC] shorten ``KalmanFilterTransformerSIMD`` to remove ``pykalman`` dependency (:pr:`10057`) :user:`fkiraly`
* [DOC] Fix documented default value of ``error_score`` parameter in forecasting benchmark (:pr:`10062`) :user:`benHeid`
* [DOC] Fix "to to" double-word typo in docstrings (:pr:`10077`) :user:`direkkakkar319-ops`
* [DOC] improve ``DirectReductionForecaster`` docstring (:pr:`10091`) :user:`fkiraly`
* [DOC] improved docstring for ``craft``, ``deps``, and ``imports`` serialization utilities (:pr:`9261`) :user:`fkiraly`
* [DOC] Skip fit and predict in doc example of ``Prophetverse`` and ``HierarchicalProphet`` (:pr:`10172`) :user:`jgyasu`
* [DOC] clarify ``_post_init__`` contract w.r.t. memory and compute heavy operations (:pr:`10188`) :user:`fkiraly`
* [DOC] Fix incorrect reference in SlidingWindowSplitter docstring (:pr:`9825`) :user:`Saloni-0465`
* [DOC] Document ``__dynamic_tags__`` constructor method in extension templates (:pr:`10296`) :user:`fkiraly`
* [DOC] ``ForecastingRandomizedSearchCV`` usage example in docstring (:pr:`10294`) :user:`SajeelHussain`
* [DOC] ForecastingGridSearchCV Examples indentation fix in docstring (:pr:`10303`) :user:`SajeelHussain`
* [DOC] add mentions of python 3.14 in missing documentation locations (:pr:`10317`) :user:`fkiraly`
* [DOC] in developer contribution guide, update documentation on pull request stacking (:pr:`10304`) :user:`fkiraly`
* [DOC] Fix WDTW docstring typo (:pr:`10331`) :user:`Saloni-0465`
* [DOC] clarify ``TemporalTrainTestSplitter`` docstring (:pr:`10341`) :user:`adrynalean`
* [DOC] Make spelling consistent: "exogeneous" to "exogenous" (:pr:`10135`) :user:`direkkakkar319-ops`

Maintenance
~~~~~~~~~~~

* [MNT] add vm estimators to test-all workflow (:pr:`9112`) :user:`neha222222`
* Bump ``actions/download-artifact`` from ``6`` to ``7`` (:pr:`9167`) :user:`dependabot[bot]`
* Bump ``actions/upload-artifact`` from ``5`` to ``6`` (:pr:`9168`) :user:`dependabot[bot]`
* [MNT] bound ``torch<2.6`` (:pr:`9171`) :user:`fkiraly`
* [MNT] CI step with pinned dependencies in August 2024 (:pr:`9170`) :user:`fkiraly`
* [MNT] ``scipy 1.17`` compatibility patch (:pr:`9238`) :user:`fkiraly`
* [ENH] dockerfiles: Python 3.13 and 3.14 support (:pr:`9130`) :user:`crocmons`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-gallery`` requirement from ``<0.20.0`` to ``<0.21.0`` (:pr:`9148`) :user:`dependabot[bot]`
* [MNT] bound ``lightning<2.6`` (:pr:`9173`) :user:`fkiraly`
* Update ``skpro`` requirement from ``<2.11.0,>=2`` to ``>=2,<2.12.0`` (:pr:`9179`) :user:`dependabot[bot]`
* [MNT] merge release wheels testing workflows (:pr:`9190`) :user:`fkiraly`
* [MNT] prioritize empty return in ``run_test_vm`` (:pr:`9192`) :user:`fkiraly`
* [ENH] Prevent ``test_all`` to run on forks (:pr:`9123`) :user:`Abelarm`
* [MNT] move ``autots`` testing to dedicated VM (:pr:`9206`) :user:`fkiraly`
* Update ``autots`` requirement from ``<0.7,>=0.6.1`` to ``>=0.6.1,<1.1`` (:pr:`9147`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``networkx`` requirement from ``<3.5`` to ``<3.7`` (:pr:`9221`) :user:`dependabot[bot]`
* [MNT] remove ``pandas 1`` CI (:pr:`9387`) :user:`fkiraly`
* Bump ``actions/download-artifact`` from ``7`` to ``8`` (:pr:`9513`) :user:`dependabot[bot]`
* Bump ``actions/upload-artifact`` from ``6`` to ``7`` (:pr:`9514`) :user:`dependabot[bot]`
* [MNT] Updated lower bound for skbase version support (:pr:`9723`) :user:`RecreationalMath`
* [MNT] all-contributors update (:pr:`9803`) :user:`github-actions[bot]`
* [MNT] increase ``numpy`` bound to ``<2.5`` (:pr:`9817`) :user:`fkiraly`
* [MNT] clean up depsets for 1.0 release (:pr:`9386`) :user:`fkiraly`
* [MNT] simplify ``all_extras`` soft dependency set (:pr:`9870`) :user:`fkiraly`
* [MNT] Use ``uv`` date cutoffs instead of extras for old dependency version testing (:pr:`9872`) :user:`zanieb`, :user:`fkiraly`
* Update ``skpro`` requirement from ``<2.12.0,>=2`` to ``>=2,<2.13.0`` (:pr:`9886`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-issues`` requirement from ``<6.0.0`` to ``<7.0.0`` (:pr:`9907`) :user:`dependabot[bot]`
* Update ``scikit-base`` requirement from ``<0.14.0,>=0.13.1`` to ``>=0.13.1,<1.1.0`` (:pr:`9952`) :user:`dependabot[bot]`
* Update ``pytest-randomly`` requirement from ``<4.1,>=3.15`` to ``>=3.15,<4.2`` (:pr:`9961`) :user:`dependabot[bot]`
* [MNT] make ``test-est`` CI element require ``test-nosoftdeps`` (:pr:`9974`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`9927`) :user:`github-actions[bot]`
* [MNT] Update CODEOWNERS to active core developers (:pr:`9978`) :user:`fkiraly`
* [MNT] point ``pykalman`` import to package after its restoration (:pr:`9976`) :user:`fkiraly`
* [MNT] remove module specific tests from CI (:pr:`10011`) :user:`fkiraly`
* [MNT] chunk estimator VM tests to ensure maximum matrix size of 256 is not exceeded in ``test-est`` (:pr:`10012`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-gallery`` requirement from ``<0.21.0`` to ``<0.22.0`` (:pr:`10032`) :user:`dependabot[bot]`
* [MNT] in ``test-est`` CI, ensure all dependencies are resolved at once (:pr:`10046`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`10033`) :user:`github-actions[bot]`
* [MNT] all-contributors update (:pr:`10149`) :user:`github-actions[bot]`
* [MNT] add the ``artificial-intelligence`` keyword to ``pyproject.toml`` (:pr:`10242`) :user:`fkiraly`
* [MNT] Update Makefile install target for pyproject builds (:pr:`10244`) :user:`nvphungdev`
* [MNT] replace deprecated setup.py install with pip install in Makefile (:pr:`10254`) :user:`algojogacor`
* [MNT] all-contributors update (:pr:`10334`) :user:`github-actions[bot]`
* Update ``skpro`` requirement from ``<2.13.0,>=2`` to ``>=2,<2.14.0`` (:pr:`10353`) :user:`dependabot[bot]`
* [MNT] remove ``_contrib`` folder from package (:pr:`10370`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`9182`) :user:`github-actions[bot]`
* [MNT] all-contributors update (:pr:`10210`) :user:`github-actions[bot]`
* [MNT] Deduplicate ``sktime.utils.dependencies`` methods (:pr:`9403`) :user:`RecreationalMath`
* [MNT] Update Makefile install target for pyproject builds (:pr:`10244`) :user:`nvphungdev`
* [MNT] ``1.0.0`` deprecations and change actions (:pr:`10377`) :user:`fkiraly`


Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixes to ``craft`` utility and datatypes returns (:pr:`9688`) :user:`fkiraly`
* [BUG] Add missing ``raise`` keywords to Exceptions across core modules (:pr:`10060`) :user:`rakshaak29`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix cutoff in ``evaluate`` global mode, use ``y_hist`` not global ``y_train`` (:pr:`10373`) :user:`Nischal1425`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``load_fpp3`` by updating CRAN package version strings (:pr:`10147`) :user:`Rusheel86`

Datatypes, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixes to ``craft`` utility and datatypes returns (:pr:`9688`) :user:`fkiraly`
* [BUG] fix ``gluonts_ListDataset_panel`` metadata (:pr:`10061`) :user:`goyaladitya05`

Forecasting
^^^^^^^^^^^

* [BUG] Fix ``hf_xet`` dependency name to ``hf-xet`` in ``moirai_forecaster.py`` (:pr:`9189`) :user:`gupta-tilak`
* [BUG] fix ``VECM`` wrong tag and internal variable name handling (:pr:`9205`) :user:`fkiraly`
* [BUG] Skip non-converged ``AutoETS`` fits during model selection (:pr:`9292`) :user:`sabasiddique1`
* [BUG] bound ``transformers`` dependency (:pr:`9596`) :user:`SimonBlanke`
* [BUG] Resolve ``Prophet`` crash by robustly handling ``stan_backend`` and fixing test dimensions (:pr:`9234`) :user:`DCchoudhury15`
* [BUG] fix API non-conformance in ``Chronos2Forecaster`` (:pr:`9924`) :user:`fkiraly`
* [BUG] Chronos2 truncation axis fix and added a regression test (:pr:`9955`) :user:`Chetansahney`
* [BUG] fix ``LagLlamaForecaster._predict`` self-mutation of ``_is_range_index`` (:pr:`9921`) :user:`shaun0927`
* [BUG] Fix ``PatchTSTForecaster`` compatibility with ``transformers>=5.0`` (:pr:`9874`) :user:`neha222222`
* [BUG] Fix ``TinyTimeMixerForecaster`` ``AttributeError`` with ``transformers>=5.0`` (:pr:`9875`) :user:`neha222222`
* [BUG] fix ``GreykiteForecaster`` test flags (:pr:`10150`) :user:`fkiraly`
* [BUG] ``ChronosForecaster`` compatibility for ``transformers 5.X`` (:pr:`10132`) :user:`nikol-damyanova`
* [BUG] Fix Chronos-Bolt incompatibility with ``transformers >=5.x`` and restore test coverage (:pr:`10167`) :user:`Sonika-19`
* [BUG] Fix error message for forecaster count validation for ``TransformedTargetForecaster`` (:pr:`10043`) :user:`benHeid`
* [BUG] Fix ``TimesFM`` dependency imports and enable VM testing (:pr:`10265`) :user:`geetu040`
* [BUG] fix ``TimesFMForecaster`` multiton method name (:pr:`10302`) :user:`fkiraly`
* [BUG] fix ``pmdarima`` forecasters ``y.name`` preservation in ``predict`` (:pr:`10276`) :user:`fkiraly`
* [BUG] add missing ``tests:libs`` and ``tests:vm`` tags for forecasters with internal dependencies (:pr:`10277`) :user:`fkiraly`
* [BUG] fix ``HFTransformersForecaster`` compatibility with ``transformers >= 4.41`` (:pr:`10087`) :user:`Nischal1425`
* [BUG] fix ``predict_interval`` index mismatch for ``ARIMA`` / ``AutoARIMA`` full in-sample fh (:pr:`10319`) :user:`kpal002`
* [BUG] Fix ``ChronosForecaster`` ``T5Stack`` initialization on ``transformers>=5.0`` (:pr:`10085`) :user:`sabasiddique1`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] fork necessary functions from ``seasonal`` package (:pr:`9155`) :user:`JATAYU000`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix IndexError in twe_alignment_path default bounding matrix (:pr:`9196`) :user:`DCchoudhury15`
* [BUG] Remove duplicate ``BasetDetector._transform_score`` function (:pr:`9835`) :user:`direkkakkar319-ops`
* [BUG] fix ``BaseDetector`` sparse-to-dense conversion for ``pd.DataFrame`` input (:pr:`9890`) :user:`direkkakkar319-ops`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix NaN handling in ``ProximityForest`` ``_stdp`` calculation (:pr:`9186`) :user:`TenFinges`
* [BUG] Improve default hidden layer activation in CNN based classifier and regressor (:pr:`9050`) :user:`RecreationalMath`
* [BUG] Fix padding macnn conv layer tensorflow (:pr:`9307`) :user:`Faakhir30`
* [BUG] fix optimizer instantiation in ``BaseDeepClassifierPyTorch`` class (:pr:`9359`) :user:`RecreationalMath`
* [BUG] ``RocketClassifier`` - fix expected outputs + readd test (fixes issue #7921) (:pr:`9152`) :user:`SimonBlanke`
* [BUG] Followup bug fixing on Inceptiontime (:pr:`9643`) :user:`Faakhir30`
* [BUG] Fix ``TSCOptCV`` incorrect base class inheritance (:pr:`10098`) :user:`direkkakkar319-ops`
* [BUG] Fix parameter order in ``MCDCNN`` estimators' docstring and constructor & add type hints (:pr:`9393`) :user:`Faakhir30`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Improve default hidden layer activation in CNN based classifier and regressor (:pr:`9050`) :user:`RecreationalMath`
* [BUG] Fix padding macnn conv layer tensorflow (:pr:`9307`) :user:`Faakhir30`
* [BUG] Followup bug fixing on Inceptiontime (:pr:`9643`) :user:`Faakhir30`
* [BUG] Fix parameter order in ``MCDCNN`` estimators' docstring and constructor & add type hints (:pr:`9393`) :user:`Faakhir30`

Transformations
^^^^^^^^^^^^^^^

* [BUG] Fix ``ColumnwiseTransformer`` ``sklearn`` support using ``coerce_scitype`` (:pr:`9200`) :user:`DCchoudhury15`
* [BUG] Fix WindowSummarizer bfill across multiindex groups (:pr:`9243`) :user:`marrov`
* [BUG] Guard logsignature post-rescaling and add regression test (:pr:`9285`) :user:`sabasiddique1`
* [BUG] Replace ``.rename()`` with ``.rename_categories()`` to prevent ``FutureWarning`` in ``DateTimeFeatures`` (:pr:`9433`) :user:`FlyingDragon112`
* [BUG] Fix TSBootstrap test tag typo ``tests:vms`` -> ``tests:vm`` (:pr:`9959`) :user:`PragnyaKhandelwal`
* [BUG] remove eval from TransformIf condition evaluation (:pr:`9993`) :user:`PragnyaKhandelwal`
* [BUG] Fix duplicated mean in ``std_transformer`` (:pr:`10186`) :user:`Saloni-0465`

MLOps & Deployment
^^^^^^^^^^^^^^^^^^

* [BUG] fix ``mlflow`` test failure - double use of database reference (:pr:`9185`) :user:`jdhruv555`

On-board libraries - ``fracdiff``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Failing test case in ``fracdiff`` (:pr:`10185`) :user:`direkkakkar319-ops`


Contributors
~~~~~~~~~~~~

:user:`12jaspreetsingh`,
:user:`Abelarm`,
:user:`abhimanyudalal1`,
:user:`adan-shahid`,
:user:`adrynalean`,
:user:`algojogacor`,
:user:`alphaleporus`,
:user:`Aniketsy`,
:user:`archittmittal`,
:user:`Ask-812`,
:user:`AyushI7G`,
:user:`benHeid`,
:user:`Chetansahney`,
:user:`CloseChoice`,
:user:`crocmons`,
:user:`DCchoudhury15`,
:user:`Deep-Axe`,
:user:`direkkakkar319-ops`,
:user:`EmanAbdelhaleem`,
:user:`Faakhir30`,
:user:`fkiraly`,
:user:`FlyingDragon112`,
:user:`G26karthik`,
:user:`Gautam-Bharadwaj`,
:user:`geetu040`,
:user:`Giggitycountless`,
:user:`goyaladitya05`,
:user:`gun29may`,
:user:`gupta-tilak`,
:user:`haosenwang1018`,
:user:`Ironankit525`,
:user:`JATAYU000`,
:user:`jdhruv555`,
:user:`jgyasu`,
:user:`junaidaslam2006`,
:user:`Kevin23-design`,
:user:`kpal002`,
:user:`marrov`,
:user:`Mohit25f101`,
:user:`neha222222`,
:user:`neharoy3`,
:user:`NestroyMusoke`,
:user:`nikol-damyanova`,
:user:`Nischal1425`,
:user:`nvphungdev`,
:user:`OldPatrick`,
:user:`onkar717`,
:user:`paramsureliya`,
:user:`PewterZz`,
:user:`piyushbiraje`,
:user:`PragnyaKhandelwal`,
:user:`pranavvp16`,
:user:`priyanshuharshbodhi1`,
:user:`purvanshjoshi`,
:user:`R2-STAR`,
:user:`rakshaak29`,
:user:`RecreationalMath`,
:user:`Rusheel86`,
:user:`sabasiddique1`,
:user:`SajeelHussain`,
:user:`Saloni-0465`,
:user:`shaun0927`,
:user:`SimonBlanke`,
:user:`Sonika-19`,
:user:`Spandan-Mishra`,
:user:`SpitFire19`,
:user:`srupat`,
:user:`TenFinges`,
:user:`thecaptain789`,
:user:`thisisrick25`,
:user:`varun-kht`,
:user:`vedantag17`,
:user:`xenonnn4w`,
:user:`yash-sangwan`,
:user:`zstinnett3`


Version 0.40.1 - 2025-11-24
---------------------------

Mini-release to correct Zenodo indexing record.


Version 0.40.0 - 2025-11-24
---------------------------

Highlights
~~~~~~~~~~

* ``sktime`` now supports ``python 3.14`` (:pr:`8939`) :user:`fkiraly`
* ARAR forecaster (:pr:`9062`) :user:`Akai01`
* Double ML forecaster for causal forecasting with confounder adjustment (:pr:`8797`) :user:`geetu040`,  :user:`XAheli`
* Activation functions are now configurable in most deep learning regressors and classifiers (:pr:`8934`) :user:`noxthot`
* ConvTimeNet for time series forecasting (:pr:`8963`) :user:`Tanuj-Taneja1`
* TSB forecaster for intermittent demand (:pr:`7995`) :user:`swetha3456`
* ``TiRexForecaster`` now uses the official ``tirex-ts`` package (:pr:`8876`) :user:`martinloretzzz`
* ``fABBA`` Transform (:pr:`8838`) :user:`poopsiclepooding`
* ``pmdarima`` based estimators now support ``numpy 2.X``, since ``pmdarima`` is now compatible with it.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``python 3.14`` is now supported by the ``sktime`` framework. Individual estimators
  may not support it yet, users should consult the ``python_dependencies`` tag.
* ``pytorch-forecasting`` (forecasting soft dependency) bounds have been updated to
  ``>=1.0.0,<1.6.0``.
* ``freia`` and ``pykan`` soft dependencies have been removed from the
  deep learning soft dependency set ``dl``. Users of estimators
  depending on these packages will need to install them separately.

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] extend ``scitype`` type inference utility to cover ``sklearn`` metrics and splitters (:pr:`8883`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Test param sets for MeanAbsoluteError (:pr:`8957`) :user:`Astrael1`
* [ENH] test parameters for MAE (:pr:`8924`) :user:`leonicus`
* [ENH] refactor benchmark storage handlers (:pr:`8940`) :user:`omkar-334`
* [ENH] benchmarks to work without file being written (:pr:`8937`) :user:`fkiraly`
* [ENH] internal architecture improvements to benchmarking module (:pr:`8250`) :user:`fkiraly`
* [ENH] in benchmarking module, replace "no file IO" handling with null handler (:pr:`8977`) :user:`fkiraly`
* [ENH] MeanArctangentAbsolutePercentageError (MAAPE) metric (#9094) (:pr:`9095`) :user:`alphaleporus`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] only run ``test_load_fpp3_public`` when ``rdata`` is installed (:pr:`8891`) :user:`noxthot`
* [ENH] More Dataset Classes for Existing Loaders (:pr:`8894`) :user:`jgyasu`
* [ENH] Optionally download entire HuggingFace dataset repos in one snapshot to cut benchmark API calls (:issue:`9124`) :user:`jgyasu`

Forecasting
^^^^^^^^^^^

* [ENH] TSB forecaster for intermittent demand (:pr:`7995`) :user:`swetha3456`
* [ENH] Moved SARIMAX skipping all tests from _config.py to estimator tag (:pr:`8981`) :user:`mabuimo`
* [ENH] ConvTimeNet for time series forecasting (:pr:`8963`) :user:`Tanuj-Taneja1`
* [ENH] Use ``tirex-ts`` package for TiRex model (:pr:`8876`) :user:`martinloretzzz`
* [ENH] improve soft dependency isolation patterns (:pr:`8997`) :user:`fkiraly`
* [ENH] ``DMLForecaster`` for causal forecasting with confounder adjustment (:pr:`8797`) :user:`geetu040`, :user:`XAheli`
* [ENH] update ``MOIRAIForecaster`` with ``hf_xet`` requirement (:pr:`9032`) :user:`fkiraly`
* [ENH] Align ``_predict`` method parameters ``{fh, X}`` order across BaseForecaster subclasses (:pr:`9066`) :user:`Faakhir30`
* [ENH] ARAR forecaster (:pr:`9062`) :user:`Akai01`
* [ENH] ``UnobservedComponents`` second set of test parameters (:pr:`8970`) :user:`Abelarm`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] detector test scenario and smoke test for detector estimators #8896 (:pr:`8914`) :user:`AryanDhanuka10`
* [ENH] Test param sets for ``InformationGainSegmentation`` (:pr:`8968`) :user:`Astrael1`
* [ENH] set some missing estimator tags (:pr:`9072`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``BOSSEnsemble`` second set of test parameters (:pr:`8922`) :user:`Abelarm`
* [ENH] ``MrSQM`` - correctly set randomness capability tags (:pr:`8941`) :user:`fkiraly`
* [ENH] Moved Proximity classes skipped test from ``tests._config`` to estimator tags (:pr:`8935`) :user:`Abelarm`
* [ENH] ``CanonicalIntervalForest`` second set of test parameters (:pr:`8951`) :user:`Abelarm`
* [ENH] Propagate and unify use of ``activation`` and ``activation_*`` in various deep learning based models (:pr:`8934`) :user:`noxthot`
* [ENH] torch based RNN classifier (:pr:`8842`) :user:`RecreationalMath`
* [ENH] correctly set random seed tags for ``MVTSTransformerClassifier`` (:pr:`9016`) :user:`fkiraly`
* [ENH] improve soft dependency isolation patterns (:pr:`8997`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Propagate and unify use of ``activation`` and ``activation_*`` in various deep learning based models (:pr:`8934`) :user:`noxthot`
* [ENH] Move SimpleRNNRegressor test skip config from ``tests._config`` to estimator tags (:pr:`8982`) :user:`AdKnow`
* [ENH] Move test skip config from ``tests._config`` to FCN Regressor tags (:pr:`9084`) :user:`Navya-1817`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Extends ``HolidayFeature`` for ``PeriodIndex`` (:pr:`8777`) :user:`JATAYU000`
* [ENH] Test parameter sets for ``ReducerTransform`` (:pr:`8911`) :user:`Priyanshu1303d`
* [ENH] Test parameter sets for ``TimeBinner`` (:pr:`8865`) :user:`AryanDhanuka10`
* [ENH] Test parameter sets for ``LogTransformer`` (:pr:`8956`) :user:`Astrael1`
* [ENH] transformer tags for changes to ``unequal_length`` property (:pr:`8959`) :user:`fkiraly`
* [ENH] ``fABBA`` Transform (:pr:`8838`) :user:`poopsiclepooding`
* [ENH] Test parameter sets for ``TruncationTransformer`` (:pr:`8948`) :user:`Astrael1`
* [ENH] Make ``TruncationTransformer`` handle incorrect arguments (:pr:`8980`) :user:`Astrael1`
* [ENH] Test parameter sets for ``DWTTransformer`` (:pr:`8983`) :user:`mabuimo`
* [ENH] Test parameter sets for ``WhiteNoiseAugmenter`` (:pr:`8943`) :user:`Astrael1`
* [ENH] set some missing estimator tags (:pr:`9072`) :user:`fkiraly`
* [ENH] Move ``RandomIntervals`` test skip from ``_config.py`` to estimator tags (:pr:`8874`) :user:`sanskarmodi8`

Test framework
^^^^^^^^^^^^^^

* [ENH] remove ``SeasonalityPeriodogram`` from framework core estimator tests (:pr:`8893`) :user:`fkiraly`
* [ENH] skip ``ClearSky`` categorical input test (:pr:`8926`) :user:`fkiraly`
* [ENH] detector test scenario and smoke test for detector estimators (:pr:`8914`) :user:`AryanDhanuka10`
* [ENH] Move ``PlateauFinder`` test skip from config to estimator tags (:pr:`8919`) :user:`Navya-1817`
* [ENH] add helpful error message to ``check_estimator`` if estimator dependencies are not present (:pr:`8958`) :user:`fkiraly`
* [ENH] ``is_module_changed`` to return ``True`` if path cannot be found instead of exception raised (:pr:`8991`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] Fix class name of UCR UEA datasets for docs build (:pr:`8859`) :user:`jgyasu`
* [DOC] fix formatting of ``DateTimeFeatures`` docstring (:pr:`8927`) :user:`fkiraly`
* [DOC] Add mention of lowerdeps in testing guide (:pr:`8930`) :user:`Astrael1`
* [DOC] Fix code / doc mismatches in regards to ``activation`` for ``TapNetRegressor``, ``CNTCNetwork``, and ``MACNNRegressor`` (:pr:`8899`) :user:`noxthot`
* [DOC] correct extension templates re ``capability:exogenous`` (:pr:`8920`) :user:`fkiraly`
* [DOC] minor formatting improvement to ``ForecastingHorizon`` docstring (:pr:`8960`) :user:`fkiraly`
* [DOC] improved developer documentation for adding new base interfaces (:pr:`9003`) :user:`fkiraly`
* [DOC] documented tags for time series aligners (:pr:`9000`) :user:`fkiraly`
* [DOC] better documentation for benchmarking file backend handlings json, parquet, csv. (:pr:`9043`) :user:`fkiraly`
* [DOC] Adding some links in example notebook (:pr:`8925`) :user:`Astrael1`
* [DOC] Add Classifier Benchmarking Notebook to Docs (:pr:`8901`) :user:`jgyasu`
* [DOC] Fix rendering of examples of ``AlignerDTW`` (:pr:`9067`) :user:`Faakhir30`
* [DOC] Add seasonal example to ``NaiveForecaster`` (#9085) (:pr:`9086`) :user:`alphaleporus`

Maintenance
~~~~~~~~~~~

* [MNT] address ``setuptools`` vulnerabilities (:pr:`8887`) :user:`yarnabrina`
* [MNT] in tests, set ``matplotlib`` silent backend and print python deps (:pr:`8908`) :user:`fkiraly`
* [MNT] Change ``allcontributors`` update to a CRON job (:pr:`8849`) :user:`JATAYU000`
* [MNT] Skip doctests where external dataset is downloaded (:pr:`8915`) :user:`jgyasu`
* [MNT] Update ``skforecast`` bounds (:pr:`8888`) :user:`yarnabrina`
* [MNT] all-contributors update (:pr:`8962`) :user:`github-actions[bot]`
* [MNT] temporarily skip failing ``ProximityTree`` and ``ProximityForest`` tests (:pr:`8947`) :user:`fkiraly`
* [MNT] Move CI from pip to uv (:pr:`8918`) :user:`Abelarm`
* [MNT] Bump ``astral-sh/setup-uv`` from ``6`` to ``7`` (:pr:`8972`) :user:`dependabot[bot]`
* [MNT] Bump ``actions/setup-node`` from ``5`` to ``6`` (:pr:`8974`) :user:`dependabot[bot]`
* [MNT] all-contributors update (:pr:`8979`) :user:`github-actions[bot]`
* [MNT] revert to ``pip`` on failing ``test_external_data`` (:pr:`8985`) :user:`fkiraly`
* [MNT] Fixing CI test failing for ``python 3.10`` (:pr:`8986`) :user:`Abelarm`
* [MNT] Update ``pytorch-forecasting`` requirement from ``<1.5.0,>=1.0.0`` to ``>=1.0.0,<1.6.0`` (:pr:`8961`) :user:`dependabot[bot]`
* [MNT] Bump ``actions/download-artifact`` from ``5`` to ``6`` (:pr:`8996`) :user:`dependabot[bot]`
* [MNT] Bump ``actions/upload-artifact`` from ``4`` to ``5`` (:pr:`8995`) :user:`dependabot[bot]`
* [MNT] all-contributors update (:pr:`8998`) :user:`github-actions[bot]`
* [MNT] remove ``pykan`` soft dependency from ``dl`` depset (:pr:`9001`) :user:`fkiraly`
* [MNT] remove ``freia`` soft dependency from ``dl`` depset (:pr:`9002`) :user:`fkiraly`
* [MNT] temporary skip of failing tests in ``ClaspSegmentation`` (:pr:`9015`) :user:`fkiraly`
* [MNT] add new AI ``pypi`` classifier to ``pyproject.toml`` (:pr:`9024`) :user:`fkiraly`
* [MNT] all-contributors update (:pr:`9029`) :user:`github-actions[bot]`
* [MNT] bump ``prophetverse`` facing placeholder record version bounds to ``prophetverse<0.11.0`` (:pr:`8992`) :user:`fkiraly`
* [MNT] isolate ``peft`` in ``HFTransformersForecaster`` doctest (:pr:`9035`) :user:`fkiraly`
* [MNT] Update ``pytest`` requirement from ``<8.5,>=7.4`` to ``>=7.4,<9.1`` (:pr:`9054`) :user:`dependabot[bot]`
* [MNT] Add ``funding.json`` (:pr:`9057`) :user:`jgyasu`
* [MNT] fix ``funding.json`` format (:pr:`9063`) :user:`fkiraly`
* [MNT] Fix ``funding.json`` (:pr:`9064`) :user:`fkiraly`
* [MNT] Add CITATION.cff for sktime (:pr:`9051`) :user:`jgyasu`
* [MNT] python 3.14 support (:pr:`8939`) :user:`fkiraly`
* [MNT] Bump ``actions/checkout`` from ``5`` to ``6`` (:pr:`9090`) :user:`dependabot[bot]`
* [MNT] fix ``set-output`` deprecation in github-actions (:pr:`8913`) :user:`noxthot`
* [MNT] all-contributors update (:pr:`9046`) :user:`github-actions[bot]`
* [MNT] all-contributors update (:pr:`9065`) :user:`github-actions[bot]`
* [MNT] all-contributors update (:pr:`9096`) :user:`github-actions[bot]`
* [MNT] 0.40.0 deprecations and change actions (:pr:`9080`) :user:`fkiraly`

Fixes
~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix Dataset Loader Loading Logic in Benchmarking Module (:pr:`8861`) :user:`jgyasu`
* [BUG] Correct ``task_id`` in benchmark result for all kinds of dataset loaders (:pr:`8897`) :user:`jgyasu`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``DatasetDownloader`` doctest (:pr:`8860`) :user:`fkiraly`
* [BUG] fix ``USChange`` dataset class (:pr:`9052`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Fix ``ChronosForecaster`` failure on newer ``transformers`` versions (:pr:`8877`) :user:`Sanchay117`
* [BUG] fixed probabilistic predictions of ``SkforecastRecursive`` (:pr:`8921`) :user:`yarnabrina`
* [BUG] ChronosForecaster gives a "Can't pickle" error (:pr:`8944`) :user:`JATAYU000`
* [BUG] Fix ``ConvTimeNetForecaster`` test configuration paths (:pr:`8990`) :user:`fkiraly`
* [BUG] Fix ``_safe_import`` import error in ``ConvTimeNetForecaster`` (:pr:`9012`) :user:`jgyasu`
* [BUG] Enable exogenous variables support in ``MOIRAIForecaster`` (:pr:`9008`) :user:`pranavvp16`
* [BUG] MSTL does not support a trend_forecaster that needs ``fh`` during ``fit`` (:pr:`8931`) :user:`Abelarm`
* [BUG] ``BaggingForecaster`` fails ``test_update_with_exogenous_variables`` (:pr:`9053`) :user:`JATAYU000`
* [BUG] Fix ``ForecastingPipeline`` ``MultiIndex`` handling in _transform method (:pr:`9075`) :user:`XAheli`
* [BUG] ``ESRNNForecaster`` fails ``test_persistence_via_pickle`` (:pr:`8989`) :user:`JATAYU000`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``SubLOF`` mutating input ``DataFrame`` in ``_predict`` (:pr:`8873`) :user:`sanskarmodi8`
* [BUG] fix ``GreedyGaussianSegmentation`` ``predict`` API conformance (:pr:`8967`) :user:`Astrael1`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] in ``CNNClassifier`` and ``CNNRegressor``, fix hidden layer activation function parameter passing (:pr:`8880`) :user:`noxthot`
* [BUG] fix proximity forest random-state + pickle (:pr:`8965`) :user:`SimonBlanke`
* [BUG] fix ``ColumnEnsembleClassifier`` ``remainder`` handling (:pr:`8916`) :user:`Abelarm`
* [BUG] Improve default ``activation_hidden`` in ``SimpleRNNClassifier``, ``SimpleRNNRegressor`` & ``RNNNetwork`` (:pr:`9048`) :user:`RecreationalMath`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] in ``CNNClassifier`` and ``CNNRegressor``, fix hidden layer activation function parameter passing (:pr:`8880`) :user:`noxthot`
* [BUG] remove ``KNeighborsTimeSeriesRegressor`` spurious ``numba`` dependency tag (:pr:`9019`) :user:`fkiraly`
* [BUG] Add missing estimator dependency checks in ``BaseRegressor`` class (:pr:`9018`) :user:`RecreationalMath`
* [BUG] Improve default ``activation_hidden`` in ``SimpleRNNClassifier``, ``SimpleRNNRegressor`` & ``RNNNetwork`` (:pr:`9048`) :user:`RecreationalMath`

Contributors
~~~~~~~~~~~~

:user:`Abelarm`,
:user:`AdKnow`,
:user:`Akai01`,
:user:`alphaleporus`,
:user:`AryanDhanuka10`,
:user:`Astrael1`,
:user:`Faakhir30`,
:user:`fkiraly`,
:user:`JATAYU000`,
:user:`jgyasu`,
:user:`leonicus`,
:user:`mabuimo`,
:user:`martinloretzzz`,
:user:`Navya-1817`,
:user:`noxthot`,
:user:`omkar-334`,
:user:`poopsiclepooding`,
:user:`pranavvp16`,
:user:`Priyanshu1303d`,
:user:`RecreationalMath`,
:user:`Sanchay117`,
:user:`sanskarmodi8`,
:user:`SimonBlanke`,
:user:`swetha3456`,
:user:`Tanuj-Taneja1`,
:user:`XAheli`,
:user:`yarnabrina`


Version 0.39.0 - 2025-09-22
---------------------------

Release focusing on:

* python 3.9 end-of-life
* changes to tag framework, testing framework
* scheduled deprecations

Also includes new estimators relying on changes to tag and testing framework.

Highlights
~~~~~~~~~~

* TiRex foundation model forecaster (:pr:`8683`) :user:`sinemkilicdere`
* Toto foundation model forecaster (:pr:`8708`) :user:`JATAYU000`
* Dataset Loader Class to load UCR UEA Datasets from ``sktime`` ``huggingface`` repo (:pr:`8786`) :user:`jgyasu`
* Dataset Loader Class to load Monash Forecasting Datasets from ``sktime`` ``huggingface`` repo (:pr:`8751`) :user:`jgyasu`
* ``hyperactive`` based tuners for forecasting and time series classification (:pr:`8705`) :user:`fkiraly`, :user:`SimonBlanke`
* ``prophetverse`` hierarchical forecasters updated; new configurable API, intermittent/hurdle distributions (:pr:`8792`) :user:`felipeangelimvieira`, :user:`tingiskhan`
* ``ConvTimeNet`` for time series classification (:pr:`8761`) :user:`Tanuj-Taneja1`
* Element-wise arithmetic operator transformer (:pr:`8711`) :user:`oresthes`


Dependency changes
~~~~~~~~~~~~~~~~~~

* ``python 3.9`` is no longer supported; minimum python version is now ``3.10``.
* ``numba`` bound, where present in dependency sets, has been updated to ``<0.63``.
* the following packages have been removed from dependency sets due to being
  unmaintained, rarely used, or subject to strict implied secondary dependency bounds:
  ``dtaidistance``, ``filterpy``, ``mne``, ``seasonal``, ``stumpy``, ``tbats``.
  These dependencies are still tested in separate test VMs, and users can still
  use estimators depending on them by installing the packages separately, e.g.,
  manually, or through using the ``registry.deps`` utility.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

* capability tags for exogenous variables and multivariate data
  (``capability:exogenous``, ``capability:multivariate``) replace the
  ``ignores-exogeneous-X`` and ``univariate-only`` tags, respectively.
  See details below.

* new tags for stochasticity and determinism of estimators are introduced:
  ``capability:random_state``, a boolean tag, indicating whether the estimator
  has a ``random_state`` parameter; and ``property:randomness``, a string tag
  with values ``"deterministic"``, ``"stochastic"``, and
  ``"derandomized"``, indicating whether the estimator is deterministic, stochastic,
  or deterministic after setting ``random_state``, respectively.
  These tags can be used for retrieval, and are also used in the test framework.
  Maintainers of third party estimators should set these tags appropriately,
  and suite tests will check whether they are correctly set. However,
  code will not break if these tags are not set.

* the default for ``capability:categorical_in_X`` in transformation estimators
  is now ``True``. This prevents blockage in composition cases where the tag
  is not explicitly set, e.g., using a ``FunctionTransformer`` with a categorical
  compatible function in a pipeline. As this default is more permissive, user code
  will not break. Maintainers of third party estimators should set this tag
  in their transformation estimators, if they do not support categorical data in ``X``.

* a new ``capability:categorical_in_y`` tag for transformatoin estimators has been
  added, with a default of ``True``. This tag indicates whether the transformation
  estimator can handle categorical data in ``y``. Users whose estimators can
  handle ``y``, but not categorical ``y``, should set this tag to ``False``.
  All other estimators do not need to set this tag.


Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

On-board libraries
^^^^^^^^^^^^^^^^^^

* The ``sktime.libs.pykalman`` module is deprecated.
  It will redirect to the ``pykalman`` package from 0.42.0
  onwards, and will be removed entirely in version 1.0.0.
  Users of ``pykalman`` based estimators in ``sktime`` can continue to use them,
  and the estimator API itself will not change. However, users will need
  to install ``pykalman`` separately, as it is no longer included in ``sktime``.
  Users of the ``sktime.libs.pykalman`` fork should migrate their imports
  to the ``pykalman`` package distributed via PyPI before ``sktime`` 1.0.0.
  The ``pykalman`` package is now maintained by the ``sktime`` team.

Estimator Tags
^^^^^^^^^^^^^^

* The ``ignores-exogeneous-X`` tag for forecasters is replaced
  by ``capability:exogenous``.
  The logic of the tag is flipped, i.e., if ``capability:exogenous=True``,
  the estimator can handle exogenous variables.
  Until 1.0.0, the old tag can still be used, but will emit a warning.
  Users and maintainers of third party estimators should update their
  code and estimators to use the new tag.

* the ``univariate-only`` tag present in multiple estimator types is
  renamed to ``capability:multivariate``,
  with boolean flip. If ``capability:multivariate=True``, the estimator
  can handle multivariate data. Until 1.0.0, the old tag can still be used,
  but will emit a warning. Users and maintainers of third party estimators
  should update their code and estimators to use the new tag.

Forecasting
^^^^^^^^^^^

* ``EnbPIForecaster`` default bootstrap method has now changed to
  ``sktime`` ``MovingBlockBootstrapTransformer``
* ``statsforecast`` estimators no longer imply ``scipy<1.16`` in the
  ``python_dependencies`` tag, as ``statsforecast`` now supports
  ``scipy>=1.16``.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] replace ``ignores-exogeneous-X`` tag by ``capability:exogenous`` (:pr:`8353`) :user:`fkiraly`
* [ENH] improvements to ``check_estimator`` (:pr:`8799`) :user:`fkiraly`
* [ENH] rename ``univariate-only`` tag to ``capability:multivariate``, with boolean flip (:pr:`8818`) :user:`fkiraly`
* [ENH] tags for stochasticity/determinism in estimators and conditional test logic (:pr:`8765`) :user:`fkiraly`
* [ENH] set some missing tags (:pr:`8831`) :user:`fkiraly`
* [ENH] tag deprecation test extension to warn third party developers of deprecated tags (:pr:`8846`) :user:`fkiraly`
* [ENH] remove dead code ``TagManager`` that was moved to ``scikit-base`` (:pr:`8850`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``sklearn`` compatibility - fork ``scikit-learn`` ``_weighted_percentage`` (:pr:`8805`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] fpp3 dataset was updated on CRAN; updated loader to use the latest (:pr:`8778`) :user:`ericjb`
* [ENH] Dataset Loader Class for UCR UEA Datasets (:pr:`8786`) :user:`jgyasu`
* [ENH] Dataset Loader Class for Monash Forecasting Datasets (:pr:`8751`) :user:`jgyasu`

Forecasting
^^^^^^^^^^^

* [ENH] TiRex foundation model forecaster (:pr:`8683`) :user:`sinemkilicdere`
* [ENH] skip failures of exogenous forecast tests from issue #8787 until resolved (:pr:`8803`) :user:`fkiraly`
* [ENH] replace ``ignores-exogeneous-X`` tag by ``capability:exogenous`` (:pr:`8353`) :user:`fkiraly`
* [ENH] Interface Toto foundation model (:pr:`8708`) :user:`JATAYU000`
* [ENH] allow transformer instance as deseasonalizer in ``ThetaForecaster``, fix test cases (:pr:`8817`) :user:`fkiraly`
* [ENH] rename ``univariate-only`` tag to ``capability:multivariate``, with boolean flip (:pr:`8818`) :user:`fkiraly`
* [ENH] fix ``UpdateRefitsEvery`` and ``UpdateEvery`` stream update compositors to work with newer ``pandas`` ``DateOffset`` (:pr:`8822`) :user:`fkiraly`
* [ENH] ``hyperactive`` based tuners for forecasting (:pr:`8705`) :user:`fkiraly`, :user:`SimonBlanke`
* [ENH] add testing for ``PykanForecaster`` (:pr:`8733`) :user:`fkiraly`
* [ENH] Update ``Prophetverse`` version bounds (:pr:`8792`) :user:`felipeangelimvieira`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] rename ``univariate-only`` tag to ``capability:multivariate``, with boolean flip (:pr:`8818`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] relax tests for ``TEASER`` estimator (:pr:`8824`) :user:`fkiraly`
* [ENH] ``hyperactive`` based tuners for time series classification (:pr:`8705`) :user:`fkiraly`, :user:`SimonBlanke`
* [ENH] ``ConvTimeNet`` for time series classification (:pr:`8761`) :user:`Tanuj-Taneja1`

Transformations
^^^^^^^^^^^^^^^

* [ENH] set default for ``capability:categorical_in_X`` to ``True`` for transformation estimators (:pr:`8758`) :user:`fkiraly`
* [ENH] rename ``univariate-only`` tag to ``capability:multivariate``, with boolean flip (:pr:`8818`) :user:`fkiraly`
* [ENH] Element-wise arithmetic operator transformer (:pr:`8711`) :user:`oresthes`
* [ENH] Extend ``IxToX`` with level selector shorthands and add unit tests (:pr:`8802`) :user:`RobKuebler`
* [ENH] Add second test parameter set for ``SAX`` (:pr:`8839`) :user:`piyushbiraje`

Test framework
^^^^^^^^^^^^^^

* [ENH] test for consistency of placeholder record signatures (:pr:`8825`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] add missing docs page for ``plot_critical_difference`` (:pr:`8757`) :user:`fkiraly`
* [DOC] improve docstring of ``check_estimator`` (:pr:`8756`) :user:`fkiraly`
* [DOC] Fix Install Command (:pr:`8788`) :user:`jgyasu`
* [DOC] better documentation of time series scitypes, full mathematical documentation of ``Hierarchical`` and ``Table`` type (:pr:`8795`) :user:`fkiraly`
* [DOC] assorted documentation fixes (:pr:`8816`) :user:`fkiraly`
* [DOC] pre-filled transformer extension template for series-to-features transformers (:pr:`8834`) :user:`fkiraly`
* [DOC] restructure dataset docs (:pr:`8854`) :user:`fkiraly`
* [DOC] Update developer guide on how to run doctests (:pr:`8853`) :user:`Astrael1`

Maintenance
~~~~~~~~~~~

* [MNT] Bump ``actions/setup-python`` from ``5`` to ``6`` (:pr:`8773`) :user:`dependabot[bot]`
* [MNT] Bump ``actions/setup-node`` from ``4`` to ``5`` (:pr:`8772`) :user:`dependabot[bot]`
* [MNT] Update ``pytest-randomly`` requirement from ``<3.17,>=3.15`` to ``>=3.15,<4.1`` (:pr:`8790`) :user:`dependabot[bot]`
* [MNT] python 3.9 end-of-life (:pr:`8800`) :user:`fkiraly`
* [MNT] remove some rare and outdated soft dependencies (:pr:`8804`) :user:`fkiraly`
* [MNT] remove more rare / abandoned packages from soft dependency set (:pr:`8812`) :user:`fkiraly`
* [MNT] 0.39.0 deprecations and change actions (:pr:`8783`) :user:`fkiraly`
* [MNT] Update ``ruff`` linting target version to python 3.10, additional drops of 3.9 references (:pr:`8801`) :user:`yarnabrina`
* [MNT] [Dependabot](deps): Update numba requirement from ``<0.62`` to ``<0.63`` (:pr:`8821`) :user:`dependabot[bot]`
* [MNT] remove ``python<3.13`` bound in some dependency sets for ``numba`` (:pr:`8823`) :user:`fkiraly`
* [MNT] deprecation of ``pykalman`` fork in ``sktime`` (:pr:`8829`) :user:`fkiraly`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix bug in ``_safe_import`` when importing package and ``pkg_name`` is not ``None`` (:pr:`8763`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``n_instances`` test and its values in the tags (:pr:`8794`) :user:`jgyasu`
* [BUG] fix incorrect paths for ``UCRUEADataset`` (:pr:`8815`) :user:`fkiraly`
* [BUG] fix ``HierarchicalToyData`` dataset ``n_instances`` tag value (:pr:`8819`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``DirectReductionForecaster`` failure on newer ``pandas`` (:pr:`8782`) :user:`fkiraly`
* [BUG] fix ``PykanForecaster`` test failures (:pr:`8764`) :user:`JATAYU000`
* [BUG] fix ``predict_var`` of ``ResidualBoostingForecaster`` (:pr:`8806`) :user:`fkiraly`

Time Series Anomalies, Changepoints, Segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

[BUG] partially fix non-conformance of ``IGTS`` estimator (:pr:`8833`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``DirectReductionForecaster`` failure on newer ``pandas`` (:pr:`8782`) :user:`fkiraly`
* [BUG] fix ``MatrixProfile`` ``TypeError`` (:pr:`8798`) :user:`JATAYU000`

Contributors
~~~~~~~~~~~~

:user:`Astrael1`,
:user:`ericjb`,
:user:`felipeangelimvieira`,
:user:`fkiraly`,
:user:`JATAYU000`,
:user:`jgyasu`,
:user:`oresthes`,
:user:`piyushbiraje`,
:user:`RobKuebler`,
:user:`SimonBlanke`,
:user:`sinemkilicdere`,
:user:`Tanuj-Taneja1`,
:user:`tingiskhan`,
:user:`yarnabrina`

Version 0.38.5 - 2025-08-21
---------------------------

Highlights
~~~~~~~~~~

* Residual Boosting Forecaster, can be used to add exogenous or probabilistic capability to forecasters (:pr:`8582`) :user:`Sanchay117`
* ``TinyTimeMixer`` forecaster now supports exogenous data (:pr:`8709`) :user:`akshathmangudi`
* ``InceptionTimeClassifier`` now supports class weights (:pr:`8509`) :user:`Virgile-Foussereau`
* New Dataset Downloaders for TS Datasets (:pr:`8505`) :user:`jgyasu`
* percentage forecasting metrics now allow ``relative_to=y_pred`` (:pr:`8335`) :user:`OnePunchMonk`
* Jarque-Bera, variance break, and Ljung-Box tests/statistics (:pr:`8017`) :user:`HarshvirSandhu`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``temporian`` has been removed from the recommended ``transformations``
  dependency set, as it appears to be unmaintained
* ``esig`` has been removed as a soft dependency
* ``arch`` (forecasting soft dependency) bounds have been updated to ``<7.3``


Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

Most ``sktime`` dataset loaders now use ``huggingface`` datasets as a configurable
primary backend. Source files are hosted in the ``sktime`` huggingface organization.

If ``huggingface`` is not installed or available alternative backends are used, such as
direct download from UCR/UEA archive.

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

A new tag ``capability:class_weight : bool`` has been added to indicate support for
class weights. If set, a ``class_weight`` parameter can be passed to the
constructor of classifiers with this tag, to specify class weights for training.


Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] add more common packages in standard ``show_versions`` return (:pr:`8484`) :user:`fkiraly`
* [ENH] tests for ``parallelize`` backend abstraction utility (:pr:`8622`) :user:`Sanchay117`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] change ``MeanAbsolutePercentageError`` parent to ``BaseForecastingErrorMetric`` (:pr:`8632`) :user:`fkiraly`
* [ENH] ``relative_to=y_pred`` support for percentage error forecasting metric classes (:pr:`8335`) :user:`OnePunchMonk`
* [ENH] MASE efficient ``_evaluate_by_index`` (:pr:`8611`) :user:`thearshkumar`
* [ENH] implement efficient ``_evaluate_by_index`` for ``GeometricMeanAbsoluteError`` (:pr:`7095`) :user:`KaustubhUp025`, :user:`fkiraly`
* [ENH] Refactor Benchmarking Classes (:pr:`8666`) :user:`jgyasu`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] New Dataset Downloaders for TS Datasets (:pr:`8505`) :user:`jgyasu`

Forecasting
^^^^^^^^^^^

* [ENH] ``LTSFNLinearForecaster``, ``LTSFDLinearForecaster``,  and ``LTSFLinearForecaster`` ``get_test_params`` returns two sets (:pr:`8528`) :user:`thearshkumar`
* [ENH] Added tag to ``PytorchForecastingTFT`` and removed from ``tests/_config`` (:pr:`8559`) :user:`thearshkumar`
* [ENH] ``darts`` compatibility patch for ``darts 0.35.0`` and higher (:pr:`8584`) :user:`fkiraly`
* [ENH] ``patchtst`` deep learning model for forecasting (:pr:`6787`) :user:`julian-fong`
* [ENH] Residual Booster Forecaster (:pr:`8582`) :user:`Sanchay117`
* [ENH] split forecasting tuners module into individual files (:pr:`8418`) :user:`fkiraly`
* [ENH] Exogenous Handling in ``TinyTimeMixer`` Forecaster (:pr:`8709`) :user:`akshathmangudi`
* [ENH] Minor ``statsforecast ``updates (:pr:`8692`) :user:`yarnabrina`
* [ENH] in-sample prediction capability for `ARCH` forecaster :user:`SzymonStolarski`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Jarque-Bera, variance break, and Ljung-Box tests/statistics (:pr:`8017`) :user:`HarshvirSandhu`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ensure that any change in ``classification.sklearn`` triggers the classification tests (:pr:`8609`) :user:`fkiraly`
* [ENH] return histogram option in ``IndividualBOSS`` (:pr:`8636`) :user:`Pradyumn-cloud`
* [ENH] Move ``FCNClassifier`` test skip rule to estimator tag (:pr:`8603`) :user:`sinemkilicdere`
* [ENH] Allows 1 mismatch in ``RotationForest`` tests (:pr:`8628`) :user:`akshathmangudi`
* [ENH] remove ``esig`` soft dependency and move ``esig`` based estimators to own test VM (:pr:`8679`) :user:`fkiraly`
* [ENH] remove customized ``attentionLSTM`` layer. Replace with ``keras`` attention (:pr:`8721`) :user:`jnrusson1`
* [ENH] add class weight to ``InceptionTimeClassifier`` and capabability tag (:pr:`8509`) :user:`Virgile-Foussereau`
* [ENH] add tests for TSC ``evaluate`` parallelization backends  (:pr:`8737`) :user:`thisisrick25`
* [ENH] improve classifier ``evaluate`` defaults and documentation (:pr:`8739`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] accept str distances in ``TimeSeriesDBSCAN``, allow distance parameters (:pr:`8608`) :user:`Burnie-Murray`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Replace deprecated ``_transform_single_feature`` with transform in ``_drcif_feature`` (:pr:`8599`) :user:`Anamika457`
* [ENH] Second test parameter set for ``MiniRocketMultivariate``, ``MiniRocketMultivariateVariable`` and ``MultiRocket``  (:pr:`8631`) :user:`IsaiasRT`
* [ENH] Move ``WindowSummarizer`` test skip to estimator tag (:pr:`8671`) :user:`Pranavsingh431`
* [ENH] remove ``esig`` soft dependency and move ``esig`` based estimators to own test VM (:pr:`8679`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] Added tag to ``PytorchForecastingTFT`` and removed from ``tests/_config`` (:pr:`8559`) :user:`thearshkumar`
* [ENH] tests for ``parallelize`` backend abstraction utility (:pr:`8622`) :user:`Sanchay117`

Documentation
~~~~~~~~~~~~~

* [DOC] improve formatting and clarity in ``python_dependencies`` tag description (:pr:`8517`) :user:`fkiraly`
* [DOC] Add guide for module-level soft dependency imports (#7690) (:pr:`8386`) :user:`fkiraly`, :user:`aarsh1a`
* [DOC] fix import location of ``_safe_import`` in developer guide (:pr:`8577`) :user:`fkiraly`
* [DOC] correct private docstrings for forecasting metrics (:pr:`8644`) :user:`fkiraly`
* [DOC] fix some broken links on the "decision making" page (:pr:`8583`) :user:`fkiraly`
* [DOC] add GC.OS donation mechanism to ``FUNDING.yml`` (:pr:`8623`) :user:`fkiraly`
* [DOC] Add ``plot_windows`` to API documentation (:pr:`8286`) :user:`aarushitandon0`
* [DOC] document metric tags in the tags API (:pr:`8638`) :user:`fkiraly`
* [DOC] correct and improve ``_percentage_error`` docstring and related docstrings (:pr:`8640`) :user:`fkiraly`
* [DOC] add links from estimator type specific API reference to subsection of tags API reference (:pr:`8637`) :user:`fkiraly`
* [DOC] improved formatting and clarity in docstrings of forecasting metrics (:pr:`8633`) :user:`fkiraly`
* [DOC] Level 2 page-toc (:pr:`8657`) :user:`thearshkumar`
* [DOC] add ``ResidualBoostingForecaster`` to the API reference (:pr:`8675`) :user:`fkiraly`
* [DOC] Add ``ClassificationBenchmark`` to API Reference (:pr:`8676`) :user:`jgyasu`
* [DOC] math formula and ``evaluate_by_index`` explanation for ``MeanLinexError`` (:pr:`8627`) :user:`sinemkilicdere`
* [DOC] improved docstrings for forecasting performance metrics (:pr:`8682`) :user:`fkiraly`
* [DOC] Corrected typos in ``examples/02 classification.ipynb`` (:pr:`8689`) :user:`hudeqiWH`
* [DOC] minor fixes to documentation (:pr:`8695`) :user:`fkiraly`
* [DOC] minor formatting improvement in dependency handling guide (:pr:`8720`) :user:`fkiraly`
* [DOC] various minor docstring formatting fixes (:pr:`8669`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] separate dependency set for notebooks, reduce dependencies in notebook CI (:pr:`8598`) :user:`fkiraly`
* [MNT] update notebook CI python version to 3.11 (:pr:`8604`) :user:`fkiraly`
* [MNT] remove unmaintained (?) package ``temporian`` from recommended ``transformations`` depset (:pr:`8485`) :user:`fkiraly`
* [MNT] reorder CI steps to minimize expected runtime (:pr:`8557`) :user:`fkiraly`
* [MNT] Update ``pytest-xdist`` requirement from ``<3.8,>=3.3`` to ``>=3.3,<3.9`` (:pr:`8470`) :user:`dependabot[bot]`
* [MNT] granular test runs in CI in single-estimator VM (:pr:`8647`) :user:`fkiraly`
* [MNT] Fix ``shellcheck`` line ending issues on Windows (:pr:`8502`) :user:`XAheli`
* [MNT] Bump ``actions/download-artifact`` from ``4`` to ``5`` (:pr:`8668`) :user:`dependabot[bot]`
* [MNT] CI: change ``macos-13`` runners to ``macos-latest``, of arm64 Architecture (:pr:`7715`) :user:`abhishek-iitmadras`
* [MNT] partial revert of #7715 for ``test-cython-estimators`` job. (:pr:`8680`) :user:`fkiraly`
* [MNT] Bump ``actions/checkout`` from ``4`` to ``5`` (:pr:`8687`) :user:`dependabot[bot]`
* [MNT] pre-commit autoupdate (:pr:`8694`) :user:`yarnabrina`
* [MNT] Check versions in wheels workflow (:pr:`8718`) :user:`szepeviktor`
* [MNT] ensure release depends on ``check_tag`` (:pr:`8726`) :user:`fkiraly`
* [MNT] Exclude Python 3.13 + macos-13 combo from CI to fix torch issue (#8127) (:pr:`8304`) :user:`adityagarwal15`
* [MNT] remove ``requires_cython`` tag and separate VM handling in favour of ``tests:vm`` (:pr:`8674`) :user:`fkiraly`
* [MNT] Improved changelog generator to sort by subsection (:pr:`8132`) :user:`Mujeeb4`
* [MNT] improved changelog generator: group PRs by module labels like Forecasting and Classification (:pr:`8579`) :user:`sinemkilicdere`
* [MNT] Update test_vms to use ``macos-latest`` in CI and configure osx setup in github scripts to dynamically install dependencies (:pr:`8624`) :user:`julian-fong`
* [MNT] Upgrade CI to set ``test-full`` to use ``macos-latest`` runners (:pr:`8670`) :user:`julian-fong`
* [MNT] Turn off ``mps`` for macos runners on ``tests:vm`` estimators and fixes ``momentfm`` CI failures (:pr:`8642`) :user:`julian-fong`
* [MNT] update ``arch`` bound to ``arch<7.3`` (:pr:`8743`) :user:`fkiraly`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``ray`` backend unintended side effects on ``backend_params`` by replacing ``list.pop`` with ``list.get`` (:pr:`8162`) :user:`LHoelper`
* [BUG] ensure ``deps`` dependency inspection is compatible with disjunctions in estimator dependency tags (:pr:`8585`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``backend`` and ``backend_params`` in TSC ``evaluate`` being ignored (:pr:`8702`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Fix the predictions from the ``ARCH`` model implementation (:pr:`8610`) :user:`SzymonStolarski`
* [BUG] RRF sometimes creates the wrong PeriodIndex when the frequency is higher than 1 (:pr:`8606`) :user:`LHoelper`
* [ENH] Add full exogenous variable support for statsmodels adapter _update() method when update_params=False (:pr:`8626`) :user:`Alexis-Fauxbaton`
* [BUG] Fix failing tests for pytorch forecasting models. (:pr:`7844`) :user:`Sohaib-Ahmed21`
* [BUG] suppressing ``dict`` while running TTM doctest (:pr:`8738`) :user:`akshathmangudi`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``np.ndarray`` incompatibility in ``BaseDetector.fit_transform`` (:pr:`8329`) :user:`Imvedansh`
* [BUG] Fix missing input conversion in ``BaseDetector`` (:pr:`8328`) :user:`Rajdeep-naha`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] decouple classifier, clusterer, regressor extension contract from ``n_jobs`` parameter (:pr:`8549`) :user:`fkiraly`
* [BUG] CNTCClassifier throws error when you provide callbacks. (:pr:`8660`) :user:`garar`
* [BUG] fix ``backend`` and ``backend_params`` in TSC ``evaluate`` being ignored (:pr:`8702`) :user:`fkiraly`
* [BUG] fix parallelization and pickling in TSC ``evaluate`` (:pr:`8741`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] decouple classifier, clusterer, regressor extension contract from ``n_jobs`` parameter (:pr:`8549`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] decouple classifier, clusterer, regressor extension contract from ``n_jobs`` parameter (:pr:`8549`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`aarsh1a`,
:user:`aarushitandon0`,
:user:`abhishek-iitmadras`,
:user:`adityagarwal15`,
:user:`akshathmangudi`,
:user:`Alexis-Fauxbaton`,
:user:`Anamika457`,
:user:`Burnie-Murray`,
:user:`fkiraly`,
:user:`garar`,
:user:`HarshvirSandhu`,
:user:`hudeqiWH`,
:user:`Imvedansh`,
:user:`IsaiasRT`,
:user:`jgyasu`,
:user:`jnrusson1`,
:user:`julian-fong`,
:user:`LHoelper`,
:user:`Mujeeb4`,
:user:`OnePunchMonk`,
:user:`Pradyumn-cloud`,
:user:`Pranavsingh431`,
:user:`Rajdeep-naha`,
:user:`Sanchay117`,
:user:`sinemkilicdere`,
:user:`Sohaib-Ahmed21`,
:user:`szepeviktor`,
:user:`SzymonStolarski`,
:user:`thearshkumar`,
:user:`thisisrick25`,
:user:`Virgile-Foussereau`,
:user:`XAheli`,
:user:`yarnabrina`


Version 0.38.4 - 2025-07-17
---------------------------

Release focusing on bugfixes and ``scikit-learn`` downwards compatibility after 1.7.0
and increasing test framework reliability.


Enhancements
~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* [ENH] The trend argument for ARDL forecaster can now also be 'ctt' (:pr:`8062`) :user:`ericjb`
* [ENH] remove internal broadcasting in ``ChronosForecaster`` in favour of programmatic broadcasting (:pr:`8561`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] more robust tag cloning in multiplexers for classification and regression (:pr:`8550`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] move test skip config to estimators (:pr:`8496`) :user:`fkiraly`
* [ENH] move test skips to estimators for estimators with their own VM (:pr:`8514`) :user:`fkiraly`
* [ENH] fix some failing doctests (:pr:`8536`) :user:`fkiraly`
* [ENH] ``tests:libs`` tag to specify library dependencies of estimators for differential testing (:pr:`8513`) :user:`fkiraly`
* [ENH] ``scikit-learn`` and ``pandas`` downwards compatibility patch (:pr:`8552`) :user:`fkiraly`
* [ENH] loosen condition for ``skpro`` dependency exception in ``BaseForecaster.predict_proba`` (:pr:`8554`) :user:`fkiraly`
* [ENH] add conditional testing to ``transformations.hierarchical.reconcile`` module (:pr:`8494`) :user:`fkiraly`
* [ENH] Move test skip config of ``TapNetClassifier`` from ``tests._config`` to estimator tags (:pr:`8516`) :user:`xenonnn4w`
* [ENH] Move test skip config of ``CNTCRegressor`` from ``tests._config`` to estimator tags (:pr:`8527`) :user:`Ghxst07`
* [ENH] Moved test skip config of ``DistanceFeatures`` from ``tests._config`` to estimator tags (:pr:`8520`) :user:`IsaiasRT`
* [ENH] Moved test skip config of ``ResNetClassifier`` from ``tests._config`` to estimator tags  (:pr:`8564`) :user:`Burnie-Murray`

Documentation
~~~~~~~~~~~~~

* [DOC] Notebook Demonstrating Benchmarking of Classifiers (:pr:`8373`) :user:`jgyasu`
* [DOC] Correct note about unequal-length time series support in ``sktime`` (:pr:`8510`) :user:`jgyasu`
* [DOC] fix ``TimeMoEForecaster`` doctest (:pr:`8541`) :user:`fkiraly`
* [DOC] Update the broken ``all-contributors.org`` website link to the correct GitHub repository URL (:pr:`8539`) :user:`Tirath5504`
* [DOC] Note about package names in ``_check_soft_dependencies`` (:pr:`8529`) :user:`jgyasu`
* [DOC] fix broken API reference of ``ColumnSelect`` and ``IndexSubset`` (:pr:`8504`) :user:`fkiraly`
* [DOC] A typo in ``test_all_estimators`` (:pr:`8534`) :user:`phoeenniixx`

Maintenance
~~~~~~~~~~~

* [MNT] do not trigger VM tests for non-core estimators on framework changes (:pr:`8497`) :user:`fkiraly`
* [MNT] CI steps to test by estimator with estimator specific dependencies, controlled by tag for separate VM (:pr:`7087`) :user:`fkiraly`, :user:`julianfong`
* [MNT] fix two instances of empty strategy in GHA (:pr:`8500`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Bump ``actions/setup-python`` from ``4`` to ``5`` (:pr:`8507`) :user:`dependabot[bot]`
* [MNT] full test run on mid-to-lower dependency version range, 2023 state of core deps (:pr:`4016`) :user:`fkiraly`
* [MNT] replace ``dorny/paths-filter`` third party action with ``git diff`` call in ``detect-package-change`` (:pr:`8556`) :user:`fkiraly`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``sklearn`` tag inspection in ``scikit-learn < 1.6`` (:pr:`8546`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Fix ``TimesFM`` ``_safe_import`` (:pr:`8511`) :user:`thearshkumar`

Test framework
^^^^^^^^^^^^^^

* [BUG] fix ``run_test_for_module`` usage in ``tests:libs`` tag (:pr:`8548`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`Burnie-Murray`,
:user:`ericjb`,
:user:`fkiraly`,
:user:`Ghxst07`,
:user:`IsaiasRT`,
:user:`jgyasu`,
:user:`julianfong`,
:user:`phoeenniixx`,
:user:`thearshkumar`,
:user:`Tirath5504`,
:user:`xenonnn4w`


Version 0.38.3 - 2025-07-04
---------------------------

Hotfix for failures of ``ChronosForecaster`` and ``TinyTimeMixerForecaster``.

Contents
~~~~~~~~

* [BUG] fix accidental removal of dataclass types in ``ChronosForecaster`` and ``TinyTimeMixerForecaster`` (:pr:`8488`) :user:`fkiraly`

Version 0.38.2 - 2025-07-03
---------------------------

``transformers 4.53`` compatibility patch, minor maintenance and documentation updates.

Contents
~~~~~~~~

* [MNT] CI: ``Add ubuntu-22.04-arm`` runners to enhance arm aarch64 architecture testing and maintenance (:pr:`7695`) :user:`abhishek-iitmadras`
* [MNT] fix: add ``aarch64`` installation constraint for ``esig`` and ``ts2vg`` (:pr:`8471`) :user:`abhishek-iitmadras`
* [MNT] Skip mlflow test jobs if ``sktime`` folder or ``pyproject.toml`` is untouched (:pr:`8474`) :user:`yarnabrina`
* [MNT] replace unsafe imports from ``torch`` and ``transformers`` with ``_safe_import`` pattern (:pr:`8476`) :user:`fkiraly`
* [MNT] update ``transformers`` imports for 4.53 compatibility (:pr:`8478`) :user:`fkiraly`
* [DOC] use clearer language in extension template preamble (:pr:`8466`) :user:`fkiraly`
* [DOC] add missing API reference for ``GreykiteForecaster`` (:pr:`8472`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`abhishek-iitmadras`,
:user:`fkiraly`,
:user:`yarnabrina`


Version 0.38.1 - 2025-06-26
---------------------------

``scikit-learn 1.7`` compatibility hotfix, thanks go to :user:`andretheronsa`.

Contents
~~~~~~~~

* [BUG] fix forecasting metric functions incompatible with ``scikit-learn 1.7`` (:pr:`8459`) :user:`andretheronsa`
* [MNT] revert docs to pre-8385 state (:pr:`8454`, :pr:`8444`) :user:`fkiraly`, :user:`yarnabrina`

Contributors
~~~~~~~~~~~~

:user:`andretheronsa`,
:user:`fkiraly`,
:user:`yarnabrina`


Version 0.38.0 - 2025-06-24
---------------------------

Maintenance release with scheduled deprecations and change actions.

For the last non-maintenance content update, see 0.37.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numpy`` (core dependency) bounds have been updated to ``<2.4``
* ``pandas`` (core dependency) bounds have been updated to ``<2.4``
* ``scikit-learn`` (core dependency) bounds have been updated to ``<1.8``
* ``scipy`` (core dependency) bounds have been updated to ``<1.17``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* deprecated methods from ``BaseBenchmark`` have been removed
* ``forecasting_validation`` utility has been removed - users should call ``ForecastingBenchmark`` instead

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* unused copies datasets have been removed from ``sktime.datasets.data``.
  Users should replace any direct read of data files in ``sktime.datasets.data`` with loading
  via dataset classes or loader functions. For example, reading ``ArrowHead_TRAIN.tsv``
  should be replaced by calling ``load`` from
  ``sktime.datasets.classification.ArrowHead``.

Forecasting
^^^^^^^^^^^

* removed: the ``proba`` module has been removed from ``sktime``. Users should replace
  imports from ``sktime.proba`` with imports from ``skpro.distributions``, in the ``skpro`` package.

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update pandas requirement from ``<2.3.0,>=1.1`` to ``>=1.1,<2.4.0`` (:pr:`8349`) :user:`dependabot[bot]`
* [MNT] lint ``conf.py`` (:pr:`8437`) :user:`fkiraly`
* [MNT] increase ``joblib`` bound to ``joblib<1.7`` (:pr:`8424`) :user:`fkiraly`
* [MNT] revert documentation PR 8385 (:pr:`8442`) :user:`fkiraly`
* [MNT] add ``scipy<1.16`` bounds to incompatible estimators (:pr:`8447`) :user:`fkiraly`
* [MNT] raise ``numpy`` bound to ``numpy<2.4`` (:pr:`8414`) :user:`fkiraly`
* [MNT] 0.38.0 deprecations and change actions (:pr:`8429`) :user:`fkiraly`
* [MNT] Delete Redundant Dataset Files (:pr:`8441`) :user:`jgyasu`
* [MNT] ``sklearn 1.7`` compatibility (:pr:`8439`) :user:`fkiraly`
* [MNT] raise ``scikit-learn`` bound to  ``<1.8.0`` (:pr:`8402`) :user:`fkiraly`
* [MNT] Delete Redundant Dataset Files (:pr:`8441`) :user:`jgyasu`

Documentation
~~~~~~~~~~~~~

* [DOC] Add new reconcilers to API reference (:pr:`8440`) :user:`felipeangelimvieira`

Fixes
~~~~~

* [BUG] Documentation ``conf.py`` is missing mandatory extensions (:pr:`8435`) :user:`felipeangelimvieira`
* [BUG] fix sphinx changelog link generation and panel overview (:pr:`8432`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`felipeangelimvieira`,
:user:`fkiraly`,
:user:`jgyasu`,
:user:`yarnabrina`


Version 0.37.1 - 2025-06-22
---------------------------

Highlights
~~~~~~~~~~

* new reconciler module, new non-negative reconciliation (:pr:`7697`) :user:`felipeangelimvieira`
* ``ClassificationBenchmark`` and ``evaluate`` utility for benchmarking time series classifiers (:pr:`8267`, :pr:`8357`) :user:`ksharma6`, :user:`jgyasu`
* ``momentfm`` foundation model forecaster (:pr:`6570`) :user:`julian-fong`
* ``momentfm`` foundation model time series classifier  (:pr:`8263`) :user:`julian-fong`
* ``ForecastKnownValues`` can now handle multi-index prescribed forecasts (:pr:`8236`) :user:`RobKuebler`
* sliding greedy splitter (:pr:`8168`) :user:`marrov`
* forecast ``evaluate`` utility can now handle temporal and global splits (:pr:`8064`) :user:`benHeid`
* ``SkforecastRecursive`` now supports in-sample ``predict_quantiles`` (:pr:`8255`) :user:`nahcol10`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``optuna`` (tuning soft dependency) bounds have been updated to ``<4.5``

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] improve formatting of ``_safe_import`` docstrings (:pr:`8226`) :user:`fkiraly`
* [ENH] ``_placeholder_record`` to allow mirroring of multiple locations, update of ``skchange`` import locations (:pr:`8232`) :user:`fkiraly`
* [ENH] avoid all-tags retrieval, add package name to tag aliaser (:pr:`8401`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add temporal global split to forecast ``evaluate`` utility (:pr:`8064`) :user:`benHeid`
* [ENH] sliding greedy splitter (:pr:`8168`) :user:`marrov`
* [ENH] make ``numpy`` output coercions consistent in metrics and distances (:pr:`8194`) :user:`fkiraly`
* [ENH] Visualisation utility for global splits (:pr:`8204`) :user:`benHeid`
* [ENH] Add ``relative_to`` parameter to percentage error metrics to enable relative-by-prediction metrics - part 1, functions (:pr:`8266`) :user:`OmBiradar`
* [ENH] refactor forecasting metrics into individual private submodules (:pr:`8279`) :user:`fkiraly`
* [ENH] enforce ``MeanSquaredErrorPercentage`` to be positive (:pr:`8318`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Use ``sktime`` Provided Dataset in ``TSC`` Dataset Loaders (:pr:`8416`) :user:`jgyasu`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add ``is_hierarchical`` method to check whether a dataframe is hierarchical (:pr:`8170`) :user:`gbilleyPeco`

Documentation build
^^^^^^^^^^^^^^^^^^^

* [ENH] Speed up docs building and minor docs fixes (:pr:`8385`) :user:`mateuszkasprowicz`

Forecasting
^^^^^^^^^^^

* [ENH] interfacing ``momentfm`` forecaster as a deep learning module  (:pr:`6570`) :user:`julian-fong`
* [ENH] make ``ForecastKnownValues`` multiindex-ready (:pr:`8236`) :user:`RobKuebler`
* [ENH] Add regularization hyperparameter in ``ReconcilerForecaster`` (:pr:`7660`) :user:`HarshvirSandhu`
* [ENH] ``Greykite`` forecaster integration (:pr:`7902`) :user:`vedantag17`
* [ENH] change forecaster default tag value of `capability:categorical_in_X` to `True` to enable composition case (:pr:`8231`) :user:`fkiraly`
* [ENH] ``SkforecastRecursive`` - support in-sample ``predict_quantiles`` (:pr:`8255`) :user:`nahcol10`
* [ENH] enable univariate mode for ``DynamicFactor`` forecaster (:pr:`8345`) :user:`fkiraly`
* [ENH] minor improvements to ``MultiplexForecaster`` (:pr:`8422`) :user:`fkiraly`

MLOps & Deployment
^^^^^^^^^^^^^^^^^^

* [ENH] Fix MLflow 3.0 compatibility while maintaining 2.x support (:pr:`8395`) :user:`amanmogal`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``skchange`` homogenization: variable identification + minor fixes (:pr:`7509`) :user:`Tveten`
* [ENH] update of ``skchange`` import locations (:pr:`8232`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Extending categorical framework support in ``X`` to time series classifiers (:pr:`8114`) :user:`Ankit-1204`
* [ENH] Make grid search parameters in ``ShapeDTW`` configurable to enable faster testing (:pr:`8324`) :user:`benHeid`
* [ENH] ``momentfm`` classifier  (:pr:`8263`) :user:`julian-fong`
* [ENH] ``evaluate`` for TSC and TSR (:pr:`8267`, :pr:`6888`) :user:`jgyasu`, :user:`ksharma6`
* [ENH] Second Set of Test Parameters ``TimeSeriesForest`` (:pr:`8337`) :user:`nmwitzig`
* [ENH] Add ``predict_proba`` tag for classifier to estimator overview table (:pr:`8344`) :user:`jgyasu`
* [ENH] Add parallelization support for TSC ``evaluate`` (:pr:`8347`) :user:`jgyasu`
* [ENH] ``ClassificationBenchmark`` for benchmarking time series classifiers (:pr:`8357`) :user:`jgyasu`
* [ENH] Tests for TSC ``evaluate`` Parallel Backend (:pr:`8359`) :user:`jgyasu`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] make ``numpy`` output coercions consistent in metrics and distances (:pr:`8194`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Extending categorical framework support in ``X`` to time series regressors (:pr:`8114`) :user:`Ankit-1204`
* [ENH] ``evaluate`` for TSC and TSR (:pr:`8267`, :pr:`6888`) :user:`jgyasu`, :user:`ksharma6`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Enable ``EnbPIForecaster`` to work with ``sktime`` native bootstrap algorithms (:pr:`7562`) :user:`benHeid`
* [ENH] Simplify ``HampelFilter`` code and add a unit test (:pr:`8249`) :user:`RobKuebler`
* [ENH] Add missing space to ``Pipeline`` constructor warning (:pr:`8275`) :user:`yury-fedotov`
* [ENH] Implement reconcilers as transformations, and add new non-negative reconciliation (:pr:`7697`) :user:`felipeangelimvieira`
* [ENH] faster ``MovingBlockBootstrapTransformer`` tests, improved docstring (:pr:`8420`) :user:`fkiraly`

Test Framework
^^^^^^^^^^^^^^

* [ENH] move ``run_doctest`` to ``scikit-base`` (:pr:`8319`) :user:`fkiraly`
* [ENH] refactor test flag logic to ``tests._config`` (:pr:`8000`) :user:`fkiraly`
* [ENH] test framework: "core classes" and non-core classes with different test trigger conditions (:pr:`8408`) :user:`fkiraly`
* [ENH] core dependency changes also trigger estimator tests (:pr:`8415`) :user:`fkiraly`
* [ENH] remove some unstable and long running estimators from the core testing set (:pr:`8421`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] mathematical reference for probabilistic forecasting metrics (:pr:`8213`) :user:`fkiraly`
* [DOC] improve ``VARReduce`` docstring (:pr:`8179`) :user:`fkiraly`
* [DOC] GC.OS sponsoring badge in ``README.md`` (:pr:`8320`) :user:`fkiraly`
* [DOC] add missing imports in ``fracdiff`` docstrings (:pr:`8317`) :user:`fkiraly`
* [DOC] fix broken docstring of ``KNeighborsTimeSeriesClassifierTslearn`` (:pr:`8341`) :user:`fkiraly`
* [DOC] mathematical formulae for MASE and MedASE (:pr:`8339`) :user:`piyushbiraje`
* [DOC] Add reference to the updated roadmap page in ``contributing.rst`` (:pr:`8350`) :user:`jgyasu`
* [DOC] fix ``KNeighborsTimeSeriesClassifierTslearn`` docstring (:pr:`8410`) :user:`fkiraly`
* [DOC] Fix citation formatting in ``lower_bounding.py`` to resolve doc warnings (:pr:`8389`) :user:`mohamed-halemo`
* [DOC] Fix failing doctest in ``ARLagOrderSelector`` example (:pr:`8407`) :user:`andoriyaprashant`
* [DOC] fix ``MomentFMClassifier`` docstring example (:pr:`8419`) :user:`fkiraly`
* [DOC] Update ``glossary.rst`` (:pr:`8214`) :user:`pcpp94`
* [DOC] Improves documentation in ``Testing and continuous integration`` webpage (:pr:`8247`) :user:`julian-fong`
* [DOC] Fix Docstring Example of Distance Based Classifiers (:pr:`8313`) :user:`jgyasu`
* [DOC] Update ``utils.rst`` API reference to add ``plot_windows`` (:pr:`7993`) :user:`Prahitha`
* [DOC] Fix documentation typos throughout the code base5 (:pr:`8301`) :user:`szepeviktor`

Maintenance
~~~~~~~~~~~

* [MNT] remove soft dependency from ``ForecastingOptunaSearchCV`` docstring example (:pr:`8202`) :user:`fkiraly`
* [MNT] fix ``VECM`` docstring example skip (:pr:`8207`) :user:`fkiraly`
* [MNT] fix ``apply_split`` doctest and skip ``SARIMAX`` failures (:pr:`8220`) :user:`fkiraly`
* [MNT] remove ``stefanzweifel/git-auto-commit-action`` from ``all-contributors`` workflow (:pr:`8369`) :user:`fkiraly`
* [MNT] add ``scipy<1.16`` bound to ``statsforecast`` and ``pmdarima`` based forecasters (:pr:`8427`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``pytest-timeout`` requirement from ``<2.4,>=2.1`` to ``>=2.1,<2.5`` (:pr:`8242`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``pytest-xdist`` requirement from ``<3.7,>=3.3`` to ``>=3.3,<3.8`` (:pr:`8303`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``pytest`` requirement from ``<8.4,>=7.4`` to ``>=7.4,<8.5`` (:pr:`8338`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``pytorch-forecasting`` requirement from ``<1.4.0,>=1.0.0`` to ``>=1.0.0,<1.5.0`` (:pr:`8399`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``optuna`` requirement from ``<4.3`` to ``<4.4`` (:pr:`8197`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``optuna`` requirement from ``<4.4`` to ``<4.5`` (:pr:`8400`) :user:`dependabot[bot]`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix links to documentation from estimator html repr (:pr:`8178`) :user:`mateuszkasprowicz`
* [BUG] ``_safe_import`` to avoid failures due to soft dependency chains in ``sktime/libs/uni2ts/forecast.py`` (:pr:`8192`) :user:`jgyasu`
* [BUG] fix ``_check_soft_dependencies`` error message if version is wrong (:pr:`8430`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``fh`` handling in greedy splitters (:pr:`8200`) :user:`marrov`
* [BUG] Fix ``"kkwargs"`` typo in ``ForecastingBenchmark`` (:pr:`8306`) :user:`yury-fedotov`
* [BUG] Fix boundary equality in ``EmpiricalCoverage`` (:pr:`8372`) :user:`marrov`

Forecasting
^^^^^^^^^^^

* [BUG] Fix aggregation function assignment in ``EnbPI`` class (:pr:`8230`) :user:`marrov`
* [BUG] fix recursive reduction tests (:pr:`8274`) :user:`fkiraly`
* [BUG] fix pandas future warning in ``pytorch-forecasting`` adapter due to in-place modification of a copy (:pr:`8269`) :user:`jobs-git`
* [BUG] fix: use names keyword instead of name (:pr:`8257`) :user:`RobKuebler`
* [BUG] fix wrong return of fit in doc tests of ``MoiraiForecaster`` and ``TimeLLM`` (:pr:`8326`) :user:`benHeid`
* [BUG] fix incorrect scitype inference in forecasting pipelines for polymorphic forecasters (:pr:`8237`) :user:`nahcol10`
* [BUG] remove broken reducer tests (:pr:`8412`) :user:`fkiraly`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fixed ``AlignerDTW`` when ``window_size`` needs to be passed given ``window_type`` (:pr:`8124`) :user:`OmBiradar`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``RotationForest`` for a custom ``base_estimator`` (:pr:`8270`) :user:`fkiraly`
* [BUG] reindex features in ``TSFreshClassifier.predict_proba`` to match training columns (:pr:`8285`) :user:`Pranavsingh431`

Transformations
^^^^^^^^^^^^^^^

* [BUG] Fix ``Aggregator`` ``inverse_transform`` being skipped (:pr:`8358`) :user:`felipeangelimvieira`

Test framework
^^^^^^^^^^^^^^

* [BUG] fix accidental failure in fixture generating utility ``_get_parallel_test_fixtures``, (:pr:`8193`) :user:`fkiraly`
* [BUG] fix differential testing logic for ``DateTimeFeatures`` specific test (:pr:`8293`) :user:`andoriyaprashant`

Contributors
~~~~~~~~~~~~

:user:`amanmogal`,
:user:`andoriyaprashant`,
:user:`Ankit-1204`,
:user:`benHeid`,
:user:`felipeangelimvieira`,
:user:`fkiraly`,
:user:`gbilleyPeco`,
:user:`HarshvirSandhu`,
:user:`jgyasu`,
:user:`jobs-git`,
:user:`julian-fong`,
:user:`ksharma6`,
:user:`marrov`,
:user:`mateuszkasprowicz`,
:user:`mohamed-halemo`,
:user:`nahcol10`,
:user:`nmwitzig`,
:user:`OmBiradar`,
:user:`pcpp94`,
:user:`piyushbiraje`,
:user:`Prahitha`,
:user:`Pranavsingh431`,
:user:`RobKuebler`,
:user:`szepeviktor`,
:user:`Tveten`,
:user:`vedantag17`,
:user:`yury-fedotov`


Version 0.37.0 - 2025-04-12
---------------------------

Maintenance release with scheduled deprecations and change actions.

For the last non-maintenance content update, see 0.36.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``keras-self-attention`` (deep learning soft dependency) is no longer a soft dependency.
  The package has been abandoned and is now vendored in ``sktime``.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting and transformation pipelines can now be built with an ``scikit-learn``
estimator directly, without needing to wrap in ``TabularToSeriesAdaptor``.

The behaviour is the same as before, but the ``TabularToSeriesAdaptor`` is now optional.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* deprecated: the ``handles-missing-data`` tag is deprecated and renamed to ``capability:missing_values``,
  to be consistent with other estimator types. The old tag name ``handles-missing-data`` can be used until 1.0.0,
  when it will be removed, but will raise a deprecation warning.
* removed: the deprecated ``HierarchyEnsembleForecaster.fitted_list`` parameter has been removed.
  Users should use ``get_fitted_params`` or ``forecasters_`` instead.

Time Series Anomalies, Changepoints, Segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* removed: the deprecated ``annotation`` module has been removed. Users should replace
  imports from ``sktime.annotation`` with imports from ``sktime.detection``.
* removed: the deprecated ``Y`` argument in detector methods has been removed.
  Instead, users should use the ``y`` argument.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``_safe_import`` to allow multiple inheritance from multiple mock classes (:pr:`8061`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] refactor ``datatypes`` registry to ``scikit-base`` records (:pr:`7816`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] remove accidental ``univariate-only`` tags from forecasters (:pr:`8180`) :user:`fkiraly`
* [ENH] start rename of ``handles-missing-data`` tag to ``capability:missing_values`` (:pr:`7917`) :user:`fkiraly`
* [ENH] automatic transformer coercion in explicit forecasting pipeline specification syntax (:pr:`8153`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] automatic transformer coercion in explicit transformer pipeline specification syntax (:pr:`8160`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] ``0.37.0`` deprecations and change actions (:pr:`8148`) :user:`fkiraly`
* [MNT] skip some known failing tests (:pr:`8152`) :user:`fkiraly`
* [MNT] docstring example fixes and test skips (:pr:`8159`) :user:`fkiraly`
* [MNT] temporary skip ``SCINetForecaster`` (:pr:`8171`) :user:`fkiraly`
* [MNT] remove ``tsbootstrap`` soft dependency from ``all_extras_pandas2`` dependency set (:pr:`8174`) :user:`fkiraly`
* [MNT] vendor abandoned ``keras-self-attention`` library (:pr:`8155`) :user:`fkiraly`
* [MNT] skip tests with ``ray`` parallelization fixtures (:pr:`8188`) :user:`fkiraly`
* [MNT] skip ``VECM`` doctest due to ``pandas 1`` incompatibility (:pr:`8187`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix ``scitype`` return in case ``coerce_to_list=False`` and ``force_single_scitype=False`` if two or more types are detected (:pr:`8133`) :user:`fkiraly`
* [BUG] Stop Importing Modules if Raised an Exception in ``_safe_import`` (:pr:`8182`) :user:`jgyasu`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`jgyasu`


Version 0.36.1 - 2025-04-04
---------------------------

Highlights
~~~~~~~~~~

* ``Time-LLM`` forecaster (:pr:`7663`) :user:`jgyasu`
* ``TimeMoE`` forecaster (:pr:`7869`) :user:`PranavBhatP`
* support for ``chronos-bolt`` in ``ChronosForecaster`` (:pr:`7718`) :user:`PranavBhatP`
* ``simdkalman``-based Kalman filter transformers (:pr:`8030`) :user:`oseiskar`
* ``ray`` parallelization backend (:pr:`8031`) :user:`LHoelper`
* ``HierarchyEnsembleForecaster`` can now select different parallelization backends (:pr:`7954`) :user:`LHolper`
* ``ADIDA`` intermittency forecaster from ``statsforecast`` (:pr:`7754`) :user:`vedantag17`
* ``SeasonalDummies`` - one hot encoding for seasonal categorical variable transformer (:pr:`7915`) :user:`ericjb`
* Revised Forecasting Benchmarking Module (:pr:`7603`) :user:`benHeid`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``tensorflow`` (deep learning soft dependency) bounds have been updated to ``<2.20``
* ``dask`` (data container and parallelization back-end soft dependency) bounds have been updated to ``<2025.2.1,>2024.8.2``
* ``ray`` is now a soft dependency (parallelization back-end)

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

* all native parallelization locations now accept ``"ray"`` as a parallelization backend, for example
    forecasting parameter tuning, or hierarchical parallelization via ``set_config``

* ``ForecastingBenchmark`` has been reworked:

  * accepts ``sktime``-in-memory data formats and dataset loaders
  * provides different handlers for benchmarking outputs, including ``json``, ``csv``, and ``parquet``.
  * supports global forecasters

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add utility ``_safe_import`` for programmatic soft dependency isolation (:pr:`7702`) :user:`jgyasu`
* [ENH] private utilities for safe argument passing to function with unknown signature (:pr:`7766`) :user:`fkiraly`
* [ENH] extend ``_check_soft_dependencies`` to allow dependency disjunctions (:pr:`7943`) :user:`fkiraly`
* [ENH] refactor ``scitype`` detection logic and meta-estimator clone logic to include ``sklearn`` estimator types (:pr:`8131`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Extend forecasting benchmark to global setting (:pr:`6774`) :user:`XinyuWuu`
* [ENH] Add error handling to ``cINNForecaster``'s ``CurveFitForecaster`` (:pr:`7602`) :user:`Utkarsh-Aggarwal`
* [ENH] Revision Forecasting Benchmarking Module (:pr:`7603`) :user:`benHeid`
* [ENH] Extend benchmarking to accept sktime-in-memory data formats (:pr:`5055`) :user:`hazrulakmal`
* [ENH] benchmarking: make write to ``csv`` file optional (:pr:`7850`) :user:`fkiraly`
* [ENH] speed up forecasting ``evaluate`` benchmark input checks (:pr:`7899`) :user:`fkiraly`
* [ENH] coerce scalar forecasting metric outputs to ``float`` (:pr:`8074`) :user:`fkiraly`
* [ENH] Ensure Forecasting Metrics Return ``np.float64`` (:pr:`8099`) :user:`amitsubhashchejara`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Data loader functions for datasets to return ``y`` with numeric ``dtype`` (:pr:`7588`) :user:`vedantag17`

Forecasting
^^^^^^^^^^^

* [ENH] ``STLForecaster`` - added method ``plot_components`` (:pr:`6423`) :user:`ericjb`
* [ENH] ``ADIDA`` intermittency forecaster from ``statsforecast`` (:pr:`7754`) :user:`vedantag17`
* [ENH] add clusterer use to ``GroupByCategoryForecaster`` and docstrings (:pr:`7782`) :user:`fkiraly`
* [ENH] Implement support for ``chronos-bolt`` in ``ChronosForecaster`` (:pr:`7718`) :user:`PranavBhatP`
* [ENH] ``HierarchyEnsembleForecaster`` parallelization backends (:pr:`7954`) :user:`LHoelper`
* [ENH] improve methodology test coverage for ``DirectReductionForecaster`` and ``RecursiveReductionForecaster`` (:pr:`7770`) :user:`PranavBhatP`
* [ENH] reducer - minor code clarity refactor (:pr:`7556`) :user:`fkiraly`
* [ENH] add ``fit_strategy`` for ``TinyTimeMixerForecaster`` (:pr:`7648`) :user:`Sohaib-Ahmed21`
* [ENH] TimeLLM for Forecasting (vendored) (:pr:`7663`) :user:`jgyasu`
* [ENH] Enable the HF Transformers Forecaster to pass model as object (:pr:`7689`) :user:`Spinachboul`
* [ENH] ES-RNN Forecaster (:pr:`7772`) :user:`Ankit-1204`
* [ENH] move naive forecasters to separate folder (:pr:`8067`) :user:`fkiraly`
* [ENH] ``TimeMoE`` forecaster (vendored) (:pr:`7869`) :user:`PranavBhatP`

Parameter estimation
^^^^^^^^^^^^^^^^^^^^

* [ENH] Extended parameter estimator base class with y in ``fit`` (:pr:`7737`) :user:`satvshr`
* [ENH] test parameter estimator ``update`` in suite tests (:pr:`7952`) :user:`fkiraly`

Registry and search
^^^^^^^^^^^^^^^^^^^

* [ENH] change ``imports`` utility to produce public import paths (:pr:`8073`) :user:`fkiraly`

Test Framework
^^^^^^^^^^^^^^

* [ENH] Test case to ensure an ``AssertionError`` is thrown if ``EXCLUDED_TESTS_BY_TEST`` is not updated (:pr:`7622`) :user:`satvshr`
* [ENH] fix ``test_excluded_tests_by_test`` for ``HFTransformersForecaster`` (:pr:`7882`) :user:`fkiraly`
* [ENH] improve condition and error message in ``test_excluded_tests_by_test`` (:pr:`7904`) :user:`fkiraly`
* [ENH] trigger differential tests if core framework modules change (:pr:`7923`) :user:`fkiraly`
* [ENH] add some missing differential test skips (:pr:`8004`) :user:`fkiraly`
* [ENH] ``check_estimator`` verbose output on passed and failed tests if ``raise_exceptions=True`` (:pr:`8047`) :user:`fkiraly`
* [ENH] handle ``BaseForecaster.predict_proba`` ``skpro`` dependency in ``TestAllEstimators`` (:pr:`8023`) :user:`fkiraly`
* [ENH] minor linting fix in ``tests._config`` (:pr:`7912`) :user:`fkiraly`
* [ENH] Relax Panel-To-Panel transformations to allow changing the number of instances (:pr:`7991`) :user:`felipeangelimvieira`
* [ENH] catch ``test_fit_idempotent`` ``predict_proba`` soft dependency error (:pr:`8076`) :user:`fkiraly`

Time Series Anomalies, Changepoints, Segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Time Series AUPRC Anomaly detection metric based on QuoVadisTAD (:pr:`7729`) :user:`Ankit-1024`

Transformations
^^^^^^^^^^^^^^^

* [ENH] param sets for ``MiniRocket`` (:pr:`7814`) :user:`Bergschaf`
* [ENH] added test parameters to ``Rocket`` estimator (:pr:`7813`) :user:`fkiraly`
* [ENH] Adds Seasonal dummies features via a transformer ``SeasonalDummies`` (one hot encoding for seasonal categorical variable) (:pr:`7915`) :user:`ericjb`
* [ENH] repeater bootstrap (:pr:`5854`) :user:`fkiraly`
* [ENH] Use ``RBFLayer``  to do the transformations in ``RBFTransformer`` and move ``RBFLayer`` and ``RBFNetwork`` to ``networks`` (:pr:`7730`) :user:`phoeenniixx`
* [ENH] Use valid covariance matrices in Kalman filter unit tests (:pr:`8029`) :user:`oseiskar`
* [ENH] move Kalman filter transformers into folder module (:pr:`8066`) :user:`fkiraly`
* [ENH] Add ``simdkalman``-based Series and Panel transformers (:pr:`8030`) :user:`oseiskar`
* [ENH] Allow ``Merger`` to work on hierarchical inputs (:pr:`8071`) :user:`wilsbj`

Documentation
~~~~~~~~~~~~~

* [DOC] minor fixes to data types documentation (:pr:`7777`) :user:`fkiraly`
* [DOC] fix link to developer guide in new contributor instructions (:pr:`7842`) :user:`fkiraly`, :user:`yarnabrina`
* [DOC] update enbpi docstrings (:pr:`7835`) :user:`Spinachboul`
* [DOC] Creating template for performance metrics for detection (:pr:`7740`) :user:`Ankit-1204`
* [DOC] fixing examples link (:pr:`7911`) :user:`fkiraly`
* [DOC] ``FCNClassifier`` - add Wang et al reference (:pr:`7884`) :user:`itsbharatj`
* [DOC] added docstring to the ``HierarchicalDask`` class (:pr:`7684`) :user:`TomatoChocolate12`
* [DOC] clarify assumptions on function ``fun`` in ``utils.parallel.parallelize`` (:pr:`7823`) :user:`fkiraly`
* [DOC] minor typo fix in ``add_estimators.rst`` (:pr:`7956`) :user:`fkiraly`
* [DOC] Added example for ``AlignerNaive`` and ``AlignerLuckyDtw`` (:pr:`7795`) :user:`haroon0x`
* [DOC] fix ``RotationForest`` docstring example (:pr:`7978`) :user:`fkiraly`
* [DOC] minor linting improvement (:pr:`7987`) :user:`fkiraly`
* [DOC] extension templates improvements (:pr:`7898`) :user:`fkiraly`
* [DOC] improved API reference for ``python_dependencies`` tag (:pr:`8022`) :user:`fkiraly`
* [DOC] fix ``FCNClassifier`` docstring (:pr:`8044`) :user:`tapyu`
* [DOC] fix a few broken glossary refs (:pr:`8050`) :user:`fkiraly`
* [DOC] add clear reference to ``ReconcilerForecaster`` in ``Reconciler`` documentation (:pr:`8045`) :user:`fkiraly`
* [DOC] remove some failing docstring examples (:pr:`8121`) :user:`fkiraly`
* [DOC] docstring example fixes - functions (:pr:`8126`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Removes ``MiniRocket`` from ``EXCLUDED_TESTS_BY_TEST`` list to fix CI failures (:pr:`7860`) :user:`satvshr`
* [MNT] Add LLM prompt to template (:pr:`7851`) :user:`felipeangelimvieira`
* [MNT] Avoid skipping of unit tests of several forecasters (:pr:`7826`) :user:`yarnabrina`
* [MNT] temporary skip of ``MACNNClassifier`` failing tests (:pr:`7959`) :user:`fkiraly`
* [MNT] temporary skip of ``MCDCNNClassifier`` failing tests (:pr:`7960`) :user:`fkiraly`
* [MNT] remove ``tj-actions`` (:pr:`7989`) :user:`fkiraly`
* [MNT] move release to trusted publishers (:pr:`7990`) :user:`fkiraly`
* [MNT] temporary skip of ``VARMAX`` tests due to timeout (:pr:`7986`) :user:`fkiraly`
* [MNT] isolate ``pykan`` imports inside estimator (:pr:`6885`) :user:`fkiraly`
* [MNT] temporary skip of ``pytorch-forecasting`` tests until resolution of #7997 (:pr:`7998`) :user:`fkiraly`
* [MNT] Updating pre-commit hooks and running all hooks on all files (:pr:`7996`) :user:`yarnabrina`
* [MNT] temporary skip of ``STDBSCAN`` clusterer (:pr:`8024`) :user:`fkiraly`
* [MNT] For ``TSFreshFeatureExtractor`` remove upper bound of ``scipy`` set lower for ``tsfresh`` (:pr:`7847`) :user:`benHeid`
* [MNT] lint ``test_kalman_filter`` (:pr:`8054`) :user:`fkiraly`
* [MNT] increase ``pytorch-forecasting`` bound (:pr:`7783`) :user:`fkiraly`
* [MNT] Update ``pyproject.toml`` to install tensorflow up until python 3.12 (:pr:`7865`) :user:`Reckadon`
* [MNT] remove ``numpy 2`` dependency handler from ``BaseObject`` (:pr:`7955`) :user:`fkiraly`
* [MNT] address ``numpy`` array assignment deprecation (:pr:`7919`) :user:`fkiraly`
* [MNT] address some ``pandas`` deprecation warnings (:pr:`7866`) :user:`fkiraly`
* [MNT] temporary skip for ``DistanceFeatures`` until fix of known failures (:pr:`8078`) :user:`fkiraly`
* [MNT] temporary skip for ``TimeSeriesKvisibility`` until fix of known failures (:pr:`8079`) :user:`fkiraly`
* [MNT] Removes ``MiniRocket`` from ``EXCLUDED_TESTS_BY_TEST`` list to fix CI failures (:pr:`7860`) :user:`satvshr`
* [MNT] temporary skip of ``pytorch-forecasting`` tests until resolution of #7997 (:pr:`7998`) :user:`fkiraly`
* [MNT] Temporarily remove ``RecursiveReductionForecaster`` from unit tests (:pr:`8081`) :user:`felipeangelimvieira`
* [MNT] skip early classifier ``TEASER`` in ``test_multiprocessing_idempotent`` (:pr:`8085`) :user:`fkiraly`
* [MNT] skip ``test_transformation_can_return_new_instances`` until resolution of #8084 (:pr:`8086`) :user:`fkiraly`
* [MNT] remove ``dask`` from 3.13 dep sets due to failure of dependency resolution (:pr:`8101`) :user:`fkiraly`
* [MNT] Remove debugging line from test_check_estimator (:pr:`8104`) :user:`felipeangelimvieira`
* [MNT] update ``PyKANForecaster`` dependency set (:pr:`8109`) :user:`fkiraly`
* [MNT] remove ``CNTCRegressor`` parameter test skip (:pr:`8122`) :user:`fkiraly`
* [MNT] prevent ``torch`` installation on ``python 3.13`` and macos (:pr:`8143`) :user:`fkiraly`
* [MNT] increase ``tensorflow`` bound to ``<2.20`` (:pr:`8119`) :user:`fkiraly`
* [MNT] update ``dask`` version to ``dask<2025.2.1,>2024.8.2`` (:pr:`8083`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``sphinx-gallery`` requirement from ``<0.19.0`` to ``<0.20.0`` (:pr:`7819`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``dask`` requirement from ``<2024.8.1`` to ``<2025.2.1`` (:pr:`7857`) :user:`dependabot[bot]`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``_safe_import`` and Add Tests (:pr:`7888`) :user:`jgyasu`
* [BUG] safer context manager for ``pandas 2.2`` warning suppression (:pr:`7910`) :user:`fkiraly`
* [BUG] fix ``_check_estimator_deps`` in disjunction case (:pr:`8025`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Add missing frequencies to ``load_forecastingdata`` (:pr:`7575`) :user:`benHeid`
* [BUG] fix ``load_fpp3`` with fallback URL to avoid failure from changing CRAN URLs (:pr:`7799`) :user:`ericjb`

Data Types, Checks, Conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] conversion ``Series``-``pd.DataFrame`` to ``Series``-``pd.Series`` now retains original column name as attr name in ``pd.Series`` (:pr:`7762`) :user:`ericjb`
* [BUG] fix unpack error from ``check_align`` in ``datatypes.alignment`` (:pr:`7821`) :user:`geetu040`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``BaggingForecaster.predict_proba`` (:pr:`7791`) :user:`fkiraly`
* [BUG] fix (str, forecaster, count) parametrization for ``EnsembleForecaster`` (:pr:`7785`) :user:`fkiraly`
* [BUG] fix ``statsmodels`` adapter variable name for ``pd.Series`` (:pr:`7832`) :user:`fkiraly`
* [BUG] ``test_get_test_params_coverage`` throws an error when all tests are triggered (:pr:`7878`) :user:`satvshr`
* [BUG] Fix ``RecursiveReductionForecaster`` failing ``test_hierarchical_with_exogeneous`` (:pr:`7927`) :user:`felipeangelimvieira`
* [BUG] hack-fix for round trip conversions of ``pandas`` time series (:pr:`7925`) :user:`fkiraly`
* [BUG] ensure ``statsforecast`` adapter keeps track of trained forecaster (:pr:`7983`) :user:`yarnabrina`
* [BUG] Fix ``HierarchyEnsembleForecaster`` test failure (:pr:`7992`) :user:`wilsbj`
* [BUG] fix ``_HeterogenousEnsembleForecaster`` parameter inspection (:pr:`7984`) :user:`fkiraly`
* [BUG] fix ``_HeterogenousMetaForecaster`` handling of ``forecasters_`` (:pr:`8020`) :user:`fkiraly`
* [BUG] Use ``_DelegatedForecaster`` in ``HierarchicalProphet``, add upper bound to ``prophetverse`` version (:pr:`7980`) :user:`felipeangelimvieira`
* [BUG] MAPA forecaster - missing clone, using exogenous data (:pr:`7872`) :user:`satvshr`
* [BUG] fix timestamp format change in ``fh.to_absolute`` (:pr:`7914`, :pr:`8110`) :user:`XinyuWuu`
* [BUG] fix ``freq`` loss in ``NaiveForecaster`` (:pr:`8091`) :user:`XinyuWuu`

Parameter estimation
^^^^^^^^^^^^^^^^^^^^

* [BUG] fix parameter estimator missing univariate scenario and masked bugs (:pr:`7932`) :user:`fkiraly`

Test Framework
^^^^^^^^^^^^^^

* [BUG] fix failing ``TestAllForecasters`` test collection due to ``pytest`` inheritance bug (:pr:`7789`) :user:`yarnabrina`
* [BUG] fix ``check_estimator`` integration for ``TestAllGlobalForecasters`` (:pr:`7800`) :user:`fkiraly`, :user:`sohaib-ahmed21`
* [BUG] in tests, handle soft dependency in ``BaseForecaster.predict_proba`` on ``skpro`` (:pr:`7981`) :user:`fkiraly`
* [BUG] Testing util ``retrieve_scenarios should`` select scenarios for forecasters, clusterers, and classifiers (:pr:`7971`) :user:`wilsbj`
* [BUG] catch ``test_fit_idempotent`` ``predict_proba`` soft dependency error - secondary fix (:pr:`8080`) :user:`fkiraly`
* [BUG] ensure ``test_doctest_examples`` checks doctests correctly (:pr:`8065`) :user:`fkiraly`

Time Series Anomalies, Changepoints, Segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] ``BaseDetector`` - Incorrect docstring and tests for ``segments_to_change_points`` (:pr:`7640`) :user:`satvshr`

Time Series Classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix sporadic out-of-bounds error in ``ProximityStump`` and WDTW (:pr:`7836`) :user:`fkiraly`
* [BUG] skip ``RocketClassifier`` expected output test until resolved (:pr:`7922`) :user:`fkiraly`
* [BUG] Fix serialization errors in tests of ``MACNNClassifier`` (:pr:`8057`) :user:`benHeid`

Time Series Clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] ``TimeSeriesKVisibility`` - fix missing ``python_dependencies`` tag (:pr:`7972`) :user:`fkiraly`
* [BUG] fix broken clustering tests in ``TestAllClusterers`` (:pr:`7977`) :user:`fkiraly`
* [BUG] Fix failing tests for ``SklearnClustererPipeline``, ``TimeSeriesDBSCAN``, ``ClustererPipeline`` (:pr:`8028`) :user:`wilsbj`

Time Series Regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] squeeze output of ``CNTCRegressor`` (:pr:`8116`) :user:`benHeid`

Transformations
^^^^^^^^^^^^^^^

* [BUG] ``sklearn 1.6.X`` compatibility for ``TabularToSeriesAdaptor`` - handle ``stateless`` tag by ``requires_fit`` in ``adapt.py`` (:pr:`7845`) :user:`benHeid`
* [BUG] Fix infinite recursion in ``_SuppressWarningPattern`` and ``LossySetitemError`` in ``SummaryTransformer`` (:pr:`7903`) :user:`celestinoxp`
* [BUG] fix ``Series``-to-``Primitives`` transformer output index for hierarchical data (:pr:`8037`) :user:`fkiraly`
* [BUG] Handle hierarchical mtype in ``ClustererAsTransformer`` (:pr:`8013`) :user:`felipeangelimvieira`
* [BUG] Hierarchical data passed to ``ClustererAsTransformer`` fails (:pr:`8053`) :user:`wilsbj`
* [BUG] fix expected output length tests for hierarchical transformations (:pr:`8069`) :user:`fkiraly`
* [BUG] Make ``_TransformChangeNInstances`` capable of handling hierarchical test scenarios (:pr:`8092`) :user:`felipeangelimvieira`
* [BUG] Handle hierarchical input types in ``ColumnConcatenator`` correctly (:pr:`8070`) :user:`wilsbj`

On-board library: ``vmdpy``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix VMD odd length data returns even length decomposition (:pr:`8094`) :user:`danferns`, :user:`LorchZachery`

Contributors
~~~~~~~~~~~~

:user:`amitsubhashchejara`,
:user:`Ankit-1204`,
:user:`benHeid`,
:user:`Bergschaf`,
:user:`celestinoxp`,
:user:`danferns`,
:user:`ericjb`,
:user:`felipeangelimvieira`,
:user:`fkiraly`,
:user:`geetu040`,
:user:`haroon0x`,
:user:`hazrulakmal`,
:user:`itsbharatj`,
:user:`jgyasu`,
:user:`LHoelper`,
:user:`LorchZachery`,
:user:`oseiskar`,
:user:`phoeenniixx`,
:user:`PranavBhatP`,
:user:`Reckadon`,
:user:`satvshr`,
:user:`Sohaib-Ahmed21`,
:user:`Spinachboul`,
:user:`tapyu`,
:user:`TomatoChocolate12`,
:user:`Utkarsh-Aggarwal`,
:user:`vedantag17`,
:user:`wilsbj`,
:user:`XinyuWuu`,
:user:`yarnabrina`


Version 0.36.0 - 2025-02-03
---------------------------

Maintenance release with scheduled updates to version bounds.

For the last non-maintenance content update, see 0.35.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numpy`` (core dependency) bounds have been updated to ``<2.3.0``
* ``scikit-learn`` (core dependency) bounds have been updated to ``<1.7.0``

Contents
~~~~~~~~

* [ENH] ``sklearn 1.6.X`` compatibility patch (:pr:`7751`, :pr:`7755`) :user:`fkiraly`
* [ENH] fix minor typos in error messages (:pr:`7750`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``numpy`` requirement from ``<2.2,>=1.21`` to ``>=1.21,<2.`` (:pr:`7675`, :pr:`7747`) :user:`dependabot[bot]`
* [MNT] raise ``scikit-learn`` bound to ``<1.7.0`` (:pr:`7742`) :user:`fkiraly`
* [MNT] fix some faulty instances of dependency handling (:pr:`7760`) :user:`fkiraly`
* [BUG] fix ``BaseDatatype.__call__`` dispatching to private, not public method (:pr:`7748`) :user:`fkiraly`


Version 0.35.1 - 2025-02-02
---------------------------

Highlights
~~~~~~~~~~

* Forecasting metrics ``__call__`` can be passed ``by_index`` to return per-index metric ``evaluate_by_index`` (:pr:`7608`) :user:`benHeid`
* MAPA forecaster (:pr:`7620`) :user:`phoeenniixx`
* Interface to ``skforecast.recursive.ForecasterRecursive`` (:pr:`7554`) :user:`yarnabrina`
* Native reducers (2nd generation) now support arbitrary imputation strategies (:pr:`7535`, :pr:`7646`) :user:`lenaklosik`
* New detection metrics: RAND Index, windowed F1-score (:pr:`7533`, :pr:`7628`) :user:`gavinkatz001`
* forecasting ``evaluate`` now allows returning fitted estimators via ``return_model`` parameter (:pr:`7637`) :user:`marrov`
* Tags and object API for Datasets (:pr:`7398`) :user:`felipeangelimvieira`
* K-visibility clustering algorithm (:pr:`7592`) :user:`seigpe`
* Interface to ``statmodels`` ``ar_select_order`` for lag order estimation (:pr:`7693`) :user:`satvshr`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``skpro`` (probability distributions soft dependency) bounds have been updated to ``>=2,<2.10.0``
* ``numba`` (computation soft dependency) bounds have been updated to ``<0.62``
* ``optuna`` (hyperparameter optimization soft dependency) bounds have been updated to ``<4.3``
* ``pykan`` (forecasting soft dependency) bounds have been updated to ``>=0.2.1,<0.2.9``
* ``dask`` (data container and parallelization back-end soft dependency) bounds have been updated to ``<2025.1.1``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* a unified API has been introduced for data sets and data loaders,
following the ``scikit-base`` pattern.
A unified ``load`` method is now available for all data loaders,
with further unified API points such as ``keys`` and tags for retrieval.
For further details, see :ref:`datasets_ref` reference.

Forecasting
^^^^^^^^^^^

* All Forecasting metrics can now be constructed with a ``by_index=True`` argument.
This will result in a direct call returning the metric per time index.
This is equivalent to a call of the ``evaluate_by_index`` method.
``by_index=False`` is the default, and dispatches, as currently, to the ``evaluate``
method of the metric.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

In ``HierarchyEnsembleForecaster``, the ``fitted_list`` attribute is deprecated.
To access the fitted estimators, users should use instead either the ``get_fitted_params`` method,
or the attribute ``forecasters_``.
Given a fitted instance ``f``, a deprecated read call to ``f.fitted_list`` can be replaced
by ``f.get_fitted_params()['forecasters']`` or ``f.forecasters_``.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] html display of estimators - tag and consistent handling of via ``_steps_attr`` in ``HeterogenousMetaEstimator`` descendants (:pr:`7233`) :user:`mateuszkasprowicz`
* [ENH] sync dependency checkers with ``scikit-base`` (:pr:`7529`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] base design for detection metrics (:pr:`7515`) :user:`fkiraly`
* [ENH] refactor ``InstanceSplitter`` to a utility ``apply_split`` to apply an ``sklearn`` split to a time series collection (:pr:`7330`) :user:`ksharma6`
* [ENH] Detection metrics - coercion to detection type in boilerplate (:pr:`7546`) :user:`fkiraly`
* [ENH] reduce requested metadata in forecasting metric input check (:pr:`7514`) :user:`fkiraly`
* [ENH] Expose ``evaluate`` params to ``add_task`` of forecasting benchmark (:pr:`7574`) :user:`benHeid`
* [ENH] Implement efficient ``_evaluate_by_index`` for ``MedianSquaredError`` (:pr:`7615`) :user:`satvshr`
* [ENH] RAND Index metric for time series segmentation (:pr:`7533`) :user:`gavinkatz001`
* [ENH] forecasting ``evaluate``: new ``return_model`` parameter to return fitted estimator states (:pr:`7637`) :user:`marrov`
* [ENH] windowed F1-score for detection (:pr:`7628`) :user:`gavinkatz001`
* [ENH] Implement efficient ``_evaluate_by_index`` for MdAPE (:pr:`7606`) :user:`HarshvirSandhu`
* [ENH] Forecasting metrics dispatch of ``__call__`` to ``evaluate`` vs ``evaluate_by_index`` (:pr:`7608`) :user:`benHeid`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Dataset object interface (:pr:`7398`) :user:`felipeangelimvieira`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Remove ``gluonts dependency`` in ``gluonts_ListDataset_panel`` mtype (:pr:`7558`) :user:`PranavBhatP`
* [ENH] data types: early check for python type and host module to improve performance and dependency isolation (:pr:`7736`) :user:`fkiraly`
* [ENH] refactor `Alignment` and `Proba` datatypes to `scikit-base` records (:pr:`7739`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] deprecate ``fitted_list`` attribute of ``HierarchyEnsembleForecaster`` and  (:pr:`7423`) :user:`sanskarmodi8`
* [ENH] refactor forecasting metric tests prep - object_type tag ``metric_forecasting`` (:pr:`7516`) :user:`fkiraly`
* [ENH] Add ``SplineTrendForecaster`` (:pr:`7487`, :pr:`7502`) :user:`Dehelaan`, :user:`jgyasu`
* [ENH] Interface to ``skforecast.recursive.ForecasterRecursive`` (:pr:`7554`) :user:`yarnabrina`
* [ENH] naive thresholding detector (:pr:`7576`) :user:`fkiraly`
* [ENH] Forecaster imputer for ``RecursiveReductionForecaster`` (:pr:`7535`) :user:`lenaklosik`
* [ENH] ``TinyTimeMixer`` Validation split efficiency fix (:pr:`7647`) :user:`RHYTHM2405`
* [ENH] allow arbitrary imputation transformers in 2nd generation reducers (:pr:`7646`) :user:`fkiraly`
* [ENH] MAPA forecaster (:pr:`7620`) :user:`phoeenniixx`
* [ENH] Set ``context_len`` and ``horizon_len`` per default in ``TimesFMForecaster`` (:pr:`7597`) :user:`tanvincible`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Interface to ``statmodels`` ``ar_select_order`` (:pr:`7693`) :user:`satvshr`

Registry and search
^^^^^^^^^^^^^^^^^^^

* [ENH] change ``all_estimators`` retrieval to be entirely tag based (:pr:`7555`) :user:`fkiraly`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] detection module rework - populate author and maintainer tags (:pr:`7510`) :user:`fkiraly`
* [ENH] Fix ``BaseDetector`` for segmentation and HMM estimators (:pr:`7480`) :user:`y-mx`, :user:`fkiraly`
* [ENH] refactor checks for detector outputs into separate module (:pr:`7542`) :user:`fkiraly`
* [ENH] detection base class input checks and conversions (:pr:`7577`) :user:`fkiraly`
* [ENH] ``ClaSPSegmentation`` fixes for new detection interface (:pr:`7585`) :user:`fkiraly`
* [ENH] ``PyODDetector`` fixes for new detector interface (:pr:`7584`) :user:`fkiraly`
* [ENH] window based time series segmentation via clustering (:pr:`7612`) :user:`Ankit-1204`
* [ENH] ``BinarySegmentation`` fixes for new detection interface (:pr:`7504`) :user:`Alex-JG3`
* [ENH] ``GreedyGaussianSegmentation`` fixes for new detection interface (:pr:`7472`) :user:`Spinachboul`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] add ``sklearn`` compliance to ``RotationForest`` (:pr:`7638`) :user:`PranavBhatP`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] improvements to clusterer base class and tests (:pr:`7665`) :user:`fkiraly`
* [ENH] K-visibility clustering algorithm (:pr:`7592`) :user:`seigpe`
* [ENH] clusterers: improved checking for ``X`` in ``fit`` and ``predict`` in ``capability:out_of_sample = False`` case, minor improvements to ``predict_proba`` default (:pr:`7593`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Add multiple test parameter sets for ``YtoX`` transformer (:pr:`7469`) :user:`tanvincible`
* [ENH] create ``rbf_forecaster.py`` using ``RBFTransformer`` Neural networks (:pr:`7334`) :user:`phoeenniixx`

Test framework
^^^^^^^^^^^^^^

* [ENH] Refactor test class registry to type records (:pr:`7525`) :user:`fkiraly`
* [ENH] migrate tests for point forecasting metrics to test class (:pr:`7532`) :user:`fkiraly`
* [ENH] clusterer test suite (:pr:`7589`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] Add contributor Gavin Katz to .all-contributorsrc file (:pr:`7513`) :user:`gavinkatz001`
* [DOC] Added Note in docstring of InceptionTimeClassifier for fixing #7453 (:pr:`7508`) :user:`skinan`
* [DOC] Fixing some typos in ``transformation.rst`` (:pr:`7520`) :user:`phoeenniixx`
* [DOC] docstring usage examples for ``AlignerDTW`` and ``AlignerDTWfromDist`` (:pr:`7381`) :user:`Adarsh2345`
* [DOC] API reference documentation for ``SeriesXarray`` mtype (:pr:`7494`) :user:`SABARNO-PRAMANICK`
* [DOC] add proper credits to hfawaz and dl-4-tsc in various time series classifiers (:pr:`7518`) :user:`fkiraly`
* [DOC] API specification docstrings for ``TablePdDataFrame`` and ``TablePdSeries`` mtypes (:pr:`7540`) :user:`VjayRam`
* [DOC] API reference for mtype PanelGluontsList (:pr:`7539`) :user:`b9junkers`
* [DOC] document new ``visual_block_kind`` tag (:pr:`7524`) :user:`fkiraly`
* [DOC] API reference for ``TableNp1D`` mtype (:pr:`7553`) :user:`RUPESH-KUMAR01`
* [DOC] Add missing docstring for functions in ``/transformations/panel/catch22.py`` (:pr:`7527`) :user:`PranavBhatP`
* [DOC] Added docstrings for TableNp2d and TableListOfDict classes (:pr:`7563`) :user:`VjayRam`
* [DOC] minor formatting improvement in ``hf_transformers_forecaster`` (:pr:`7659`) :user:`fkiraly`
* [DOC] Update the docstring of sameloc splitter with a proper mathematical description (:pr:`7550`) :user:`keitaVigano`
* [DOC] AutoREG docstring includes non-existent arguments #7653 (:pr:`7654`) :user:`cheachu`
* [DOC] minor improvements in data loader docs (:pr:`7633`) :user:`fkiraly`
* [DOC] Fixed ``TablePolarsEager`` rendering issues related to recent merged PR #7666 (:pr:`7699`) :user:`fnhirwa`
* [DOC] improved formatting and clarity in release manager guide (:pr:`7705`) :user:`fkiraly`
* [DOC] improvements to git workflow guide, note about avoiding rebase (:pr:`7670`) :user:`fkiraly`
* [DOC] API reference for detection metrics (:pr:`7722`) :user:`fkiraly`
* [DOC] improved docstring for grouped/clustering forecaster compositors (:pr:`7709`) :user:`fkiraly`
* [DOC] add newer patterns to handle multivariate data in tutorial (:pr:`7362`) :user:`PranavBhatP`
* [DOC] update GitHub name of NoaWegerhoff (:pr:`7682`) :user:`fkiraly`
* [DOC] Fix typo in example code in documentation requiring double brackets to slice dataframe. DeepAR (:pr:`7641`) :user:`gbilleyPeco`
* [DOC] Fix typo in Add Estimators Documentation (:pr:`7519`) :user:`jgyasu`
* [DOC] Fixes #7623 Invalid Link  (:pr:`7625`) :user:`jgyasu`
* [DOC] Added Description for ``TablePolarsEager`` (:pr:`7666`) :user:`RHYTHM2405`
* [DOC] Fix invalid link to elections repository in sktime's website (:pr:`7631`) :user:`tanvincible`
* [DOC] Fix typo in example code in documentation requiring double brackets to slice dataframe. (:pr:`7639`) :user:`gbilleyPeco`
* [DOC] update ttm docstring to inform about zero-shot/fine-tuning (:pr:`7280`) :user:`geetu040`

Maintenance
~~~~~~~~~~~

* [MNT] Bump ``statsforecast`` to latest version (:pr:`7573`) :user:`yarnabrina`
* [MNT] ``tsfresh`` estimators - temporary bound on ``scipy`` (:pr:`7624`) :user:`fkiraly`
* [MNT] temporary skip of ``test_st_on_unit_test`` (:pr:`7726`) :user:`fkiraly`
* [MNT] fix: add ``aarch64`` installation constraint for ``temporian`` (:pr:`7692`) :user:`abhishek-iitmadras`
* [MNT] [Dependabot](deps): Update ``pykan`` requirement from ``<0.2.7,>=0.2.1`` to ``>=0.2.1,<0.2.9`` (:pr:`7396`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``dask`` requirement from ``<2024.8.1`` to ``<2025.1.1`` (:pr:`7481`, :pr:`7545`, :pr:`7658`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``skpro`` requirement from ``<2.9.0,>=2`` to ``>=2,<2.10.0`` (:pr:`7704`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``numba`` requirement from ``<0.61`` to ``<0.62`` (:pr:`7677`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``optuna`` requirement from ``<4.2`` to ``<4.3`` (:pr:`7676`) :user:`dependabot[bot]`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Accepting prereleases as valid python version (:pr:`7544`) :user:`Abelarm`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``get_fitted_params`` access to wrapped estimators in ``_HeterogenousEnsembleForecaster`` descendants (:pr:`7522`) :user:`fkiraly`
* [BUG] fix use of ``Imputer`` in ``RecursiveReductionForecaster`` (:pr:`7706`) :user:`Salzemann`

Neural networks
^^^^^^^^^^^^^^^

* [BUG] ``AttentionLSTM`` - Remove activity regularizers (:pr:`7582`) :user:`marcosfelt`

Registry and search
^^^^^^^^^^^^^^^^^^^

* [BUG] fixing spurious retrieval of fallback ``Normal`` distribution (:pr:`7720`) :user:`fkiraly`
* [BUG] fix ``all_estimators`` lookup in case a tag is used that is not scitype specific (:pr:`7679`) :user:`fkiraly`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Ensured that all ``_fit`` etc have lower case ``y`` (:pr:`7673`) :user:`KrishBakshi`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix expected outputs tests of ``ShapeletTransformClassifier`` post shapelet transform fix #7499 (:pr:`7734`) :user:`fkiraly`
* [BUG] fix bugs in ``MACNNClassifier``, ``MACNNRegressor`` (:pr:`7651`) :user:`KrishBakshi`


Transformations
^^^^^^^^^^^^^^^

* [BUG] Fix inconsistency in ``_online_shapelet_distance`` std computation (:pr:`7499`) :user:`fnhirwa`
* [BUG] ``TSFreshFeatureExtractor`` and ``TSFreshRelevantFeatureExtractor``: fix distributor not getting passed through to ``extract_features`` (:pr:`7541`) :user:`marcosfelt`
* [BUG] in transformers, do not pass ``y`` to inner in case of scitype mismatch (:pr:`7733`) :user:`fkiraly`


Contributors
~~~~~~~~~~~~

:user:`Abelarm`,
:user:`abhishek-iitmadras`,
:user:`Adarsh2345`,
:user:`Alex-JG3`,
:user:`Ankit-1204`,
:user:`b9junkers`,
:user:`benHeid`,
:user:`cheachu`,
:user:`Dehelaan`,
:user:`felipeangelimvieira`,
:user:`fkiraly`,
:user:`fnhirwa`,
:user:`gavinkatz001`,
:user:`gbilleyPeco`,
:user:`geetu040`,
:user:`HarshvirSandhu`,
:user:`jgyasu`,
:user:`keitaVigano`,
:user:`KrishBakshi`,
:user:`ksharma6`,
:user:`lenaklosik`,
:user:`marcosfelt`,
:user:`marrov`,
:user:`mateuszkasprowicz`,
:user:`phoeenniixx`,
:user:`PranavBhatP`,
:user:`RHYTHM2405`,
:user:`RUPESH-KUMAR01`,
:user:`SABARNO-PRAMANICK`,
:user:`Salzemann`,
:user:`sanskarmodi8`,
:user:`satvshr`,
:user:`seigpe`,
:user:`skinan`,
:user:`Spinachboul`,
:user:`tanvincible`,
:user:`VjayRam`,
:user:`y-mx`,
:user:`yarnabrina`


Version 0.35.0 - 2024-12-09
---------------------------

Maintenance release with scheduled deprecations and change actions.

For the last non-maintenance content update, see 0.34.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-base`` bounds have been updated to ``>=0.6.1,<0.13.0``
* ``skpro`` (probability distributions soft dependency) bounds have been updated to ``>=2,<2.9.0``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* From ``sktime 0.38.0``, forecasters' ``predict_proba`` will
  require ``skpro`` to be present in the python environment,
  for distribution objects to represent distributional forecasts.
  Since ``sktime 0.35.0``, an error is raised upon call of
  forecaster ``predict_proba`` if ``skpro`` is not present
  in the environment.
  Users of forecasters' ``predict_proba`` should ensure
  that ``skpro`` is installed in the environment.

* The probability distributions module ``sktime.proba`` deprecated and will
  be fully replaced by ``skpro`` in ``sktime 0.38.0``.
  Until ``sktime 0.38.0``, imports from ``sktime.proba`` will continue working,
  defaulting to ``sktime.proba`` if ``skpro`` is not present,
  otherwise redirecting imports to ``skpro`` objects.
  Since ``sktime 0.35.0``, an error is raised if ``skpro`` is not present
  in the environment, otherwise imports are redirected to ``skpro``.
  Direct or indirect users of ``sktime.proba`` should ensure ``skpro`` is
  installed in the environment.
  Direct users of the ``sktime.proba`` module should,
  in addition, replace any imports from
  ``sktime.proba`` with imports from ``skpro.distributions``.

* in ``neuralforecast`` facing estimator interfaces, the default for the
  ``broadcasting`` parameter has been consistently changed to ``False``.

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update scikit-base requirement from ``<0.12.0,>=0.6.1`` to ``>=0.6.1,<0.13.0`` (:pr:`7392`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update skpro requirement from ``<2.8.0,>=2`` to ``>=2,<2.9.0`` (:pr:`7406`) :user:`dependabot[bot]`
* [MNT] bound ``peft<0.14.0`` (:pr:`7495`) :user:`fkiraly`
* [MNT] 0.35.0 deprecations and change actions (:pr:`7485`) :user:`fkiraly`
* [MNT] remove top level import of transformers (:pr:`7491`) :user:`yarnabrina`
* [MNT] add upper bound to skforecast autoreg adapter (:pr:`7488`) :user:`yarnabrina`
* [DOC] fix failing cells in detection notebook after ``skchange`` update (:pr:`7483`) :user:`fkiraly`
* [BUG] Fix codec error on traditional Chinese Windows systems (:pr:`7498`) :user:`fnhirwa`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`fnhirwa`,
:user:`yarnabrina`


Version 0.34.1 - 2024-11-29
---------------------------

Highlights
~~~~~~~~~~

* Full rework of detectors API, module is now maturing. :user:`tveten`, :user:`alex-jg3`, :user:`fkiraly`, :user:`alyssadsouza`, :user:`ShivamJ07`, :user:`RobotPsychologist`
* in forecasting metrics, allow a callable to be passed as ``sample_weight`` for dynamic weight generation (:pr:`7288`) :user:`MarkusSagen`
* Interfaces to new ``neuralforecast`` estimators (:pr:`7434`) :user:`yarnabrina`
* Box-Cox bias adjustment for forecasters (:pr:`7268`) :user:`sanskarmodi8`, :user:`talat-khattatov`
* SCINet forecaster (:pr:`7400`) :user:`Sohaib-Ahmed21`
* Spatio-Temporal DBSCAN clusterer (:pr:`7353`) :user:`vagechirkov`, :user:`vectornd`
* Signature moments transformer  (:pr:`7320`) :user:`VectorNd`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``dask`` (data container and parallelization back-end soft dependency) bounds have been updated to ``<2024.11.3``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

Forecasting metrics now allow a callable to be passed as ``sample_weight`` for dynamic weight generation.
The precise contract the callables need to satisfy is documented in the docstrings.

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The core API for time series detectors has changed, and has been homogenized with the API of ``skchange``.

The changes are in parts breaking, and require adjustments in the user code.
The changes were necessary to ensure a consistent API for time series detectors.

* ``BaseDetector.predict`` now returns a ``pd.DataFrame``. This ``DataFrame`` always
  has a ``RangeIndex``, with individual rows corresponding to individual events.
  The ``DataFrame`` has at least a column ``"ilocs"``, which contains the integer indices of the detected events,
  in reference to the argument ``X`` passed to ``predict``.
  The format, for an entry, can be a single integer or a left-closed ``pd.Interval`` of integers,
  indicating either a single point or a segment of points.
* an additional column ``"labels"`` may be present in cases of labelled events.
* ``BaseDetector.predict_points`` and ``predict_segments`` now also return ``pd.DataFrame``,
  following the same format as ``predict``, with the difference that ``predict_points``
  coerces detected events to points, taking start and end points of segments as separate points.
  ``predict_segments`` coerces detected events to segments, possibly single-index segments.
* ``BaseDetector.transform`` now always returns a ``pd.DataFrame`` with, which has
  at least a column ``"transform"`` containing the transformed series.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] refactor ``_check_estimator_types`` to use record class interface (:pr:`7395`) :user:`fkiraly`
* [ENH] parity of ``_HeterogenousMetaEstimator._check_estimator`` with ``skbase`` and fixes in ``EnsembleForecaster.__init__`` (:pr:`7429`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] MSRE-percent forecasting metric (:pr:`7394`) :user:`jusssch`, :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] add ``RecursiveReductionForecaster`` to module exports, tests, and documentation (:pr:`4806`) :user:`fkiraly`
* [ENH] ``EnsembleForecaster`` option to specify multiple copies of same forecaster easily (:pr:`7424`) :user:`ericjb`
* [ENH] Add new arguments to neuralforecast rnn and lstm (:pr:`7422`) :user:`yarnabrina`
* [ENH] Box-Cox bias adjustment for forecasters (:pr:`7268`) :user:`sanskarmodi8`, :user:`talat-khattatov`
* [ENH] in forecasting metrics, allow a callable to be passed as ``sample_weight`` for dynamic weight generation (:pr:`7288`) :user:`MarkusSagen`
* [ENH] SCINet forecaster (:pr:`7400`) :user:`Sohaib-Ahmed21`
* [ENH] Reduce memory footprint of ``statsmodels`` adapter - save necessary ``_y`` info to remove need for ``_y`` (:pr:`7417`) :user:`hudsonhoch`
* [ENH] Interface new ``neuralforecast`` estimators (:pr:`7434`) :user:`yarnabrina`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Test parameter set for ``STRAY`` (:pr:`7420`) :user:`tajir0`
* [ENH] add ``_transform_score`` template and remove dead ``fmt`` related code from detectors (:pr:`7425`) :user:`ShivamJ07`
* [ENH] homogenization of sktime and skchange detection API - base class ``predict`` return type (:pr:`7433`) :user:`alyssadsouza`
* [ENH] rename private ``make_annotation_problem`` to ``make_detection_problem`` (:pr:`7436`) :user:`fkiraly`
* [ENH] minor improvements to ``BaseDetector`` (:pr:`7435`) :user:`fkiraly`
* [ENH] move detector non-suite tests to ``detection`` folder (:pr:`7445`) :user:`fkiraly`
* [ENH] homogenization of ``sktime`` and ``skchange`` detection API - part 1 - base class and ``y`` argument (:pr:`7342`) :user:`fkiraly`
* [ENH] homogenization of sktime and skchange detection API - part 2 - base class ``transform`` return type (:pr:`7432`) :user:`alyssadsouza`
* [ENH] move detector classes to ``detection`` module (:pr:`7448`) :user:`fkiraly`
* [ENH] conditional testing and imports for estimator specific tests in ``detection`` module (:pr:`7446`) :user:`fkiraly`
* [ENH] add detector specific tags to the tag registry and tags API reference (:pr:`7443`) :user:`liya-zhu`
* [ENH] detector dummies (:pr:`7440`) :user:`fkiraly`
* [ENH] Changed scitype name ``"series-annotator"`` to ``"detector"`` (:pr:`7361`) :user:`jgyfutub`
* [ENH] homogenization of ``sktime`` and ``skchange`` detection API - base class ``predict_scores`` return type (:pr:`7460`) :user:`alyssadsouza`
* [ENH] homogenization of ``sktime`` and ``skchange`` detection API - base class ``predict_points`` return type (:pr:`7459`) :user:`alyssadsouza`
* [ENH] ``skchange`` rename of ``Capa`` to ``CAPA`` (:pr:`7457`) :user:`fkiraly`
* [ENH] move detector tests to ``detection`` module (:pr:`7455`, :pr:`7464`) :user:`fkiraly`
* [ENH] renaming of detector suite tests (:pr:`7465`) :user:`fkiraly`
* [ENH] fix API incompatibility of ``SubLOF`` detector (:pr:`7468`) :user:`fkiraly`
* [ENH] add ``skchange`` change point detectors as placeholder records (:pr:`7458`) :user:`ShivamJ07`, :user:`fkiraly`
* [ENH] add placeholder records for ``skchange`` segment anomaly detectors (:pr:`7470`) :user:`fkiraly`
* [ENH] update ``DetectorPipeline`` and ``DetectorAsTransformer`` inner calls and docstrings (:pr:`7475`) :user:`fkiraly`
* [ENH] homogenization of sktime and skchange detection API - ``predict``, ``predict_points``, ``predict_segments`` (:pr:`7476`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] second test parameter to ``Arsenal`` classifier  (:pr:`7335`) :user:`jusssch`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Spatio-Temporal DBSCAN clusterer (:pr:`7353`) :user:`vagechirkov`, :user:`vectornd`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Test parameter sets for ``ComposableTimeSeriesForestRegressor`` (:pr:`7431`) :user:`Dehelaan`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Signature Moments transformer  (:pr:`7320`) :user:`VectorNd`
* [ENH] added test parameter set for ColumnTransformer (:pr:`7442`) :user:`sanskarmodi8`
* [ENH] second test parameter set in ``_multirocket_multivariate`` (:pr:`7344`) :user:`medha-14`

Test framework
^^^^^^^^^^^^^^

* [ENH] detection module suite tests coverage extension for methods (:pr:`6958`) :user:`Alex-JG3`

Documentation
~~~~~~~~~~~~~

* [DOC] fix typos in changelog, better explanation of scoring parameters (:pr:`7324`) :user:`fkiraly`
* [DOC] in docstring, rename ``Example``  to ``Examples`` sections (:pr:`7341`) :user:`fkiraly`
* [DOC] add docstring example for ``DropNA`` (:pr:`7327`) :user:`SSROCKS30`
* [DOC] Fixed sktime logo positioning in the README (:pr:`7322`) :user:`Akhsuna07`
* [DOC] Add uni2ts in libs/README.md (:pr:`7348`) :user:`pranavvp16`
* [DOC] Small typo on explanation of regression (:pr:`7366`) :user:`manolotis`
* [DOC] Add Binary Segmentation Estimator to API reference (:pr:`7379`) :user:`Dehelaan`
* [DOC] Add ``timesfm`` in libs/README.md (:pr:`7358`) :user:`geetu040`
* [DOC] categories for clustering algorithms in API reference (:pr:`7369`) :user:`fkiraly`
* [DOC] API reference for data representations (:pr:`7231`) :user:`fkiraly`
* [DOC] Improving the ``installation`` instructions to improve clarity (:pr:`7339`) :user:`julian-fong`
* [DOC] fixes to the mtype API reference (:pr:`7393`) :user:`fkiraly`
* [DOC] fix duplications of the word "correspond" (:pr:`7403`) :user:`fkiraly`
* [DOC] Add import location to HolidayFeatures docs (:pr:`7401`) :user:`mjste`
* [DOC] add rubric for time series detectors to estimator overview (:pr:`7389`) :user:`gavinkatz001`
* [DOC] provide proper mathematical description in docstring of sliding window splitter. (:pr:`7376`) :user:`keitaVigano`
* [DOC] add detector tags to estimator overview, fix API reference (:pr:`7473`) :user:`fkiraly`
* [DOC] improve formatting of forecasting metrics (:pr:`7474`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] allow ``optuna<4.2`` and test 3.13 support (:pr:`7384`) :user:`fkiraly`
* [MNT] ``detection`` module - move CI from ``annotation`` module (:pr:`7456`) :user:`fkiraly`
* [MNT] updating versions of pre-commit hooks (:pr:`7461`) :user:`yarnabrina`
* [MNT] [Dependabot](deps): Update ``dask`` requirement from ``<2024.8.1`` to ``<2024.11.3`` (:pr:`7387`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``pytest-randomly`` requirement from ``<3.16,>=3.15`` to ``>=3.15,<3.17`` (:pr:`7338`) :user:`dependabot[bot]`

Fixes
~~~~~

Forecasting
^^^^^^^^^^^

* [BUG] rectify ``ignores-exogeneous-X`` tag value in ``Croston`` (:pr:`7404`) :user:`yarnabrina`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``BaseDetector`` methods for case of no points detected (:pr:`7439`) :user:`fkiraly`
* [BUG] ensure ``BaseDetector.transform`` uses ``iloc`` indexing (:pr:`7444`) :user:`fkiraly`
* [BUG] fix ``BaseDetector.change_points_to_segments`` (:pr:`7452`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix input shape in ``CNTCClassifier`` and ``CNTCRegressor`` (:pr:`7269`) :user:`sanskarmodi8`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix input shape in ``CNTCClassifier`` (:pr:`7269`) :user:`sanskarmodi8`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix input shape in ``CNTCRegressor`` (:pr:`7269`) :user:`sanskarmodi8`

Test framework
^^^^^^^^^^^^^^

* [BUG] fix ``check_estimator`` test in case of failure (:pr:`7430`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`Akhsuna07`,
:user:`Alex-JG3`,
:user:`alyssadsouza`,
:user:`Dehelaan`,
:user:`ericjb`,
:user:`fkiraly`,
:user:`gavinkatz001`,
:user:`geetu040`,
:user:`hudsonhoch`,
:user:`jgyfutub`,
:user:`julian-fong`,
:user:`jusssch`,
:user:`keitaVigano`,
:user:`liya-zhu`,
:user:`manolotis`,
:user:`MarkusSagen`,
:user:`medha-14`,
:user:`mjste`,
:user:`pranavvp16`,
:user:`sanskarmodi8`,
:user:`ShivamJ07`,
:user:`Sohaib-Ahmed21`,
:user:`SSROCKS30`,
:user:`tajir0`,
:user:`talat-khattatov`,
:user:`vagechirkov`,
:user:`VectorNd`,
:user:`yarnabrina`

Version 0.34.0 - 2024-10-19
---------------------------

Maintenance release:

* full support for ``python 3.13``
* scheduled deprecations and change actions.

For last non-maintenance content updates, see 0.33.2.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numpy`` bounds have been updated to ``>=1.21,<2.2``
* ``scikit-base`` bounds have been updated to ``>=0.6.1,<0.12.0``
* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.59``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* The ``annotation`` module will be renamed to ``detection``, starting with 0.34.0.
  Until a future release not earlier than 0.37.0 or 1.0.0, the module will be available
  under both names to ensure downwards compatibility of imports.
* The ``annotation`` soft dependency set will be renamed to ``detection``.
  The ``annotation`` soft dependency set will be available until a future release
  not earlier than 0.37.0 or 1.0.0,
  to ensure downwards compatibility of imports.

Maintenance
~~~~~~~~~~~

* [MNT] python 3.13 support in ``pyproject.toml`` and CI (:pr:`7198`) :user:`fkiraly`
* [MNT] disable ``numpy<2`` bound for ``prophet`` (:pr:`6740`) :user:`fkiraly`
* [MNT] 0.34.0 deprecations and change actions (:pr:`7302`) :user:`fkiraly`
* [MNT] prepare rename ``annotation`` module to ``detection`` - mapped imports (:pr:`7294`) :user:`fkiraly`
* [MNT] deduplicate ``sktime`` and ``skbase`` ``BaseEstimator`` (:pr:`7213`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update numpy requirement from ``<2.1,>=1.21`` to ``>=1.21,<2.2`` (:pr:`7103`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update scikit-base requirement from ``<0.9.0,>=0.6.1`` to ``>=0.6.1,<0.12.0`` (:pr:`7238`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update holidays requirement from ``<0.55,>=0.29`` to ``>=0.29,<0.59`` (:pr:`7308`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update sphinx-issues requirement from ``<5.0.0`` to ``<6.0.0`` (:pr:`7307`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] replace documentation references to "annotation" with "detection" (:pr:`7299`) :user:`fkiraly`
* [DOC] change imports in detection tutorial to ``detection`` module (:pr:`7306`) :user:`fkiraly`


Version 0.33.2 - 2024-10-17
---------------------------

Highlights
~~~~~~~~~~

* new forecaster: interface to Chronos (zero-shot) foundation model forecaster (:pr:`7001`) :user:`Z-Fran`, :user:`geetu040`, :user:`benHeid`, :user:`rigvedmanoj`
* new classifiers: GRU-based time series classifiers (:pr:`6952`) :user:`fnhirwa`
* new transformer: temporal radial basis function features (:pr:`7261`) :user:`phoeenniixx`
* new ``ExpandingSlidingWindowSplitter``, switching from expanding window to sliding window at cutoff point (:pr:`7193`) :user:`MarkusSagen`
* ``pytorch-forecasting`` and ``neuralforecast`` models now provide probabilistic forecasts for global forecasting (:pr:`6628`, :pr:`6666`) :user:`XinyuWuu`
* ``PolynomialTrendForecaster`` now can make probabilistic forecasts (:pr:`6424`) :user:`ericjb`
* ``TimesFMForecaster`` now allows to select the source package, and zero-shot usage has been memory optimized (:pr:`7204`, :pr:`7212`) :user:`Prtm2110`, :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``skpro`` (forecasting soft dependency) bounds have been updated to ``>=2,<2.8.0``
* ``u8darts`` (forecasting soft dependency) bounds have been updated to ``>=0.29.0,<0.32.0``
* ``dask`` (data container and parallelization back-end soft dependency) bounds have been updated to ``<2024.10.1``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Performance metrics for probabilistic forecasting, for interval and quantile returns,
can now optionally be constructed with an ``alpha`` (quantile forecasts) or ``coverage`` (interval forecasts) parameter,
for example ``EmpiricalCoverage(coverage=0.7)`` for "empirical coverage at nominal interval coverage 70 percent".

These are for use with benchmarking or tuning interfaces, where a metric is provided,
but ``predict_interval`` or ``predict_quantiles`` are not explicitly called.

In such a case, the parameter of the metric will be used by the tuner or benchmark utility to
tune with the metric at that quantile ``alpha`` or interval ``coverage``.

For example, ``ForecastingGridSearchCV(fcst, cv, scoring=PinballLoss(alpha=[0.3, 0.7]))``,
to tune the forecaster ``fcst`` scored by the pinball loss at quantiles 0.3 and 0.7.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] version tag for objects and estimators (:pr:`3629`) :user:`fkiraly`
* [ENH] add test that html repr of objects does not crash (:pr:`7151`) :user:`fkiraly`
* [ENH] decorators for singleton and multiton oop pattern (:pr:`7203`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``ExpandingSlidingWindowSplitter``, switching from expanding window to sliding window at cutoff point (:pr:`7193`) :user:`MarkusSagen`
* [ENH] added ``coverage`` parameter to all metrics of ``pred_interval`` type (:pr:`7278`) :user:`talat-khattatov`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] refactor ``datatypes`` module to ``scikit-base`` classes and data records (:pr:`7161`) :user:`fkiraly`
* [ENH] Fix polars ``PerformanceWarning`` when object is of type ``polars.LazyFrame`` (:pr:`7221`) :user:`shivanshsinghal-22`

Forecasting
^^^^^^^^^^^

* [ENH] Added method ``predict_interval`` to ``PolynomialTrendForecaster`` (:pr:`6424`) :user:`ericjb`
* [ENH] Quantile Forecast for ``pytorch-forecasting`` Models with Global Forecast API (:pr:`6628`) :user:`XinyuWuu`
* [ENH] Global Forecast API for ``NeuralForecast`` interface (:pr:`6666`) :user:`XinyuWuu`
* [ENH] testing global forecasters: reduces number of obs in ``_make_hierarchical`` for test data generation to ensure shorter runtimes (:pr:`6948`) :user:`julian-fong`
* [ENH] interface to Chronos (zero-shot) foundation model forecaster (:pr:`7001`) :user:`Z-Fran`, :user:`geetu040`, :user:`benHeid`, :user:`rigvedmanoj`
* [ENH] Added ``get_test_params`` in ``ThetaLinesTransformer``  (:pr:`7199`) :user:`Anuragwagh`
* [ENH] cached ``timesfm`` instance in case of repeated use (:pr:`7204`) :user:`fkiraly`
* [ENH] refactor probabilistic prediction default dispatching logic to mixin class (:pr:`7230`) :user:`fkiraly`
* [ENH] ``TimesFMForecaster`` dependencies now depends on ``use_source_package`` (:pr:`7212`) :user:`Prtm2110`
* [ENH] python 3.13 compatibility - ``SquaringResiduals`` (:pr:`7244`) :user:`fkiraly`

Registry and search
^^^^^^^^^^^^^^^^^^^

* [ENH] python 3.13 compatibility - ``craft`` (:pr:`7251`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] GRU-based time series classifiers (:pr:`6952`) :user:`fnhirwa`

Transformations
^^^^^^^^^^^^^^^

* [ENH] ``HOG1D`` Transformer add new test parameter set to ``get_test_params`` (:pr:`7183`) :user:`Humorloos`
* [ENH] Added second parameters example to ``get_test_params`` of ``Filter`` (:pr:`7178`) :user:`KarlKolibri`
* [ENH] temporal radial basis function feature transformer (:pr:`7261`) :user:`phoeenniixx`

Test framework
^^^^^^^^^^^^^^

* [ENH] ``get_test_params`` cases in composites conditional on soft dependencies to use ``_check_estimator_deps`` (:pr:`7225`) :user:`shivanshsinghal-22`

Documentation
~~~~~~~~~~~~~

* [DOC] Added reference of  ``load-tecator``  (:pr:`7171`) :user:`vedantag17`
* [DOC] Add example to ``HOG1DTransformer`` (:pr:`7180`) :user:`Humorloos`
* [DOC] add docstring example for ``PaddingTransformer`` (:pr:`7179`) :user:`jan-mue`
* [DOC] Added docstring example for ``HurstExponentTransformer`` (:pr:`7185`) :user:`Dehelaan`
* [DOC] add docstring example to ``Filter`` transformer (:pr:`7175`) :user:`fkiraly`
* [DOC] clearer install instructions (:pr:`7206`) :user:`fkiraly`
* [DOC] Added MOIRAIforecaster to the API docs, create new section on pretrained FM (:pr:`7223`) :user:`Dehelaan`
* [DOC] improved docstrings for k-nearest neighbours classifier and regressor (:pr:`7241`) :user:`fkiraly`
* [DOC] ``SlidingWindowSplitter`` - proper mathematical description (:pr:`7195`) :user:`fkiraly`
* [DOC] anomaly and changepoint detection notebook from ODSC 2024 (:pr:`7284`) :user:`alex-jg3`, :user:`fkiraly`
* [DOC] Fixes Time Series Segmentation with sktime and ClaSP notebook example (:pr:`7283`) :user:`RobotPsychologist`
* [DOC] Fixed minor grammatical errors in README.md (:pr:`7262`) :user:`Smoothengineer`
* [DOC] added missing import statements in ReverseAugmenter docstring example (:pr:`7265`) :user:`sanskarmodi8`
* [DOC] clarify how ``fh`` in forecasting methods is interpreted (:pr:`7227`) :user:`ericjb`

Maintenance
~~~~~~~~~~~

* [MNT] Removes coverage upload steps from CI (:pr:`7012`) :user:`Prtm2110`
* [MNT] [Dependabot](deps): Update ``skpro`` requirement from ``<2.6.0,>=2`` to ``>=2,<2.8.0`` (:pr:`7245`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``sphinx-gallery`` requirement from ``<0.18.0`` to ``<0.19.0`` (:pr:`7264`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``u8darts`` requirement from ``<0.31,>=0.29.0`` to ``>=0.29.0,<0.32`` (:pr:`7272`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``dask`` requirement from ``<2024.8.1`` to ``<2024.10.1`` (:pr:`7292`) :user:`dependabot[bot]`

Fixes
~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``ExpandingCutoffSplitter`` when ``step_length > 1`` (:pr:`7290`) :user:`ninedigits`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] skip the test ``load_fpp3`` if ``rdata`` is not installed (:pr:`7181`) :user:`jan-mue`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixed ``dask.dataframe`` import error in ``dask_to_pd`` module (:pr:`7260`) :user:`sanskarmodi8`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``ForecastingHorizon.to_absolute`` with multiple frequencies (:pr:`7172`) :user:`tianjiqx`
* [BUG] in ``ReconcilerForecaster``, fix ``return_totals`` parameter for all strategies (:pr:`7208`) :user:`SaiRevanth25`
* [BUG] Fix ``DartsLinearRegression`` failing instead of giving a warning (:pr:`7235`) :user:`fnhirwa`
* [BUG] Fix ``Prophet`` not tagged as ``handles-missing-data`` (:pr:`7267`) :user:`Garve`
* [BUG] fix singular matrices in ``test_reconcilerforecaster_return_totals`` (:pr:`7293`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`alex-jg3`,
:user:`Anuragwagh`,
:user:`benHeid`,
:user:`Dehelaan`,
:user:`ericjb`,
:user:`fkiraly`,
:user:`fnhirwa`,
:user:`Garve`,
:user:`geetu040`,
:user:`Humorloos`,
:user:`jan-mue`,
:user:`julian-fong`,
:user:`KarlKolibri`,
:user:`MarkusSagen`,
:user:`ninedigits`,
:user:`phoeenniixx`,
:user:`Prtm2110`,
:user:`RobotPsychologist`,
:user:`rigvedmanoj`,
:user:`SaiRevanth25`,
:user:`sanskarmodi8`,
:user:`shivanshsinghal-22`,
:user:`Smoothengineer`,
:user:`talat-khattatov`,
:user:`tianjiqx`,
:user:`vedantag17`,
:user:`XinyuWuu`,
:user:`Z-Fran`


Version 0.33.1 - 2024-09-26
---------------------------

Small feature release for showcase at pydata Paris.

Highlights
~~~~~~~~~~

* interface for MOIRAI foundation model (:pr:`6746`) :user:`pranavvp16`, :user:`benHeid`
* ``GroupbyCategoryForecaster`` for applying panel forecasting by category or segment (:pr:`7066`) :user:`felipeangelimvieira`
* In ``ReconcilerForecaster``, users can now choose to return a dataframe without ``__total`` (:pr:`7127`) :user:`SaiRevanth25`
* time series segmentation via clustering (:pr:`6782`) :user:`ankit-1204`
* logger transformer for logging pipeline inputs and outputs (:pr:`7074`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``optuna`` (hyperparameter optimization soft dependency) bounds have been updated to ``<4.1``
* ``mne`` (transformations soft dependency) bounds have been updated to ``>=1.5,<1.9``

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``is_scitype`` utility for scitype checking, improve support of estimators with multiple object types (:pr:`7143`) :user:`benHeid`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Hierarchical scitype support for ``polars`` (:pr:`6697`) :user:`pranavvp16`
* [ENH] refactor ``datatypes`` example fixtures to ``BaseObject`` classes (:pr:`7133`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] Add interface for MOIRAI foundation model (:pr:`6746`) :user:`pranavvp16`, :user:`benHeid`
* [ENH] ``ThetaForecaster`` - add one more parameter set (:pr:`7055`) :user:`fkiraly`
* [ENH] ``GroupbyCategoryForecaster`` for applying panel forecasting by category or segment (:pr:`7066`) :user:`felipeangelimvieira`
* [ENH] Adding a parameter to ``ReconcilerForecaster`` to return a dataframe without the dunder levels (:pr:`7127`) :user:`SaiRevanth25`
* [ENH] add ``_predict_var`` in ``test_pred_int_tag`` (:pr:`7154`) :user:`fkiraly`

Registry and search
^^^^^^^^^^^^^^^^^^^

* [ENH] retrieval utilities for all functions or classes in a module (:pr:`7089`) :user:`fkiraly`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] time series segmentation via clustering (:pr:`6782`) :user:`ankit-1204`

Transformations
^^^^^^^^^^^^^^^

* [ENH] logger transformer for logging pipeline inputs and outputs (:pr:`7074`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] correct incorrect bounds mentioned in 0.33.0 changelog (:pr:`7114`) :user:`fkiraly`
* [DOC] Added a docstring example to TimeSeriesKernelKMeans (:pr:`7124`) :user:`Saptarshi-Bandopadhyay`
* [DOC] update core developers on team page, formatting (:pr:`7140`) :user:`fkiraly`
* [DOC] minor documentation fixes (:pr:`7141`) :user:`fkiraly`
* [DOC] add quicklinks at top of README box (:pr:`7159`) :user:`fkiraly`
* [DOC] remove 2024 elections registration news item (:pr:`7158`) :user:`fkiraly`
* [DOC] remove references to ``nested_univ`` from extension templates (:pr:`7058`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Updating pre-commit hooks and corresponding changes (:pr:`7109`) :user:`yarnabrina`
* [MNT] [Dependabot](deps): Update ``optuna`` requirement from ``<3.7`` to ``<4.1`` (:pr:`7104`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``mne`` requirement from ``<1.8,>=1.5`` to ``>=1.5,<1.9`` (:pr:`7129`) :user:`dependabot[bot]`
* [MNT] temporarily skip ``temporian`` related failure of ``test_complex_function`` until #7040 is resolved (:pr:`7147`) :user:`fkiraly`
* [MNT] fix FPP3 download link (:pr:`7164`) :user:`fkiraly`, :user:`ericjb`
* [MNT] bound ``SignatureTransformer`` to ``numpy<2`` (:pr:`7163`) :user:`fkiraly`
* [MNT] remove ptf install from example notebooks (:pr:`7165`) :user:`XinyuWuu`
* [MNT] remove python version bound from ``pytorch-forecasting`` based estimators (:pr:`7102`) :user:`fkiraly`

Fixes
~~~~~

Forecasting
^^^^^^^^^^^

* [BUG] Fix pykan forecaster (:pr:`7150`) :user:`benHeid`
* [BUG] fix probabilistic forecasts if only ``_predict_var`` is implemented (:pr:`7153`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``drop_na`` and update mode of ``Differencer`` transformation (:pr:`7115`) :user:`fkiraly`
Test framework

Contributors
~~~~~~~~~~~~

:user:`ankit-1204`,
:user:`benHeid`,
:user:`ericjb`,
:user:`fkiraly`,
:user:`pranavvp16`,
:user:`SaiRevanth25`,
:user:`Saptarshi-Bandopadhyay`,
:user:`XinyuWuu`,
:user:`yarnabrina`


Version 0.33.0 - 2024-09-09
---------------------------

Maintenance release, with scheduled deprecations and change actions.

For last non-maintenance content updates, see 0.32.4 and 0.32.2.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-base`` (core dependency) bounds have been updated to ``>=0.6.1,<0.10.0``
* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.57``
* ``pykan`` (deep learning soft dependency) bounds have been updated to ``>=0.2,<0.2.7``
* ``mne`` (transformations soft dependency) bounds have been updated to ``>=1.5,<1.9``
* ``dask`` (data container and parallelization back-end soft dependency) bounds have been updated to ``<2024.8.3``
* ``pytorch-forecasting`` (forecasting soft dependency) bounds have been updated to ``>=1.0.0,<1.2.0``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* in ``DirectReductionForecaster`` the default for ``windows_identical`` has changed
  to ``False``.

Maintenance
~~~~~~~~~~~

* [MNT] Try to reduce load for the runners (:pr:`7061`) :user:`benHeid`
* [MNT] 0.33.0 deprecations and change actions (:pr:`7091`) :user:`fkiraly`
* [MNT] ffp3 datasets URLs changed on CRAN; updated ``_fpp3_loaders.py`` accordingly (:pr:`7084`) :user:`ericjb`
* [MNT] remove <3.11 restriction for ``pytorch-forecasting``, add upper bound (:pr:`7092`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``dask`` requirement from ``<2024.8.2`` to ``<2024.8.3`` (:pr:`7062`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``numpy`` requirement from ``<2.1,>=1.21`` to ``>=1.21,<2.2`` (:pr:`7007`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``scikit-base`` requirement from ``<0.9.0,>=0.6.1`` to ``>=0.6.1,<0.10.0`` (:pr:`7035`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``holidays`` requirement from ``<0.56,>=0.29`` to ``>=0.29,<0.57`` (:pr:`7096`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``pykan`` requirement from ``<0.2.2,>=0.2`` to ``>=0.2,<0.2.7`` (:pr:`7010`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``mne`` requirement from ``<1.8,>=1.5`` to ``>=1.5,<1.9`` (:pr:`7004`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] Adds :user:`SaiRevanth25`` contributions to all-contributors file (:pr:`7085`) :user:`SaiRevanth25`
* [DOC] fix typo and formatting in installation docs (:pr:`7060`) :user:`Saptarshi-Bandopadhyay`

Enhancements
~~~~~~~~~~~~

* [ENH] change ``test_inheritance`` to be more lenient to framework level extensions (:pr:`7067`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`benHeid`,
:user:`ericjb`,
:user:`fkiraly`,
:user:`SaiRevanth25`,
:user:`Saptarshi-Bandopadhyay`


Version 0.32.4 - 2024-09-06
---------------------------

Small feature and fix release for:

* colab compatibility, hotfix for ``polars`` dependency incompatibility
* compatibility with ``skchange`` 2nd party integration
* improvements to the anomalies, changepoints, segmentation framework
* documentation update related to upcoming ``sktime`` elections

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

* A scitype adaptation framework is introduced, allowing use of an estimator of one type in
  a slot for another, via type coercion. The coercion framework covers ``sklearn``, ``skpro``, and ``sktime`` estimators
  currently, and is extensible. A user and developer shorthand for such coercion is provided
  as the ``registry.coerce_scitype`` function, which dispatches to individual coercion mechanisms.
* Time series clusterers that produce a cluster assignment can be coerced to transformations,
  enabling their use in any pipeline slot for transformations.
* Anomaly and changepoint detectors can now be pipelined with transformations, resulting in a detector.
  Dunder concatenation ``transformer * detector`` will default to this.
* Anomaly and changepoint detectors can be coerced to transformations, enabling their use in any
  pipeline slot for transformations.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] decouple registry from base modules, scitype specific data records for documentation of estimator types  (:pr:`6998`) :user:`fkiraly`
* [ENH] scitype coercion and checking utility (:pr:`6969`) :user:`fkiraly`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add padded f1 score for evaluating change point detection algorithms (:pr:`7034`) :user:`Alex-JG3`
* [ENH] improvements to ``BaseSeriesAnnotator`` base class for anomaly, changepoint, segments (:pr:`7073`) :user:`fkiraly`
* [ENH] pipeline for anomaly, changepoint detectors and segmenters (:pr:`7071`) :user:`fkiraly`
* [ENH] coercion to use time series anomaly, changepoint detectors as transformers (:pr:`7072`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] enable use of clusterers as transformations, enable ``TransformSelectForecaster`` use of clusterers for group selection (:pr:`7068`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Hurst exponent feature extraction transformer (:pr:`7065`) :user:`phoeenniixx`

Documentation
~~~~~~~~~~~~~

* [DOC] Add SVG version of the sktime logo with no text  (:pr:`7024`) :user:`wirrywoo`
* [DOC] Improve documentation for ``TinyTimeMixer`` (:pr:`7009`) :user:`geetu040`
* [DOC] fix broken links in continuous integration docs (:pr:`7059`) :user:`Saptarshi-Bandopadhyay`
* [DOC] split list of transformation pipeline components into subcategories (:pr:`7075`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix ``sktime`` crash with older ``polars`` versions (:pr:`7057`) :user:`fkiraly`
* [BUG] Fix ``ForecastX.update`` when the ``forecaster_X_exogeneous`` is set to ``"complement"`` (:pr:`7041`) :user:`fnhirwa`
* [BUG] fix ``ExpandingCutoffSplitter`` for case where ``fh`` is not continuous (:pr:`7053`) :user:`ninedigits`

Contributors
~~~~~~~~~~~~

:user:`Alex-JG3`,
:user:`fkiraly`,
:user:`fnhirwa`,
:user:`geetu040`,
:user:`ninedigits`,
:user:`phoeenniixx`,
:user:`Saptarshi-Bandopadhyay`,
:user:`wirrywoo`

Version 0.32.3 - 2024-08-27
---------------------------

Hotfix release with bugfix for html representation of forecasting pipelines.

For last non-maintenance content updates, see 0.32.2.

Contents
~~~~~~~~

* [BUG] fix html display for ``TransformedTargetForecaster`` and ``ForecastingPipeline``

Version 0.32.2 - 2024-08-26
---------------------------

Highlights
~~~~~~~~~~

* ``HierarchicalProphet`` forecaster from ``prophetverse`` (:pr:`7028`) :user:`felipeangelimvieira`
* Regularized VAR reduction forecaster, ``VARReduce`` (:pr:`6725`) :user:`meraldoantonio`
* Interface to TimesFM Forecaster (:pr:`6571`) :user:`geetu040`
* Subsequence Extraction Transformer (:pr:`6967`) :user:`wirrywoo`
* Framework support for categorical data has been extended to transformers and pipelines (:pr:`6924`) :user:`Abhay-Lejith`
* Clusterer tags for capability to assign cluster centers (:pr:`7018`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``holiday`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.56``
* ``dask`` (data container and parallelization back-end) bounds have been updated to ``<2024.8.2``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

New tags for clusterers have been added to characterize capabilities
to assign cluster centers. The following boolean tags have been added:

* ``capability:predict``, whether the clusterer can assign cluster labels via ``predict``
* ``capability:predict_proba``, for probabilistic cluster assignment
* ``capability:out_of_sample``, for out-of-sample cluster assignment.
  If False, the clusterer can only assign clusters to data points seen during fitting.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] placeholder record decorator (:pr:`7029`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Hierarchical sales toydata generator from workshops (:pr:`6953`) :user:`marrov`
* [ENH] Convert the date column to a period with daily frequency in ``load_m5`` (:pr:`6990`) :user:`SaiRevanth25`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Polars ``Series`` scitype supports  (:pr:`6485`) :user:`pranavvp16`
* [ENH] Polars ``Panel`` scitype support  (:pr:`6552`) :user:`pranavvp16`
* [ENH] Addition of ``feature_kind`` metadata attribute to ``gluonts`` datatypes (:pr:`6871`) :user:`shlok191`

Forecasting
^^^^^^^^^^^

* [ENH] interface to TimesFM Forecaster (:pr:`6571`) :user:`geetu040`
* [ENH] New regularized VAR reduction forecaster, ``VARReduce`` (:pr:`6725`) :user:`meraldoantonio`
* [ENH] Add ``HierarchicalProphet`` estimator to ``prophetverse`` module (:pr:`7028`) :user:`felipeangelimvieira`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] clusterer tags for capability to assign cluster centers (:pr:`7018`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Extending categorical support in X to transformers and pipelines (:pr:`6924`) :user:`Abhay-Lejith`
* [ENH] Subsequence Extraction Transformer (:pr:`6967`) :user:`wirrywoo`

Documentation
~~~~~~~~~~~~~

* [DOC] minor improvements to docstring of ``Bollinger`` (bands) (:pr:`6978`) :user:`fkiraly`
* [DOC] Update ``.all-contributorsrc`` with council roles (:pr:`6962`) :user:`fkiraly`
* [DOC] update soft dependency handling guide for estimators (:pr:`7000`) :user:`fkiraly`
* [DOC] improvements to docstrings for panel tasks - time series classification, regression, clustering (:pr:`6991`) :user:`fkiraly`
* [DOC] update XinyuWuu's user name (:pr:`7030`) :user:`fkiraly`
* [DOC] fixes to ``TransformedTargetForecaster`` docstring (:pr:`7002`) :user:`fkiraly`
* [DOC] update intro notebook with material from ISF and EuroSciPy 2024 (:pr:`7013`) :user:`fkiraly`
* [DOC] Fix docstring for ``ExpandingCutoffSplitter`` (:pr:`7033`) :user:`ninedigits`
* [DOC] fix incorrect import in ``EnbPIForecaster`` docstring (:pr:`7015`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Refactor ``show_versions`` to use ``dependencies`` module (:pr:`6883`) :user:`fkiraly`
* [MNT] sync changelog with hotfix branch ``anirban-sktime-0.31.2`` (:pr:`6963`) :user:`yarnabrina`
* [MNT] add ``numpy 2`` incompatibility flag to ``pmdarima`` dependency (:pr:`6974`) :user:`fkiraly`
* [MNT] decorate ``test_auto_arima`` with ``numpy 2`` skip until final fix/diagnosis (:pr:`6973`) :user:`fkiraly`
* [MNT] remove ``tsbootstrap`` dependency from public dependency sets (:pr:`6966`) :user:`fkiraly`
* [MNT] rename base class ``TimeSeriesLloyds`` to ``BaseTimeSeriesLloyds`` (:pr:`6992`) :user:`fkiraly`
* [MNT] remove module level ``numba`` import warnings (:pr:`6999`) :user:`fkiraly`
* [MNT] ``esig`` based estimators: add ``numpy<2`` bound (:pr:`7036`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Bump ``tj-actions/changed-files`` from 44 to 45 (:pr:`7019`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``holidays`` requirement from ``<0.55,>=0.29`` to ``>=0.29,<0.56`` (:pr:`7006`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``dask`` requirement from ``<2024.8.1`` to ``<2024.8.2`` (:pr:`7005`) :user:`dependabot[bot]`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``test_softdep_error`` dependency handling check if environment marker tag is not satisfied (:pr:`6961`) :user:`fkiraly`
* [BUG] fix dependency checkers in case of multiple distributions available in environment, e.g., on databricks (:pr:`6986`) :user:`fkiraly`, :user:`toandaominh1997`

Benchmarking and Metrics
^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``ForecastingBenchmark`` giving an error when the dataloader returns the tuple (y, X) (:pr:`6971`) :user:`SaiRevanth25`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``nested_univ`` converter inconsistent handling of index level names (:pr:`7026`) :user:`pranavvp16`

Forecasting
^^^^^^^^^^^

* [BUG] ``TinyTimeMixerForecaster``: fix truncating index and update ``test_params`` (:pr:`6965`) :user:`geetu040`
* [BUG] Do not add season condition names as extra regressors in Prophet (:pr:`6988`) :user:`wpdonders`
* [BUG] Fix ``Prophet`` ``_get_fitted_params ``error when the timeseries is constant (:pr:`7011`) :user:`felipeangelimvieira`

Contributors
~~~~~~~~~~~~

:user:`Abhay-Lejith`,
:user:`felipeangelimvieira`,
:user:`fkiraly`,
:user:`geetu040`,
:user:`marrov`,
:user:`meraldoantonio`,
:user:`ninedigits`,
:user:`pranavvp16`,
:user:`SaiRevanth25`,
:user:`shlok191`,
:user:`toandaominh1997`,
:user:`wirrywoo`,
:user:`wpdonders`,
:user:`yarnabrina`


Version 0.32.1 - 2024-08-12
---------------------------

Hotfix release for using ``make_reduction`` with not fully ``sklearn`` compliant
tabular regressors such as from ``catboost``.

For last non-maintenance content updates, see 0.31.1.

Contents
~~~~~~~~

* [BUG] fix ``make_reduction`` type inference for non-sklearn estimators


Version 0.32.0 - 2024-08-11
---------------------------

Maintenance release, with scheduled deprecations and change actions.

For last non-maintenance content updates, see 0.31.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``skpro`` (soft dependency) bounds have been updated to ``>=2,<2.6.0``
* ``skforecast`` (forecasting soft dependency) bounds have been updated to ``<0.14.0``.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

* all ``sktime`` estimators and objects are now required to have at least
  two test parameter sets in
  ``get_test_params`` to be compliant with ``check_estimator`` contract tests.
  This requirement was previously stated in the extension template but not enforced.
  It is now also included in the automated tests via ``check_estimator``.
  Estimators without (unreserved) parameters, i.e., where two
  distinct parameter sets are not possible, are excepted from this.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* From ``sktime 0.38.0``, forecasters' ``predict_proba`` will
  require ``skpro`` to be present in the python environment,
  for distribution objects to represent distributional forecasts.
  Until ``sktime 0.35.0``, ``predict_proba`` will continue working without ``skpro``,
  defaulting to return objects in ``sktime.proba`` if ``skpro`` is not present.
  From ``sktime 0.35.0``, an error will be raised upon call of
  forecaster ``predict_proba`` if ``skpro`` is not present
  in the environment.
  Users of forecasters' ``predict_proba`` should ensure
  that ``skpro`` is installed in the environment.

* The probability distributions module ``sktime.proba`` deprecated and will
  be fully replaced by ``skpro`` in ``sktime 0.38.0``.
  Until ``sktime 0.38.0``, imports from ``sktime.proba`` will continue working,
  defaulting to ``sktime.proba`` if ``skpro`` is not present,
  otherwise redirecting imports to ``skpro`` objects.
  From ``sktime 0.35.0``, an error will be raised if ``skpro`` is not present
  in the environment, otherwise imports are redirected to ``skpro``.
  Direct or indirect users of ``sktime.proba`` should ensure ``skpro`` is
  installed in the environment.
  Direct users of the ``sktime.proba`` module should,
  in addition, replace any imports from
  ``sktime.proba`` with imports from ``skpro.distributions``.

Contents
~~~~~~~~

* [MNT] 0.32.0 deprecations and change actions (:pr:`6916`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``skpro`` requirement from ``<2.5.0,>=2`` to ``>=2,<2.6.0`` (:pr:`6897`) :user:`dependabot[bot]`
* [MNT] remove ``numpy 2`` incompatibility flag from ``numba`` based estimators (:pr:`6915`) :user:`fkiraly`
* [MNT] isolate ``joblib`` (:pr:`6385`) :user:`fkiraly`
* [MNT] handle more ``pandas`` deprecations (:pr:`6941`) :user:`fkiraly`
* [MNT] deprecation of ``proba`` module in favour of ``skpro`` soft dependency (:pr:`6940`) :user:`fkiraly`
* [MNT] update versions of ``pre-commit`` hooks (:pr:`6947`) :user:`yarnabrina`
* [MNT] 0.32.0 release action - revert temporary skip ``get_test_params`` number check for 0.21.1 and 0.22.0 release (:pr:`5114`) :user:`fkiraly`
* [MNT] Bump ``skforecast`` to ``0.13`` version allowing support for python ``3.12`` (:pr:`6946`) :user:`yarnabrina`
* [BUG] Fix ``Xt_msg`` type in ``transformations.base`` (:pr:`6944`) :user:`hliebert`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`hliebert`,
:user:`yarnabrina`


Version 0.31.2 - 2024-08-13
---------------------------

Hotfix release, released after hotfix release 0.32.1,
to apply the same hotfix to 0.31.X versions as well.

Hotfix for using ``make_reduction`` with not fully ``sklearn`` compliant
tabular regressors such as from ``catboost``.

For last non-maintenance content updates, see 0.31.1.

Contents
~~~~~~~~

* [BUG] fix ``make_reduction`` type inference for non-sklearn estimators

Notes
^^^^^

This is a hotfix for 0.31.1 release, fixing a regression. This release is not contained
in the 0.32.0 or 0.32.1 releases.


Version 0.31.1 - 2024-08-10
---------------------------

Highlights
~~~~~~~~~~

* html representation of objects now has a button linking to documentation page (:pr:`6876`) :user:`mateuszkasprowicz`
* interface to TinyTimeMixer foundation model (:pr:`6712`) :user:`geetu040`
* interface to ``autots`` ensemble (:pr:`5948`) :user:`MBristle`
* interface to  ``darts`` reduction models (:pr:`6712`) :user:`fnhirwa`, :user:`yarnabrina`
* ``LTSFTransformer`` based on ``cure-lab`` research code base (:pr:`6202`) :user:`geetu040`
* MVTS transformer classifier (:pr:`6791`) :user:`geetu040`
* forecasters can now support categorical ``X``, as per tag (:pr:`6704`, :pr:`6732`) :user:`Abhay-Lejith`
* ``DirectReductionForecaster`` now has a ``windows_identical`` option (:pr:`6650`) :user:`hliebert`
* ``ForecastingOptunaSearchCV`` can now be passed custom samplers and "higher is better" scores (:pr:`6823`, :pr:`6846`) :user:`bastisar`, :user:`gareth-brown-86`, :user:`mk406`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``holiday`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.54``
* ``dask`` (data container and parallelization back-end) bounds have been updated to ``<2024.8.1``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* implementers no longer need to set the ``package_import_alias`` tag
  when estimator dependencies have a different import name than the PEP 440 package name.
  All internal logic now only uses the PEP 440 package name.
  There is no need to remove the tag if already set, but it is no longer required.
* estimators now have a tag ``capability:categorical_in_X: bool`` to indicate
  that the estimator can handle categorical features in the input data ``X``.
  Such estimator can be used with categorical and string-valued features
  if ``X`` is passed in one of the ``pandas`` based mtypes.
* the html representation of all objects now includes a link to the documentation
  of the object, and is now in line with the ``sklearn`` html representation.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] improved environment package version check (:pr:`6776`) :user:`fkiraly`
* [ENH] Remove package import alias related internal logic and tags (:pr:`6821`) :user:`fkiraly`
* [ENH] Adding tag for categorical support in ``X`` (:pr:`6704`) :user:`Abhay-Lejith`
* [ENH] Adding categorical support: Raising error in yes/no case (:pr:`6732`) :user:`Abhay-Lejith`
* [ENH] Link to docs in object's html repr (:pr:`6876`) :user:`mateuszkasprowicz`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Data Loader for M5 dataset (:pr:`6731`) :user:`SaiRevanth25`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``check_pdmultiindex_panel`` to return names of invalid ``object`` columns if there are any (:pr:`6797`) :user:`SaiRevanth25`
* [ENH] Allow object dtype in series (:pr:`5886`) :user:`yarnabrina`
* [ENH] converter framework tests in ``datatypes`` to cover all types, including those requiring soft dependencies (:pr:`6838`) :user:`fkiraly`
* [ENH] add missing ``feature_kind`` metadata fields to ``gluonts`` based data container checkers (:pr:`6861`) :user:`fkiraly`
* [ENH] added ``feature_kind`` metadata in datatype checks (:pr:`6490`) :user:`Abhay-Lejith`
* [ENH] Adding support for ``gluonts`` ``PandasDataset`` object (:pr:`6668`) :user:`shlok191`
* [ENH] Added support for ``gluonts`` ``PandasDataset`` as a ``Series`` scitype (:pr:`6837`) :user:`shlok191`

Forecasting
^^^^^^^^^^^

* [ENH] interface to ``autots`` ensemble (:pr:`5948`) :user:`MBristle`
* [ENH] ``darts`` Reduction Models adapter (:pr:`6712`) :user:`fnhirwa`, :user:`yarnabrina`
* [ENH] Extension Template For Global Forecasting API (:pr:`6699`) :user:`XinyuWuu`
* [ENH] enable multivariate data passed to ``autots`` interface (:pr:`6805`) :user:`fkiraly`
* [ENH] Add Sampler to ``ForecastingOptunaSearchCV`` (:pr:`6823`) :user:`bastisar`
* [ENH] Improve ``TestAllGlobalForecasters`` (:pr:`6845`) :user:`XinyuWuu`
* [ENH] Add scoring direction to ``ForecastingOptunaSearchCV`` (:pr:`6846`) :user:`gareth-brown-86`, :user:`mk406`
* [ENH] de-novo implementation of ``LTSFTransformer`` based on ``cure-lab`` research code base (:pr:`6202`) :user:`geetu040`
* [ENH] Add ``windows_identical`` to ``DirectReductionForecaster`` (:pr:`6650`) :user:`hliebert`
* [ENH] updates type inference in ``make_reduction`` to use central scitype inference and allow proba tabular regressors (:pr:`6893`) :user:`fkiraly`
* [ENH] DeepAR and NHiTS and refinements for ``pytorch-forecasting`` interface (:pr:`6551`) :user:`XinyuWuu`
* [ENH] Interface to TinyTimeMixer foundation model (:pr:`6712`) :user:`geetu040`
* [ENH] remove now superfluous try-excepts in forecasting API test suite (:pr:`6906`) :user:`fkiraly`
* [ENH] improve ``test_global_forecasting_tag`` (:pr:`6929`) :user:`geetu040`

Registry and search
^^^^^^^^^^^^^^^^^^^

* [ENH] in estimator html repr, make version retrieval safer and more flexible (:pr:`6923`) :user:`fkiraly`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] time series annotation (outliers, changepoints) - test class and full ``check_estimator`` integration (:pr:`6843`) :user:`fkiraly`
* [ENH] Add Windowed Local Outlier Factor Anomaly Detector (:pr:`6524`) :user:`Alex-JG3`
* [ENH] Add binary segmentation annotator for change point detection (:pr:`6723`) :user:`Alex-JG3`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Pytorch Classifier intermediate base class for TSC (:pr:`6791`) :user:`geetu040`
* [ENH] MVTS transformer classifier (:pr:`6791`) :user:`geetu040`

Transformations
^^^^^^^^^^^^^^^

* [ENH] add second test params dict to ``Aggregator`` (:pr:`6759`) :user:`fr1ll`
* [ENH] ``pandas`` inner type and global pooling for ``TabularToSeriesAdaptor`` (:pr:`6752`) :user:`fkiraly`
* [ENH] alternative returns for ``VmdTransformer`` - mode spectra and central frequencies (:pr:`6857`) :user:`fkiraly`
* [ENH] simplify dictionaries and alias handling in ``Catch22`` (:pr:`6104`) :user:`fkiraly`
* [ENH] making ``self._is_vectorized`` access more defensive in ``BaseTransformer`` (:pr:`6863`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] make ``pyproject.toml`` parsing for differential testing more robust against non-package relevant changes (:pr:`6882`) :user:`fkiraly`

Vendor and onboard libraries
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Vendor fracdiff library (:pr:`6777`) :user:`DinoBektesevic`
* [ENH] improvements to vendored ``fracdiff`` library (:pr:`6912`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] Notebook and Template For Global Forecasting API (:pr:`6699`) :user:`XinyuWuu`
* [DOC] Add authorship credits to ``MatrixProfileTransformer`` for Stumpy authors (:pr:`6762`) :user:`alexander-lakocy`
* [DOC] add examples to ``StatsForecastGARCH`` and ``StatsForecastARCH`` docstrings (:pr:`6761`) :user:`melinny`
* [DOC] Add alignment notebook example (:pr:`6768`) :user:`alexander-lakocy`
* [DOC] fix transformers type table in API reference in accordance with sphinx guidelines (:pr:`6771`) :user:`alexander-lakocy`
* [DOC] Modify editable install to make cross-platform (:pr:`6758`) :user:`fr1ll`
* [DOC] ``TruncationTransformer`` docstring example (:pr:`6765`) :user:`ceroper`
* [DOC] De-duplicate User Guide and Examples (closes #6767) (:pr:`6770`) :user:`alexander-lakocy`
* [DOC] improved docstring of ``DWTTransformer`` (:pr:`6764`) :user:`Mitchjkjkjk`
* [DOC] various improvements to user journey on documentation page (:pr:`6760`) :user:`fkiraly`
* [DOC] Time series k means max iter parameter docstring (:pr:`6726`) :user:`AlexeyOm`
* [DOC] cross-reference estimator search from tags API reference (:pr:`6816`) :user:`fkiraly`, :user:`yarnabrina`
* [DOC] updated docstring for ``check_is_mtype`` to match skpro ``check_is_mtype`` function (:pr:`6835`) :user:`julian-fong`
* [DOC] example & tutorial notebooks: normalize execution counts, indentation, execute all cells (:pr:`6847`) :user:`fkiraly`
* [DOC] clarify column handling in docstring of ``FourierFeatures`` (:pr:`6834`) :user:`fkiraly`
* [DOC] added fork usage recommendations (:pr:`6827`) :user:`yarnabrina`
* [DOC] change links in documentation to refer to same version (:pr:`6841`) :user:`yarnabrina`
* [DOC] minor improvements to ``check_scoring`` docstring (:pr:`6877`) :user:`fkiraly`
* [DOC] add proper author credits to 1:1 interface classes - aligners, distances, forecasters, parameter estimators (:pr:`6850`) :user:`fkiraly`
* [DOC] fix docstring formatting of ``evaluate`` (:pr:`6864`) :user:`fkiraly`
* [DOC] Add documentation for benchmarking module (:pr:`6792`) :user:`benHeid`
* [DOC] add elections link on landing page (:pr:`6910`) :user:`fkiraly`
* [DOC] Add example notebook for the graphical pipeline (:pr:`5175`) :user:`benHeid`
* [DOC] git workflow guide - chained branches, fixing header fonts (:pr:`6913`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Remove ``tbats`` python version constraint (:pr:`6769`) :user:`fr1ll`
* [MNT] Update ``Callable`` import from ``typing`` to ``collections.abc`` (:pr:`6798`) :user:`yarnabrina`
* [MNT] Fix spellings using ``codespell`` and ``typos`` (:pr:`6799`) :user:`yarnabrina`
* [MNT] improved environment package version check (:pr:`6776`) :user:`fkiraly`
* [MNT] downgrade pykan version to ``<0.2.2`` (:pr:`6853`) :user:`geetu040`
* [MNT] add non-unicode characters check to the linter (:pr:`6807`) :user:`fnhirwa`
* [MNT] updates and fixes to type hints (:pr:`6743`) :user:`ZhipengXue97`
* [MNT] Resolve the issue with diacritics failing to be decoded on Windows (:pr:`6862`) :user:`fnhirwa`
* [MNT] sync docstring and code formatting of dependency checker module with ``skbase`` (:pr:`6873`) :user:`fkiraly`
* [MNT] Remove package import alias related internal logic and tags (:pr:`6821`) :user:`fkiraly`
* [MNT] restrict failing Mr-SEQL version (:pr:`6879`) :user:`fkiraly`
* [MNT] release workflow: Upgrade deprecated pypa action parameter (:pr:`6878`) :user:`szepeviktor`
* [MNT] Fix ``pykan`` import and dependency checks (:pr:`6881`) :user:`fkiraly`
* [MNT] temporarily pin ``matplotlib`` below ``3.9.1`` (:pr:`6890`) :user:`yarnabrina`
* [MNT] make ``pyproject.toml`` parsing for differential testing more robust against non-package relevant changes (:pr:`6882`) :user:`fkiraly`
* [MNT] formatter for jupyter notebook json in build tools (:pr:`6849`) :user:`fkiraly`
* [MNT] sync differential testing utilities with ``skpro`` (:pr:`6840`) :user:`fkiraly`
* [MNT] Handle deprecations from ``pandas`` (:pr:`6855`) :user:`fkiraly`
* [MNT] sync docstring and code formatting of dependency checker module with ``skbase`` (:pr:`6873`) :user:`fkiraly`
* [MNT] fix ``.all-contributorsrc`` syntax (:pr:`6918`) :user:`fkiraly`
* [MNT] Resolve the issue with diacritics failing to be decoded on Windows (:pr:`6862`) :user:`fnhirwa`
* [MNT] changelog utility: fix termination condition to retrieve merged PR (:pr:`6920`) :user:`fkiraly`
* [MNT] restore ``holidays`` lower bound to ``0.29`` (:pr:`6921`) :user:`fkiraly`
* [MNT] Updating the GHA dependencies to install OSX dependencies and setting the compiler flags (:pr:`6926`) :user:`fnhirwa`
* [MNT] revert an erroneous instance of ``pandas`` deprecation fix (:pr:`6925`) :user:`fkiraly`
* [MNT] Update the path to script to fix #6926 (:pr:`6933`) :user:`fnhirwa`
* [MNT] [Dependabot](deps): Update ``pytest`` requirement from ``<8.3,>=7.4`` to ``>=7.4,<8.4`` (:pr:`6819`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``dask`` requirement from ``<2024.6.3`` to ``<2024.7.2`` (:pr:`6818`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``sphinx-gallery`` requirement from ``<0.17.0`` to ``<0.18.0`` (:pr:`6820`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``holidays`` requirement from ``<0.53,>=0.52`` to ``>=0.52,<0.54`` (:pr:`6780`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update sphinx requirement from ``!=7.2.0,<8.0.0`` to ``!=7.2.0,<9.0.0`` (:pr:`6865`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``holidays`` requirement from ``<0.54,>=0.52`` to ``>=0.52,<0.55`` (:pr:`6898`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``dask`` requirement from ``<2024.7.2`` to ``<2024.8.1`` (:pr:`6907`) :user:`dependabot[bot]`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``_check_soft_dependencies`` for post and pre versions of patch versions (:pr:`6909`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix type inconsistency in conversion ``pandas`` to ``xarray`` based ``Series`` (:pr:`6856`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Fix ``pykan`` dependency and set lower bound (:pr:`6789`) :user:`benHeid`
* [BUG] correct dependency tag for ``pytorch-forecasting`` forecasters: rename ``pytorch_forecasting`` to correct package name ``pytorch-forecasting`` (:pr:`6830`) :user:`XinyuWuu`

Registry and search
^^^^^^^^^^^^^^^^^^^

* [BUG] fix polymorphic estimators missing in estimator overview, e.g., ``pytorch-forecasting`` forecasters (:pr:`6803`) :user:`fkiraly`

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix bug when predicting segments from clasp change point annotator (:pr:`6756`) :user:`Alex-JG3`

Transformations
^^^^^^^^^^^^^^^

* [BUG] Refactor ``ADICVTransformer`` and fix CV calculation (:pr:`6757`) :user:`sbhobbes`
* [BUG] fix ``BaseTransformer`` broadcasting condition in ``inverse_transform`` for decomposers (:pr:`6824`) :user:`fkiraly`
* [BUG] fix ``MSTL`` inverse transform and use in forecasting pipeline (:pr:`6825`) :user:`fkiraly`
* [BUG] fix handling of ``numpy`` integers in refactored ``Catch22`` transformation (:pr:`6934`) :user:`fkiraly`

Visualization
^^^^^^^^^^^^^

* [BUG] In ``plot_series``, trim unused levels when verifying dataframe formatting (:pr:`6754`) :user:`SultanOrazbayev`

Contributors
~~~~~~~~~~~~

:user:`Abhay-Lejith`,
:user:`Alex-JG3`,
:user:`alexander-lakocy`,
:user:`AlexeyOm`,
:user:`bastisar`,
:user:`benHeid`,
:user:`ceroper`,
:user:`DinoBektesevic`,
:user:`fkiraly`,
:user:`fnhirwa`,
:user:`fr1ll`,
:user:`gareth-brown-86`,
:user:`geetu040`,
:user:`hliebert`,
:user:`julian-fong`,
:user:`mateuszkasprowicz`,
:user:`MBristle`,
:user:`melinny`,
:user:`Mitchjkjkjk`,
:user:`mk406`,
:user:`SaiRevanth25`,
:user:`sbhobbes`,
:user:`shlok191`,
:user:`SultanOrazbayev`,
:user:`szepeviktor`,
:user:`XinyuWuu`,
:user:`yarnabrina`,
:user:`ZhipengXue97`


Version 0.31.0 - 2024-07-11
---------------------------

Maintenance release:

* scheduled deprecations and change actions
* ``numpy 2`` compatibility
* code style and pre-commit updates, using ``ruff`` for linting

For last non-maintenance content updates, see 0.30.2.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numpy`` (core dependency) bounds have been updated to ``<2.1,>=1.21``
* ``skpro`` (soft dependency) bounds have been updated to ``>=2,<2.5.0``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Time series anomalies, changepoints, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* The ``fmt`` argument in time series annotators is now deprecated.
  Users should use the ``predict`` and ``transform`` methods instead,
  ``predict`` instead of ``fmt="sparse"``, and ``transform`` instead of
  ``fmt="dense"``.

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* The ``convert_y_to_keras`` method in deep learning classifiers has been removed.
  Users who have been using this method should
  instead use ``OneHotEncoder`` from ``sklearn`` directly, as ``convert_y_to_keras``
  is a simple wrapper around ``OneHotEncoder`` with default settings.

Contents
~~~~~~~~

* [MNT] raise ``numpy`` bound to ``numpy < 2.1``, ``numpy 2`` compatibility (:pr:`6624`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update skpro requirement from ``<2.4.0,>=2`` to ``>=2,<2.5.0`` (:pr:`6663`) :user:`dependabot[bot]`
* [MNT] bound ``prophet`` based forecasters to ``numpy<2`` due to incompatibility of ``prophet`` (:pr:`6721`) :user:`fkiraly`
* [MNT] further ``numpy 2`` compatibility fixes in estimators (:pr:`6729`) :user:`fkiraly`
* [MNT] handle ``numpy 2`` incompatible soft deps (:pr:`6728`) :user:`fkiraly`
* [MNT] Upgrade code style beyond ``python 3.8`` (:pr:`6330`) :user:`yarnabrina`
* [MNT] Update pre commit hooks post dropping ``python 3.8`` support (:pr:`6331`) :user:`yarnabrina`
* [MNT] suppress aggressive ``freq`` related warnings from ``pandas 2.2`` (:pr:`6733`) :user:`fkiraly`
* [MNT] 0.31.0 deprecations and change actions (:pr:`6716`) :user:`fkiraly`
* [MNT] switch to ``ruff`` as linting tool (:pr:`6676`) :user:`fnhirwa`
* [ENH] refactor and bugfixes for environment checker utilities (:pr:`6719`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`fnhirwa`,
:user:`yarnabrina`


Version 0.30.2 - 2024-07-04
---------------------------

Highlights
~~~~~~~~~~

* new `estimator overview table and estimator search page <https://www.sktime.net/en/stable/estimator_overview.html>`_ (:pr:`6147`) :user:`duydl`
* ``HFTransformersForecaster`` (hugging face transformers connector) now has a user friendly interface for applying PEFT methods (:pr:`6457`) :user:`geetu040`
* ``ForecastingOptunaSearchCV`` for hyper-parameter tuning of forecasters via ``optuna`` (:pr:`6630`) :user:`mk406`, :user:`gareth-brown-86`
* ``prophetverse`` package forecasters are now indexed by ``sktime`` (:pr:`6614`) :user:`felipeangelimvieira`
* ``pytorch-forecasting`` adapter, experimental global forecasting API (:pr:`6228`) :user:`XinyuWuu`
* ``skforecast`` adapter for reduction strategies (:pr:`6531`) :user:`Abhay-Lejith`, :user:`yarnabrina`
* EnbPI based forecaster with components from ``aws-fortuna`` (:pr:`6449`) :user:`benHeid`
* DTW distances and aligners from ``dtaidistance`` (:pr:`6578`) :user:`fkiraly`
* ``parametrize_with_checks`` utility for granular API compliance test setup in 2nd/3rd party libraries (:pr:`6588`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.53``
* ``dask`` (data container and parallelization back-end) bounds have been updated to ``<2024.5.3``
* ``optuna`` is now a soft dependency, via the ``ForecastingOptunaSearchCV`` estimator, in the ``all_extras`` soft dependency set,
  with bounds ``<3.7``
* ``pytorch-forecasting`` is now a soft dependency, in the ``dl`` (deep learning) soft dependency set
* ``skforecast`` is now a soft dependency, in the ``all_extras`` soft dependency set and the ``forecasting`` soft dependency set,
  with bounds ``<0.13,>=0.12.1``
* ``dtaidistance`` is now a soft dependency, in the ``all_extras`` soft dependency set and the ``alignment`` soft dependency set,
  with bounds ``<2.4``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

The base forecaster interface now has a dedicated interface point for
global forecasting or fine-tuning: in forecasters supporting global forecast,
an ``y`` argument may be passed in ``predict``, indicating new time series instances
for a global forecast, or a context for foundation models.
Forecasters capable of global forecasting or fine-tuning (this is the same interface
point) are tagged with the tag ``capability:global_forecasting``, value ``True``.

The global forecasting and fine-tuning interfaces are currently experimental,
and may undergo changes.

Users are invited to give feedback, and test the feature with the new
``pytorch-forecasting`` adapter.

Test framework
^^^^^^^^^^^^^^

* 2nd and 3rd party extension packages can now use the ``parametrize_with_checks``
  utility to set up granular API compliance tests. For detailed usage notes,
  consult the extender guide: :ref:`developer_guide_add_estimators`.
* various quality-of-life improvements have been made to facilitate
  indexing an estimator in the estimator overview and estimator search for
  developers of API compatible 2nd and 3rd party packages,
  without adding it directly to the main ``sktime`` repository.
  For detailed usage notes, consult the extender guide:
  :ref:`developer_guide_add_estimators`, or inspect the ``Prophetverse`` forecaster
  as a worked example.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] prevent imports caused by ``_check_soft_dependencies``, speed up dependency check and test collection time (:pr:`6355`) :user:`fkiraly`, :user:`yarnabrina`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Parallelization option for ``ForecastingBenchmark`` (:pr:`6568`) :user:`benHeid`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Added GluonTS datasets as ``sktime`` mtypes (:pr:`6530`) :user:`shlok191`

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [ENH] DTW distances from ``dtaidistance`` (:pr:`6578`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] ``pytorch-forecasting`` adapter with Global Forecasting API (:pr:`6228`) :user:`XinyuWuu`
* [ENH] fitted parameter forwarding utility, forward ``statsforecast`` estimators' fitted parameters (:pr:`6349`) :user:`fkiraly`
* [ENH] EnbPI based forecaster with components from ``aws-fortuna`` (:pr:`6449`) :user:`benHeid`
* [ENH] ``skforecast`` ForecasterAutoreg adapter  (:pr:`6531`) :user:`Abhay-Lejith`, :user:`yarnabrina`
* [ENH] Extend ``HFTransformersForecaster`` for PEFT methods (:pr:`6457`) :user:`geetu040`
* [ENH] in ``BaseForecaster``, move check for ``capability:insample`` to ``_check_fh`` boilerplate (:pr:`6593`) :user:`XinyuWuu`
* [ENH] indexing ``prophetverse`` forecaster (:pr:`6614`) :user:`fkiraly`
* [ENH] ``ForecastingOptunaSearchCV`` for hyper-parameter tuning of forecasters via ``optuna`` (:pr:`6630`) :user:`mk406`, :user:`gareth-brown-86`

Registry and search
^^^^^^^^^^^^^^^^^^^

* [ENH] enhanced estimator overview table - tag display and search (:pr:`6147`) :user:`duydl`, :user:`fkiraly`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [ENH] DTW aligners from ``dtaidistance`` (:pr:`6578`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] resolve duplication in KNeighborsClassifier and KNeighborsRegressor (:pr:`6504`) :user:`Z-Fran`
* [ENH] added two test params sets to ``FCNNetwork`` (:pr:`6562`) :user:`TheoWeih`
* [ENH] further refactor of knn classifier and regressor (:pr:`6615`) :user:`fkiraly`
* [ENH] update ``tests._config`` to skip various sporadically failing tests for Proximity Forest and Proximity Tree until fixed (:pr:`6638`) :user:`julian-fong`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Time Series Regression grid search (:pr:`6118`) :user:`ksharma6`
* [ENH] test parameters for ``RocketRegressor`` (:pr:`6149`) :user:`iaryangoyal`
* [ENH] resolve duplication in KNeighborsClassifier and KNeighborsRegressor (:pr:`6504`) :user:`Z-Fran`
* [ENH] further refactor of knn classifier and regressor (:pr:`6615`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] refactor ``WindowSummarizer`` tests (:pr:`6564`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] differential testing for base functionality in various modules (:pr:`6534`) :user:`fkiraly`
* [ENH] further differential testing for the ``transformations`` module (:pr:`6533`) :user:`fkiraly`
* [ENH] differential testing in ``dist_kernels`` and ``clustering`` modules (:pr:`6543`) :user:`fkiraly`
* [ENH] simplify and add differential testing to ``forecasting.compose.tests`` module (:pr:`6563`) :user:`fkiraly`
* [ENH] simplify and add differential testing to ``sktime.pipeline`` module (:pr:`6565`) :user:`fkiraly`
* [ENH] differential testing in ``benchmarking`` module (:pr:`6566`) :user:`fkiraly`
* [ENH] move doctests to main test suite to ensure conditional execution (:pr:`6536`) :user:`fkiraly`
* [ENH] minor improvements to test efficiency (:pr:`6586`) :user:`fkiraly`
* [ENH] ``parametrize_with_checks`` utility for granular API compliance test setup in 2nd/3rd party libraries (:pr:`6588`) :user:`fkiraly`
* [ENH] differential testing to ``utils`` module (:pr:`6620`) :user:`fkiraly`
* [ENH] differential testing and minor improvements to ``forecasting.base`` tests (:pr:`6619`) :user:`fkiraly`
* [ENH] differential testing for ``performance_metrics`` module (:pr:`6616`) :user:`fkiraly`
* [ENH] fixes and improvements to ``pytest`` ``doctest`` integration (:pr:`6621`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] fix broken links on webpage docs (:pr:`6339`) :user:`duydl`
* [DOC] document more tags (:pr:`6496`) :user:`fkiraly`
* [DOC] fix minor typos in tags API reference (:pr:`6631`) :user:`fkiraly`
* [DOC] update dependencies reference (:pr:`6655`) :user:`emmanuel-ferdman`
* [DOC] fix minor typo in developer comment in ``BaseTransformer`` (:pr:`6689`) :user:`Spinachboul`
* [DOC] rst roadmap documentation page stale since 2021 - replace by correct links to recent roadmaps (:pr:`6556`) :user:`fkiraly`
* [DOC] clarify docs on ARIMA estimators, add author credits for upstream (:pr:`6705`) :user:`fkiraly`
* [DOC] credit :user:`doberbauer`` for ``pykalman`` python 3.11 compatibility fix (:pr:`6662`) :user:`doberbauer`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update holidays requirement from ``<0.51,>=0.29`` to ``>=0.29,<0.52`` (:pr:`6634`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update holidays requirement from ``<0.52,>=0.29`` to ``>=0.52,<0.53`` (:pr:`6702`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update dask requirement from ``<2024.6.1`` to ``<2024.6.2`` (:pr:`6643`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update numba requirement from ``<0.60,>=0.53`` to ``>=0.53,<0.61`` (:pr:`6590`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update dask requirement from ``<2024.6.2`` to ``<2024.6.3`` (:pr:`6647`) :user:`dependabot[bot]`
* [MNT] remove coverage reporting and ``pytest-cov`` from PR CI and ``setup.cfg`` (:pr:`6363`) :user:`fkiraly`
* [MNT] ``numpy 2`` compatibility fixes - estimators (:pr:`6626`) :user:`fkiraly`
* [MNT] ``scipy`` ``1.14.0`` compatibility for ``deep_equals`` plugin for ``csr_matrix`` (:pr:`6664`) :user:`fkiraly`
* [MNT] deprecate unused ``_check_soft_dependencies`` argument ``suppress_import_stdout`` (:pr:`6691`) :user:`fkiraly`

Fixes
~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``AUCalibration`` probabilistic metric for ``multivariate`` case (:pr:`6617`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [BUG] fix bug 4076: ``PerformanceWarning`` in ``load_from_tsfile_to_dataframe`` (:pr:`6632`) :user:`ericjb`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] patch over ``pandas 2.2.X`` issue in ``freq`` timestamp/period round trip conversion for period start timestamps such as ``"MonthBegin"`` (:pr:`6574`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] fix passing of ``y`` in ``ForecastingPipeline`` (:pr:`6706`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix bug in fitted parameter override in ``pyts`` and ``tslearn`` adapters (:pr:`6707`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix bug in fitted parameter override in ``pyts`` and ``tslearn`` adapters (:pr:`6707`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] in ``TimeSeriesForestRegressor``, fix failure: ``self.criterion`` does not exist (:pr:`6573`) :user:`ksharma6`

Test framework
^^^^^^^^^^^^^^

* [BUG] partially revert ``pytest.skip`` change from #6233 due to side effects in downstream test suites (:pr:`6508`) :user:`fkiraly`
* [BUG] fix test failures introduced by differential testing refactor (:pr:`6585`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``HolidayFeatures`` crashes if dataframe doesn't contain specified date  (:pr:`6550`) :user:`fnhirwa`
* [BUG] in ``Differencer``, make explicit clone to avoid ``SettingWithCopyWarning`` (:pr:`6567`) :user:`benHeid`
* [BUG] minirocket: fix zero division errors #5174 (:pr:`6612`) :user:`benshaw2`
* [BUG] ensure correct setting of ``requires_X`` and ``requires_y`` tag for ``FeatureUnion`` (:pr:`6695`) :user:`fkiraly`
* [BUG] ensure correct setting of ``requires_X`` and ``requires_y`` tag for ``TransformerPipeline`` (:pr:`6692`) :user:`fkiraly`
* [BUG] partial fix for dropped column names in ``PaddingTransformer`` (:pr:`6693`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`Abhay-Lejith`,
:user:`benHeid`,
:user:`benshaw2`,
:user:`doberbauer`,
:user:`emmanuel-ferdman`,
:user:`ericjb`,
:user:`felipeangelimvieira`,
:user:`fkiraly`,
:user:`fnhirwa`,
:user:`gareth-brown-86`,
:user:`geetu040`,
:user:`iaryangoyal`,
:user:`julian-fong`,
:user:`ksharma6`,
:user:`mk406`,
:user:`shlok191`,
:user:`Spinachboul`,
:user:`TheoWeih`,
:user:`XinyuWuu`,
:user:`yarnabrina`,
:user:`Z-Fran`


Version 0.30.1 - 2024-06-04
---------------------------

Minimal maintenance update with actions consolidating onboard packages.

For last major feature update, see 0.29.1.

Contents
~~~~~~~~

* [MNT] reorganization of onboard libs - ``pykalman``, ``vmdpy`` (:pr:`6535`) :user:`fkiraly`
* [MNT] differential testing for ``split`` module (:pr:`6532`) :user:`fkiraly`


Version 0.30.0 - 2024-06-03
---------------------------

Major upgrade to the time series anomaly, changepoints, segmentation API (:user:`Alex-JG3`).
Users should review the section in the release notes.

Kindly also note the python 3.8 End-of-life warning below.

Also includes scheduled deprecations and change actions.

For last major feature update, see 0.29.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``joblib`` is now an explicit core dependency, with bounds ``<1.5,>=1.2.0``.
  Previously, ``joblib`` was an indirect core dependency, via ``scikit-learn``.
  Due to direct imports, this was changed to an explicit dependency.

* ``scikit-learn`` (core dependency) bounds have been updated to ``>=0.24,<1.6.0``

* ``scikit-base`` (core dependency) bounds have been updated to ``>=0.6.1,<0.9.0``

* ``skpro`` (soft dependency) bounds have been updated to ``>=2,<2.4.0``

* ``kotsu`` is not longer a soft dependency required by the forecasting benchmarking
  framework. The ``kotsu`` package is no longer maintained,
  and its necessary imports have beend moved
  to ``sktime`` as private utilities until refactor. See :pr:`6514`.

* ``pykalman`` (transformations soft dependency) has been forked into ``sktime``,
  as ``sktime.libs.pykalman``, as the original package is no longer maintained,
  see ``sktime`` issue 5414 or ``pykalman`` issue 109.

  * The package fork will be maintained in ``sktime``.
  * Direct users of ``pykalman`` can replace imports ``from pykalman import x``
    with equivalent imports ``from sktime.libs.pykalman import x``.
  * Indirect users via the transformer ``KalmanFilterTransformerPK`` will not be
    impacted as APIs do not change, except that they no longer require
    the original ``pykalman`` package in their python environment.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

The time series annotation, anomalies, changepoints, segmentation API has been
fully reworked to be in line with ``scikit-base`` patterns, ``sktime`` tags,
and to provide a more consistent and flexible interface.

* the API provides ``predict`` methods for annotation labels, e.g., segments,
  outlier points, and a ``transform`` method for indicator series, for instance
  1/0 indicator whether an anomaly is present at the time stamp.
* the ``fmt`` argument used in some estimators is now deprecated,
  in favour of using ``predict`` or ``transform``.
* The type of annotation, e.g., change points or segmentation, is
  encoded by the new tag ``task`` used in time series annotators,
  with values ``anomaly_detection``, ``segmentation``, ``changepoint_detection``.
* Low-level methods allow polymorphic use of annotators, e.g., a changepoint detector
  to be used for segmentation, via ``predict_points`` or ``predict_segments``.
  The ``predict`` method defaults to the type of annotation defined by ``task``.

A full tutorial with examples will be created over the next release cycles,
and further enhancements are planned.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Python 3.8 End-of-life
^^^^^^^^^^^^^^^^^^^^^^

``sktime`` now requires Python version ``>=3.9``.
No errors will be raised on Python 3.8, but test coverage and support for
Python 3.8 has been dropped.

Kindly note for context: python 3.8 will reach end of life
in October 2024, and multiple ``sktime`` core dependencies,
including ``scikit-learn``, have already dropped support for 3.8.

Forecasting
^^^^^^^^^^^

``cINNForecaster`` has been renamed to ``CINNForecaster``.
The estimator is no longer available under its old name,
after the deprecation period.
Users should replace any imports of ``cINNForecaster``
with imports of ``CINNForecaster``.

Enhancements
~~~~~~~~~~~~

* [ENH] Rework of base series annotator API (:pr:`6265`) :user:`Alex-JG3`
* [ENH] upgrade ``is_module_changed`` test utility for paths (:pr:`6518`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] updated ``all_estimators`` docstring for ``re.Pattern`` support (:pr:`6478`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update skpro requirement from ``<2.3.0,>=2`` to ``>=2,<2.4.0`` (:pr:`6443`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update scikit-learn requirement from ``<1.5.0,>=0.24`` to ``>=0.24,<1.6.0`` (:pr:`6462`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update scikit-base requirement from ``<0.8.0,>=0.6.1`` to ``>=0.6.1,<0.9.0`` (:pr:`6488`) :user:`dependabot[bot]`
* [MNT] drop test coverage on python 3.8 in CI (:pr:`6329`) :user:`yarnabrina`
* [MNT] final change cycle (0.30.0) for renaming ``cINNForecaster`` to ``CINNForecaster`` (:pr:`6367`) :user:`geetu040`
* [MNT] added ``joblib`` as core dependency (:pr:`6384`) :user:`yarnabrina`
* [MNT] 0.30.0 deprecations and change actions (:pr:`6468`) :user:`fkiraly`
* [MNT] modified CRLF line endings to LF line endings (:pr:`6512`) :user:`yarnabrina`
* [MNT] Move dependency checkers to separate module in ``utils`` (:pr:`6354`) :user:`fkiraly`
* [MNT] resolution to ``pykalman`` issue - ``sktime`` local pykalman fork (:pr:`6188`) :user:`fkiraly`
* [MNT] add systematic differential test switch to low-level tests (:pr:`6511`) :user:`fkiraly`
* [MNT] isolate ``utils`` module init and ``sktime`` init from external imports (:pr:`6516`) :user:`fkiraly`
* [MNT] preparing refactor of benchmark framework: folding minimal ``kotsu`` library into ``sktime`` (:pr:`6514`) :user:`fkiraly`
* [MNT] run tests in ``distances`` module only if it has changed (:pr:`6517`) :user:`fkiraly`
* [MNT] refactor ``pykalman`` tests to ``pytest`` and conditional execution (:pr:`6519`) :user:`fkiraly`
* [MNT] conditional execution of tests in ``datatypes`` module (:pr:`6520`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`Alex-JG3`,
:user:`dependabot[bot]`,
:user:`fkiraly`,
:user:`geetu040`,
:user:`yarnabrina`


Version 0.29.1 - 2024-05-30
---------------------------

Highlights
~~~~~~~~~~

* ``TransformSelectForecaster`` to apply different forecasters depending on series type (e.g., intermittent, lumpy) (:pr:`6453`) :user:`shlok191`
* Kolmogorov-Arnold Network (KAN) forecaster (:pr:`6386`) :user:`benHeid`
* New probabilistic forecast metrics: interval width (sharpness), area under the
  calibration curve (:pr:`6437`, :pr:`6460`) :user:`fkiraly`
* Data loader for fpp3 (Forecasting, Princniples and Practice) datasets via ``rdata`` package, in ``sktime`` data formats (:pr:`6477`) :user:`ericjb`
* Bollinger Bands transformation (:pr:`6473`) :user:`ishanpai`
* ADI/CV2 (Syntetos/Boylan) feature extractor (:pr:`6336`) :user:`shlok191`
* ``ExpandingCutoffSplitter`` - splitter by moving cutoff (:pr:`6360`) :user:`ninedigits`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.50``
* ``pycatch22`` (transformations soft dependency) bounds have been updated to ``<0.4.6``
* ``dtw-python`` (distances and alignment soft dependency) bounds have been updated to ``>=1.3,<1.6``
* ``dask`` (data container and parallelization back-end) bounds have been updated to ``<2024.5.2``
* ``transformers`` (forecasting soft dependency) bounds have been updated to ``<4.41.0``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* all metrics for point forecasts now support weighting, via the ``sample_weight`` parameter.
  If passed, the metric will be weighted by the sample weights.
  For hierarchical data, the weights are applied to the series level,
  in this case all series need to have same length.
  Probabilistic metrics do not support weighting yet, this will be added in a future release.

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* all time series aligners now possess the ``capability:unequal_length`` tag,
  which is ``True`` if the aligner can handle time series of unequal length,
  and ``False`` otherwise. An informative error message, based on the tag,
  is now raised if an aligner not supporting unequal length time series is used on such data.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* The ``convert_y_to_keras`` method in deep learning classifiers has been deprecated and
  will be removed in 0.31.0. Users who have been using this method should
  instead use ``OneHotEncoder`` from ``sklearn`` directly, as ``convert_y_to_keras``
  is a simple wrapper around ``OneHotEncoder`` with default settings.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``ExpandingCutoffSplitter`` - splitter by moving cutoff (:pr:`6360`) :user:`ninedigits`
* [ENH] Interval width (sharpness) metric (:pr:`6437`) :user:`fkiraly`
* [ENH] unsigned area under the calibration curve metric for distribution forecasts (:pr:`6460`) :user:`fkiraly`
* [ENH] forecasting metrics: ensure uniform support and testing for ``sample_weight`` parameter (:pr:`6495`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [ENH] data loader for fpp3 datasets from CRAN via ``rdata`` package, to ``sktime`` data formats (:pr:`6477`) :user:`ericjb`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Polars conversion utilities (:pr:`6455`) :user:`pranavvp16`

Forecasting
^^^^^^^^^^^

* [ENH] Kolmogorov-Arnold Network (KAN) forecaster (:pr:`6386`) :user:`benHeid`
* [ENH] Compositor to apply forecasters depending on series type (e.g., intermittent) (:pr:`6453`) :user:`shlok191`
* [ENH] compatibility of ``ForecastingHorizon`` with ``pandas`` ``freq`` ``2Y`` on ``pandas 2.2.0`` and above (:pr:`6500`) :user:`fkiraly`
* [ENH] add test case for ``ForecastingHorizon``  ``pandas 2.2.X`` compatibility, failure case #6499 (:pr:`6503`) :user:`fkiraly`
* [ENH] remove ``Prophet`` from ``test_differencer_cutoff`` (:pr:`6492`) :user:`fkiraly`
* [ENH] address deprecation and raise error in ``test_differencer_cutoff`` (:pr:`6493`) :user:`fkiraly`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [ENH] time series aligners capability check at input, tag for unequal length capability (:pr:`6486`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Make deep classifier's ``convert_y_to_keras`` private (:pr:`6373`) :user:`cedricdonie`
* [ENH] classification test scenario with three classes and ``pd-multiindex`` mtype (:pr:`6374`) :user:`fkiraly`
* [ENH] test classifiers on str dtype ``y``, ensure ``predict`` returns same type and labels (:pr:`6428`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Test Parameters for `FinancialHolidaysTransformer` (:pr:`6334`) :user:`sharma-kshitij-ks`
* [ENH] ADI/CV feature extractor (:pr:`6336`) :user:`shlok191`
* [ENH] Bollinger Bands (:pr:`6473`) :user:`ishanpai`

Test framework
^^^^^^^^^^^^^^

* [ENH] enable ``check_estimator`` and ``QuickTester.run_tests`` to work with skip marked ``pytest`` tests (:pr:`6233`) :user:`YelenaYY`
* [ENH] make ``get_packages_with_changed_specs`` safe to mutation of return (:pr:`6451`) :user:`fkiraly`

Visualization
^^^^^^^^^^^^^

* [ENH] ``plot_series`` improved to use ``matplotlib`` conventions;
  ``plot_interval`` can now plot multiple overlaid intervals (:pr:`6416`, :pr:`6501`) :user:`ericjb`


Documentation
~~~~~~~~~~~~~

* [DOC] remove redundant/duplicative classification tutorial notebooks (:pr:`6401`) :user:`fkiraly`
* [DOC] update meetup time to new 1pm slot (:pr:`6402`) :user:`fkiraly`
* [DOC] explanation of ``get_test_params`` in test framework example (:pr:`6434`) :user:`fkiraly`
* [DOC] fix download badges in README (:pr:`6479`) :user:`fkiraly`
* [DOC] improved formatting of transformation docstrings (:pr:`6489`) :user:`fkiraly`
* [DOC] document more tags: transformations (:pr:`6351`) :user:`fkiraly`
* [DOC] Improve docstrings for metrics (:pr:`6419`) :user:`fkiraly`
* [DOC] fixed wrong sentence in the documentation (:pr:`6375`) :user:`helloplayer1`
* [DOC] Correct docstring for conversion functions of ``dask_to_pd`` (:pr:`6439`) :user:`pranavvp16`
* [DOC] Fix hugging face transformers documentation (:pr:`6450``) :user:`benheid`
* [DOC] ``plot_calibration`` docstring - formal explanation of the plot (:pr:`6414`) :user:`fkiraly`
* [DOC] high-level explanation of deprecation policy principles (:pr:`6464`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update holidays requirement from ``<0.49,>=0.29`` to ``>=0.29,<0.50`` (:pr:`6456`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update pycatch22 requirement from ``<0.4.4`` to <0.4.6`` (:pr:`6442`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update sphinx-design requirement from ``<0.6.0`` to ``<0.7.0`` (:pr:`6471`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update dask requirement from ``<2024.5.1`` to ``<2024.5.2`` (:pr:`6444`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update dtw-python requirement from ``<1.5,>=1.3`` to ``>=1.3,<1.6`` (:pr:`6474`) :user:`dependabot[bot]`
* [MNT] include unit tests in ``sktime/tests`` in per module tests (:pr:`6353`) :user:`yarnabrina`
* [MNT] maintenance changes for ``AutoTBATS`` (:pr:`6400`) :user:`yarnabrina`
* [MNT] bound ``transformers<4.41.0`` (:pr:`6447`) :user:`fkiraly`
* [MNT] ``sklearn 1.5.0`` compatibility patch (:pr:`6464`) :user:`fkiraly`
* [MNT] skip doctest for ``all_estimators`` (:pr:`6476`) :user:`fkiraly`
* [MNT] address various deprecation and computation warnings (:pr:`6482`) :user:`fkiraly`
* [MNT] address further deprecation warnings from ``pandas`` (:pr:`6494`) :user:`fkiraly`
* [MNT] fix the docs local build failure due to corrupt notebook (:pr:`6426`) :user:`fnhirwa`

Fixes
~~~~~

Forecasting
^^^^^^^^^^^

* [BUG] fix ``ForecastX`` when ``forecaster_X_exogeneous="complement"`` (:pr:`6433`) :user:`fnhirwa`
* [BUG] Modified VAR code to allow ``predict_quantiles`` of 0.5 (fixes #4742) (:pr:`6441`) :user:`meraldoantonio`

Neural networks
^^^^^^^^^^^^^^^

* [BUG] Remove duplicated ``BaseDeepNetworkPyTorch`` in ``networks.base`` (:pr:`6398`) :user:`luca-miniati`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Resolve ``LSTMFCNClassifier`` changing ``callback`` parameter (:pr:`6239`) :user:`ArthrowAbstract`
* [BUG] fix ``_get_train_probs`` in some classifiers to accept any input data type (:pr:`6377`) :user:`fkiraly`
* [BUG] fix ``BaggingClassifier`` for column subsampling case (:pr:`6429`) :user:`fkiraly`
* [BUG] fix ``ProximityForest``, tree, stump, and ``IndividualBOSS`` returning ``y`` of different type in ``predict`` (:pr:`6432`) :user:`fkiraly`
* [BUG] fix classifier default ``_predict`` returning integer labels always, even if ``fit`` ``y`` was not integer (:pr:`6430`) :user:`fkiraly`
* [BUG] in ``CNNClassifier``, ensure ``filter_sizes`` and ``padding`` is passed on (:pr:`6452`) :user:`fkiraly`
* [BUG] fix ``BaseClassifier.fit_predict`` and ``fit_predict_proba`` for ``pd-multiindex`` mtype (:pr:`6491`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Resolve ``LSTMFCNRegressor`` changing ``callback`` parameter (:pr:`6239`) :user:`ArthrowAbstract`
* [BUG] in ``CNNRegressor``, ensure ``filter_sizes`` and ``padding`` is passed on (:pr:`6452`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix to make ``LabelEncoder`` compatible with ``sktime`` pipelines (:pr:`6458`) :user:`Abhay-Lejith`

Test framework
^^^^^^^^^^^^^^

* [BUG] allow metric classes to be called with ``multilevel`` arg if series is not hierarchical (:pr:`6418`) :user:`fkiraly`
* [BUG] fix ``test_run_test_for_class`` logic check if ``ONLY_CHANGED_MODULES`` flag is ``False`` and all estimator dependencies are present (:pr:`6383`) :user:`fkiraly`
* [BUG] fix ``test_run_test_for_class`` test logic (:pr:`6448`) :user:`fkiraly`

Visualization
^^^^^^^^^^^^^

* [BUG] fix ``xticks`` fore date-like data in ``plot_series`` (:pr:`6416`, :pr:`6501`) :user:`ericjb`

Contributors
~~~~~~~~~~~~

:user:`Abhay-Lejith`,
:user:`ArthrowAbstract`,
:user:`benHeid`,
:user:`cedricdonie`,
:user:`ericjb`,
:user:`fkiraly`,
:user:`fnhirwa`,
:user:`helloplayer1`,
:user:`ishanpai`,
:user:`luca-miniati`,
:user:`meraldoantonio`,
:user:`ninedigits`,
:user:`pranavvp16`,
:user:`sharma-kshitij-ks`,
:user:`shlok191`,
:user:`yarnabrina`,
:user:`YelenaYY`


Version 0.29.0 - 2024-04-28
---------------------------

Kindly note the python 3.8 End-of-life warning below.

Maintenance release:

* scheduled deprecations and change actions
* optimization of test collection speed

For last non-maintenance content updates, see 0.28.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sktime`` now requires ``scikit-base>=0.6.1`` (core dependency), this has changed
  from previously no lower bound.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Python 3.8 End-of-life
^^^^^^^^^^^^^^^^^^^^^^

From ``sktime`` 0.30.0, sktime will require Python version >=3.9.
No errors will be raised, but test coverage and support for
Python 3.8 will be dropped from 0.30.0 onwards.

Kindly note for context: python 3.8 will reach end of life
in October 2024, and multiple ``sktime`` core dependencies,
including ``scikit-learn``, have already dropped support for 3.8.

Forecasting
^^^^^^^^^^^

``cINNForecaster`` has been renamed to ``CINNForecaster``.
The estimator is available under its past name at its
current location until 0.30.0, when the old name will be removed.
To prepare for the name change,
replace any imports of ``cINNForecaster`` with imports of ``CINNForecaster``.

Transformations
^^^^^^^^^^^^^^^

* The ``n_jobs`` parameter in the ``Catch22`` transformer has been removed.
  Users should pass parallelization backend parameters via ``set_config`` instead.
  To specify ``n_jobs``, use any of the backends supporting it in the
  ``backend:parallel`` configuration, such as ``"loky"`` or ``"multithreading"``.
  The ``n_jobs`` parameter should be passed via the
  ``backend:parallel:params`` configuration.
  To retain previous behaviour, with a specific setting of ``n_jobs=x``,
  use ``set_config(**{"backend:parallel": "loky", "backend:parallel:params": {"n_jobs": x}})``.

Contents
~~~~~~~~

* [MNT] change cycle (0.29.0) for renaming ``cINNForecaster`` to ``CINNForecaster`` (:pr:`6238`) :user:`geetu040`
* [MNT] ``python 3.8`` End-of-life and ``sktime`` support drop warning (:pr:`6348`) :user:`fkiraly`
* [MNT] speed up test collection - cache differential testing switch utilities (:pr:`6357`) :user:`fkiraly`, :user:`yarnabrina`
* [MNT] temporary skip of estimators involved in timeouts #6344 (:pr:`6361`) :user:`fkiraly`
* [MNT] 0.29.0 deprecations and change actions (:pr:`6350`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`geetu040`,
:user:`yarnabrina`


Version 0.28.1 - 2024-04-25
---------------------------

Highlights
~~~~~~~~~~

* Experimental Hugging Face interface for pre-trained forecasters and foundation models (:pr:`5796`) :user:`benHeid`
* estimator tags are now `systematically documented in the API reference <https://www.sktime.net/en/latest/api_reference/tags.html>`_ (:pr:`6289`) :user:`fkiraly`
* new classifiers, transformers from ``pyts`` interfaced: BOSSVS, learning shapelets, shapelet transform (:pr:`6296`) :user:`johannfaouzi` (author), :user:`fkiraly` (interface)
* new classifiers from ``tslearn`` interfaced: time series SVC, SVR, learning shapelets (:pr:`6273`) :user:`rtavenar` (author), :user:`fkiraly` (interface)
* ``ForecastX`` can now use use future-unknown exogenous variables if passed in ``predict`` (:pr:`6199`) :user:`yarnabrina`
* bagging/bootstrap forecaster can now be applied to multivariate, exogeneous, hierarchical data and produces fully probabilistic forecasts (:pr:`6052`) :user:`fkiraly`
* ``neuralforecast`` models now have settings to auto-detect date-time ``freq``, and pass ``optimizer`` (:pr:`6235`, :pr:`6237`) :user:`pranavvp16`, :user:`geetu040`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``dask`` (data container and parallelization back-end) bounds have been updated to ``<2024.4.2``
* ``arch`` (transformation and parameter estimation soft dependency) bounds have been updated to ``>=5.6,<7.1.0``
* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.48``
* ``mne`` (transformations soft dependency) bounds have been updated to ``>=1.5,<1.8``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

All objects and estimators now can, in addition to the existing PEP 440 package dependency specifier tags,
specify PEP 508 compatible environment markers for their dependencies,
via the ``env_marker`` tag. Values should be PEP 508 compliant strings, e.g., ``platform_system!="Windows"``.

This allows for more fine-grained control over the dependencies of estimators, where needed,
e.g., for estimators that require specific operating systems.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] PEP 508 environment markers for estimators (:pr:`6144`) :user:`fkiraly`
* [ENH] enhancements to tag system, systematic API docs for tags (:pr:`6289`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] instance splitter to apply ``sklearn`` splitter to panel data (:pr:`6055`) :user:`fkiraly`
* [ENH] efficient ``_evaluate_by_index`` for MSE and RMSE (``MeanSquaredError``) (:pr:`6248`) :user:`fkiraly`
* [ENH] implement efficient ``_evaluate_by_index`` for ``MedianAbsoluteError`` class (:pr:`6251`) :user:`mobley-trent`

Forecasting
^^^^^^^^^^^

* [ENH] Hugging Face interface for pre-trained forecasters (:pr:`5796`) :user:`benHeid`
* [ENH] bagging/bootstrap forecaster extended to multivariate, exogeneous, hierarchical data (:pr:`6052`) :user:`fkiraly`
* [ENH] Minor ``neuralforecast`` related changes (:pr:`6312`) :user:`yarnabrina`
* [ENH] Option to use future-unknown exogenous variables in ``ForecastX`` if passed in ``predict`` (:pr:`6199`) :user:`yarnabrina`
* [ENH] Add ``optimizer`` param for ``neuralforecast`` models (:pr:`6235`) :user:`pranavvp16`
* [ENH] Update behavior of ``freq="auto"`` in ``neuralforecast`` facing estimators (:pr:`6237`) :user:`geetu040`
* [ENH] ``TBATS`` test parameters to cover doc example (:pr:`6292`) :user:`fkiraly`

Neural networks
^^^^^^^^^^^^^^^

* [ENH] added test parameters to ``CNNNetwork`` and ``ResnetNetwork`` (:pr:`6209`) :user:`julian-fong`
* [ENH] added test parameters for the LSTM FCNN network (:pr:`6281`) :user:`shlok191`

Probability distributions and simulators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] extend ``Empirical`` distribution to hierarchical data (:pr:`6066`) :user:`fkiraly`
* [ENH] mixture distribution, from ``skpro`` (:pr:`6179`) :user:`vandit98`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] added test parameters for ``MatrixProfileClassifier`` (:pr:`6193`) :user:`MMTrooper`
* [ENH] interfaces to further ``tslearn`` estimators (:pr:`6273`) :user:`fkiraly`
* [ENH] interfaces to further ``pyts`` classifiers (:pr:`6296`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] clusterer test scenario with unequal length time series; fix clusterer tags (:pr:`6277`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] k-nearest neighbors regressor: support for non-brute algorithms and non-precomputed mode to improve memory efficiency (:pr:`6217`) :user:`Z-Fran`

Transformations
^^^^^^^^^^^^^^^

* [ENH] make ``TabularToSeriesAdaptor`` compatible with ``sklearn`` transformers that accept only ``y``, e.g., ``LabelEncoder`` (:pr:`5982`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] make ``get_examples`` side effect safe via ``deepcopy`` (:pr:`6259`) :user:`fkiraly`
* [ENH] refactor test scenario creation to be lazy rather than on module load (:pr:`6278`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] update installation instructions on ``conda`` soft dependencies (:pr:`6229`) :user:`fkiraly`
* [DOC] add missing import statements to the ``InvertAugmenter`` docstring example (:pr:`6236`) :user:`Anteemony`
* [DOC] Adding Usage Example in docstring (:pr:`6264`) :user:`MihirsinhChauhan`
* [DOC] improve docstring formatting in probabilistic metrics (:pr:`6256`) :user:`fkiraly`
* [DOC] ``authors`` tag - extension template instructions to credit 3rd party interfaced authors (:pr:`5953`) :user:`fkiraly`
* [DOC] Refactor examples directory and link to docs/source/examples (:pr:`6210`) :user:`duydl`
* [DOC] author credits to ``tslearn`` authors (:pr:`6269`) :user:`fkiraly`
* [DOC] author credits to ``pyts`` authors (:pr:`6270`) :user:`fkiraly`
* [DOC] Update README.md - time of Friday meetups (:pr:`6293`) :user:`fkiraly`
* [DOC] systematic API docs for tags (:pr:`6289`) :user:`fkiraly`
* [DOC] in extension templates, clarify handling of soft dependencies (:pr:`6325`) :user:`fkiraly`
* [DOC] author credits to ``pycatch22`` authors, fix missing documentation page (:pr:`6300`) :user:`fkiraly`
* [DOC] added usage examples to multiple estimator docstrings (:pr:`6187`) :user:`MihirsinhChauhan`
* [DOC] Miscellaneous aesthetic improvements to docs UI (:pr:`6211`) :user:`duydl`
* [DOC] Remove redundant code in tutorial section 2.2.4 (:pr:`6267`) :user:`iamSathishR`
* [DOC] Added an example to ``WhiteNoiseAugmenter``  (:pr:`6200`) :user:`SamruddhiNavale`

Maintenance
~~~~~~~~~~~

* [MNT] Basic fix and enhancement of doc local build process (:pr:`6128`) :user:`duydl`
* [MNT] temporary skip for failure #6260 (:pr:`6262`) :user:`fkiraly`
* [MNT] Update dask requirement from ``<2024.2.2`` to ``<2024.4.2``, add new required ``dataframe`` extra to ``pyproject.toml``. (:pr:`6282`) :user:`yarnabrina`
* [MNT] fix isolation of ``mlflow`` soft dependencies (:pr:`6285`) :user:`fkiraly`
* [MNT] add :user:`slavik57` as a maintenance contributor for fixing ``conda-forge`` ``sktime-all-extras 0.28.0`` release (:pr:`6308`) :user:`tm-slavik57`
* [MNT] set GHA macos runner consistently to ``macos-13`` (:pr:`6328`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update ``holidays`` requirement from ``<0.46,>=0.29`` to ``>=0.29,<0.47`` (:pr:`6250`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``holidays`` requirement from ``<0.47,>=0.29`` to ``>=0.29,<0.48`` (:pr:`6302`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``arch`` requirement from ``<6.4.0,>=5.6`` to ``>=5.6,<7.1.0`` (:pr:`6307`, :pr:`6309`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``pytest-xdist`` requirement from ``<3.6,>=3.3`` to ``>=3.3,<3.7`` (:pr:`6316`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``mne`` requirement from ``<1.7,>=1.5`` to ``>=1.5,<1.8`` (:pr:`6317`) :user:`dependabot[bot]`
* [MNT] Update ``dask`` requirement from ``<2024.2.2`` to ``<2024.4.2``, add new required ``dataframe`` extra to ``pyproject.toml``. (:pr:`6282`) :user:`yarnabrina`

Fixes
~~~~~

Data loaders
^^^^^^^^^^^^

* [BUG] Fix ``tsf`` data error log and make it more precise (:pr:`6258`) :user:`pranavvp16`

Forecasting
^^^^^^^^^^^

* [BUG] Fix ``NaiveForecaster`` with ``sp>1`` (:pr:`5923`) :user:`benHeid`
* [BUG] fix ``FallbackForecaster`` failing with ``ForecastByLevel`` when ``nan_predict_policy='raise'`` (:pr:`6231`) :user:`ninedigits`
* [BUG] Add regression test for bug 3177 (:pr:`6246`) :user:`benHeid`
* [BUG] fix failing test in ``neuralforecast`` auto freq, amid ``pandas`` ``freq`` deprecations (:pr:`6321`) :user:`geetu040`

Probability distributions and simulators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``var`` of ``Laplace`` distribution (:pr:`6324`) :user:`fkiraly`
* [BUG] fix ``Empirical`` index to be ``pd.MultiIndex`` for hierarchical data index (:pr:`6341`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix dependent tags of ``TimeSeriesDBSCAN`` (:pr:`6322`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] in ``CNNRegressor``, fix ``self.model not found`` error when ``verbose=True`` (:pr:`6232`) :user:`morestart`

Transformations
^^^^^^^^^^^^^^^

* [BUG] ``Imputer`` bugfix #6224 (:pr:`6253`) :user:`Ram0nB`
* [BUG] Fix backfill of custom function in ``window_feature`` (:pr:`6294`) :user:`toandaominh1997`
* [BUG] fixed indexing of return in ``TSBootstrapAdapter`` (:pr:`6326`) :user:`astrogilda`
* [BUG] Fix ``STLTransformer.inverse_transform`` for univariate case (:pr:`6338`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`Anteemony`,
:user:`astrogilda`,
:user:`benHeid`,
:user:`duydl`,
:user:`fkiraly`,
:user:`geetu040`,
:user:`iamSathishR`,
:user:`julian-fong`,
:user:`MihirsinhChauhan`,
:user:`MMTrooper`,
:user:`mobley-trent`,
:user:`morestart`,
:user:`ninedigits`,
:user:`pranavvp16`,
:user:`Ram0nB`,
:user:`SamruddhiNavale`,
:user:`shlok191`,
:user:`slavik57`,
:user:`tm-slavik57`,
:user:`toandaominh1997`,
:user:`vandit98`,
:user:`yarnabrina`,
:user:`Z-Fran`


Version 0.28.0 - 2024-03-27
---------------------------

Maintenance release:

* scheduled deprecations and change actions
* support for ``pandas 2.2.X``

For last non-maintenance content updates, see 0.27.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sktime`` now supports ``pandas`` ``2.2.X``, bounds have been updated to ``<2.3.0,>=1.1``.
* ``temporian`` (transformations soft dependency) bounds have been updated to ``>=0.7.0,<0.9.0``.
* ``pykalman-bardo`` dependencies have been replaced by the original fork ``pykalman``.
  ``pykalman-bardo`` has been merged back into ``pykalman``,
  which is no longer abandoned.
  This is a soft dependency, and the switch does not affect users installing
  ``sktime`` using one of its dependency sets.


Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* in ``ProphetPiecewiseLinearTrendForecaster``, the seasonality parameters
  ``yearly_seasonality``, ``weekly_seasonality`` and ``daily_seasonality``
  now have default values of ``False``.
  To retain previous behaviour, set these parameters explicitly to ``"auto"``.

Transformations
^^^^^^^^^^^^^^^

* The ``n_jobs`` parameter in the ``Catch22`` transformer is deprecated
  and will be removed in 0.29.0.
  Users should pass parallelization backend parameters via ``set_config`` instead.
  To specify ``n_jobs``, use any of the backends supporting it in the
  ``backend:parallel`` configuration, such as ``"loky"`` or ``"multithreading"``.
  The ``n_jobs`` parameter should be passed via the
  ``backend:parallel:params`` configuration.
  To retain previous behaviour, with a specific setting of ``n_jobs=x``,
  use ``set_config(**{"backend:parallel": "loky", "backend:parallel:params": {"n_jobs": x}})``.
* The ``n_jobs`` parameter in the ``Catch22Wrapper`` transformer has been removed.
  Users should pass parallelization backend parameters via ``set_config`` instead.
  To specify ``n_jobs``, use any of the backends supporting it in the
  ``backend:parallel`` configuration, such as ``"loky"`` or ``"multithreading"``.
  The ``n_jobs`` parameter should be passed via the
  ``backend:parallel:params`` configuration.
  To retain previous behaviour, with a specific setting of ``n_jobs=x``,
  use ``set_config(**{"backend:parallel": "loky", "backend:parallel:params": {"n_jobs": x}})``.
* ``panel.dictionary_based.PAA`` has been renamed to ``PAAlegacy`` in 0.27.0,
  and ``sktime.transformations.series.PAA2`` has been renamed to ``PAA``.
  ``PAA`` is now the primary PAA implementation in ``sktime``.
  After completion of the deprecation cycle, the estimators are no longer available
  under their previous names.
  To migrate dependent code to use the new names, do one of the following:
  1. replace use of ``PAA`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``PAA2`` from ``sktime.transformations.series.paa``, switching
  parameter names appropriately, or
  2. replace use of ``PAA`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``PAAlegacy`` from ``sktime.transformations.panel.dictionary_based``,
  without change of parameter values.
* ``panel.dictionary_based.SAX`` has been renamed to ``SAXlegacy`` in 0.27.0,
  while ``sktime.transformations.series.SAX2`` has been renamed to ``SAX``.
  ``SAX`` is now the primary SAX implementation in ``sktime``,
  while the former ``SAX`` will continue to be available as ``SAXlegacy``.
  After completion of the deprecation cycle, the estimators are no longer available
  under their previous names.
  To migrate dependent code to use the new names, do one of the following:
  1. replace use of ``SAX`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``SAX2`` from ``sktime.transformations.series.paa``, switching
  parameter names appropriately, or
  2. replace use of ``SAX`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``SAXlegacy`` from ``sktime.transformations.panel.dictionary_based``,
  without change of parameter values.

Contents
~~~~~~~~

* [MNT] 0.28.0 deprecations and change actions (:pr:`6198`) :user:`fkiraly`
* [MNT] raise ``pandas`` bound to ``pandas<2.3.0`` (:pr:`5841`) :user:`fkiraly`
* [MNT] update ``temporian`` bound to ``<0.9.0,!=0.8.0`` (:pr:`6222`) :user:`fkiraly`
* [MNT] revert switch from ``pykalman`` to ``pykalman-bardo`` (:pr:`6114`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update ``pytest-cov`` requirement from ``<4.2,>=4.1`` to ``>=4.1,<5.1`` (:pr:`6215`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump ``tj-actions/changed-files`` from 43 to 44 (:pr:`6226`) :user:`dependabot[bot]`
* [ENH] stricter condition for ``get_test_params`` not failing in repo soft dependency isolation tests (:pr:`6223`) :user:`fkiraly`


Version 0.27.1 - 2024-03-25
---------------------------

Highlights
~~~~~~~~~~

* Phase 1 integration with ``temporian`` - ``TemporianTransformer`` transformer (:pr:`5980`) :user:`ianspektor`, :user:`achoum`, :user:`javiber`
* Phase 1 integration with ``tsbootstrap`` - ``TSBootstrapAdapter`` transformer (:pr:`5887`) :user:`benHeid`, :user:`astrogilda`, :user:`fkiraly`
* Shapelet transform from ``pyts`` available as ``sktime`` transformer (:pr:`6082`) :user:`Abhay-Lejith`
* ``Catch22`` transformer now supports short aliases and parallelization backend selection (:pr:`6002`) :user:`julnow`
* forecasting tuners can now return performances of all parameters, via ``return_n_best_forecasters=-1`` (:pr:`6031`) :user:`HassnHamada`
* ``NeuralForecastRNN`` can now auto-detect ``freq`` (:pr:`6039`) :user:`geetu040`
* time series splitters are now first-class objects, with suite tests and ``check_estimator`` support (:pr:`6051`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``temporian`` is now a soft dependency for ``sktime`` (transformations)
* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.46``
* ``dtw-python`` bounds have been updated to ``>=1.3,<1.5`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

* time series splitters are now full first-class citizens. Interface conformance
  can now be checked with ``check_estimator``.


Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

``cINNForecaster`` will be renamed to CINNForecaster in sktime 0.29.0.
The estimator is available under the future name at its
current location, and will be available under its deprecated name
until 0.30.0. To prepare for the name change,
replace any imports of ``cINNForecaster`` with imports of ``CINNForecaster``.


Enhancements
~~~~~~~~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``check_estimator`` integration for splitters (:pr:`6051`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [ENH] automatic inference of file ending in data loaders for single file types (:pr:`6045`) :user:`SaiRevanth25`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] use ``Index.unique`` instead of ``set`` in conversion from ``pd-multiindex`` to ``df-list`` mtype by :user:`fkiraly` (:pr:`6007`)

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [ENH] Second test parameter set for shapeDTW (:pr:`6093`) :user:`XinyuWuu`
* [ENH] add ``colalign`` functionality to ``ScipyDist`` class as specified in the docstrings (:pr:`6110`) :user:`fnhirwa`

Forecasting
^^^^^^^^^^^

* [ENH] forecasting tuners, ``return_n_best_forecasters=-1`` to return performances of all forecasters (:pr:`6031`) :user:`HassnHamada`
* [ENH] ``NeuralForecastRNN`` ``freq`` auto-detect feature (:pr:`6039`) :user:`geetu040`
* [ENH] ``neuralforecast`` based LSTM model by :user:`pranavvp16` (:pr:`6047`)
* [ENH] fix ``ForecastingHorizon.freq`` handling for ``pandas 2.2.X`` by :user:`fkiraly` (:pr:`6057`)

Neural network templates
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] added test params to ``RNNNetwork`` (:pr:`6155`) :user:`julian-fong`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] remove private methods from parameters of ``ProximityForest``, ``ProximityTree``, and ``ProximityStump`` by :user:`fnhirwa` (:pr:`6046`)

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] add new test parameter sets for ``TimeSeriesKMeansTslearn`` (:pr:`6195`) :user:`shankariraja`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Migrate DL regressors from ``sktime-dl``: CNTC, InceptionTime, MACNN (:pr:`6038`) :user:`nilesh05apr`
* [ENH] ``MultiplexRegressor`` - autoML multiplexer for time series regressors (:pr:`6075`) :user:`ksharma6`

Transformations
^^^^^^^^^^^^^^^

* [ENH] ``tsbootstrap`` transformer adapter (:pr:`5887`) :user:`benHeid`
* [ENH] ``TemporianTransformer`` - interface to ``temporian`` (:pr:`5980`) :user:`ianspektor`, :user:`achoum`
* [ENH] Refactored and improved ``Catch22`` transformer - support for column names, short aliases, refactor to ``pd.Series``, ``sktime`` native parallelization (:pr:`6002`) :user:`julnow`
* [ENH] Examples for ``YtoX`` transformer (:pr:`6028`, :pr:`6059`) :user:`fkiraly`, :user:`geetu040`
* [ENH] Shapelet transform interfacing ``pyts`` (:pr:`6082`) :user:`Abhay-Lejith`
* [ENH] Add a ``test_mstl`` module checking if ``transform`` returns desired components by :user:`kcentric` (:pr:`6084`)
* [ENH] add test cases for ``HampelFilter`` by :user:`fkiraly` (:pr:`6087`)
* [ENH] Second test parameter set for Kalman Filter (:pr:`6095`) :user:`XinyuWuu`
* [ENH] Add ``MSTL`` import statement in ``detrend`` by :user:`geetu040` (:pr:`6116`)

Test framework
^^^^^^^^^^^^^^

* [ENH] test suite for splitters (:pr:`6051`) :user:`fkiraly`


Documentation
~~~~~~~~~~~~~

* [DOC] Fix invalid use of single-grave in docstrings (:pr:`6023`) :user:`geetu040`
* [DOC] Fix typos in changelog by :user:`yarnabrina` (:pr:`6034`)
* [DOC] corrected Discord channel mention in developer guide (:pr:`6163`) :user:`shankariraja`
* [DOC] add credit to :user:`rikstarmans in ``FallbackForecaster`` (:pr:`6069`) :user:`fkiraly`
* [DOC] Added an example to MLPRegressor #4264  (:pr:`6135`) :user:`vandit98`
* [DOC] in ``BaseSeriesAnnotator``, document the ``int_label`` option (:pr:`6143`) :user:`Alex-JG3`
* [DOC] fix typo in ``_registry.py`` (:pr:`6160`) :user:`pranavvp16`
* [DOC] minor clarifications in mtype descriptions (:pr:`6078`) :user:`fkiraly`
* [DOC] ExponentialSmoothing default method change from L-BFGS-B to SLSQP (:pr:`6186`) :user:`manuel-munoz-aguirre`
* [DOC] fix missing exports in time series regression API ref (:pr:`6191`) :user:`fkiraly`
* [DOC] add more examples to CoC from python software foundation CoC (:pr:`6185`) :user:`fkiraly`
* [DOC] correct deprecation versions in ``BaseDeepClassifier`` docstring (:pr:`6197`) :user:`fkiraly`
* [DOC] update maintainer tag information in docs and PR template (:pr:`6072`) :user:`fkiraly`
* [DOC] Add hall-of-fame widget to README (Added the Hall-of-fame section) #3716  (:pr:`6203`) :user:`KaustubhUp025`
* [DOC] Added docstring example to ``DummyClassifier`` (:pr:`6146`) :user:`YashKhare20`
* [DOC] Added docstring for lstmfcn and MLP classifiers (:pr:`6136`) :user:`vandit98`
* [DOC] Fix syntax error in "getting started" example code block for Time Series Regression (:pr:`6022`) :user:`sahusiddharth`
* [DOC] Added blank lines to properly render ``FourierFeatures`` docstring, ``sp_list`` (:pr:`5984`) :user:`tiloye`
* [DOC] add missing author credits of :user:`ivarzap` (:pr:`6050`) :user:`fkiraly`
* [DOC] fix various typos (:pr:`6043`) :user:`fkiraly`
* [DOC] clarification regarding immutability of ``self``-params in extension templates (:pr:`6053`) :user:`fkiraly`
* [DOC] Fix invalid use of single-grave in docstrings (:pr:`6023`) :user:`geetu040`
* [DOC] Added docstring example to ``CNNRegressor`` (:pr:`6102`) :user:`meraldoantonio`
* [DOC] corrected Discord channel mention in developer guide (:pr:`6163`) :user:`shankariraja`
* [DOC] add credit to :user:`rikstarmans` in ``FallbackForecaster`` (:pr:`6069`) :user:`fkiraly`
* [DOC] Added an example to ``MLPRegressor`` (:pr:`6135`) :user:`vandit98`
* [DOC] fix typo in ``_registry.py`` (:pr:`6160`) :user:`pranavvp16`
* [DOC] minor clarifications in mtype descriptions by :user:`fkiraly` (:pr:`6078`)
* [DOC] ``ExponentialSmoothing`` - fix docstring after default method change from ``L-BFGS-B`` to SLSQP`` (:pr:`6186`) :user:`manuel-munoz-aguirre`
* [DOC] fix missing imports in time series regression API ref (:pr:`6191`) :user:`fkiraly`
* [DOC] add more examples to CoC from python software foundation CoC (:pr:`6185`) :user:`fkiraly`
* [DOC] correct deprecation versions in ``BaseDeepClassifier`` docstring (:pr:`6197`) :user:`fkiraly`
* [DOC] update maintainer tag information in docs and PR template (:pr:`6072`) :user:`fkiraly`
* [DOC] Add hall-of-fame widget and section to README (:pr:`6203`) :user:`KaustubhUp025`


Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps-dev): Update ``holidays`` requirement from ``<0.45,>=0.29`` to ``>=0.29,<0.46`` (:pr:`6164`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``dtw-python`` requirement from ``<1.4,>=1.3`` to ``>=1.3,<1.5`` (:pr:`6165`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump ``tj-actions/changed-files`` from 42 to 43 (:pr:`6125`) :user:`dependabot[bot]`
* [MNT] temporary skip sporadically failing tests for ``ShapeletTransformPyts`` (:pr:`6172`) :user:`fkiraly`
* [MNT] create build tool to check invalid backticks (:pr:`6088`) :user:`geetu040`
* [MNT] decouple ``catch22`` module from ``numba`` utilities (:pr:`6101`) :user:`fkiraly`
* [MNT] bound ``temporian<0.8.0`` (:pr:`6184`) :user:`fkiraly`
* [MNT] Ensure Update Contributors does not run on main (:pr:`6189`) :user:`Greyisheep`, :user:`duydl`
* [MNT] initialize change cycle (0.28.0) for renaming ``cINNForecaster`` to ``CINNForecaster`` (:pr:`6121`) :user:`geetu040`
* [MNT] Fix failing tests due to ``tensorflow`` update (:pr:`6098`) :user:`benHeid`
* [MNT] silence sporadic failure in ``test_evaluate_error_score`` (:pr:`6058`) :user:`fkiraly`
* [MNT] update ``statsforecast`` version in ``forecasting`` extra  (:pr:`6064`) :user:`yarnabrina`
* [MNT] Docker files updated by (:pr:`6076`) :user:`deysanjeeb`
* [MNT] deprecation action timing for ``Catch22`` changes  (:pr:`6123`) :user:`fkiraly`
* [MNT] run ``update-contributors`` workflow only on PR by (:pr:`6133`) :user:`fkiraly`
* [MNT] temporary skip sporadically failing tests for ``ShapeletTransformPyts`` (:pr:`6172`) :user:`fkiraly`
* [MNT] enable concurrency settings in 'Install and Test' GHA workflow (:pr:`6074`) :user:`MEMEO-PRO`
* [MNT] temporary skip for some sporadic failures on ``main`` (:pr:`6208`) :user:`fkiraly`


Fixes
~~~~~

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [BUG] Fix various issues in shapeDTW (:pr:`6093`) :user:`XinyuWuu`
* [BUG] resolve redundant or problematic statements in ``numba`` bounding matrix routines (:pr:`6183`) :user:`albertoazzari`

Estimator registry
^^^^^^^^^^^^^^^^^^

* [BUG] remove unnecessary line in ``all_estimators`` (:pr:`6103`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Fixed ``SARIMAX`` failure when ``X`` is passed to predict but not ``fit``  (:pr:`6005`) :user:`Abhay-Lejith`
* [BUG] fix ``BaseForecaster.predict_var`` default if ``predict_proba`` is implemented (:pr:`6067`) :user:`fkiraly`
* [BUG] In ``ForecastingHorizon``, ignore ``ValueError`` on ``pd.infer_freq`` when index has fewer than 3 values (:pr:`6097`) :user:`tpvasconcelos`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``super`` calls in deep learning classifiers and regressors (:pr:`6139`) :user:`fkiraly`
* [BUG] Resolved wrong arg name ``lr`` in ``SimpleRNNClassifier`` and regressor, fix minor ``batch_size`` param issue in ``ResNetClassifier`` (:pr:`6154`) :user:`vandit98`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``BaseRegressor.score`` method failing with ``sklearn.metrics r2_score got an unexpected keyword argument 'normalize`` (:pr:`6019`) :user:`Cyril-Meyer`
* [BUG] fix ``super`` calls in deep learning classifiers and regressors (:pr:`6139`) :user:`fkiraly`
* [BUG] fix network construction in ``InceptionTimeRegressor`` (:pr:`6140`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``FeatureUnion`` for primitive outputs (:pr:`6079`) :user:`fkiraly`, :user:`fspinna`
* [BUG] Fix unexpected NaN values in ``Summarizer`` (:pr:`6081`) :user:`ShreeshaM07`
* [BUG] Update ``_shapelet_transform_numba.py`` to improve numerical stability (:pr:`6141`) :user:`stevcabello`

Test framework
^^^^^^^^^^^^^^

* [BUG] fix ``deep_equals`` when comparing ``ForecastingHorizon`` of different lengths by :user:`MBristle` (:pr:`5954`)

Webpage
^^^^^^^

* [BUG] fix search function for estimator overview not working (:pr:`6105`) :user:`duydl`

Contributors
~~~~~~~~~~~~

:user:`Abhay-Lejith`,
:user:`achoum`,
:user:`albertoazzari`,
:user:`Alex-JG3`,
:user:`astrogilda`,
:user:`benHeid`,
:user:`Cyril-Meyer`,
:user:`deysanjeeb`,
:user:`duydl`,
:user:`fkiraly`,
:user:`fnhirwa`,
:user:`fspinna`,
:user:`geetu040`,
:user:`Greyisheep`,
:user:`HassnHamada`,
:user:`ianspektor`,
:user:`javiber`,
:user:`julian-fong`,
:user:`julnow`,
:user:`KaustubhUp025`,
:user:`kcentric`,
:user:`ksharma6`,
:user:`manuel-munoz-aguirre`,
:user:`MBristle`,
:user:`MEMEO-PRO`,
:user:`meraldoantonio`,
:user:`nilesh05apr`,
:user:`pranavvp16`,
:user:`SaiRevanth25`,
:user:`sahusiddharth`,
:user:`shankariraja`,
:user:`stevcabello`,
:user:`tiloye`,
:user:`tpvasconcelos`,
:user:`vandit98`,
:user:`XinyuWuu`,
:user:`YashKhare20`


Version 0.27.0 - 2024-02-28
---------------------------

Maintenance release:

* scheduled deprecations and change actions
* support for soft dependency ``numba 0.59`` and ``numba`` under ``python 3.12``
* minor documentation updates, website updates for GSoC 2024

For last non-maintenance content updates, see 0.26.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numba`` bounds have been updated to ``<0.60``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting tuners
^^^^^^^^^^^^^^^^^^

* in forecasting tuners ``ForecastingGridSearchCV``, ``ForecastingRandomizedSearchCV``,
  ``ForecastingSkoptSearchCV``, the ``joblib`` backend specific parameters ``n_jobs``,
  ``pre_dispatch`` have been removed.
  Users should pass backend parameters via the ``backend_params`` parameter instead.
  Direct replacements are ``backend='joblib'``,
  and ``n_jobs`` and ``pre_dispatch`` passed via ``backend_params``.

Transformations
^^^^^^^^^^^^^^^

* in ``SplitterSummarizer``, the ``remember_data`` argument has been removed.
  Users should use the ``fit_on`` and ``transform_on`` arguments instead.
  Logic identical argument replacements are:
  ``remember_data=True`` with ``fit_on='all_train'`` and
  ``transform_on='all_train'``; and ``remember_data=False`` with
  ``"fit_on='transform_train'`` and ``transform_on='transform_train'``.
* ``panel.dictionary_based.PAA`` has been renamed to ``PAAlegacy`` in 0.27.0,
  and ``sktime.transformations.series.PAA2`` has been renamed to ``PAA``.
  ``PAA`` is now the primary PAA implementation in ``sktime``,
  while the former ``PAA`` will continue to be available as ``PAAlegacy``.
  Both estimators are also available under their former name
  until 0.28.0.
  To prepare for the name change, do one of the following:
  1. replace use of ``PAA`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``PAA2`` from ``sktime.transformations.series.paa``, switching
  parameter names appropriately, or
  2. replace use of ``PAA`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``PAAlegacy`` from ``sktime.transformations.panel.dictionary_based``,
  without change of parameter values.
* ``panel.dictionary_based.SAX`` has been renamed to ``SAXlegacy`` in 0.27.0,
  while ``sktime.transformations.series.SAX2`` has been renamed to ``SAX``.
  ``SAX`` is now the primary SAX implementation in ``sktime``,
  while the former ``SAX`` will continue to be available as ``SAXlegacy``.
  Both estimators are also available under their former name
  until 0.28.0.
  To prepare for the name change, do one of the following:
  1. replace use of ``SAX`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``SAX2`` from ``sktime.transformations.series.paa``, switching
  parameter names appropriately, or
  2. replace use of ``SAX`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``SAXlegacy`` from ``sktime.transformations.panel.dictionary_based``,
  without change of parameter values.


Contents
~~~~~~~~

Documentation
~~~~~~~~~~~~~

* [DOC] improved formatting of ``HierarchyEnsembleForecaster`` docstring (:pr:`6008`) :user:`fkiraly`
* [DOC] add missing ``PluginParamsTransformer`` to API reference (:pr:`6010`) :user:`fkiraly`
* [DOC] update contact links in code of conduct (:pr:`6011`) :user:`fkiraly`
* [DOC] 2024 summer programme links on ``sktime.net`` landing page (:pr:`6013`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] 0.27.0 deprecations and change actions (:pr:`5974`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update ``numba`` requirement from ``<0.59`` to ``<0.60`` (:pr:`5877`) :user:`dependabot[bot]`


Version 0.26.1 - 2024-02-26
---------------------------

Highlights
~~~~~~~~~~

* Conditional Invertible Neural Network forecaster - from 2022 BigDEAL challenge (:pr:`5339`) :user:`benHeid`
* ``neuralforecast`` adapter and rnn forecaster (:pr:`5962`) :user:`yarnabrina`
* ``FallbackForecaster`` now supports probabilistic forecasters and setting of nan handling policy (:pr:`5847`, :pr:`5924`) :user:`ninedigits`
* ``statsforecast`` ``AutoTBATS`` interface (:pr:`5908`) :user:`yarnabrina`
* k-nearest neighbor classifiers from ``pyts`` and ``tslearn`` (:pr:`5939`, :pr:`5952`) :user:`fkiraly`
* ``pyts`` ``ROCKET`` transformation (:pr:`5851`) :user:`fkiraly`
* deep learning regressors from ``sktime-dl`` migrated: FCN, LSTMFCN, MLP (:pr:`6001`) :user:`nilesh05apr`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``dask`` (data container and parallelization back-end) bounds have been updated to ``<2024.2.2``
* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.44``
* ``pyts`` is now a soft dependency for classification and transformations

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Transformations
^^^^^^^^^^^^^^^

All transformation dunders now automatically coerce ``sklearn`` transformers to
``sktime`` transformers, wrapping in ``TabularToSeriesAdaptor`` is no longer necessary
when using ``sklearn`` transformers in ``sktime`` pipelines specified by dunders.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Transformations
^^^^^^^^^^^^^^^

The ``n_jobs`` parameter of ``Catch22Wrapper`` has been deprecated
and will be removed in ``sktime`` 0.28.0.
Users should pass parallelization backend parameters via ``set_config`` instead.

Enhancements
~~~~~~~~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] efficient ``_evaluate_by_index`` for ``MeanAbsolutePercentageError`` (:pr:`5842`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [ENH] add encoding parameter in data loaders (:pr:`6000`) :user:`Cyril-Meyer`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``polars`` based ``Table`` mtype, feature name metadata (:pr:`5757`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] Conditional Invertible Neural Network forecaster (:pr:`5339`) :user:`benHeid`
* [ENH] Expose seasonality parameters of ``ProphetPiecewiseLinearTrendForecaster`` (:pr:`5834`) :user:`sbuse`
* [ENH] centralize logic for safe clone of delegator tags - forecasting (:pr:`5845`) :user:`fkiraly`
* [ENH] ``FallbackForecaster`` - support for probabilistic forecasters (:pr:`5847`) :user:`ninedigits`
* [ENH] interface to ``ARIMA`` from ``statsmodels`` library (:pr:`5857`) :user:`arnaujc91`
* [ENH] Improved specificity of some error messages in forecasters and transformations (:pr:`5882`) :user:`fkiraly`
* [ENH] ``statsforecast`` ``AutoTBATS`` direct interface estimator (:pr:`5908`) :user:`yarnabrina`
* [ENH] Several updates in direct ``statsforecast`` interface estimators (:pr:`5920`) :user:`yarnabrina`
* [ENH] Add nan policy handler for ``FallbackForecaster`` (:pr:`5924`) :user:`ninedigits`
* [ENH] ``ForecastX`` option to use future-known variables as exogenous variables in forecasting future-unknown exogenous variables (:pr:`5926`) :user:`fkiraly`
* [ENH] ``neuralforecast`` adapter and rnn forecaster (:pr:`5962`) :user:`yarnabrina`
* [ENH] rearchitect ``ForecastingSkoptSearchCV`` on abstract parallelization backend (:pr:`5973`) :user:`fkiraly`
* [ENH] in ``ForecastingPipeline``, allow ``None`` ``X`` to be passed to transformers (:pr:`5977`) :user:`albahhar`, :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] second set of test parameters for ``GMMHMM`` (:pr:`5931`) :user:`sanjayk0508`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] k-nearest neighbors classifier: support for non-brute algorithms and non-precomputed mode to improve memory efficiency (:pr:`5937`) :user:`fkiraly`
* [ENH] adapter to ``pyts`` ``KNeighborsClassifier`` (:pr:`5939`) :user:`fkiraly`
* [ENH] adapter to ``tslearn`` ``KNeighborsTimeSeriesClassifier`` (:pr:`5952`) :user:`fkiraly`
* [ENH] Feature importance capability tag for classifiers (:pr:`5969`) :user:`sanjayk0508`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Migrate DL regressors from ``sktime-dl``: FCN, LSTMFCN, MLP (:pr:`6001`) :user:`nilesh05apr`

Transformations
^^^^^^^^^^^^^^^

* [ENH] ``pyts`` adapter and interface to ``pyts`` ``ROCKET`` (:pr:`5851`) :user:`fkiraly`
* [ENH] in transformer dunders, uniformize coercion of ``sklearn`` transformers (:pr:`5869`) :user:`fkiraly`
* [ENH] Improved specificity of some error messages in forecasters and transformations (:pr:`5882`) :user:`fkiraly`
* [ENH] second set of test parameters for ``TSInterpolator`` (:pr:`5910`) :user:`sanjayk0508`
* [ENH] improved output type checking error messages in ``BaseTransformer.transform`` (:pr:`5921`) :user:`fkiraly`
* [ENH] refactor ``Catch22Wrapper`` transformer to use ``pd.Series`` type internally (:pr:`5983`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] testing estimators whose package dependencies are changed in ``pyproject.toml`` (:pr:`5727`) :user:`fkiraly`


Fixes
~~~~~

Forecasting
^^^^^^^^^^^

* [BUG] Remove duplicative setting of ``_fh`` and ``_y`` in _fit of ``_pytorch.py`` (:pr:`5889`) :user:`benHeid`
* [BUG] ``BaseForecaster`` - move ``check_fh`` to inner loop if vectorized (:pr:`5900`) :user:`ciaran-g`
* [BUG] fix sporadic failure of ``ConformalIntervals`` if ``sample_frac`` is too low (:pr:`59/2`) :user:`fkiraly`

Pipelines
^^^^^^^^^

* [BUG] In ``Pipeline``, empty dummy step's buffer only if new data arrive (:pr:`5837`) :user:`benHeid`

Probability distributions and simulators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix missing loc/scale in ``TDistribution`` methods (:pr:`5942`) :user:`ivarzap`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] corrected default loss function to ``CNNClassifier`` (:pr:`5852`) :user:`Vasudeva-bit`
* [BUG] fix ``BaseClassifier.fit_predict`` for multioutput ``y`` and non-none ``cv`` (:pr:`5928`) :user:`fkiraly`
* [BUG] fix input check error message in ``BaseTransformer`` (:pr:`5947`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix input check error message in `BaseTransformer` (:pr:`5947`) :user:`fkiraly`
* [BUG] Fixed transform method of MSTL transformer (:pr:`5996`) :user:`Abhay-Lejith`


Maintenance
~~~~~~~~~~~

* [MNT] improvements to modular CI framework - part 2, merge frameworks (:pr:`5785`) :user:`fkiraly`
* [MNT] ``pandas 2.2.X`` compatibility fixes (:pr:`5840`) :user:`fkiraly`
* [MNT] fix moto breaking change by using different mocking methods depending on version (:pr:`5858`) :user:`yarnabrina`
* [MNT] address some ``pandas`` deprecations (:pr:`5883`) :user:`fkiraly`
* [MNT] addressed ``FutureWarning`` for RMSE by using newer ``root_mean_absolute_error`` function (:pr:`5884`) :user:`yarnabrina`
* [MNT] Skip ``mlflow`` tests when soft-dependencies are absent (:pr:`5888`) :user:`achieveordie`
* [MNT] fix failing CRON "test all" workflow (:pr:`5925`) :user:`fkiraly`
* [MNT] update versions of several actions (:pr:`5929`) :user:`yarnabrina`
* [MNT] Add codecov token to coverage uploads (:pr:`5930`) :user:`yarnabrina`
* [MNT] CI on main fix: add checkout step to detect steps in CI (:pr:`5945`) :user:`fkiraly`
* [MNT] address some upcoming deprecations (:pr:`5971`) :user:`fkiraly`
* [MNT] avoid running unit tests in CI for documentation/template/etc changes (:pr:`5976`) :user:`yarnabrina`
* [MNT] [Dependabot](deps-dev): Update dask requirement from ``<2024.1.1`` to ``<2024.1.2`` (:pr:`5861`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update dask requirement from ``<2024.1.2`` to ``<2024.2.1`` (:pr:`5958`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update holidays requirement from ``<0.43,>=0.29`` to ``>=0.29,<0.44`` (:pr:`5965`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update dask requirement from ``<2024.2.1`` to ``<2024.2.2`` (:pr:`5991`) :user:`dependabot[bot]`


Documentation
~~~~~~~~~~~~~

* [DOC] recipes for simple parameter change and deprecation management (:pr:`5875`) :user:`fkiraly`
* [DOC] improved deprecation recipes (:pr:`5890`) :user:`fkiraly`
* [DOC] fixing broken link to ``DropNA`` in API reference (:pr:`5899`) :user:`sbuse`
* [DOC] remove obsolete request for contribution (python 3.10 compatibility) in install docs (:pr:`5901`) :user:`fkiraly`
* [DOC] use tags for estimator overview (:pr:`5906`) :user:`fkiraly`
* [DOC] add "maintainers" column to estimator overview (:pr:`5911`) :user:`fkiraly`
* [DOC] fix ``ARDL`` API reference (:pr:`5912`) :user:`fkiraly`
* [DOC] add GitHub ID hyperlinks in estimator table (:pr:`5916`) :user:`fkiraly`
* [DOC] fix odd formatting in deprecation timeline example (:pr:`5957`) :user:`fkiraly`
* [DOC] improved glossary and forecasting docstrings (:pr:`5968`) :user:`fkiraly`
* [DOC] remove type annotations in extension templates (:pr:`5970`) :user:`fkiraly`
* [DOC] Typo in documentation, fixed monotonous to monotonic  (:pr:`5946`) :user:`eduardojp26`
* [DOC] fixed typo in docstring (:pr:`5949`) :user:`yarnabrina`
* [DOC] fixed typo in docstring (:pr:`5950`) :user:`yarnabrina`
* [DOC] format docstrings in ``feature_selection.py`` correctly (:pr:`5994`) :user:`oleeviyababu`


Contributors
~~~~~~~~~~~~

:user:`Abhay-Lejith`,
:user:`achieveordie`,
:user:`albahhar`,
:user:`arnaujc91`,
:user:`benHeid`,
:user:`ciaran-g`,
:user:`Cyril-Meyer`,
:user:`eduardojp26`,
:user:`fkiraly`,
:user:`ivarzap`,
:user:`ninedigits`,
:user:`oleeviyababu`,
:user:`sanjayk0508`,
:user:`sbuse`,
:user:`Vasudeva-bit`,
:user:`yarnabrina`


Version 0.26.0 - 2024-01-27
---------------------------

Maintenance release:

* support for ``scikit-learn 1.4.X``
* scheduled deprecations
* minor bugfix

For last non-maintenance content updates, see 0.25.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-learn`` bounds have been updated to ``>=0.24.0,<1.5.0``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* in forecasting ``evaluate``, ``kwargs`` have been removed.
  Users should pass backend parameters via the ``backend_params``
  parameter instead.

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* in ``check_is_mtype``, the default of ``msg_return_dict`` has now changed to ``"dict"``

Forecasting tuners
^^^^^^^^^^^^^^^^^^

* in forecasting tuners ``ForecastingGridSearchCV``, ``ForecastingRandomizedSearchCV``,
  ``ForecastingSkoptSearchCV``, use of ``joblib`` backend specific parameters ``n_jobs``,
  ``pre_dispatch`` has been deprecated, and will be removed in ``sktime`` 0.27.0.
  Users should pass backend parameters via the ``backend_params`` parameter instead.

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* In ``SimpleRNNClassifier``, the ``num_epochs`` parameter has been
  renamed to ``n_epochs``. The original parameter of name ``num_epochs`` has now
  been removed.

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* In ``SimpleRNNRegressor``, the ``num_epochs`` parameter has been
  renamed to ``n_epochs``. The original parameter of name ``num_epochs`` has now
  been removed.

Contents
~~~~~~~~

* [MNT] 0.26.0 deprecations and change actions (:pr:`5817`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update ``scikit-learn`` requirement from
  ``<1.4.0,>=0.24`` to ``>=0.24,<1.5.0`` (:pr:`5776`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump styfle/cancel-workflow-action from ``0.12.0``
  to ``0.12.1`` (:pr:`5839`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump dorny/paths-filter
  from ``2`` to ``3`` (:pr:`5838`) :user:`dependabot[bot]`
* [BUG] fix tag handling in ``IgnoreX`` (:pr:`5843`) :user:`tpvasconcelos`, :user:`fkiraly`


Version 0.25.1 - 2024-01-24
---------------------------

Highlights
~~~~~~~~~~

* in ``make_reduction``, direct reduction forecaster now supports probabilistic tabular regressors from ``skpro`` (:pr:`5536`) :user:`fkiraly`
* new, efficient, parallelizable PAA and SAX transformer implementations, available as ``PAA2``, ``SAX2`` (:pr:`5742`) :user:`steenrotsman`
* ``FallbackForecaster``, fallback chain of multiple forecaster for exception handling (:pr:`5779`) :user:`ninedigits`
* time series classification: ``sktime`` native grid search, multiplexer for autoML (:pr:`4596`, :pr:`5678`) :user:`achieveordie`, :user:`fkiraly`
* ``IgnoreX`` - forecasting compositor to ignore exogenous data, for use in tuning (:pr:`5769`) :user:`hliebert`, :user:`fkiraly`
* classifier migrated from ``sktime-dl``: CNTC classifier (:pr:`3978`) :user:`aurumnpegasus`
* authors and maintainers of algorithms are now tracked via tags ``"authors"`` and ``"maintainers"``, see below

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``arch`` (forecasting and parameter estimation soft dependency) bounds have been updated to ``>=5.6,<6.4.0`` (:pr:`5771`) :user:`dependabot[bot]`
* ``mne`` (transformations soft dependency) bounds have been updated to  ``>=1.5,<1.7`` (:pr:`5585`) :user:`dependabot[bot]`
* ``dask`` (data container and parallelization back-end) bounds have been updated to ``<2024.1.1`` (:pr:`5748`) :user:`dependabot[bot]`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* estimators and objects now record author and maintainer information in the new
  tags ``"authors"`` and ``"maintainers"``. This is required only for estimators
  in ``sktime`` proper and compatible third party packages. It is also used to generate
  mini-package headers used in lookup functionality of the ``sktime`` webpage.
* author and maintainer information in the ``sktime`` package is no longer recorded in
  ``CODEOWNERS``, but in the new tags ``"authors"`` and ``"maintainers"``.
  Authors and maintainer do not need to action this change, as it has been carried out
  by the ``sktime`` maintainers. However, authors and maintainers are encouraged to
  check the information in the tags, and to flag any accidental omissions or errors.

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* forecasting point prediction metrics now also support parallelization via
  ``set_config``, for broadcasting on hierarchical or multivariate data

Forecasting
^^^^^^^^^^^

* forecasters can now be prevented from storing a reference to all seen data
  as ``self._y`` and ``self._X`` by setting the config ``"remember_data"`` to
  ``False`` via ``set_config``. This is useful for serialization of forecasters.
  Currently, the setting is only supported for a combination of data and forecasters
  where instance or variable broadcasting is not triggered,
  but the feature will be extended to all situations in the future.

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Parameter plugin or estimation based parameter tuning estimators can now be quickly constructed
  with the ``*`` dunder, which will construct a ``PluginParamsForecaster`` or ``PluginParamsTransformer``
  with all fitted parameters (``get_fitted_params``) of the left element plugged in into the right element
  (``set_params``), where parameter names match.
  For instance, ``SeasonalityACF() * Deseasonalizer()`` will construct
  a ``Deseasonalizer`` whose ``sp`` (seasonality period) parameter is tuned
  by ``SeasonalityACF``,  estimating ``sp`` via the ACF significance criterion on the series.
* The ``*`` dunder binds to the left, for instance
  ``Differencer() * SeasonalityACF() * Deseasonalizer()`` will construct
  a ``Deseasonalizer`` whose ``sp`` (seasonality period) parameter is tuned
  by ``SeasonalityACF``, estimating ``sp`` via the ACF significance criterion
  on first differenced data (for stationarity).
  Here first differencing is not applied to the ``Deseasonalizer``,
  but only to the input of ``SeasonalityACF``, as the first ``*`` constructs
  a parameter estimator, and the second ``*`` plugs in the parameter estimator into
  the ``Deseasonalizer``.

Transformations
^^^^^^^^^^^^^^^

* transformations, i.e., ``BaseTransformer`` descendant instances,
  can now also return ``None`` in ``_transform``, this is interpreted as empty data.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Transformations
^^^^^^^^^^^^^^^

* ``panel.dictionary_based.PAA`` will be renamed to ``PAAlegacy`` in ``sktime`` 0.27.0,
  while ``sktime.transformations.series.PAA2`` will be renamed to ``PAA``.
  ``PAA2`` will become the primary PAA implementation in ``sktime``,
  while the current ``PAA`` will continue to be available as ``PAAlegacy``.
  Both estimators are also available under their future name at their
  current location, and will be available under their deprecated name
  until 0.28.0.
  To prepare for the name change, do one of the following:
  1. replace use of ``PAA`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``PAA2`` from ``sktime.transformations.series.paa``, switching
  parameter names appropriately, or
  2. replace use of ``PAA`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``PAAlegacy`` from ``sktime.transformations.panel.dictionary_based``,
  without change of parameter values.
* ``panel.dictionary_based.SAX`` will be renamed to ``SAXlegacy`` in ``sktime`` 0.27.0,
  while ``sktime.transformations.series.SAX2`` will be renamed to ``SAX``.
  ``SAX2`` will become the primary SAX implementation in ``sktime``,
  while the current ``SAX`` will continue to be available as ``SAXlegacy``.
  Both estimators are also available under their future name at their
  current location, and will be available under their deprecated name
  until 0.28.0.
  To prepare for the name change, do one of the following:
  1. replace use of ``SAX`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``SAX2`` from ``sktime.transformations.series.paa``, switching
  parameter names appropriately, or
  2. replace use of ``SAX`` from ``sktime.transformations.panel.dictionary_based``
  by use of ``SAXlegacy`` from ``sktime.transformations.panel.dictionary_based``,
  without change of parameter values.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] update ``deep_equals`` to accommodate plugins, e.g., for ``polars`` (:pr:`5504`) :user:`fkiraly`
* [ENH] Replace ``isinstance`` by ``object_type`` tag based checks (:pr:`5657`) :user:`benheid`
* [ENH] author and maintainer tags (:pr:`5754`) :user:`fkiraly`
* [ENH] enable ``all_tags`` to retrieve estimator and object tags (:pr:`5798`) :user:`fkiraly`
* [ENH] remove maintainer information from ``CODEOWNERS`` in favour of estimator tags (:pr:`5808`) :user:`fkiraly`
* [ENH] author and maintainer tags for alignment and distances modules (:pr:`5801`) :user:`fkiraly`
* [ENH] author and maintainer tags for forecasting module (:pr:`5802`) :user:`fkiraly`
* [ENH] author and maintainer tags for distributions and parameter fitting module (:pr:`5803`) :user:`fkiraly`
* [ENH] author and maintainer tags for classification, clustering and regression modules (:pr:`5807`) :user:`fkiraly`
* [ENH] author and maintainer tags for transformer module (:pr:`5800`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Repeat splitter composition (:pr:`5737`) :user:`fkiraly`
* [ENH] parallelization support and config for forecasting performance metrics (:pr:`5813`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] in ``VectorizedDF``, partially decouple internal data store from methods (:pr:`5681`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] ``Imputer``: conditional parameter handling logic (:pr:`3916`) :user:`aiwalter`, :user:`fkiraly``
* [ENH] support for probabilistic regressors (``skpro``) in ``make_reduction``, direct reduction (:pr:`5536`) :user:`fkiraly`
* [ENH] private utility for ``BaseForecaster`` get columns, for all ``predict``-like functions (:pr:`5590`) :user:`fkiraly`
* [ENH] adding second test parameters for ``TBATS`` (:pr:`5689`) :user:`NguyenChienFelix33`
* [ENH] config to turn off data memory in forecasters (:pr:`5676`) :user:`fkiraly`, :user:`corradomio`
* [ENH] Simplify conditional statements in direct reducer (:pr:`5725`) :user:`fkiraly`
* [ENH] forecasting compositor to ignore exogenous data (:pr:`5769`) :user:`hliebert`, :user:`fkiraly`
* [ENH] add ``disp`` parameter to ``SARIMAX`` to control output verbosity (:pr:`5770`) :user:`tvdboom`
* [ENH] expose parameters supported by ``fit`` method of ``SARIMAX`` in ``statsmodels`` (:pr:`5787`) :user:`yarnabrina`
* [ENH] ``FallbackForecaster``, fallback upon fail with multiple forecaster chain (:pr:`5779`) :user:`ninedigits`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Simplify ``BaseEstimator._get_fitted_params()`` and ``BaseParamFitter`` inheritance of that method (:pr:`5633`) :user:`tpvasconcelos`
* [ENH] parameter plugin for estimator into transformers, right concat dunder (:pr:`5764`) :user:`fkiraly`

Probability distributions and simulators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] bring distributions module on par with ``skpro`` distributions (:pr:`5708`) :user:`fkiraly`, :user:`alex-jg3`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] migrating CNTC network and classifier for classification from ``sktime-dl`` (:pr:`3978`) :user:`aurumnpegasus`, :user:`fkiraly`
* [ENH] grid search for time series classification (:pr:`4596`) :user:`achieveordie`, :user:`fkiraly`
* [ENH] reduce private coupling of ``IndividualBOSS`` classifier and ``BaseClassifier`` (:pr:`5654`) :user:`fkiraly`
* [ENH] multiplexer classifier (:pr:`5678`) :user:`fkiraly`
* [ENH] refactor structure of time series forest classifier related files (:pr:`5751`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] better explanation about fit/transform instance linking in instance-wise transformers in error messages, and pointer to common solution (:pr:`5652`) :user:`fkiraly`
* [ENH] New ``PAA`` and ``SAX`` transformer implementations (:pr:`5742`) :user:`steenrotsman`
* [ENH] feature upgrade for ``SplitterSummarizer`` - granular control of inner ``fit``/``transform`` input (:pr:`5750`) :user:`fkiraly`
* [ENH] allow ``BaseTransformer._transform`` to return ``None`` (:pr:`5772`) :user:`fkiraly`, :user:`hliebert`

Test framework
^^^^^^^^^^^^^^

* [ENH] refactor tests with parallelization backend fixtures to programmatic backend fixture lookup (:pr:`5714`) :user:`fkiraly`
* [ENH] further refactor parallelization backend test fixtures to use central location (:pr:`5734`) :user:`fkiraly`


Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix scitype inference utility for all cases (:pr:`5672`) :user:`fkiraly`
* [BUG] fixes for minor typos in error message related to custom ``joblib`` backend selection (:pr:`5724`) :user:`fkiraly`
* [BUG] handles ``AttributeError`` in ``show_versions`` when dependency lacks ``__version__`` (:pr:`5793`) :user:`yarnabrina`
* [BUG] fix type error in parallelization backend test fixture refactor (:pr:`5760`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix dynamic ``make_forecasting_scorer`` for newer ``sklearn`` metrics (:pr:`5717`) :user:`fkiraly`
* [BUG] fix ``test_evaluate_error_score`` to skip test of expected warning raised if the ``joblib`` backend is ``"loky"`` or ``"multiprocessing"`` (:pr:`5780`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [BUG] fix ``extract_path`` arg in ``sktime.datasets.load_UCR_UEA_dataset`` (:pr:`5744`) :user:`steenrotsman`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``deep_equals`` for ``np.array`` with ``dtype="object"`` (:pr:`5697`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``ForecastingHorizon.get_expected_pred_idx`` ``sort_time`` (:pr:`5726`) :user:`fkiraly`
* [BUG] in ``BaggingForecaster``, fix ``random_state`` handling (:pr:`5730`) :user:`fkiraly`

Pipelines
^^^^^^^^^

* [BUG] Enable ``pipeline.fit`` without X (:pr:`5656`) :user:`benheid`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``predict`` output conversion failure in ``BaseClassifier``, ``BaseRegressor``, if ``y_inner_mtype`` tag is a list (:pr:`5680`) :user:`fkiraly`
* [BUG] fix ``test_multioutput`` for genuinely multioutput classifiers (:pr:`5700`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``predict`` output conversion failure in ``BaseClassifier``, ``BaseRegressor``, if ``y_inner_mtype`` tag is a list (:pr:`5680`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] skip sporadic test errors in ``ExponentialSmoothing`` (:pr:`5516`) :user:`achieveordie`
* [BUG] fix sporadic permutation of internal feature columns in ``TSFreshClassifier.predict`` (:pr:`5673`) :user:`fkiraly`
* [BUG] fix backend strings in transformer ``test_base`` (:pr:`5695`) :user:`fkiraly`
* [BUG] Ensure ``MultiRocketMultivariate`` uses ``random_state`` (:pr:`5710`) :user:`chrico-bu-uab`

Test framework
^^^^^^^^^^^^^^

* [BUG] Fixing dockerized tests (:pr:`5426`) :user:`kurayami07734`


Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps-dev): Update sphinx-issues requirement from ``<4.0.0`` to ``<5.0.0`` (:pr:`5792`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump tj-actions/changed-files from 41 to 42 (:pr:`5777`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update arch requirement from ``<6.3.0,>=5.6`` to ``>=5.6,<6.4.0`` (:pr:`5771`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update mne requirement from ``<1.6,>=1.5`` to ``>=1.5,<1.7`` (:pr:`5585`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update dask requirement from ``<2023.12.2`` to ``<2024.1.1`` (:pr:`5748`) :user:`dependabot[bot]`
* [MNT] improvements to modular CI framework - clearer naming, ``pyproject`` handling (:pr:`5713`) :user:`fkiraly`
* [MNT] temporary deactivation of new CI (:pr:`5795`) :user:`fkiraly`
* [MNT] fix faulty deprecation logic for ``n_jobs``, ``pre_dispatch`` in forecasting tuners, bump deprecation to 0.27.0 (:pr:`5784`) :user:`fkiraly`
* [MNT] update python version in binder dockerfile to 3.11 (:pr:`5762`) :user:`fkiraly`
* [MNT] address various deprecations from ``pandas`` (:pr:`5733`) :user:`fkiraly`, :user:`yarnabrina`
* [MNT] ``scikit-learn 1.4.0`` compatibility patches (:pr:`5782`, :pr:`5811`) :user:`fkiraly`
* [MNT] Code quality updates (:pr:`5786`) :user:`yarnabrina`
* [MNT] change cycle for making ``SAX2`` and ``PAA2`` primary implementation renamed to ``SAX``, ``PAA`` (:pr:`5799`) :user:`fkiraly`
* [MNT] remove maintainer information from ``CODEOWNERS`` in favour of estimator tags (:pr:`5808`) :user:`fkiraly`
* [MNT] addressing more ``pandas`` deprecations (:pr:`5816`) :user:`fkiraly`
* [MNT] address ``pd.DataFrame.groupby(axis=1)`` deprecation in ``EnsembleForecaster`` (:pr:`5707`) :user:`ninedigits`
* [MNT] add missing ``__author__`` field for ``MultiRocket`` and ``MultiRocketMultivariate`` (:pr:`5698`) :user:`fkiraly`
* [MNT] addressing ``DataFrame.groupby(axis=1)`` deprecation in metric classes (:pr:`5709`) :user:`fkiraly`
* [MNT] added upper bound ``pycatch22<0.4.5`` in ``transformations`` dependency set to avoid installation error on windows (:pr:`5670`) :user:`yarnabrina`
* [MNT] refactoring new CI to fix some bugs and other minor enhancements (:pr:`5638`) :user:`yarnabrina`
* [MNT] Update ``tslearn`` dependency version in pyproject.toml (:pr:`5686`) :user:`DManowitz`
* [MNT] fix several spelling mistakes (:pr:`5639`) :user:`yarnabrina`

Documentation
~~~~~~~~~~~~~

* [DOC] comment in ``CONTRIBUTORS.md`` that source file is ``all-contributorsrc`` (:pr:`5687`) :user:`fkiraly`
* [DOC] improved docstring for ``TrendForecaster`` and ``PolynomialTrendForecaster`` (:pr:`5747`) :user:`fkiraly`
* [DOC] updated algorithm inclusion guide (:pr:`5753`) :user:`fkiraly`
* [DOC] improved docstring for ``TimeSeriesForestClassifier`` (:pr:`5741`) :user:`fkiraly`
* [DOC] fix ``scitype`` string of transformers in API ref (:pr:`5759`) :user:`fkiraly`
* [DOC] improved formatting of tag section in extension templates (:pr:`5812`) :user:`fkiraly`
* [DOC] ``Imputer``: docstring clarity improvement, conditional parameter handling logic (:pr:`3916`) :user:`aiwalter`, :user:`fkiraly``
* [DOC] extension template for time series splitters (:pr:`5769`) :user:`fkiraly`
* [DOC] update soft dependency handling guide for tests with tag based dependency checking (:pr:`5756`) :user:`fkiraly`
* [DOC] fix all import failures in API docs and related missing exports (:pr:`5752`) :user:`fkiraly`
* [DOC] improve clarity in describing ``strategy="refit"`` in forecasting tuners' docstrings (:pr:`5711`) :user:`fkiraly`
* [DOC] correct type statement in forecasting tuner regarding ``forecaster`` (:pr:`5699`) :user:`fkiraly`
* [DOC] various minor API reference improvements (:pr:`5721`) :user:`fkiraly`
* [DOC] add ``ReducerTransform`` and ``DirectReductionForecaster`` to API reference (:pr:`5690`) :user:`fkiraly`
* [DOC] remove outdated ``sktime-dl`` reference in ``README.md`` (:pr:`5685`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`aiwalter`,
:user:`alex-jg3`,
:user:`aurumnpegasus`,
:user:`benheid`,
:user:`chrico-bu-uab`,
:user:`corradomio`,
:user:`DManowitz`,
:user:`fkiraly`,
:user:`hliebert`,
:user:`NguyenChienFelix33`,
:user:`ninedigits`,
:user:`kurayami07734`,
:user:`steenrotsman`,
:user:`tpvasconcelos`,
:user:`tvdboom`,
:user:`yarnabrina`


Version 0.25.0 - 2023-12-26
---------------------------

Release with base class updates and scheduled deprecations:

* framework support for multioutput classifiers, regressors
  (:pr:`5408`, :pr:`5651`, :pr:`5662`) :user:`Vasudeva-bit`, :user:`fkiraly`
* framework support for panel-to-series transformers (:pr:`5351`) :user:`benHeid`
* scheduled deprecations

For last larger feature update, see 0.24.2.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Time series classification and regression
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* the base class framework now supports multioutput classifiers or regressors.
  All classifiers and regressors are now able to make multioutput predictions,
  including all third party classifiers and regressors.
  A multioutput ``y`` can now be passed, in the form of a 2D ``np.ndarray`` or
  ``pd.DataFrame``, with one column per output.
  The ``predict`` method will then return a predicted output of the same type.
  To retain downwards compatibility, ``predict`` will always return a 1D ``np.ndarray``
  for univariate outputs, this is currently not subject to deprecation.

* Genuinely multioutput classifiers and regressors are labelled with the new
  tag ``capability:multioutput`` being ``True``.
  All other classifiers and regressors broadcast by column of ``y``,
  and a parallelization backend can be selected via ``set_config``,
  by setting the ``backend:parallel`` and ``backend:parallel:params`` configuration
  flags, see the ``set_config`` docstring for details.
  Broadcasting extends automatically to all existing third party classifiers
  and regressors via base class inheritance once ``sktime`` is updated,
  the estimator classes themselves do not need to be updated.

* classifiers and regressors now have a tag ``y_inner_mtype``, this allows extenders
  to specify an internal ``mtype``, of ``Table`` scitype.
  The mtype specified i the tag is the guaranteed
  mtype of ``y`` seen in the private ``_fit`` method.
  The default is the same as previously
  implicit, the ``numpy1D`` mtype.
  Therefore, third party classifiers and regressors do not need to be updated,
  and should be fully upwards compatible.

Transformations
^^^^^^^^^^^^^^^

* the base class framework now supports transformations that aggregate ``Panel`` data
  to ``Series`` data, i.e., panel-to-series transformers, e.g., averaging.
  Such transformers are identified by the tags
  ``scitype:transform-input`` being ``"Panel"``,
  and ``scitype:transform-output`` being ``"Series"``.
  An example is ``Merger``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* time series splitters, i.e., descendants of ``BaseSplitter``, have moved from
  ``sktime.forecasting.model_selection`` to ``sktime.split``.
  They are no longer available in the old location
  ``sktime.forecasting.model_selection``, since 0.25.0.
  Forecasting tuners are still present in ``sktime.forecasting.model_selection``,
  and their locationn is not subject to deprecation.

* in forecasting ``evaluate``, the order of columns in the return data frame
  has changed. Users should consult the docstring of ``evaluate`` for details.

* in forecasting ``evaluate``, the ``compute`` argument was removed,
  after deprecation in 0.24.0.
  Its purpose was to distinguish lazy or eager evaluation in
  the ``dask`` parallelization backend.
  To switch between lazy and eager evaluation, users should instead
  select ``dask`` or ``dask_lazy`` via the ``backend`` parameter.

* in forecasting ``evaluate``, ``kwargs`` are deprecated, removal has been
  moved to 0.26.0. Users should pass backend parameters via the ``backend_params``
  parameter instead.


Contents
~~~~~~~~

* [ENH] Multioutput capability for all time series classifiers and regressors, broadcasting and tag (:pr:`5408`) :user:`Vasudeva-bit`
* [ENH] Support for panel-to-series transformers, merger transformation (:pr:`5351`) :user:`benHeid`
* [ENH] allow object ``dtype``-s in ``pandas`` based ``Table`` mtype-s (:pr:`5651`) :user:`fkiraly`
* [ENH] intermediate base class for panel tasks - classification, regression (:pr:`5662`) :user:`fkiraly`
* [MNT] CI element to test blogpost notebooks (:pr:`5663`) :user:`fkiraly`, :user:`yarnabrina`
* [MNT] 0.25.0 deprecations and change actions (:pr:`5613`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`benHeid`,
:user:`fkiraly`,
:user:`Vasudeva-bit`,
:user:`yarnabrina`

Version 0.24.2 - 2023-12-24
---------------------------

Highlights
~~~~~~~~~~

* ``FunctionParamFitter`` for custom parameter switching, e.g., applying forecaster or transformer
  conditional on instance properties (:pr:`5630`) :user:`tpvasconcelos`
* ``calibration_plot`` for probabilistic forecasts (:pr:`5632`) :user:`benHeid`
* ``prophet`` based piecewise linear trend forecaster (:pr:`5592`) :user:`sbuse`
* new transformer: dilation mapping (:pr:`5557`) :user:`fspinna`
* custom ``joblib`` backends are now supported in parallelization via ``set_config`` (:pr:`5537`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``dask`` (data container and parallelization back-end) bounds have been updated to ``<2023.12.2``.
* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.40``.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* ``fit_predict`` now allows specification of ``X_pred`` argument for ``predict``.
  If passed, ``X_pred`` is used as ``X`` in ``predict``, instead of ``X``.
  This is useful for forecasters that expect ``X`` to be subset to the
  forecasting horizon.
* custom ``joblib`` backends for hierarchical and multivariate forecast broadcasting
  are now supported. To use a custom ``joblib`` backend, use ``set_config`` to
  set the ``backend:parallel`` configuration flag to ``"joblib"``,
  and set the ``backend`` parameter in the ``dict`` set via ``backend:parallel:params``
  to the name of the custom ``joblib`` backend. Further backend parameters
  can be passed in the same ``dict``. See docstring of ``set_config`` for details.

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* In ``SimpleRNNClassifier``, the ``num_epochs`` parameter is deprecated and has been
  renamed to ``n_epochs``. ``num_epochs`` can be used until ``sktime`` 0.25.last,
  but will be removed in ``sktime`` 0.26.0. A deprecation warning is raised if
  ``num_epochs`` is used.

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* In ``SimpleRNNRegressor``, the ``num_epochs`` parameter is deprecated and has been
  renamed to ``n_epochs``. ``num_epochs`` can be used until ``sktime`` 0.25.last,
  but will be removed in ``sktime`` 0.26.0. A deprecation warning is raised if
  ``num_epochs`` is used.

Transformations
^^^^^^^^^^^^^^^

* custom ``joblib`` backends for hierarchical and multivariate transformer broadcasting
  are now supported. To use a custom ``joblib`` backend, use ``set_config`` to
  set the ``backend:parallel`` configuration flag to ``"joblib"``,
  and set the ``backend`` parameter in the ``dict`` set via ``backend:parallel:params``
  to the name of the custom ``joblib`` backend. Further backend parameters
  can be passed in the same ``dict``. See docstring of ``set_config`` for details.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] improved error messages for input checks in base classes (:pr:`5510`) :user:`fkiraly`
* [ENH] support for custom ``joblib`` backends in parallelization (:pr:`5537`) :user:`fkiraly`
* [ENH] consistent use of ``np.ndarray`` for mtype tags (:pr:`5648`) :user:`fkiraly`
* [ENH] set output format parameter in ``sktime`` internal ``check_is_mtype`` calls to silence deprecation warnings (:pr:`5563`) :user:`benHeid`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] cutoff and forecasting horizon ``loc`` based splitter (:pr:`5575`) :user:`fkiraly`
* [ENH] enable tag related registry tests for ``splitter`` estimator type (:pr:`5576`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``sklearn`` facing coercion utility for ``pd.DataFrame``, to ``str`` columns (:pr:`5550`) :user:`fkiraly`
* [ENH] ``deep_equals`` - clearer return on diffs from ``dtypes`` and ``index``, relaxation of ``MultiIndex`` equality check (:pr:`5560`) :user:`fkiraly`
* [ENH] Uniformization of ``pandas`` index types in mtypes (:pr:`5561`) :user:`fkiraly`
* [ENH] ``n_features`` and ``feature_names`` metadata field for time series mtypes (:pr:`5596`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] expected forecast prediction index utility in ``ForecastingHorizon`` (:pr:`5501`) :user:`fkiraly`
* [ENH] refactor index generation in reducers to use ``ForecastingHorizon`` method (:pr:`5539`) :user:`fkiraly`
* [ENH] fix index name check for reduction forecasters (:pr:`5543`) :user:`fkiraly`
* [ENH] forecaster ``fit_predict`` with ``X_pred`` argument for ``predict`` (:pr:`5562`) :user:`fkiraly`
* [ENH] refactor ``DirectReductionForecaster``to use ``sklearn`` input coercion utility (:pr:`5581`) :user:`fkiraly`
* [ENH] export and test ``DirectReductionForecaster`` (:pr:`5582`) :user:`fkiraly`
* [ENH] ``prophet`` based piecewise linear trend forecaster (:pr:`5592`) :user:`sbuse`
* [ENH] Add ``fit_kwargs`` to ``Prophet`` (:pr:`5597`) :user:`tpvasconcelos`
* [ENH] ``Croston`` test parameters - integer smoothing parameter (:pr:`5608`) :user:`NguyenChienFelix33`
* [ENH] ``prophet`` adapter - safer handling of ``fit_kwargs`` (:pr:`5622`) :user:`fkiraly`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add new ``FunctionParamFitter`` parameter estimator (:pr:`5630`) :user:`tpvasconcelos`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^
* [ENH] Change ``GGS`` to inherit from ``BaseSeriesAnnotator`` (:pr:`5315`) :user:`Alex-JG3`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] enable testing ``MrSQM`` for persistence in ``nsfa>0`` case after upstream bugfix (:pr:`5171`) :user:`fkiraly`
* [ENH] ``num_epochs`` renamed to ``n_epochs`` in ``SimpleRNNClassifier`` and ``SimpleRNNRegressor`` (:pr:`5607`) :user:`aeyazadil`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] enable tag related registry tests for ``clusterer`` estimator type (:pr:`5576`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] dilation mapping transformer (:pr:`5557`) :user:`fspinna`
* [ENH] second test parameter set for ``TSFreshRelevantFeatureExtractor`` (:pr:`5623`) :user:`fkiraly`

Visualization
^^^^^^^^^^^^^

* [ENH] Add ``calibration_plot`` for probabilistic forecasts (:pr:`5632`) :user:`benHeid`

Test framework
^^^^^^^^^^^^^^

* [ENH] reactivate and fix ``test_multiprocessing_idempotent`` (:pr:`5573`) :user:`fkiraly`
* [ENH] test class register, refactor ``check_estimator`` test gathering to central location (:pr:`5574`) :user:`fkiraly`
* [ENH] conditional testing of objects - test if covering test class has changed (:pr:`5579`) :user:`fkiraly`


Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``scitype`` ``coerce_to_list`` parameter, add test coverage (:pr:`5578`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix typos in mtype tags ``np.ndarray``, from erroneous ``nd.array`` (:pr:`5645`) :user:`yarnabrina`

Forecasting
^^^^^^^^^^^

* [BUG] in ``ARCH``, fix ``str`` coercion of ``pd.Series`` name (:pr:`5407`) :user:`Vasudeva-bit`
* [BUG] in reduced regressor, copy or truncate ``X`` if it does not fit the forecasting horizon (:pr:`5542`) :user:`benHeid`
* [BUG] pass correct level argument from ``StatsForecastBackAdapter`` to ``statsforecast`` (:pr:`5587`) :user:`sd2k`
* [BUG] fix ``HierarchyEnsembleForecaster`` returned unexpected predictions if data had only one hierarchy level and forecasters specified by node (:pr:`5615`) :user:`VyomkeshVyas`
* [BUG] fix loss of time zone attribute in ``ForecastingHorizon.to_absolute`` (:pr:`5628`) :user:`fkiraly`
* [BUG] change index match to integer in ``_StatsModelsAdapter`` predict (:pr:`5642`) :user:`ciaran-g`

Transformations
^^^^^^^^^^^^^^^

* [BUG] ``TsFreshFeatureExtractor`` - correct wrong forwarded parameter name ``profiling`` (:pr:`5600`) :user:`sssilvar`
* [BUG] Correct inference of ``TransformerPipeline`` output type tag (:pr:`5625`) :user:`fkiraly`

Visualization
^^^^^^^^^^^^^

* [BUG] Fix multiple figures created by ``plot_windows`` (:pr:`5636`) :user:`benHeid`


Maintenance
~~~~~~~~~~~

* [MNT] CI Modifications (:pr:`5498`) :user:`yarnabrina`
* [MNT] rename variables in base (:pr:`5502`) :user:`yarnabrina`
* [MNT] addressing various ``pandas`` related deprecations (:pr:`5583`) :user:`fkiraly`
* [MNT] Update pre commit hooks (:pr:`5646`) :user:`yarnabrina`
* [MNT] [Dependabot](deps-dev): Update ``pytest-xdist`` requirement from ``<3.4,>=3.3`` to ``>=3.3,<3.5`` (:pr:`5551`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``dask`` requirement from ``<2023.7.1`` to ``<2023.11.1`` (:pr:`5552`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``dask`` requirement from ``<2023.11.1`` to ``<2023.12.2`` (:pr:`5629`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``holidays`` requirement from ``<0.36,>=0.29`` to ``>=0.29,<0.37`` (:pr:`5538`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``holidays`` requirement from ``<0.37,>=0.29`` to ``>=0.29,<0.38`` (:pr:`5565`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``holidays`` requirement from ``<0.38,>=0.29`` to ``>=0.29,<0.40`` (:pr:`5637`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-gallery`` requirement from ``<0.15.0`` to ``<0.16.0`` (:pr:`5566`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``pytest-xdist`` requirement from ``<3.5,>=3.3`` to ``>=3.3,<3.6`` (:pr:`5567`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``pycatch22`` requirement from ``<0.4.4`` to ``<0.4.5`` (:pr:`5542`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/download-artifact from 3 to 4 (:pr:`5627`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/setup-python from 4 to 5 (:pr:`5605`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/upload-artifact from 3 to 4 (:pr:`5626`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] splitter full API reference page (:pr:`5577`) :user:`fkiraly`
* [DOC] Correct ReST syntax in "RocketClassifier" (:pr:`5564`) :user:`rahulporuri`
* [DOC] Added notebook accompanying Joanna Lenczuk's blog post for testing (:pr:`5604`) :user:`onyekaugochukwu`, :user:`joanlenczuk`
* [DOC] Remove extra parameter in docstring with incorrect definition (:pr:`5617`) :user:`wayneadams`
* [DOC] fix and complete ``YfromX`` docstring (:pr:`5593`) :user:`fkiraly`
* [DOC] fix typo in ``AA_datatypes_and_datasets.ipynb`` panel data loading example (:pr:`5594`) :user:`fkiraly`
* [DOC] forecasting ``evaluate`` utility - improved algorithm description in docstring #5603  (:pr:`5603`) :user:`adamkells`
* [DOC] add explanation about fit/transform instance linking behaviour of rocket transformers (:pr:`5621`) :user:`fkiraly`
* [DOC] Adjust ``FunctionTransformer``'s docstring (:pr:`5634`) :user:`tpvasconcelos`
* [DOC] fixed typo in ``pytest.mark.skipif`` (:pr:`5640`) :user:`yarnabrina`

Contributors
~~~~~~~~~~~~

:user:`adamkells`,
:user:`aeyazadil`,
:user:`Alex-JG3`,
:user:`benHeid`,
:user:`ciaran-g`,
:user:`fkiraly`,
:user:`fspinna`,
:user:`joanlenczuk`,
:user:`NguyenChienFelix33`,
:user:`onyekaugochukwu`,
:user:`rahulporuri`,
:user:`sbuse`,
:user:`sd2k`,
:user:`sssilvar`,
:user:`tpvasconcelos`,
:user:`Vasudeva-bit`,
:user:`VyomkeshVyas`,
:user:`wayneadams`,
:user:`yarnabrina`

Version 0.24.1 - 2023-11-05
---------------------------

Highlights
~~~~~~~~~~

* ``torch`` adapter, LTSF forecasters - linear, D-linear, N-linear (:pr:`4891`, :pr:`5514`) :user:`luca-miniati`
* more period options in ``FourierFeatures``: ``pandas`` period alias and from offset column (:pr:`5513`) :user:`Ram0nB`
* ``iisignature`` backend option for ``SignatureTransformer`` (:pr:`5398`) :user:`sz85512678`
* ``TimeSeriesForestClassifier`` feature importance and optimized interval generation (:pr:`5338`) :user:`YHallouard`
* all stationarity tests from ``arch`` package available as estimators (:pr:`5439`) :user:`Vasudeva-bit`
* Hyperbolic sine transformation and its inverse, ``ScaledAsinhTransformer``, for soft input or output clipping (:pr:`5389`) :user:`ali-parizad`
* estimator serialization: user choice of ``serialization_format`` in ``save`` method and ``mlfow`` plugin,
  support for ``cloudpickle`` (:pr:`5486`, :pr:`5526`) :user:`achieveordie`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.36``.
* ``torch`` is now a managed soft dependency for neural networks (``dl`` test set)

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

* if using ``scikit-base>=0.6.1``: ``set_params`` now recognizes unique ``__``-separated
  suffixes as aliases for full parameter string, e.g., ``set_params(foo="bar")``
  instead of ``set_params(estimator__detrender__forecaster__supercalifragilistic__foo="bar")``.
  This extends to use of parameter names in tuners, e.g., ``ForecastingGridSearchCV`` grids,
  and estimators internally using ``set_params``. The behaviour of ``get_params`` is unchanged.
* ``sktime`` now supports ``cloudpickle`` for estimator serialization, with ``pickle``
  being the standard serialization backend.
  To select the serialization backend, use the ``serialization_format`` parameter
  of estimators' ``save`` method.
  ``cloudpickle`` is already a soft dependency, therefore no dependency change is required.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] test that ``set_params`` recognizes unique suffixes as aliases for full parameter string (:pr:`2931`) :user:`fkiraly`
* [ENH] estimator serialization: user choice of ``serialization_format``, support for ``cloudpickle`` (:pr:`5486`) :user:`achieveordie`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] in ``ExpandingGreedySplitter``, allow ``float`` ``step_size`` (:pr:`5329`) :user:`fkiraly`
* [ENH] Sensible default for ``BaseSplitter.get_n_splits`` (:pr:`5412`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add tecator dataset for time series regression as ``sktime`` onboard dataset (:pr:`5428`) :user:`JonathanBechtel`

Forecasting
^^^^^^^^^^^

* [ENH] ``LTSFLinearForecaster``, ``LTSFLinearNetwork``, ``BaseDeepNetworkPyTorch`` (:pr:`4891`) :user:`luca-miniati`
* [ENH] ``LTSFDLinearForecaster``, ``LTSFNLinearForecaster`` (:pr:`5514`) :user:`luca-miniati`
* [ENH] parallel backend selection for forecasting tuners (:pr:`5430`) :user:`fkiraly`
* [ENH] in ``NaiveForecaster``, add valid variance prediction for in-sample forecasts (:pr:`5499`) :user:`fkiraly`

MLOps & Deployment
^^^^^^^^^^^^^^^^^^

* [ENH] in ``mlflow`` plugin, improve informativity of ``ModuleNotFoundError`` messages (:pr:`5487`) :user:`achieveordie`
* [ENH] Add support for DL estimator persistence in ``mlflow`` plugin (:pr:`5526`) :user:`achieveordie`

Neural networks
^^^^^^^^^^^^^^^

* [ENH] ``pytorch`` adapter for neural networks (:pr:`4891`) :user:`luca-miniati`
* [ENH] add placeholder test suite for neural networks (:pr:`5511`) :user:`fkiraly`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Interface to stationarity tests from ``arch`` package (:pr:`5439`) :user:`Vasudeva-bit`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add unit tests for change point and segmentation plotting functions (:pr:`5509`) :user:`adamkells`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``TimeSeriesForestClassifier`` feature importance and optimized interval generation (:pr:`5338`) :user:`YHallouard`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Add Hyperbolic Sine transformation and its inverse (ScaledAsinhTransformer) (:pr:`5389`) :user:`ali-parizad`
* [ENH] ``iisignature`` backend option for ``SignatureTransformer`` (:pr:`5398`) :user:`sz85512678`
* [ENH] general inverse transform for ``MSTL`` transformer (:pr:`5457`) :user:`fkiraly`
* [ENH] more period options in ``FourierFeatures``: ``pandas`` period alias and from offset column (:pr:`5513`) :user:`Ram0nB`

Maintenance
~~~~~~~~~~~

* [MNT] Auto format pyproject (:pr:`5425`) :user:`yarnabrina`
* [MNT] bound ``pycatch22<0.4.4`` due to breaking change in patch version (:pr:`5434`) :user:`fkiraly`
* [MNT] removed two recently added hooks (:pr:`5453`) :user:`yarnabrina`
* [MNT] xfail remote data loaders to silence sporadic failures (:pr:`5461`) :user:`fkiraly`
* [MNT] new CI workflow to test extras (:pr:`5375`) :user:`yarnabrina`
* [MNT] Split CI jobs per components with specific soft-dependencies (:pr:`5304`) :user:`yarnabrina`
* [MNT] Programmatically fix (all) typos (:pr:`5424`) :user:`kianmeng`
* [MNT] fix typos in ``base`` module (:pr:`5313`) :user:`yarnabrina`
* [MNT] fix typos in ``forecasting`` module (:pr:`5314`) :user:`yarnabrina`
* [MNT] added missing checkout steps (:pr:`5471`) :user:`yarnabrina`
* [MNT] adds code quality checks without outdated/deprecated Github actions (:pr:`5427`) :user:`yarnabrina`
* [MNT] revert PR #4681 (:pr:`5508`) :user:`yarnabrina`
* [MNT] address ``pandas`` constructor deprecation message from ``ExpandingGreedySplitter`` (:pr:`5500`) :user:`fkiraly`
* [MNT] address deprecation of ``pd.DataFrame.fillna`` with ``method`` arg (:pr:`5497`) :user:`fkiraly`
* [MNT] Dataset downloader testing workflow (:pr:`5437`) :user:`yarnabrina`
* [MNT] shorter names for CI workflow elements (:pr:`5470`) :user:`fkiraly`
* [MNT] skip ``load_solar`` in doctests (:pr:`5528`) :user:`fkiraly`
* [MNT] revert PR #4681 (:pr:`5508`) :user:`yarnabrina`
* [MNT] exclude downloads in "no soft dependencies" CI element (:pr:`5529`) :user:`fkiraly`

* [MNT] [Dependabot](deps): Bump actions/setup-node from 3 to 4 (:pr:`5483`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update pytest-timeout requirement from <2.2,>=2.1 to >=2.1,<2.3 (:pr:`5482`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump tj-actions/changed-files from 39 to 40 (:pr:`5492`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update holidays requirement from <0.35,>=0.29 to >=0.29,<0.36 (:pr:`5443`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] fixing docstring example for ``FhPlexForecaster`` (:pr:`4931`) :user:`fkiraly`
* [DOC] Programmatically fix (all) typos (:pr:`5424`) :user:`kianmeng`
* [DOC] comments for readability of ``pyproject.toml`` (:pr:`5472`) :user:`fkiraly`
* [DOC] streamlining API reference, fixing minor issues (:pr:`5466`) :user:`fkiraly`
* [DOC] Fix more typos (:pr:`5478`) :user:`szepeviktor`
* [DOC] update docstring of ``STLTransformer`` to correct statements on inverse and pipelines (:pr:`5455`) :user:`fkiraly`
* [DOC] improved docstrings for ``statsforecast`` estimators (:pr:`5409`) :user:`fkiraly`
* [DOC] add missing API reference entries for five deep learning classifiers (:pr:`5522`) :user:`fkiraly`
* [DOC] fixed docstrings for stationarity tests (:pr:`5531`) :user:`fkiraly`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix error message in ``_check_python_version`` (:pr:`5473`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix bug in deprecation logic of ``kwargs`` in ``evaluate`` that always set
  backend to ``dask_lazy`` if deprecated ``kwargs`` are passed (:pr:`5469`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Fix ``pandas`` ``FutureWarning`` for silent upcasting (:pr:`5395`) :user:`tpvasconcelos`
* [BUG] fix predict function of ``make_reduction`` (recursive, global) to work with tz aware data (:pr:`5464`) :user:`ciaran-g`
* [BUG] in ``TransformedTargetForecaster``, ensure correct setting of ``ignores-exogenous-X`` tag if forecaster ignores ``X``, but at least one transformer uses ``y=X``, e.g., feature selector (:pr:`5521`) :user:`fkiraly`

Parameter estimation and hypothesis testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixed incorrect signs for some stationarity tests (:pr:`5531`) :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] CLASP logic: remove indexes from exclusion zone that are out of range (:pr:`5459`) :user:`Alex-JG3`
* [BUG] in ``ClaSPSegmentation``, deal with ``k`` when it is too large for ``np.argpartition`` (:pr:`5490`) :user:`Alex-JG3`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix missing epochs parameter in ``MCDCNNClassifier._fit`` (#4996) (:pr:`5422`) :user:`pseudomo`
* [BUG] add missing exports five deep learning classifiers (:pr:`5522`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix test excepts for ``SignatureTransformer`` (:pr:`5474`) :user:`fkiraly`

Visualization
^^^^^^^^^^^^^

* [BUG] fix ``plot_series`` prediction interval plotting for 3 or less points in forecasting horizon (:pr:`5494`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`adamkells`,
:user:`Alex-JG3`,
:user:`ali-parizad`,
:user:`ciaran-g`,
:user:`fkiraly`,
:user:`JonathanBechtel`,
:user:`kianmeng`,
:user:`luca-miniati`,
:user:`pseudomo`,
:user:`Ram0nB`,
:user:`sz85512678`,
:user:`szepeviktor`,
:user:`tpvasconcelos`,
:user:`Vasudeva-bit`,
:user:`yarnabrina`,
:user:`YHallouard`


Version 0.24.0 - 2023-10-13
---------------------------

Maintenance release:

* support for python 3.12
* scheduled deprecations
* soft dependency updates

For last non-maintenance content updates, see 0.23.1.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``pykalman`` dependencies have been replaced by the fork ``pykalman-bardo``.
  ``pykalman`` is abandoned, and ``pykalman-bardo`` is a maintained fork.
  This is a soft dependency, and the switch does not affect users installing
  ``sktime`` using one of its dependency sets.
  Mid-term, we expect ``pykalman-bardo`` to be merged back into ``pykalman``,
  after which the dependency will be switched back to ``pykalman``.
* ``holidays`` (transformations soft dependency) bounds have been updated to ``>=0.29,<0.35``.
* ``numba`` (classification, regression, and transformations soft dependency) bounds have been updated to ``>=0.53,<0.59``.
* ``skpro`` (forecasting soft dependency) bounds have been updated to ``>=2.0.0,<2.2.0``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* in forecasting tuners ``ForecastingGridSearchCV``, ``ForecastingRandomizedSearchCV``,
  ``ForecastingSkoptSearchCV``, the default of parameter ``tune_by_variable``
  has been switched from ``True`` to ``False``.

Contents
~~~~~~~~

* [MNT] Update ``numba`` requirement from ``<0.58,>=0.53`` to ``>=0.53,<0.59`` (:pr:`5299`, :pr:`5319`) :user:`dependabot[bot]`, :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update ``skpro`` requirement from ``<2.1.0,>=2.0.0`` to ``>=2.0.0,<2.2.0`` (:pr:`5396`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``holidays`` requirement from ``<0.34,>=0.29`` to ``>=0.29,<0.35`` (:pr:`5342`) :user:`dependabot[bot]`
* [MNT] Migrate from ``pykalman`` to ``pykalman-bardo`` (:pr:`5277`) :user:`mbalatsko`
* [MNT] 0.24.0 deprecations and change actions (:pr:`5404`) :user:`fkiraly`
* 🚀 python 3.12 🚀  (:pr:`5345`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`mbalatsko`


Version 0.23.1 - 2023-10-12
---------------------------

Highlights
~~~~~~~~~~

* all hierarchical/multivariate forecaster and transformer broadcasting can now use parallelization backends ``joblib``, ``dask`` via ``set_config`` (:pr:`5267`, :pr:`5268`, :pr:`5301`, :pr:`5311`, :pr:`5405`) :user:`fkiraly`
* ``PeakTimeFeatures`` transformer to generate indicator features for one or multiple peak hours, days, etc (:pr:`5191`) :user:`ali-parizad`
* ARCH forecaster interfacing ``arch`` package (:pr:`5326`) :user:`Vasudeva-bit`
* forecasting reducer ``YfromX`` now makes probabilistic forecasts when using ``skpro`` probabilistic tabular regressors (:pr:`5271`) :user:`fkiraly`
* forecasting compositors ``ForecastX`` now allows fitting ``forecaster_y`` on forecasted ``X`` (:pr:`5334`) :user:`benHeid`
* lucky dynamic time warping distance and aligner, for use in time series classifiers, regressors, clusterers (:pr:`5341`) :user:`fkiraly`
* splitters have now moved to their own module, ``sktime.split`` (:pr:`5017`) :user:`BensHamza`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``attrs`` is no longer a soft dependency (time series annotation) of ``sktime``
* ``arch`` is now a soft dependency (forecasting) of ``sktime``
* ``skpro`` is now a soft dependency (forecasting) of ``sktime``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* the ``sktime`` framework now inspects estimator type primarily via the tag ``object_type``.
  This is not a breaking change as inheriting from respective base classes automatically sets the tag as well,
  via the tag inheritance system. The type inspection utility ``scitype`` is also unaffected.
  For extenders, the change enables polymorphic and dynamically typed estimators.
* warnings from ``sktime`` can now be silenced on a per-estimator basis via
  the ``warnings`` config that can be set via ``set_config`` (see docstring).

Forecasting
^^^^^^^^^^^

* hierarchical and multivariate forecasts can now use parallelization and distributed backends,
  including ``joblib`` and ``dask``, if the forecast is obtained via broadcasting.
  To enable parallelization, set the ``backend:parallel`` and/or the ``backend:parallel:params``
  configuration flags via ``set_config`` (see docstring) before fitting the forecaster.
  This change instantaneously extends to all existing third party forecasters
  that are interface conformant, via inheritance from the updated base framework.

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* time series regressors now allow single-column ``pd.DataFrame`` as ``y``.
  Current behaviour is unaffected, this is not a breaking change for existing code.

Transformations
^^^^^^^^^^^^^^^

* hierarchical and multivariate transformers can now use parallelization and distributed backends,
  including ``joblib`` and ``dask``, if the transformation is obtained via broadcasting.
  To enable parallelization, set the ``backend:parallel`` and/or the ``backend:parallel:params``
  configuration flags via ``set_config`` (see docstring) before fitting the transformer.
  This change instantaneously extends to all existing third party transformers
  that are interface conformant, via inheritance from the updated base framework.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* time series splitters, i.e., descendants of ``BaseSplitter``, have moved from
  ``sktime.forecasting.model_selection`` to ``sktime.split``.
  The old location ``model_selection`` is deprecated and will be removed in 0.25.0.
  Until 0.25.0, it is still available but will raise an informative warning message.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] warnings config (:pr:`4536`) :user:`fkiraly`
* [ENH] add exports of common utilities in ``utils`` module (:pr:`5266`) :user:`fkiraly`
* [ENH] in scitype check, replace base class register logic with type tag inspection (:pr:`5288`) :user:`fkiraly`
* [ENH] parallelization backend calls in utility module - part 1, refactor to utility module (:pr:`5268`) :user:`fkiraly`
* [ENH] parallelization backend calls in utility module - part 2, backend parameter passing (:pr:`5311`) :user:`fkiraly`
* [ENH] parallelization backend calls in utility module - part 3, backend parameter passing in base class broadcasting (:pr:`5405`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] consolidating splitters as their own module with systematic tests and extension (:pr:`5017`, :pr:`5331`) :user:`BensHamza`,  :user:`fkiraly`
* [ENH] allow ``evaluate`` to accept any combination of multiple metrics with correct predict method (:pr:`5192`) :user:`hazrulakmal`
* [ENH] add tests for ``temporal_train_test_split`` (:pr:`5332`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [ENH] dataset loaders module restructure (:pr:`5239`) :user:`hazrulakmal`

Forecasting
^^^^^^^^^^^

* [ENH] Add a ``CurveFitForecaster`` based on ``scipy`` ``optimize_curve`` (:pr:`5240`) :user:`benHeid`
* [ENH] Restructure the ``trend`` forecasters module (:pr:`5242`) :user:`benHeid`
* [ENH] ``YfromX`` - probabilistic forecasts (:pr:`5271`) :user:`fkiraly`
* [ENH] Link ``test_interval_wrappers.py`` to changes in ``evaluate`` for conditional testing (:pr:`5337`) :user:`fkiraly`
* [ENH] ``joblib`` and ``dask`` backends in broadcasting of estimators in multivariate or hierarchical case - part 1, ``VectorizedDF.vectorize_est`` (:pr:`5267`) :user:`fkiraly`
* [ENH] ``joblib`` and ``dask`` backends in broadcasting of estimators in multivariate or hierarchical case - part 2, base class config (:pr:`5301`) :user:`fkiraly`
* [ENH] ARCH model interfacing ``arch`` package (:pr:`5326`) :user:`Vasudeva-bit`
* [ENH] in ``ForecastX``, enable fitting ``forecaster_y`` on forecasted ``X`` (:pr:`5334`) :user:`benHeid`
* [ENH] Skip unnecessary fit in ``ForecastX`` if inner ``forecaster_y`` ignores ``X`` (:pr:`5353`) :user:`yarnabrina`
* [ENH] remove legacy except in ``TestAllEstimators`` for ``predict_proba`` (:pr:`5386`) :user:`fkiraly`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [ENH] lucky dynamic time warping aligner (:pr:`5341`) :user:`fkiraly`
* [ENH] sensible default ``_get_distance_matrix`` for time series aligners (:pr:`5347`) :user:`fkiraly`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] delegator for pairwise time series distances and kernels (:pr:`5340`) :user:`fkiraly`
* [ENH] lucky dynamic time warping distance (:pr:`5341`) :user:`fkiraly`
* [ENH] simplified delegator interface to ``dtw-python`` based dynamic time warping distances (:pr:`5348`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] in ``BaseRegressor``, allow ``y`` to be 1D ``pd.DataFrame`` (:pr:`5282`) :user:`mdsaad2305`

Transformations
^^^^^^^^^^^^^^^

* [ENH] ``PeakTimeFeatures`` transformer to generate indicator features for one/multiple peak/hours-day-week-, working hours, etc (:pr:`5191`) :user:`ali-parizad`
* [ENH] ``VmdTransformer``, add decompose-forecast-recompose as a docstring example and test (:pr:`5250`) :user:`fkiraly`* [ENH] improve ``evaluate`` failure error message (:pr:`5269`) :user:`fkiraly`
* [ENH] add proper ``inverse_transform`` to ``STLTransformer`` (:pr:`5300`) :user:`fkiraly`
* [ENH] ``joblib`` and ``dask`` backends in broadcasting of estimators in multivariate or hierarchical case - part 1, ``VectorizedDF.vectorize_est`` (:pr:`5267`) :user:`fkiraly`
* [ENH] ``joblib`` and ``dask`` backends in broadcasting of estimators in multivariate or hierarchical case - part 2, base class config (:pr:`5301`) :user:`fkiraly`
* [ENH] Refactor of ``DateTimeFeatures`` tests to ``pytest`` fixtures (:pr:`5397`) :user:`adamkells`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] add error message return to ``deep_equals`` assert in ``test_reconstruct_identical``  (:pr:`4927`) :user:`fkiraly`
* [ENH] incremental testing to also test if any parent class in sktime has changed (:pr:`5379`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] revert update numba requirement from <0.58,>=0.53 to >=0.53,<0.59" (:pr:`5297`) :user:`fkiraly`
* [MNT] bound ``numba<0.58`` (:pr:`5303`) :user:`fkiraly`
* [MNT] Remove ``attrs`` dependency (:pr:`5296`) :user:`Alex-JG3`
* [MNT] simplified CI - merge windows CI step with test matrix (:pr:`5362`) :user:`fkiraly`
* [MNT] towards 3.12 compatibility - replace ``distutils`` calls with equivalent functionality (:pr:`5376`) :user:`fkiraly`
* [MNT] ``skpro`` as a soft dependency (:pr:`5273`) :user:`fkiraly`
* [MNT] removed ``py37.dockerfile`` and update doc entry for CI (:pr:`5356`) :user:`kurayami07734`
* [MNT] [Dependabot](deps): Bump styfle/cancel-workflow-action from 0.11.0 to 0.12.0 (:pr:`5355`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump stefanzweifel/git-auto-commit-action from 4 to 5 (:pr:`5373`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update holidays requirement from <0.33,>=0.29 to >=0.29,<0.34 (:pr:`5276`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update numpy requirement from <1.26,>=1.21.0 to >=1.21.0,<1.27 (:pr:`5275`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update arch requirement from <6.2.0,>=5.6.0 to >=5.6.0,<6.3.0 (:pr:`5392`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] prevent line break in ``README.md`` badges table (:pr:`5263`) :user:`fkiraly`
* [DOC] forecasting extension template - add insample capability tags (:pr:`5272`) :user:`fkiraly`
* [DOC] add ``blog`` badge for ``fkiraly``, for ODSC blog post (:pr:`5291`) :user:`fkiraly`
* [DOC] speed improvement of ``partition_based_clustering`` notebook (:pr:`5278`) :user:`alexfilothodoros`
* [DOC] Documented ax argument and the figure in plot_series (:pr:`5325`) :user:`ShreeshaM07`
* [DOC] Improve Readability of Notebook 2 - Classification, Regression & Clustering (:pr:`5312`) :user:`achieveordie`
* [DOC] Added all feature names to docstring for DateTimeFeatures class (:pr:`5283`) :user:`Abhay-Lejith`
* [DOC] ``sktime`` intro notebook (:pr:`3793`) :user:`fkiraly`
* [DOC] Correct code block formatting for pre-commit install command (:pr:`5377`) :user:`alhridoy`
* [DOC] fix broken docstring example of ``AlignerDtwNumba`` (:pr:`5374`) :user:`fkiraly`
* [DOC] fix typo in classification notebook (:pr:`5390`) :user:`pirnerjonas`
* [DOC] Improved PR template for new contributors (:pr:`5381`) :user:`fkiraly`
* [DOC] dynamic docstring for ``set_config`` (:pr:`5306`) :user:`fkiraly`
* [DOC] update docstring of ``temporal_train_test_split`` (:pr:`4170`) :user:`xansh`
* [DOC] Document ``ax`` argument and the figure in ``plot_series`` (:pr:`5325`) :user:`ShreeshaM07`

Fixes
~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``temporal_train_test_split`` for hierarchical and panel data in case where ``fh`` is not passed (:pr:`5330`) :user:`fkiraly`
* [BUG] allow ``alpha`` and ``coverage`` to be passed again via metrics to ``evaluate`` (:pr:`5354`) :user:`fkiraly`, :user:`benheid`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``STLForecaster`` tag ``ignores-exogeneous-X`` to be correctly set for composites (:pr:`5365`) :user:`yarnabrina`
* [BUG] ``statsforecast 1.6.0`` compatibility - in ``statsforecast`` adapter, fixing ``RuntimeError: dictionary changed size during iteration`` (:pr:`5317`) :user:`arnaujc91`
* [BUG] ``statsforecast 1.6.0`` compatibility - fix argument differences between ``sktime`` and ``statsforecast`` (:pr:`5393`) :user:`luca-miniati`
* [BUG] Fix ``ARCH._check_predict_proba`` (:pr:`5384`) :user:`Vasudeva-bit`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [BUG] minor fixes to ``NaiveAligner`` (:pr:`5344`) :user:`fkiraly`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``numba`` errors when calling ``tslearn`` ``lcss`` (:pr:`5368`) :user:`benHeid`, :user:`BensHamza`, :user:`fkiraly`


Transformations
^^^^^^^^^^^^^^^

* [BUG] in ``Imputer``, fix ``y`` not being passed in ``method="forecaster"`` (:pr:`5287`) :user:`fkiraly`
* [BUG] ensure ``Catch22`` parameter setting ``n_jobs = -1`` uses all cores (:pr:`5361`) :user:`julnow`

Visualization
^^^^^^^^^^^^^

* [BUG] Fix inconsistent date/time index in ``plot_windows`` #4919 (:pr:`5321`) :user:`geronimos`

Contributors
~~~~~~~~~~~~

:user:`Abhay-Lejith`,
:user:`achieveordie`,
:user:`adamkells`,
:user:`Alex-JG3`,
:user:`alexfilothodoros`,
:user:`alhridoy`,
:user:`ali-parizad`,
:user:`arnaujc91`,
:user:`benHeid`,
:user:`BensHamza`,
:user:`fkiraly`,
:user:`geronimos`,
:user:`hazrulakmal`,
:user:`julnow`,
:user:`kurayami07734`,
:user:`luca-miniati`,
:user:`mdsaad2305`,
:user:`pirnerjonas`,
:user:`ShreeshaM07`,
:user:`Vasudeva-bit`,
:user:`xansh`,
:user:`yarnabrina`

Version 0.23.0 - 2023-09-17
---------------------------

Maintenance release - scheduled deprecations.

For last non-maintenance content updates, see 0.22.1.

Contents
~~~~~~~~

* end of change period in column naming convention for univariate probabilistic forecasts,
  see below for details for users and developers
* scheduled 0.23.0 deprecation actions

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting - change of column naming for univariate probabilistic forecasts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Returns of forecasters' ``predict_quantiles`` and ``predict_intervals``
are now consistent between the univariate case and multivariate cases:
the name of the uppermost (0-indexed) column level is always the variable name.

Previously, in the univariate case, it was always ``Coverage`` or ``Quantiles``.

This has been preceded by a change transition period since 0.21.0.
See the 0.21.0 and 0.22.0 changelogs for further details.

Users and extenders who have not yet completed their downstream actions
should remain on 0.22.X until they have completed their actions, and then upgrade
to 0.23.0 or later.


Version 0.22.1 - 2023-09-17
---------------------------

Highlights
~~~~~~~~~~

* Graphical Pipelines for any learning task (polymorphic) - ``Pipeline`` (:pr:`4652`) :user:`benHeid`
* all ``tslearn`` distances and kernels are now available in ``sktime`` (:pr:`5039`) :user:`fkiraly`
* new transformer: ``VmdTransformer`` (variational mode decomposition) - ``vmdpy`` is now maintained in ``sktime`` (:pr:`5129`) :user:`DaneLyttinen`, :user:`vrcarva`
* new transformer: interface to ``statsmodels`` MSTL (:pr:`5125`) :user:`luca-miniati`
* new classifier: ``MrSEQL`` time series classifier (:pr:`5178`) :user:`lnthach`, :user:`heerme`, :user:`fkiraly`
* new ``sktime`` native probability distributions: Cauchy, empirical, Laplace, Student t (:pr:`5050`, :pr:`5094`, :pr:`5161`) :user:`Alex-JG3`, :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sktime`` now supports ``pandas`` 2.1.X
* ``sktime`` now supports ``holidays`` 0.32 (soft dependency)
* ``sktime`` now supports ``statsforecast`` 1.6.X (soft dependency)

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Transformations
^^^^^^^^^^^^^^^

* Transformations (``BaseTransformer`` descendants) now have two new optional tags:
  ``"capability:inverse_transform:range"`` and ``"capability:inverse_transform:exact"``.
  The tags should be specified in the ``_tags`` class attribute of the transformer,
  in case the transformer implements ``inverse_transform`` and has
  the restrictions described below.

  * ``"capability:inverse_transform:range"`` specifies the domain of invertibility of
    the transform, must be list [lower, upper] of float".
    This is used for documentation and testing purposes.
  * ``"capability:inverse_transform:exact"`` specifies whether ``inverse_transform``
    is expected to be an exact inverse to ``transform``.
    This is used for documentation and testing purposes.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] test for specification conformance of tag register (:pr:`5170`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] speed up ``BaseSplitter`` boilerplate (:pr:`5063`) :user:`fkiraly`
* [ENH] Allow unrestricted ID string for ``BaseBenchmarking`` (:pr:`5130`) :user:`hazrulakmal`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] set mirrors for time series classification data loaders (:pr:`5260`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] speed up tests in ``test_fh`` (:pr:`5098`) :user:`fkiraly`
* [ENH] Robustifying ``ForecastingGridSearchCV`` towards free kwarg methods in estimators, e.g., graphical pipeline (:pr:`5210`) :user:`benHeid`
* [ENH] make ``statsforecast`` adapter compatible with optional ``predict`` ``level`` arguments, and different init param sets (:pr:`5112`) :user:`arnaujc91`
* [ENH] fix ``test_set_freq_hier`` for ``pandas 2.1.0`` (:pr:`5185`) :user:`fkiraly`

Pipelines
^^^^^^^^^

* [ENH] Graphical Pipelines for any learning task (polymorphic) (:pr:`4652`) :user:`benHeid`
* [ENH] add warning that graphical pipeline is experimental (:pr:`5235`) :user:`benHeid`
* [ENH] ensure ``ForecastingPipeline`` is compatible with "featurizers" (:pr:`5252`) :user:`fkiraly`

Probability distributions and simulators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Student's t-distribution (:pr:`5050`) :user:`Alex-JG3`
* [ENH] empirical distribution (:pr:`5094`) :user:`fkiraly`
* [ENH] Laplace distribution (:pr:`5161`) :user:`fkiraly`
* [ENH] Refactor of ``BaseDistribution`` and descendants - generalised distribution param broadcasting in base class (:pr:`5176`) :user:`Alex-JG3`
* [ENH] fixture names in probability distribution tests (:pr:`5159`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``MrSEQL`` time series classifier (:pr:`5178`) :user:`fkiraly`, :user:`lnthach`, :user:`heerme`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``tslearn`` distances and kernels including adapter (:pr:`5039`) :user:`fkiraly`
* [ENH] conditional execution of ``test_distance`` and ``test_distance_params`` (:pr:`5099`) :user:`fkiraly`
* [ENH] refactor and add conditional execution to ``numba`` based distance tests (:pr:`5141`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Interface statsmodels MSTL - transformer (:pr:`5125`) :user:`luca-miniati`
* [ENH] VMD (variational mode decomposition) transformer based on ``vmdpy`` (:pr:`5129`) :user:`DaneLyttinen`
* [ENH] add tag for inexact ``inverse_transform``-s (:pr:`5166`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] speed up ``test_probabilistic_metrics`` by explicit fixture generation instead of using forecaster fit/predict (:pr:`5115`) :user:`Ram0nB`
* [ENH] test forecastingdata downloads only on a small random subset (:pr:`5146`) :user:`fkiraly`
* [ENH] widen scope of change-conditional test execution (:pr:`5100`, :pr:`5135`, :pr:`5147`) :user:`fkiraly`
* [ENH] differential testing of ``cython`` based estimators (:pr:`5206`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] upgrade CI runners to latest stable images (:pr:`5031`) :user:`yarnabrina`
* [MNT] bound ``statsforecast<1.6.0`` due to recent failures (:pr:`5149`) :user:`fkiraly`
* [MNT] test forecastingdata downloads only on a small random subset (:pr:`5146`) :user:`fkiraly`
* [MNT] lower dep bound compatibility patch - ``binom_test`` (:pr:`5152`) :user:`fkiraly`
* [MNT] fix dependency isolation of ``DateTimeFeatures`` tests (:pr:`5154`) :user:`fkiraly`
* [MNT] move fixtures in ``test_reduce_global`` to ``pytest`` fixtures (:pr:`5157`) :user:`fkiraly`
* [MNT] move fixtures in ``test_dropna`` to ``pytest`` fixtures (:pr:`5153`) :user:`fkiraly`
* [MNT] Extra dependency specifications per component (:pr:`5136`) :user:`yarnabrina`
* [MNT] add ``numba`` to ``python`` 3.11 tests (:pr:`5179`) :user:`fkiraly`
* [MNT] autoupdate for copyright range in ``sphinx`` docs (:pr:`5212`) :user:`fkiraly`
* [MNT] move ``Pipeline`` exception from ``test_all_estimators`` to test ``_config`` (:pr:`5251`) :user:`fkiraly`
* [MNT] Update versions of pre commit hooks and fix ``E721`` issues pointed out by ``flake8`` (:pr:`5163`) :user:`yarnabrina`
* [MNT] [Dependabot](deps-dev): Update sphinx-gallery requirement from <0.14.0 to <0.15.0 (:pr:`5124`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update pandas requirement from <2.1.0,>=1.1.0 to >=1.1.0,<2.2.0 (:pr:`5183`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/checkout from 3 to 4 (:pr:`5189`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update holidays requirement from <0.32,>=0.29 to >=0.29,<0.33 (:pr:`5214`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update statsforecast requirement from <1.6,>=0.5.2 to >=0.5.2,<1.7 (:pr:`5215`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] provisions for treasurer role (:pr:`4798`) :user:`marrov`, :user:`kiraly`
* [DOC] Fix ``make_pipeline``, ``make_reduction``, ``window_summarizer`` & ``load_forecasting`` data docstrings  (:pr:`5065`) :user:`hazrulakmal`
* [DOC] minor docstring typo fixes in ``_DelegatedForecaster`` module (:pr:`5168`) :user:`fkiraly`
* [DOC] update forecasting extension template on ``predict_proba`` (:pr:`5138`) :user:`fkiraly`
* [DOC] speed-up tutorial notebooks - deep learning classifiers (:pr:`5169`) :user:`alexfilothodoros`
* [DOC] Fix rendering issues in ``ColumnEnsembleForecaster`` docstring, add ``ColumnEnsembleTransformer`` example (:pr:`5201`) :user:`benHeid`
* [DOC] installation instruction docs for learning task specific dependency sets (:pr:`5204`) :user:`fkiraly`
* [DOC] add allcontributors badges of benHeid (:pr:`5209`) :user:`benHeid`
* [DOC] fix typo in forecaster API reference (:pr:`5211`) :user:`fkiraly`
* [DOC] Fixing typos in ``installation.rst`` (:pr:`5213`) :user:`Akash190104`
* [DOC] Added examples for ``temporal_train_test_split`` docstring (:pr:`5216`) :user:`JonathanBechtel`
* [DOC] update to README badges: license, tutorials, and community further up (:pr:`5227`) :user:`fkiraly`
* [DOC] Simple edits to make ``STLForecaster`` docstring render properly (:pr:`5220`) :user:`hazrulakmal`
* [DOC] fixing ``conftest.py`` docstrings (:pr:`5228`) :user:`fkiraly`
* [DOC] clarify docstrings in ``trend.py`` (:pr:`5231`) :user:`sniafas`

Fixes
~~~~~

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] in splitters, correctly infer series frequency for datetime datatype if not given (:pr:`5009`) :user:`hazrulakmal`
* [BUG] fix ``BaseWindowSplitter`` ``get_n_split`` method for hierarchical data (:pr:`5012`) :user:`hazrulakmal`

Forecasting
^^^^^^^^^^^

* [BUG] fix check causing exception in ``ConformalIntervals`` in ``_predict`` (:pr:`5134`) :user:`fkiraly`
* [BUG] ensure forecasting tuners do not vectorize over columns (variables) (:pr:`5145`) :user:`fkiraly`, :user:`SmirnGregHM`
* [BUG] Fix tag to indicate support of exogenous features by ``NaiveForecaster`` (:pr:`5162`) :user:`yarnabrina`
* [BUG] Add missing ``return`` statement for ``y_dict`` in tests for composite forecasters (:pr:`5253`) :user:`BensHamza`
* [BUG] Fix missing ``y_train`` key in ``y_dict`` in tests for composite forecasters (:pr:`5255`) :user:`fkiraly`
* [BUG] Fix ``ForecastKnownValues`` failure on ``pd-multiindex`` (:pr:`5256`) :user:`mattiasatqubes`

Pipelines
^^^^^^^^^

* [BUG] fix missing ``Pipeline`` export in ``sktime.pipeline`` (:pr:`5232`) :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] prevent exception in ``PyODAnnotator.get_test_params`` (:pr:`5151`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] adds missing tag ``skip-inverse-transform`` to ``ColumnSelect`` (:pr:`5208`) :user:`benHeid`

Visualisations
^^^^^^^^^^^^^^

* [BUG] address ``matplotlib`` deprecation of ``label`` attribute (:pr:`5246`) :user:`benHeid`


Contributors
~~~~~~~~~~~~

:user:`Akash190104`,
:user:`Alex-JG3`,
:user:`alexfilothodoros`,
:user:`arnaujc91`,
:user:`benHeid`,
:user:`BensHamza`,
:user:`DaneLyttinen`,
:user:`fkiraly`,
:user:`hazrulakmal`,
:user:`heerme`,
:user:`lnthach`,
:user:`JonathanBechtel`,
:user:`luca-miniati`,
:user:`mattiasatqubes`,
:user:`Ram0nB`,
:user:`SmirnGregHM`,
:user:`sniafas`,
:user:`vrcarva`,
:user:`yarnabrina`

Version 0.22.0 - 2023-08-18
---------------------------

Maintenance release - dependency updates, scheduled deprecations.

For last non-maintenance content updates, see 0.21.1.

Contents
~~~~~~~~

* midpoint of change period in column naming convention for univariate probabilistic forecasts,
  in preparation for 0.23.0 - see below for details for users and developers
* scheduled 0.22.0 deprecation actions

Dependency changes
~~~~~~~~~~~~~~~~~~

* the ``deprecated`` has been removed as a core dependency of ``sktime``.
  No action is required of users
  or developers, as the package was used only for internal deprecation actions.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting - change of column naming for univariate probabilistic forecasts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

From 0.23.0, returns of forecasters' ``predict_quantiles`` and ``predict_intervals``
in the univariate case will be made consistent with the multivariate case:
the name of the uppermost (0-indexed) column level will always be the variable name.
Previously, in the univariate case, it was always ``Coverage`` or ``Quantiles``.

The transition period is managed by the ``legacy_interface`` argument of the two methods.
See the 0.21.0 changelog for further details.

In 0.22.0, the ``legacy_interface`` argument defaults have been changed to ``False``,
which ensures outputs are of the future, post-change naming convention.

Reminder of recommended action for users:

* Users should aim to upgrade dependent code to ``legacy_interface=False`` behaviour by 0.21.last,
  and to remove ``legacy_interface`` arguments after 0.22.0 and before 0.23.0.
  Users who need more time to upgrade dependent code can set ``legacy_interface=True`` until 0.22.last.

Extenders should use the new ``"pred_int:legacy_interface:testcfg"`` config field to upgrade their third party extensions,
this is as described in the 0.21.0 changelog.

Transformations
^^^^^^^^^^^^^^^

* in ``DateTimeFeatures``, the feature ``hour_of_week`` feature
  has been added to the ``"comprehensive"`` feature set.
  Users who would like to continue using the previous feature set
  should use the argument ``manual_selection`` instead.

List of PR
~~~~~~~~~~

* [MNT] ``failfast=False`` in the release workflow (:pr:`5120`) :user:`fkiraly`
* [MNT] 0.22.0 release action - deprecate ``deprecated`` in 0.21.0, remove in 0.22.0 (:pr:`4822`) :user:`fkiraly`
* [MNT] 0.22.0 deprecations and change actions (:pr:`5106`) :user:`fkiraly`


Version 0.21.1 - 2023-08-16
---------------------------

Highlights
~~~~~~~~~~

* holiday feature transformers (country, financial holidays; 1:1 interface) based on ``holidays`` (:pr:`4893`, :pr:`4909`) :user:`VyomkeshVyas`, :user:`yarnabrina`
* ``DropNA`` transformer to drop rows or columns with nan (:pr:`5049`) :user:`hliebert`
* ``ExpandingGreedySplitter`` for slicing test sets from end (:pr:`4917`) :user:`davidgilbertson`
* ``statsforecast`` interfaces: MSTL forecaster, ARCH family forecasters (:pr:`4865`, :pr:`4938`) :user:`luca-miniati`, :user:`eyjo`
* full rework of time series classification notebook (:pr:`5045`) :user:`fkiraly`
* improved developer experience - speedups for testing :user:`julia-kraus`, :user:`tarpas`, :user:`benheid`, :user:`fkiraly`, :user:`yarnabrina`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* Time series aligners now accept all ``Panel`` mtypes as input,
  from only ``df-list`` previously. This is not a breaking change.
* Time series aligners now have a tag ``"alignment_type"``, which can have values
  ``"full"`` and ``"partial"``, to distinguish between a full and partial alignment
  produced by ``get_alignment``. The tag can depend on parameters of the aligner.

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Pairwise transformers now have a tag ``"pwtrafo_type"``, which can have values
  ``"kernel"``, ``"distance"``, or ``"other"``, to allow the user to inspect
  whether the transformer is a kernel or distance transformer.
  This does not impact the interface. The tag is mainly for search and retrieval
  by the user. This also allows to check against methodological requirements
  of estimators, e.g., support vector machines requiring a kernel.
  However, as stated, this is not enforced by the base interface.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Speed-up ``deep_equals`` - lazy evaluation of costly error message string coercions (:pr:`5044`) :user:`benHeid`
* [ENH] sktime str/object aliasing registry mechanism (:pr:`5058`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] private ``split_loc`` and tag to control dispatch of ``split_series`` to ``split`` vs ``split_loc`` (:pr:`4903`) :user:`fkiraly`
* [ENH] applying forecasting metrics disregarding index - docstrings and tests (:pr:`4960`) :user:`fkiraly`
* [ENH] metrics classes - add testing parameters (:pr:`5097`) :user:`fkiraly`
* [ENH] tests and fixes for ``numpy`` weights in performance metrics (:pr:`5086`) :user:`fkiraly`
* [ENH] input checks for ``BaseBenchmark``, allow ``add_estimator`` to accept multiple estimators (:pr:`4877`) :user:`hazrulakmal`
* [ENH] tests and fixes for ``numpy`` weights in performance metrics - probabilistic metrics (:pr:`5104`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] rework data loader module, ability to specify download mirrors (:pr:`4985`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] improvements to ``_ColumnEstimator`` - refactor to reduce coupling with ``BaseForecaster`` (:pr:`4791`) :user:`fkiraly`
* [ENH] rewrite ``test_probabilistic_metrics`` using proper ``pytest`` fixtures (:pr:`4946`) :user:`julia-kraus`
* [ENH] add expanding greedy splitter (:pr:`4917`) :user:`davidgilbertson`
* [ENH] Interface ``statsforecast`` MSTL, ``statsforecast`` back-adapter (:pr:`4865`) :user:`luca-miniati`
* [ENH] contiguous ``fh`` option for ``FhPlexForecaster`` (:pr:`4926`) :user:`fkiraly`
* [ENH] ensure robustness of ``StatsForecastBackAdapter`` w.r.t. change of ``predict_interval`` return format (:pr:`4991`) :user:`fkiraly`
* [ENH] improve ``SARIMAX`` test parameter coverage (:pr:`4932`) :user:`janpipek`
* [ENH] interface to ``statsforecast`` ARCH family estimators (:pr:`4938`) :user:`eyjo`
* [ENH] add test cases for ``Croston`` and ``ExponentialSmoothing`` (:pr:`4935`) :user:`Gigi1111`
* [ENH] applying forecasting metrics disregarding index - docstrings and tests (:pr:`4960`) :user:`fkiraly`
* [ENH] alias strings for ``scoring`` argument in forecasting tuners (:pr:`5058`) :user:`fkiraly`
* [ENH] allow ``YfromX`` to take missing data (:pr:`5062`) :user:`eenticott-shell`

Parameter estimators
^^^^^^^^^^^^^^^^^^^^

* [ENH] speed up parameter fitter base class boilerplate (:pr:`5057`) :user:`fkiraly`

Probability distributions and simulators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] add length option to ``_bottom_hier_datagen`` hierarchical data generator, speed up ``ReconcilerForecaster`` doctest (:pr:`4979`) :user:`fkiraly`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [ENH] edit distance alignment algorithms from ``sktime`` native ``numba`` based aligners (:pr:`5075`) :user:`fkiraly`
* [ENH] extend ``BaseAligner.fit`` with input conversion (:pr:`5077`) :user:`fkiraly`
* [ENH] naive multiple aligners for baseline comparisons (:pr:`5076`) :user:`fkiraly`
* [ENH] tag for full/partial alignment, exact tests for full alignment output (:pr:`5080`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] full rework of time series classification notebook (:pr:`5045`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Explicit centroid init for ``TimeSeriesLloyds``, ``TimeSeriesKMeans`` and ``TimeSeriesKMedoids`` (:pr:`5001`) :user:`Alex-JG3`
* [ENH] generalized ``tslearn`` adapter and clusterer refactor (:pr:`4992`) :user:`fkiraly`
* [ENH] interface to all ``tslearn`` clusterers (:pr:`5037`) :user:`fkiraly`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] distance/kernel tag, uniformize base module (:pr:`5038`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] inverse transform for ``CosineTransformer``, tag handling for limited range of invertibility (:pr:`3671`) :user:`fkiraly`
* [ENH] Holiday indicator transformers by country or market based on ``holidays`` package (:pr:`4893`) :user:`yarnabrina`
* [ENH] ``HolidayFeatures`` transformer (:pr:`4909`) :user:`VyomkeshVyas`
* [ENH] enable use of ``TabularToSeriesAdaptor`` with feature selectors, and passing of ``y`` (:pr:`4978`) :user:`fkiraly`
* [ENH] speed up ``BaseTransformer`` checks and conversion boilerplate (:pr:`5036`) :user:`fkiraly`
* [ENH] ``DropNA`` transformer to drop rows or columns with nan (:pr:`5049`) :user:`hliebert`
* [ENH] speed up ``Lag`` transformer (:pr:`5035`) :user:`fkiraly`
* [ENH] option to remember data in ``SplitterSummarizer`` (:pr:`5070`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] speed-up test collection by improvements to ``_testing.scenarios`` (:pr:`4901`) :user:`tarpas`
* [ENH] test for more than one parameter sets per estimator (:pr:`2862`) :user:`fkiraly`
* [ENH] remove ``sklearn`` dependency in ``test_get_params`` (:pr:`5011`) :user:`fkiraly`
* [ENH] testing only estimators from modules that have changed compared to ``main`` (:pr:`5019`) :user:`fkiraly`, :user:`yarnabrina`
* [ENH] dependency and diff test switch for individual estimators to decorate non-suite tests (:pr:`5084`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] add ``statsforecast`` to the ``pandas2`` compatible dependency set (:pr:`4878`) :user:`fkiraly`
* [MNT] bound ``dask<2023.7.1`` to diagnose and remove bug #4925 from ``main`` (:pr:`4928`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update sphinx-design requirement from <0.5.0 to <0.6.0 (:pr:`4969`) :user:`dependabot[bot]`
* [MNT] speed up ``test_gscv_proba`` test (:pr:`4962`) :user:`fkiraly`
* [MNT] speed up ``test_stat`` benchmarking test (:pr:`4990`) :user:`fkiraly`
* [MNT] speed up clustering dunder test (:pr:`4982`) :user:`fkiraly`
* [MNT] speed up various tests in the forecasting module (:pr:`4963`) :user:`fkiraly`
* [MNT] speed up basic ``check_estimator`` tests (:pr:`4980`) :user:`fkiraly`
* [MNT] speed up costly redundant ``ElasticEnsemble`` classifier doctest (:pr:`4981`) :user:`fkiraly`
* [MNT] address various deprecation warnings (:pr:`5018`) :user:`fkiraly`
* [MNT] rename ``TestedMockClass`` to ``MockTestedClass`` (:pr:`5005`) :user:`fkiraly`
* [MNT] updated sphinx intersphinx links for other libraries (:pr:`5016`) :user:`yarnabrina`
* [MNT] fix duplication of ``pytest`` ``durations`` parameter in CI (:pr:`5034`) :user:`fkiraly`
* [MNT] speed up various non-suite tests (:pr:`5027`) :user:`fkiraly`
* [MNT] speed up various non-suite tests, part 2 (:pr:`5071`) :user:`fkiraly`
* [MNT] add more soft dependencies to ``show_versions`` (:pr:`5059`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] minor improvements to the dependencies guide (:pr:`4896`) :user:`fkiraly`
* [DOC] remove outdated references from transformers API (:pr:`4895`) :user:`fkiraly`
* [DOC] Installation documentation: Pip install without soft dependencies for conda environments (:pr:`4936`) :user:`Verogli`
* [DOC] clarifications to different installations in install documentation (:pr:`4937`) :user:`julia-kraus`
* [DOC] Contributors update (:pr:`4892`) :user:`fkiraly`
* [DOC] correct docstring of ``BaseForecaster.score``, reference to use of non-symmetric MAPE (:pr:`4948`) :user:`MBristle`
* [DOC] Contributors update (:pr:`4944`) :user:`fkiraly`
* [DOC] remove duplication of troubleshooting 'matches_not_found' in install instructions (:pr:`4956`) :user:`julia-kraus`
* [DOC] Contributors update (:pr:`4961`) :user:`fkiraly`
* [DOC] Resolve broken link (governance) in README.md (:pr:`4942`) :user:`eyjo`
* [ENH] in doc build, add copy clipboard button for Example sections (#5015) (:pr:`5015`) :user:`yarnabrina`
* [DOC] improve description of ``scoring`` in docstrings of tuning forecasters such as ``ForecastingGridSearchCV`` (:pr:`5022`) :user:`fkiraly`
* [DOC] API reference for time series aligners (:pr:`5074`) :user:`fkiraly`
* [DOC] Contributors update (:pr:`5010`) :user:`fkiraly`
* [DOC] improve formatting of docstring examples (:pr:`5078`) :user:`yarnabrina`
* [DOC] Contributors update (:pr:`5085`) :user:`fkiraly`
* [DOC] docstring example for ``PinballLoss`` (#5068) (:pr:`5068`) :user:`Ram0nB`
* [DOC] Contributors update (:pr:`5088`) :user:`fkiraly`

Fixes
~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] in ``craft``, fix false positive detection of ``True``, ``False`` as class names (:pr:`5066`) :user:`fkiraly`

Benchmarking, Metrics, Splitters
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] use correct arguments in ``geometric_mean_absolute_error`` (:pr:`4987`) :user:`yarnabrina`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``vectorize_est`` returning jumbled rows for row vectorization, pd.DataFrame return, if row names were not lexicographically ordered (:pr:`5110`) :user:`fkiraly`, :user:`hoesler`

Forecasting
^^^^^^^^^^^

* [BUG] clarify forecasting tuning estimators' docstrings and error messages in case of ``refit=False`` (:pr:`4945`) :user:`fkiraly`
* [BUG] fix ``ConformalIntervals`` failure if wrapped estimator supports hierarchical mtypes (:pr:`5091`, :pr:`5093`) :user:`fkiraly`

Parameter estimators
^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``PluginParamsForecaster`` in ``params: dict`` case (:pr:`4922`) :user:`fkiraly`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix missing transpose in ``AlignerDtwNumba`` (:pr:`5080`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``sklearn`` interface non-conformance for estimators in ``_proximity_forest.py``, add further test parameter sets (:pr:`3520`) :user:`Abelarm`, :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] add informative error messages for incompatible ``scitype`` in ``BaseClusterer`` (:pr:`4958`) :user:`achieveordie`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``DataConversionWarning`` in ``FeatureSelection`` (:pr:`4883`) :user:`fkiraly`
* [BUG] Fix forecaster based imputation strategy in ``Imputer`` if forecaster requires ``fh`` in ``fit`` (:pr:`4999`) :user:`MCRE-BE`
* [BUG] fix ``Differencer`` for integer index (:pr:`4984`) :user:`fkiraly`
* [BUG] Fix ``Differencer.inverse_transform`` on train data if ``na_handling=fill_zero`` (:pr:`4998`) :user:`benHeid`, :user:`MCRE-BE`
* [BUG] fix wrong logic for ``index_out="shift"`` in ``Lag`` transformer (:pr:`5069`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`Abelarm`,
:user:`achieveordie`,
:user:`Alex-JG3`,
:user:`benHeid`,
:user:`davidgilbertson`,
:user:`eenticott-shell`,
:user:`eyjo`,
:user:`fkiraly`,
:user:`Gigi1111`,
:user:`hazrulakmal`,
:user:`hliebert`,
:user:`janpipek`,
:user:`julia-kraus`,
:user:`luca-miniati`,
:user:`MBristle`,
:user:`MCRE-BE`,
:user:`Ram0nB`,
:user:`tarpas`,
:user:`Verogli`,
:user:`VyomkeshVyas`,
:user:`yarnabrina`

Version 0.21.0 - 2023-07-19
---------------------------

Maintenance release - dependency updates, scheduled deprecations.

For last non-maintenance content updates, see 0.20.1.

Contents
~~~~~~~~

* ``sktime`` is now compatible with ``sklearn 1.3.X``
* start of change in column naming convention for univariate probabilistic forecasts,
  in preparation for 0.23.0 - see below for details for users and developers
* scheduled 0.21.0 deprecation actions

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-learn`` version bounds now allow versions ``1.3.X``
* the ``deprecated`` package is deprecated as a core dependency of ``sktime``, and
  will cease to be a dependency from 0.22.0 onwards. No action is required of users
  or developers, as the package was used only for internal deprecation actions.
* ``pycatch22`` has been added back as a soft dependency, after python 3.7 EOL

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting - change of column naming for univariate probabilistic forecasts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

From 0.23.0, returns of forecasters' ``predict_quantiles`` and ``predict_intervals``
in the univariate case will be made consistent with the multivariate case:
the name of the uppermost (0-indexed) column level will always be the variable name.
Previously, in the univariate case, it was always ``Coverage`` or ``Quantiles``,
irrespective of the variable name present in ``y``, whereas in the multivariate case,
it was always the variable names present in ``y``.

The change will take place over two MINOR cycles, 0.21.X (early phase) and 0.22.X (late phase),
the union of which makes up the change period.
We explain the schedule below, for users, and then for maintainers of third party forecasters ("extenders").

Users should use a new, temporary ``legacy_interface`` argument to handle the change:

* Users - change period. The two forecaster methods ``predict_quantiles`` and ``predict_intervals``
  will have a new boolean argument, ``legacy_interface``. If ``True``, the methods
  produce returns with the current naming convention. If ``False``, the methods produce
  returns with the future, post-change naming convention.
* Users - early and late phase. In the early phase (0.21.X), the default value of ``legacy_interface``
  will be ``True``. In the late phase (0.22.X), the default value of ``legacy_interface`` will be ``False``.
  This change of default will occur in 0.22.0, and may be breaking for users who do not specify the argument.
* Users - post-deprecation. In 0.23.0, the ``legacy_interface`` argument will be removed.
  The methods will always produce returns with the future, post-change naming convention.
  This change may be breaking for users who do not remove the argument by 0.23.0.
* Appropriate deprecation warnings will be raised from 0.21.0 onwards, until 0.22.last.
* Users - recommended change actions. Users should aim to upgrade dependent code to ``legacy_interface=False`` behaviour by 0.21.last,
  and to remove ``legacy_interface`` arguments after 0.22.0 and before 0.23.0.
  Users who need more time to upgrade dependent code can set ``legacy_interface=True`` until 0.22.last.

Extenders should use the new ``"pred_int:legacy_interface:testcfg"`` config field to upgrade their third party extensions:

* Extenders - change period. The config field ``"pred_int:legacy_interface:testcfg"`` has been added
  to all descendants of the ``BaseForecaster`` class. This config controls the contract
  that the ``check_estimator`` and ``pytest`` tests check against, and can be set by ``set_config``.
* The default value of the tag is ``"auto"`` - this means that the tests will check against the current
  naming convention in the early phase (0.21.X), and against the future naming convention in the late phase (0.22.X),
  for ``_predict_quantiles`` or ``_predict_intervals`` having the standard signature, without ``legacy_interface``.
  From 0.23.0 on, the tag will have no effect.
* In the change period: if the tag is set to ``"new"``, the tests will always check against the new interface;
  if the tag is set to ``"old"``, the tests will check against the old interface, irrespective of the phase.
  From 0.23.0, the setting will have no effect and the tests will always check against the new interface.
* Extenders - recommended change actions: Extenders should aim to upgrade their third party extensions
  to ``"pred_int:legacy_interface:testcfg=new"`` behaviour by 0.21.last. Tests against late stage
  and post-deprecation behaviour can be enforced by setting ``forecaster.set_config({"pred_int:legacy_interface:testcfg": "new"})``,
  before passing it to ``check_estimator``.
  The ``set_config`` call can be removed after 0.22.0, and should be removed before 0.23.0, but will not be breaking if not removed.
* Extenders with a substantial user base of their own can, alternatively, implement and release ``_predict_quantiles`` and ``_predict_intervals``
  with a ``legacy_interface`` argument before 0.22.0, the default of which should be ``False`` from the beginning on (even in early phase).
  In this case, the ``"pred_int:legacy_interface:testcfg"`` tag should be set to ``"auto"``,
  and the tests will check both new and old behaviour. The ``legacy_interface`` argument can be removed after 0.23.0.
  This will result in the same transition experience for users of the extenders' forecasters as for users of ``sktime`` proper.


List of PR
~~~~~~~~~~

* [ENH] replace ``"Coverage"`` and ``"Quantiles"`` default variable name in univariate case with variable name (:pr:`4880`) :user:`fkiraly`, :user:`benheid`
* [BUG] 0.21.0 release bugfix - fix interaction of ``sklearn 1.3.0`` with dynamic error metic based on ``partial`` in ``test_make_scorer`` (:pr:`4915`) :user:`fkiraly`
* [MNT] xfail ``mlflow`` failure #4904 until debugged, gitignore for ``py-spy`` (:pr:`4913`) :user:`fkiraly`
* [DOC] 0.21.0 release action - update deprecation guide to reflect deprecation of use of `deprecated` (:pr:`4914`) :user:`fkiraly`
* [MNT] 0.21.0 release action - update ``sklearn`` bound to ``<1.4.0`` (:pr:`4778`) :user:`fkiraly`
* [MNT] 0.21.0 release action - add back ``pycatch22`` as a soft dependency post python 3.7 EOL (:pr:`4790`) :user:`fkiraly`

Version 0.20.1 - 2023-07-14
---------------------------

Highlights
~~~~~~~~~~

* data loader for Monash Forecasting Repository (:pr:`4826`) :user:`hazrulakmal`
* estimator crafter = string serialization/deserialization for all object/estimator blueprint specifications (:pr:`4738`) :user:`fkiraly`
* ``SkoptForecastingCV`` - hyperparameter tuning for forecasters using ``scikit-optimize`` (:pr:`4580`) :user:`hazrulakmal`
* new forecaster - ``statsmodels`` ``AutoReg`` interface (:pr:`4774`) :user:`CTFallon`, :user:`mgazian000`, :user:`JonathanBechtel`
* new forecaster - by-horizon ``FhPlexForecaster``, for different estimator/parameter per horizon (:pr:`4811`) :user:`fkiraly`
* new transformer - ``SplitterSummarizer`` to apply transformer by fold (:pr:`4759`) :user:`BensHamza`
* ``ColumnEnsembleTransformer`` - ``remainder`` argument (:pr:`4789`) :user:`fkiraly`
* new classifier and regressor - MCDCNN estimators migrated from ``sktime-dl`` (:pr:`4637`) :user:`achieveordie`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* object blueprint (specification) serialization/deserialization to string has been added.
  "blueprints" in this sense are object composites at init state, e.g., a pristine forecasting pipeline.
  All objects serialize by ``str`` coercion, e.g., ``str(my_pipeline)``, and deserialize
  via ``sktime.registry.craft : str -> object``. The deserializer ``craft`` is a pseudo-inverse
  of the serializer ``str`` for a fixed python environment, so can be used for fully reproducible
  specification storage and sharing, e.g., in reproducible science or performance benchmarking.
* further utilities ``registry.deps`` and ``registry.imports`` complement the serialization
  toolbox. In an environment with only core dependencies of ``sktime``, the utility
  ``deps : str -> list[str]`` produces a list of PEP 440 soft dependency specifiers
  required to craft the serialized object (e.g., a forecasting pipeline) which can be used
  to set up a python environment install before crafting. The utility ``imports : str -> str``
  produces a code block of all python compilable imports required to craft the serialized object.
* the tag ``python_dependencies_alias`` was added to manage estimator specific
  dependencies where the package name differs from the import name.
  See the estimator developer guide for further details.

Transformations
^^^^^^^^^^^^^^^

* the transformations base interface, i.e., estimators inheriting From
  ``BaseTransformer``, now allow ``X=None`` in ``transform`` without raising an
  exception.
  Individual transformers may now implement their own logic to deal with ``X=None``.

Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] estimator crafter aka deserialization of estimator spec from string (:pr:`4738`) :user:`fkiraly`
* [ENH] ``_HeterogenousMetaEstimator`` to accept list of tuples of any length (:pr:`4793`) :user:`fkiraly`
* [ENH] Improve handling of dependencies with alias (:pr:`4832`) :user:`hazrulakmal`
* [ENH] Add an explicit context manager during estimator dump (:pr:`4859`) :user:`achieveordie`, :user:`yarnabrina`

Benchmarking and Metrics
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] refactored ``evaluate`` routine, use splitters internally and allow for separate ``X``-split (:pr:`4861`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [ENH] data loader for Monash Forecasting Repository (:pr:`4826`) :user:`hazrulakmal`

Forecasting
^^^^^^^^^^^

* [ENH] refactoring of ``ForecastingHorizon`` to use ``Index`` based ``cutoff`` in private methods (:pr:`4463`) :user:`fkiraly`
* [ENH] ``SkoptForecastingCV`` - hyperparameter tuning using ``scikit-optimize`` (:pr:`4580`) :user:`hazrulakmal`
* [ENH] add more contract tests for ``predict_interval``, ``predict_quantiles`` (:pr:`4763`) :user:`yarnabrina`
* [ENH] ``statsmodels`` ``AutoReg`` interface (:pr:`4774`) :user:`CTFallon`, :user:`mgazian000`, :user:`JonathanBechtel`
* [ENH] remove private defaults in forecasting module (:pr:`4810`) :user:`fkiraly`
* [ENH] by-horizon forecaster, for different estimator/parameter per horizon (:pr:`4811`) :user:`fkiraly`
* [ENH] splitter that replicates ``loc`` of another splitter (:pr:`4851`) :user:`fkiraly`
* [ENH] test-plus-train splitter compositor (:pr:`4862`) :user:`fkiraly`
* [ENH] set ``ForecastX`` missing data handling tag to ``True`` to properly cope with future unknown variables (:pr:`4876`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ensure ``BaggingClassifier`` can be used as univariate-to-multivariate compositor (:pr:`4788`) :user:`fkiraly`
* [ENH] migrate MCDCNN classifier, regressor, network from ``sktime-dl`` (:pr:`4637`) :user:`achieveordie`
* [ENH] in ``CNNNetwork``, add options to control ``padding`` and ``filter_size`` logic (:pr:`4784`) :user:`alan191006`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] migrate MCDCNN classifier, regressor, network from ``sktime-dl`` (:pr:`4637`) :user:`achieveordie`

Transformations
^^^^^^^^^^^^^^^

* [ENH] allow ``X=None`` in ``BaseTransformer.transform`` (:pr:`4112`) :user:`fkiraly`
* [ENH] Add ``hour_of_week`` option to ``DateTimeFeatures`` transformer (:pr:`4724`) :user:`VyomkeshVyas`
* [ENH] ``ColumnEnsembleTransformer`` - ``remainder`` argument (:pr:`4789`) :user:`fkiraly`
* [ENH] ``SplitterSummarizer`` transformer to apply transformer by fold (:pr:`4759`) :user:`BensHamza`

Visualisations
^^^^^^^^^^^^^^

* [ENH] remove assumption about column names from ``plot_series`` / ``plot_interval`` (:pr:`4779`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Temporarily skip all DL Estimators (:pr:`4760`) :user:`achieveordie`
* [MNT] remove verbose flag on windows CI (:pr:`4761`) :user:`fkiraly`
* [MNT] address deprecation of ``sklearn`` ``if_delegate_has_method`` in 1.3 (:pr:`4764`) :user:`fkiraly`
* [MNT] bound ``tslearn<0.6.0`` due to bad dependency handling and massive imports (:pr:`4819`) :user:`fkiraly`
* [MNT] ensure CI for python 3.8-3.10 runs on ``pandas 2`` (:pr:`4795`) :user:`fkiraly`
* [MNT] also restrict ``tslearn`` on the ``pandas 2`` testing dependency set (:pr:`4825`) :user:`fkiraly`
* [MNT] clean-up of ``CODEOWNERS`` (:pr:`4782`) :user:`fkiraly`
* [MNT] skip failing ``test_transform_and_smooth_fp`` on ``main`` (:pr:`4836`) :user:`fkiraly`
* [MNT] unpin ``sphinx`` and plugins, with defensive upper bounds (:pr:`4823`) :user:`fkiraly`
* [MNT] Dependabot Setup (:pr:`4852`) :user:`yarnabrina`
* [MNT] update readthedocs env to python 3.11 and ubuntu 22.04 (:pr:`4821`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Bump actions/download-artifact from 2 to 3 (:pr:`4854`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump styfle/cancel-workflow-action from 0.9.1 to 0.11.0 (:pr:`4855`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/upload-artifact from 2 to 3 (:pr:`4856`) :user:`dependabot[bot]`
* [MNT] fix remaining ``sklearn 1.3.0`` compatibility issues (:pr:`4860`) :user:`fkiraly`, :user:`hazrulakmal`
* [MNT] remove forgotten ``deprecated`` import from 0.13.0 (:pr:`4824`) :user:`fkiraly`
* [MNT] Extend softdep error message tests support for packages with version specifier and alias (:pr:`4867`) :user:`hazrulakmal`, :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] Update Get Started docs, add regression vignette (:pr:`4216`) :user:`GargiChakraverty-yb`
* [DOC] adds a banner for non-latest branches in read-the-docs (:pr:`4681`) :user:`yarnabrina`
* [DOC] greatly simplified forecaster and transformer extension templates (:pr:`4729`) :user:`fkiraly`
* [DOC] Added examples to docstrings for K-Means and K-Medoids (:pr:`4736`) :user:`CTFallon`
* [DOC] Improvements to formulations in the README  (:pr:`4757`) :user:`mswat5`
* [DOC] testing guide: add ellipsis flag to doctest command (:pr:`4768`) :user:`mdsaad2305`
* [DOC] Examples added to docstrings for Time Series Forest Regressor and Dummy Regressor (:pr:`4775`) :user:`mgazian000`
* [DOC] add missing metrics to API reference (:pr:`4813`) :user:`fkiraly`
* [DOC] update date/year in LICENSE and readthedocs license constant (:pr:`4816`) :user:`fkiraly`, :user:`yarnabrina`
* [DOC] improved guide for soft dependencies (:pr:`4831`) :user:`fkiraly`
* [DOC] sort slightly disordered forecasting API reference (:pr:`4815`) :user:`fkiraly`
* [DOC] fix ``ColumnSelect`` typos in documentation (:pr:`4800`) :user:`fkiraly`
* [DOC] minor improvements to forecasting and transformer extension templates (:pr:`4828`) :user:`fkiraly`

Fixes
~~~~~

Benchmarking and Metrics
^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] allow unused parameters in metric when using ``make_forecasting_scorer`` (:pr:`4833`) :user:`fkiraly`
* [BUG] fix ``evaluate`` utility for case where ``y`` and ``X`` are not equal length (:pr:`4861`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Add temporary fix to ``_BaseWindowForecaster`` to handle simultaneous in and out-of-sample forecasts (:pr:`4812`) :user:`felipeangelimvieira`
* [BUG] fix for ``make_reduction`` with unequal panels time index for ``global`` pooling (:pr:`4644`) :user:`kbpk`
* [BUG] allows probabilistic predictions in ``DynamicFactor`` in presence of exogenous variables by (:pr:`4758`) :user:`yarnabrina`
* [BUG] Fix ``predict_residuals`` internal data type conversion (:pr:`4772`) :user:`fkiraly`, :user:`benHeid`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``BoxCoxTransformer`` failure after ``scipy`` 1.11.0 (:pr:`4770`) :user:`fkiraly`
* [BUG] ``ColumnEnsembleTransformer`` - bugfixing broken logic (:pr:`4789`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [BUG] fix sporadic failures in ``utils.plotting`` tests - set the ``matplotlib``
  backend to ``agg`` to avoid that a GUI is triggered (:pr:`4781`) :user:`benHeid`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`alan191006`,
:user:`benHeid`,
:user:`BensHamza`,
:user:`CTFallon`,
:user:`felipeangelimvieira`,
:user:`fkiraly`,
:user:`GargiChakraverty-yb`,
:user:`hazrulakmal`,
:user:`JonathanBechtel`,
:user:`kbpk`,
:user:`mdsaad2305`,
:user:`mgazian000`,
:user:`mswat5`,
:user:`VyomkeshVyas`,
:user:`yarnabrina`


Version 0.20.0 - 2023-06-21
---------------------------

Maintenance release - python 3.7 end-of-life maintenance update,
scheduled deprecations.

For last non-maintenance content updates, see 0.19.2 and 0.19.1.

Contents
~~~~~~~~

* python 3.7 is no longer supported by ``sktime``, as python 3.7 end-of-life is
  imminent (June 27), with ``sktime`` dependencies already having dropped support.
* pre-commit and coding style upgrades (3.8 plus)
* scheduled 0.20.0 deprecation actions

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numpy`` version bounds now allow versions ``1.25.X``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Python 3.7 end-of-life
^^^^^^^^^^^^^^^^^^^^^^

``sktime`` no longer supports python 3.7 with ``sktime`` 0.20.0 and later.

python reaches end-of-life on Jun 27, 2023, and core dependencies of ``sktime``
have already dropped support for python 3.7 with their most recent versions
(e.g., ``scikit-learn``).

Time Series Classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

``ComposableTimeSeriesClassifier`` and ``WeightedEnsembleClassifier``
have finished their move to ``classification.ensemble``, they are no longer
importable in their original locations.

List of PR
~~~~~~~~~~

* [MNT] 0.20.0 deprecation actions (:pr:`4733`) :user:`fkiraly`
* [MNT] 0.20.0 release action - remove python 3.7 support (:pr:`4717`) :user:`fkiraly`
* [MNT] 0.20.0 release action - increase ``scikit-base`` bound to ``<0.6.0`` (:pr:`4735`) :user:`fkiraly`
* [MNT] 0.20.0 release action - support for ``numpy 1.25`` (:pr:`4720`) :user:`jorenham`
* [MNT] 0.20.0 release action - remove initial utf comments in all python modules which are unnecessary in python 3 (:pr:`4725`) :user:`yarnabrina`
* [MNT] 0.20.0 release action - upgrade to coding style of python 3.8 and above using ``pyupgrade`` (:pr:`4726`) :user:`yarnabrina`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`jorenham`,
:user:`yarnabrina`


Version 0.19.2 - 2023-06-19
---------------------------

Highlights
~~~~~~~~~~

* ``statsforecast`` ``AutoETS`` and ``AutoCES`` interfaces (:pr:`4648`, :pr:`4649`) :user:`yarnabrina`
* developer guide on remote setup of test suite (:pr:`4689`) :user:`fkiraly`
* update to all pre-commit hook versions, corresponding changes throughout the code base (:pr:`4680`) :user:`yarnabrina`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

* ``ForecastingHorizon`` and forecasters' ``fit``, ``predict`` now support ``range``
  as input. Caveat: ``range(n)`` starts at ``0`` and ends at ``n-1``.
  For an ``n``-step-ahead forecast, including all ``n`` integer steps in the horizon, pass ``range(1, n+1)``.

Enhancements
~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* [ENH] ``statsforecast`` ``AutoETS`` direct interface estimator (:pr:`4648`) :user:`yarnabrina`
* [ENH] ``statsforecast`` ``AutoCES`` direct interface estimator (:pr:`4649`) :user:`yarnabrina`
* [ENH] improved ``BaseForecaster`` exception messages, with reference to ``self`` class name (:pr:`4699`) :user:`fkiraly`
* [ENH] support passing horizons as ``range`` object in ``ForecastingHorizon`` and in ``fit`` and ``predict`` methods (:pr:`4716`) :user:`yarnabrina`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] migrate ``ResNetRegressor`` from ``sktime-dl`` (:pr:`4638`) :user:`achieveordie`

Documentation
~~~~~~~~~~~~~

* [DOC] correct accidental duplication of 0.19.0 changelog (:pr:`4662`) :user:`fkiraly`
* [DOC] developer guide on remote setup of test suite (:pr:`4689`) :user:`fkiraly`
* [DOC] User registration link on documentation landing page (:pr:`4675`) :user:`fkiraly`
* [DOC] correct some failing doctests (:pr:`4679`) :user:`mdsaad2305`

Maintenance
~~~~~~~~~~~

* [MNT] resolve pre-commit issues on ``main`` (:pr:`4673`) :user:`yarnabrina`
* [MNT] except some DL and ``numba`` based estimators from tests to prevent memory overload (:pr:`4682`) :user:`fkiraly`
* [MNT] remove private imports from ``sklearn`` - ``set_random_state`` (:pr:`4672`) :user:`fkiraly`
* [MNT] update pre-commit hook versions and corresponding changes (:pr:`4680`) :user:`yarnabrina`
* [MNT] add ``skbase`` to default package version display of ``show_versions`` (:pr:`4694`) :user:`fkiraly`
* [MNT] reduce CI test log verbosity (:pr:`4715`) :user:`fkiraly`
* [MNT] remove python 3.7 tests from CI (:pr:`4722`) :user:`fkiraly`

Fixes
~~~~~

BaseObject
^^^^^^^^^^

* [BUG] fix ``clone`` / ``set_params`` with nested ``sklearn`` objects (:pr:`4707`) :user:`fkiraly`, :user:`hazrulakmal`

Benchmarking
^^^^^^^^^^^^

* [BUG] bugfix for ``no-update_params`` strategy in ``evaluate`` (:pr:`4686`) :user:`hazrulakmal`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix dead source link for UEA datasets (:pr:`4705`) :user:`fkiraly`
* [BUG] remove ``IOError`` dataset from TSC data registry (:pr:`4711`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix conversion from ``pd-multiindex`` to ``df-list`` if not all index levels are present (:pr:`4693`) :user:`fkiraly`
* [BUG] Fix ``vectorize_est`` returning jumbled columns for column vectorization, ``pd.DataFrame`` return, if column names were not lexicographically ordered (:pr:`4684`) :user:`fkiraly`, :user:`hoesler`

Forecasting
^^^^^^^^^^^

* [BUG] correct ``ForecastX`` behaviour in case of multivariate ``y`` (:pr:`4719`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`fkiraly`,
:user:`hazrulakmal`,
:user:`hoesler`,
:user:`mdsaad2305`,
:user:`yarnabrina`


Version 0.19.1 - 2023-05-30
---------------------------

Maintenance release - scheduled ``pandas`` dependency updates, scheduled deprecations.

For last non-maintenance content update, see 0.18.1.

Contents
~~~~~~~~

* ``pandas 2`` is now fully supported.
  All ``sktime`` native functionality remains compatible with ``pandas 1``, ``>=1.1.0``.
* scheduled deprecation of ``tensorflow`` based probability interface.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``pandas`` version bounds now allow versions ``2.0.X`` in addition to
  currently supported ``pandas 1`` versions.
  This concludes the interim period for experimental support and
  begins full support for ``pandas 2``, with aim to support any ``pandas 2`` version.
* ``tensorflow-probability`` is no longer a dependency or soft dependency,
  it has also been removed from all dependency sets (including ``dl``)

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Python 3.7 end-of-life
^^^^^^^^^^^^^^^^^^^^^^

Python 3.7 reaches end-of-life on Jun 27, 2023, and core dependencies of ``sktime``
have already dropped support for python 3.7 with their most recent versions
(e.g., ``scikit-learn``).

``sktime`` will drop support for python 3.7 with 0.20.0, or the first minor release
after Jun 27, 2023, whichever is later.

Dependencies
^^^^^^^^^^^^

* ``tensorflow-probability`` is no longer a dependency or soft dependency,
  it has also been removed from all dependency sets (including ``dl``)

Forecasting
^^^^^^^^^^^

* The ``legacy_interface`` argument has been removed from
  forecasters' ``predict_proba``. The method now always returns a ``BaseDistribution``
  object, in line with prior default behaviour, i.e., ``legacy_interface=False``.

List of PR
~~~~~~~~~~

* [MNT] 0.19.0 change action - relax ``pandas`` bound to ``<2.1.0`` (:pr:`4429`) :user:`fkiraly`
* [MNT] 0.19.0 release action - tests for both ``pandas 1`` and ``pandas 2`` (:pr:`4622`) :user:`fkiraly`
* [MNT] 0.19.0 deprecations and changes (:pr:`4646`) :user:`fkiraly`


Version 0.19.0
--------------

Skipped for maintenance purposes, should not be used.
(yanked from pypi)


Version 0.18.1 - 2023-05-22
---------------------------

Highlights
~~~~~~~~~~

* ``sktime`` now has a generic adapter class to ``statsforecast`` (:pr:`4539`, :pr:`4629`) :user:`yarnabrina`
* ``statsforecast`` ``AutoTheta`` was added with direct interface using this, more to follow (:pr:`4539`) :user:`yarnabrina`
* the time series alignment module has been updated: extension template for aligners (:pr:`4613`),
  ``numba`` based alignment paths are availableas ``sktime`` aligners (:pr:`4620`) :user:`fkiraly`
* the forecasting benchmarking framework now allows to pass multiple metrics (:pr:`4586`) :user:`hazrulakmal`
* new time series classifiers: bagging, MACNN, RNN (:pr:`4185`, :pr:`4533`, :pr:`4636`) :user:`ArushikaBansal`, :user:`fkiraly`, :user:`achieveordie`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* specification of default sample sizes for Monte Carlo approximations now
  use the ``scikit-base`` config system
* a ``quantile`` method was added, which returns a table of quantiles in
  the same format as ``BaseForecaster.predict_quantiles`` return quantile forecasts
* a ``ppf`` method was added for returning quantiles

Enhancements
~~~~~~~~~~~~

Benchmarking
^^^^^^^^^^^^

* [ENH] Clearer error message on fitting fail of ``evaluate`` (:pr:`4545`) :user:`fkiraly`
* [ENH] Extend forecasting benchmarking framework to multiple metrics, add test coverage (:pr:`4586`) :user:`hazrulakmal`

Forecasting
^^^^^^^^^^^

* [ENH] ``statsforecast`` ``AutoTheta`` direct interface estimator (:pr:`4539`) :user:`yarnabrina`
* [ENH] remove warning for length 1 forecasting pipelines (:pr:`4546`) :user:`fkiraly`
* [ENH] simple tabular prediction reduction for forecasting (:pr:`4564`) :user:`fkiraly`
* [ENH] rewrite of ``_StatsForecastAdapter`` in a generic way to support other models than ``AutoARIMA`` (:pr:`4629`) :user:`yarnabrina`

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] move probability distribution statistic approximation sample sizes to config interface (:pr:`4561`) :user:`fkiraly`
* [ENH] add more test parameter sets to ``AutoETS`` (:pr:`4588`) :user:`fkiraly`
* [ENH] improving ``BaseDistribution`` defaulting, and add test coverage (:pr:`4583`) :user:`fkiraly`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [ENH] full test suite for time series aligners (:pr:`4614`) :user:`fkiraly`
* [ENH] ``numba`` alignment paths as ``sktime`` aligners (:pr:`4620`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] `SimpleRNN` DL time series regressor, migrated from ``sktime-dl`` (:pr:`4185`) :user:`ArushikaBansal`
* [ENH] move classification ensembles to ``classification.ensembles`` (:pr:`4532`) :user:`fkiraly`
* [ENH] better documentation and test coverage for custom estimators and parameters in ``DrCIF`` (:pr:`4621`) :user:`Taise228`
* [ENH] Add MACNN classifier and network (:pr:`4636`) :user:`achieveordie`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] independent distance and multivariate aggregated kernel wrapper (:pr:`4598`) :user:`fkiraly`
* [ENH] variable subsetting dunder for distances and kernels (:pr:`4596`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] remove unnecessary conversion in ``TSFreshFeatureExtractor`` (:pr:`4571`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] replace ``joblib.hash`` with ``deep_equals`` in ``test_fit_does_not_overwrite_hyper_params`` for ``pandas`` based parameters (:pr:`4538`) :user:`fkiraly`
* [ENH] added ``msg`` argument in ``check_estimator`` (:pr:`4552`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] add silent dependencies to core dependency set (:pr:`4551`) :user:`fkiraly`
* [MNT] bound ``tensorflow-probability`` to ``<0.20.0`` (:pr:`4567`) :user:`fkiraly`
* [MNT] changing ``Union[int | float]`` to float as per issue #4379 (:pr:`4575`) :user:`mdsaad2305`
* [MNT] remove remaining soft dependency related module import warnings (:pr:`4554`) :user:`fkiraly`
* [MNT] ``pytest`` isolation in ``check_estimator`` (:pr:`4552`) :user:`fkiraly`
* [MNT] remove remaining soft dependency related module import warnings (:pr:`4554`) :user:`fkiraly`
* [MNT] temporary bound ``holidays`` to avoid error in ``Prophet``, later reverted (:pr:`4594`, :pr:`4600`) :user:`fkiraly`, :user:`yarnabrina`
* [MNT] remove ``tsfresh`` python version bounds from estimators (:pr:`4573`) :user:`fkiraly`
* [MNT] excepting ``FCNClassifier`` from CI to prevent memouts until bugfix (:pr:`4616`) :user:`fkiraly`
* [MNT] address ``kulsinski`` deprecation in ``scipy`` (:pr:`4618`) :user:`fkiraly`
* [MNT] remove forgotten ``legacy_interface`` reference from ``check_is_scitype`` docstring (:pr:`4630`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] fix typos in ``DynamicFactor`` docstrings (:pr:`4523`) :user:`kbpk`
* [DOC] improved docstrings in distances/kernels module (:pr:`4526`) :user:`fkiraly`
* [DOC] adds sktime internship link on the docs page (:pr:`4559`) :user:`fkiraly`
* [DOC] Improve Docstring for MAPE Metrics (:pr:`4563`) :user:`hazrulakmal`
* [DOC] Update link in minirocket.ipynb (:pr:`4577`) :user:`panozzaj`
* [DOC] additional glossary terms (:pr:`4556`) :user:`sanjayk0508`
* [DOC] fix warnings in make sphinx - language (``conf.py``) and ``dists_kernels.rst`` wrong imports (:pr:`4593`) :user:`mdsaad2305`
* [DOC] Add SVG version of the sktime logo (:pr:`4604`) :user:`marrov`
* [DOC] change logos to vector graphic ``png`` (:pr:`4605`) :user:`fkiraly`
* [DOC] change ``sktime`` logos to vector graphic ``svg`` (:pr:`4606`) :user:`fkiraly`
* [DOC] Remove white fill from ``svg`` and ``png`` ``sktime`` logos (:pr:`4607`) :user:`fkiraly`
* [DOC] ``AutoETS`` docstring - clarify conditional ignore of parameters dependent on ``auto`` (:pr:`4597`) :user:`luca-miniati`
* [DOC] correcting module path in ``dists_kernels.rst`` (:pr:`4625`) :user:`mdsaad2305`
* [DOC] Contributors update (:pr:`4609`) :user:`fkiraly`
* [DOC] updated ``PULL_REQUEST_TEMPLATE.md`` (:pr:`4599`) :user:`fkiraly`
* [DOC] docstring for ``SimpleRNNClassifier`` (:pr:`4572`) :user:`wasup-yash`
* [DOC] Contributors update (:pr:`4640`) :user:`fkiraly`
* [DOC] update to team/roles page (:pr:`4641`) :user:`fkiraly`
* [DOC] add examples for loading data from common tabular csv formats (:pr:`4612`) :user:`TonyZhangkz`
* [DOC] extension template for sequence aligners (:pr:`4613`) :user:`fkiraly`
* [DOC] fix minor issues in coding standards guide (:pr:`4619`) :user:`fkiraly`
* [DOC] remove forgotten ``legacy_interface`` reference from ``check_is_scitype`` docstring (:pr:`4630`) :user:`fkiraly`
* [DOC] adding doctest guide to the testing documentation (:pr:`4634`) :user:`mdsaad2305`

Fixes
~~~~~

BaseObject, BaseEstimator
^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix for ``get_fitted_params`` in ``_HeterogenousMetaEstimator`` (:pr:`4633`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] corrected default logic for ``_predict_interval`` in case ``_predict_quantiles`` is not implemented but ``_predict_proba`` is (:pr:`4529`) :user:`fkiraly`
* [BUG] ``RecursiveReductionForecaster`` pandas 2 fix (:pr:`4568`) :user:`fkiraly`
* [BUG] in ``_StatsModelsAdapter``, avoid passing ``exog`` to ``get_prediction`` of ``statsmodels`` in ``_predict_interval`` if parameter is not supported (:pr:`4589`) :user:`yarnabrina`
* [BUG] fix incorrect sorting of ``n_best_forecasters_`` in ``BaseGridCV`` if metric's ``lower_is_better`` is ``False`` (:pr:`4590`) :user:`hazrulakmal`

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix error messages in ``BaseDistribution`` if default methods are not implemented (:pr:`4628`) :user:`fkiraly`
* [BUG] fix wrong ``alpha`` sorting in ``BaseDistribution`` ``quantile`` return (:pr:`4631`) :user:`fkiraly`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix input check error message in ``BasePairwiseTransformerPanel``  (:pr:`4499`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^
* [BUG] fix broken RNN classifier (:pr:`4531`) :user:`achieveordie`
* [BUG] fix bug from clash between ``ABC`` inheritance and RNN ``fit`` override (:pr:`4527`) :user:`achieveordie` :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix broken RNN regressor (:pr:`4531`) :user:`achieveordie`
* [BUG] fix bug from clash between ``ABC`` inheritance and RNN ``fit`` override (:pr:`4527`) :user:`achieveordie` :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix informative error message on ``y`` input type check in ``BaseTransformer`` (:pr:`4525`) :user:`fkiraly`
* [BUG] fix incorrect values returned by ``DateTimeFeatures`` ``'month_of_quarter'`` feature (:pr:`4542`) :user:`fkiraly`
* [BUG] Fixes incorrect window indexing in ``HampelFilter`` (:pr:`4560`) :user:`antonioramos1`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`antonioramos1`,
:user:`ArushikaBansal`,
:user:`fkiraly`,
:user:`hazrulakmal`,
:user:`kbpk`,
:user:`luca-miniati`,
:user:`marrov`,
:user:`mdsaad2305`,
:user:`panozzaj`,
:user:`sanjayk0508`,
:user:`Taise228`,
:user:`TonyZhangkz`,
:user:`wasup-yash`,
:user:`yarnabrina`


Version 0.18.0 - 2023-04-28
---------------------------

Maintenance release - scheduled ``numba``, ``scikit-base``, ``pandas`` dependency updates,
scheduled deprecations.

For last non-maintenance content update, see 0.17.2.

Contents
~~~~~~~~

* ``numba`` has been changed to be a soft dependency. All ``numba`` based estimators
  continue working unchanged, but require explicit ``numba`` installation.
* the base module of ``sktime`` has been factored out to ``scikit-base``,
  the abstract base layer for ``scikit-learn`` like packages maintained by ``sktime``
* ``pandas 2`` support continues in testing/experimental period until 0.18.last.
  All ``sktime`` native functionality is ``pandas 2`` compatible, the transition period
  allows testing of deployments and custom extensions.
  See instructions below for upgrading dependent code to ``pandas 2``, or remaining on ``pandas 1``.
* scheduled deprecation of ``tensorflow`` based probability interface and ``VectorizedDF`` methods.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numba`` is no longer a core dependency, it has changed to soft dependency
* ``scikit-base`` is a new core dependency

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Dependencies
^^^^^^^^^^^^

* ``numba`` has changed from core dependency to soft dependency in ``sktime 0.18.0``.
  To ensure functioning of setups of ``sktime`` code dependent on ``numba`` based estimators
  going forward, ensure to install ``numba`` in the environment explicitly,
  or install the ``all_extras`` soft dependency set which will continue to contain ``numba``.
  Besides this, ``numba`` dependent estimators will function identically as before.
* ``sktime``'s base module has moved to a new core dependency, ``scikit-base``, from ``sktime 0.18.0``.
  This will not impact functionality or imports directly from ``sktime``, or any usage.
* ``tensorflow-probability`` will cease to be a soft dependency from 0.19.0,
  as the only dependency locus (forecasters' old ``predict_proba`` return type)
  is being deprecated.

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``VectorizedDF.get_iloc_indexer`` was removed.
  Developers and users should use ``iter``, ``__iter__``, or ``get_iter_indices`` instead.

Forecasting
^^^^^^^^^^^

* forecasters' ``predict_proba`` now by default returns a ``BaseDistribution``.
  The old ``tensorflow-probability`` based return from pre-0.17.0 can still be obtained
  by setting the argument ``legacy_interface=False`` in ``predict_proba``.
  This is useful for handling deprecation.
* from 0.19.0, the ``legacy_interface`` argument will be removed from ``predict_proba``,
  together with the option to return ``tensorflow-probability`` based returns.

``pandas 2`` upgrade and testing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* support for ``pandas 2`` is being introduced gradually:

  * experimental support period until 0.19.0 (all 0.17.X and 0.18.X versions)
  * full support from 0.19.0 (0.19.0, 0.19.X and onwards)

* in the experimental period (0.17.1-0.18.last):

  * ``sktime`` will have a dependency bound of ``pandas<2.0.0``
  * ``sktime`` will aim to be compatible with ``pandas 2.0.X`` as well as ``pandas 1, >=1.1.0``,
  * ``sktime`` can be run and tested with ``pandas 2.0.X`` by force-installing ``pandas 2.0.X``
  * estimators can be tested for ``pandas 2`` compatibility via ``check_estimator`` under force-installed ``pandas 2.0.X``
  * reports on compatibility issues are appreciated in :issue:`4426` (direct input or link from)

* in the full support period (0.19.0-onwards):

  * ``sktime`` requirements will allow ``pandas 2.0.X`` and extend support with ``pandas`` releases
  * ``sktime`` will aim to be compatible with ``pandas 2`` (any version), as well as ``pandas 1, >=1.1.0``
  * users choose their preferred ``pandas`` version by requirements on their downstream environment
  * the bug and issue trackers should be used as normal

List of PR
~~~~~~~~~~

* [MNT] 0.18.0 change action - ``numba`` as soft dependency (:pr:`3843`) :user:`fkiraly`
* [MNT] 0.18.0 deprecation actions (:pr:`4510`) :user:`fkiraly`
* [MNT] ensure ``predict_proba`` calls in ``mlflow`` forecasting interface explicitly call ``legacy_interface`` (:pr:`4514`) :user:`fkiraly`
* [MNT] ``skbase`` refactor - part 1: ``BaseObject`` and package dependencies (:pr:`3151`) :user:`fkiraly`
* [MNT] ``skbase`` refactor - part 2: ``all_estimators`` lookup (:pr:`3777`) :user:`fkiraly`
* [ENH] ``quantile`` method for distributions, default implementation of forecaster ``predict_quantiles`` if ``predict_proba`` is present (:pr:`4513`) :user:`fkiraly`
* [ENH] add test for ``all_estimators`` tag filter (:pr:`4512`) :user:`fkiraly`


Version 0.17.2 - 2023-04-24
---------------------------

Highlights
~~~~~~~~~~

* the transformers and pipelines tutorial from pydata global 2022 is now available in ``sktime``, see `examples <https://mybinder.org/v2/gh/sktime/sktime/main?filepath=examples>`_ (:pr:`4381`) :user:`dashapetr`
* probabilistic prediction functionality for ``SARIMAX`` (:pr:`4439`) :user:`yarnabrina`
* ``InceptionTime`` classifier from ``sktime-dl`` migrated (:pr:`3003`) :user:`tobiasweede`
* ``SplitterBootstrapTransformer`` for booststrapping based on any splitter (:pr:`4455`) :user:`fkiraly`
* ``IxToX`` transformer that creates features from time index or hierarchy label (:pr:`4416`) :user:`fkiraly`
* many bugfixes to probabilistic forecasting interfaces - ``BaggingForecaster``, ``BATS``, ``TBATS``, ``DynamicFactor``, ``VECM``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* all forecasters (``Baseforecaster`` descendants) now have the following new tags:

  * ``capability:insample``, boolean, indicating whether the classifier can make
    in-sample forecasts.
  * ``capability:pred_int:insample``, boolean, indicating whether the classifier can make
    probabilistic in-sample forecasts, e.g., prediction intervals in-sample.

* all forecasters are now tested for interface conformance for interval forecasts,
  in-sample (based on the above tags) and out-of-sample, via ``check_estimator``

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* all time series classifiers (``BaseClassifier`` descendants) now have a tag
  ``capability:predict_proba``. This indicates whether the classifier implements a
  non-default (non-delta-mass) probabilistic classification functionality.

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] allow inclusive/exclusive bounds in ``get_slice`` (:pr:`4483`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] Adds ``_predict_interval`` to ``SARIMAX`` to support ``predict_interval`` and ``predict_quantiles`` (:pr:`4439`) :user:`yarnabrina`
* [ENH] shift ``ForecastingHorizon``-``BaseForecaster`` ``cutoff`` interface to rely on public point (:pr:`4456`) :user:`fkiraly`
* [ENH] testing in-sample forecasting - replace try/except in ``test_predict_time_index`` by tag and tag dependent contract (:pr:`4476`) :user:`fkiraly`
* [ENH] remove monotonicity requirement from quantile prediction contract (:pr:`4480`) :user:`fkiraly`
* [ENH] remove superfluous implementation checks in ``_predict_interval`` and ``_predict_quantiles`` of ``BaseForecaster`` (:pr:`4481`) :user:`yarnabrina`
* [ENH] seasonal tabulation utility (:pr:`4490`) :user:`fkiraly`, :user:`marrov`
* [ENH] testing all forecasters ``predict_quantiles``, ``predict_interval`` in-sample (:pr:`4470`) :user:`fkiraly`
* [ENH] performant re-implementation of ``NaiveForecaster`` - ``"last"`` strategy (:pr:`4461`) :user:`fkiraly`
* [ENH] adds ``_predict_interval`` in ``_StatsModelsAdapter`` and inherits in other estimator to reduce code duplication (:pr:`4465`) :user:`yarnabrina`
* [ENH] in ``ForecastingHorizon``, refactor ``to_absolute().to_pandas()`` calls to a method (:pr:`4464`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``predict_proba`` capability tag for classifiers (:pr:`4012`) :user:`fkiraly`
* [ENH] migrate ``InceptionTime`` classifier and example (from ``sktime-dl``) (:pr:`3003`) :user:`tobiasweede`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

Transformations
^^^^^^^^^^^^^^^

* [ENH] ``IxToX`` transformer that creates features from time index or hierarchy label (:pr:`4416`) :user:`fkiraly`
* [ENH] ``SplitterBootstrapTransformer`` for booststrapping based on any splitter (:pr:`4455`) :user:`fkiraly`
* [ENH] transformer compositor to apply by panel or instance (:pr:`4477`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] improved ``_make_series`` utility and docstring (:pr:`4487`) :user:`fkiraly`
* [ENH] remove calls to ``return_numpy`` arg in ``_make_series`` (:pr:`4488`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Changed line endings of ``ElectricDevices.csv`` and ``GunPoint.csv`` from ``CRLF`` to ``LF`` (:pr:`4452`) :user:`yarnabrina`
* [MNT] ensure all elements in test matrix complete runs (:pr:`4472`) :user:`fkiraly`
* [MNT] add ``InceptionTimeClassifier`` and ``LSTMFCNClassifier`` as direct module export (:pr:`4484`) :user:`fkiraly`
* [MNT] address some warnings and deprecation messages from dependencies (:pr:`4486`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] Fix error in ``MiniRocket`` example code - wrong transformer (:pr:`4497`) :user:`doncarlos999`
* [DOC] add ``InceptionTimeClassifier`` and ``LSTMFCNClassifier`` to API docs (:pr:`4484`) :user:`fkiraly`
* [DOC] fix typo in cython interface reference, ``MySQM`` -> ``MrSQM`` (:pr:`4493`) :user:`fkiraly`
* [DOC] move content from pydata global 2022 (transformers, pipelines tutorial) to sktime main repo (:pr:`4381`) :user:`dashapetr`
* [DOC] improvements to description of ``sktime`` on the readthedocs landing page (:pr:`4444`) :user:`howdy07`

Fixes
~~~~~

Forecasting
^^^^^^^^^^^

* [BUG] fix ``pandas`` write error in probabilistic forecasts of ``BaggingForecaster`` (:pr:`4478`) :user:`fkiraly`
* [BUG] fix ``predict_quantiles`` in ``_PmdArimaAdapter`` and ``_StatsForecastAdapter`` post 0.17.1 (:pr:`4469`) :user:`fkiraly`
* [BUG] ``ForecastingHorizon`` constructor - override erroneously inferred ``freq`` attribute from regular ``DatetimeIndex`` based horizon (:pr:`4466`) :user:`fkiraly`, :user:`yarnabrina`
* [BUG] fix broken ``DynamicFactor._predict_interval`` (:pr:`4479`) :user:`fkiraly`
* [BUG] fix ``pmdarima`` interfaces breaking for ``X`` containing more indices than forecasting horizon (:pr:`3667`) :user:`fkiraly`, :user:`SzymonStolarski`
* [BUG] fix ``BATS`` and ``TBATS`` ``_predict_interval`` interface (:pr:`4492`, :pr:`4505`) :user:`fkiraly``
* [BUG] fix ``VECM._predict_interval`` interface for date-like indices (:pr:`4506`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [BUG] fix index error in nullable input test (:pr:`4474`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`dashapetr`,
:user:`doncarlos999`,
:user:`fkiraly`,
:user:`howdy07`,
:user:`marrov`,
:user:`SzymonStolarski`,
:user:`tobiasweede`,
:user:`yarnabrina`


Version 0.17.1 - 2023-04-10
---------------------------

Maintenance patch (``pandas 2``, ``attrs``). For last content update, see 0.17.0.

* ``pandas 2`` compatibility patch
* experimental support for ``pandas 2`` with testing and upgrade instructions for users
* ``sktime`` will continue to support ``pandas 1`` versions

User feedback and ``pandas 2`` compatibility issues are appreciated in :issue:`4426`.

Dependency changes
~~~~~~~~~~~~~~~~~~

* the version bound ``pandas<2.0.0`` will be relaxed to ``pandas<2.1.0`` in ``sktime 0.19.0``

  * option 1: to keep using ``pandas 1.X`` from ``0.19.0`` onwards, simply introduce the ``pandas<2.0.0`` bound in downstream requirements
  * option 2: to upgrade safely to ``pandas 2.X``, follow the upgrade and testing instructions below
  * neither option impacts public interfaces of ``sktime``, i.e., there are no removals, deprecations,
    or changes of contract besides the change of ``pandas`` bound in ``sktime`` requirements

* ``attrs`` changes from an implied (non-explicit) soft dependency to an explicit soft dependency (in ``all_extras``)

``pandas 2`` upgrade and testing
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* support for ``pandas 2`` will be introduced gradually:

  * experimental support period until 0.19.0 (all 0.17.X and 0.18.X versions)
  * full support from 0.19.0 (0.19.0, 0.19.X and onwards)

* in the experimental period (0.17.1-0.18.last):

  * ``sktime`` will have a dependency bound of ``pandas<2.0.0``
  * ``sktime`` will aim to be compatible with ``pandas 2.0.X`` as well as ``pandas 1, >=1.1.0``,
  * ``sktime`` can be run and tested with ``pandas 2.0.X`` by force-installing ``pandas 2.0.X``
  * estimators can be tested for ``pandas 2`` compatibility via ``check_estimator`` under force-installed ``pandas 2.0.X``
  * reports on compatibility issues are appreciated in :issue:`4426` (direct input or link from)

* in the full support period (0.19.0-onwards):

  * ``sktime`` requirements will allow ``pandas 2.0.X`` and extend support with ``pandas`` releases
  * ``sktime`` will aim to be compatible with ``pandas 2`` (any version), as well as ``pandas 1, >=1.1.0``
  * users choose their preferred ``pandas`` version by requirements on their downstream environment
  * the bug and issue trackers should be used as normal

List of PR
~~~~~~~~~~

* [MNT] address deprecation of ``"mad"`` option on ``DataFrame.agg`` and ``Series.agg`` (:pr:`4435`) :user:`fkiraly`
* [MNT] address deprecation of automatic drop on ``DataFrame.agg`` on non-numeric columns (:pr:`4436`) :user:`fkiraly`
* [MNT] resolve ``freq`` related deprecations and ``pandas 2`` failures in reducers (:pr:`4438`) :user:`fkiraly`
* [MNT] except ``Prophet`` from ``test_predict_quantiles`` due to sporadic failures (:pr:`4432`) :user:`fkiraly`
* [MNT] except ``VECM`` from ``test_predict_quantiles`` due to sporadic failures (:pr:`4442`) :user:`fkiraly`
* [MNT] fix and sharpen soft dependency isolation logic for ``statsmodels`` and ``pmdarima`` (:pr:`4443`) :user:`fkiraly`
* [MNT] isolating ``attrs`` imports (:pr:`4450`) :user:`fkiraly`

Version 0.17.0 - 2023-04-03
---------------------------

Highlights
~~~~~~~~~~

* Full support for python 3.11
* reworked probabilistic forecasting & new metrics (``LogLoss``, ``CRPS``), integration with tuning (:pr:`4190`, :pr:`4276`, :pr:`4290`, :pr:`4367`) :user:`fkiraly`
* conditional transformer ``TransformIf``, e.g., deseasonalize after seasonality test (:pr:`4248`) :user:`fkiraly`
* new transformer interfaces: Christiano-Fitzgerald and Hodrick-Prescott filter (``statsmodels``), Fourier transform (:pr:`4342`, :pr:`4402`) :user:`ken-maeda`, :user:`blazingbhavneek`
* new forecaster: ``ForecastKnownValues`` forn known or expert forecasts (:pr:`4243`) :user:`fkiraly`
* new classifier: MrSQM (:pr:`4337`) :user:`fkiraly`, :user:`lnthach`, :user:`heerme`

Dependency changes
~~~~~~~~~~~~~~~~~~

* a new soft dependency was added, the ``seasonal`` package,
  required (only) for the ``SeasonalityPeriodogram`` estimator.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject, BaseEstimator
^^^^^^^^^^^^^^^^^^^^^^^^^

* all ``sktime`` objects and estimators now possess a config interface, via new
  ``get_config`` and ``set_config`` methods. This is currently experimental,
  and there are no externally facing config fields at the moment.

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``sktime`` now recognizes nullable ``pandas`` ``dtypes`` and coerces them to
  non-nullable if necessary. Previously, nullable ``dtype`` would cause exceptions.

Forecasting
^^^^^^^^^^^

* the ``BaseDistribution`` object has been introduced as a potential return
  of full distribution forecasts and simulation queries.
  This is currently experimental, feedback and contributions are appreciated.
* Forecasters' ``predict_proba`` now returns an ``sktime`` ``BaseDistribution`` object,
  if ``tensorflow-probability`` is not present (e.g., on python 3.11), or if the
  temporary deprecation argument ``legacy_interface=False`` is set.
  The old ``tensorflow`` based interfaced will be deprecated over two cycles, see below.
* ``sktime`` now contains metrics and losses for probability distribution forecasts.
  These metrics assume ``BaseDistribution`` objects as forecasts.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Dependencies
^^^^^^^^^^^^

* ``numba`` will change from core dependency to soft dependency in ``sktime 0.18.0``.
  To ensure functioning of setups of ``sktime`` code dependent on ``numba`` based estimators
  going forward, ensure to install ``numba`` in the environment explicitly,
  or install the ``all_extras`` soft dependency set which will continue to contain ``numba``.
  Besides this, ``numba`` dependent estimators will function identically as before.
* ``sktime``'s base module will move to a new core dependency, ``skbase``, from ``sktime 0.18.0``.
  This will not impact functionality or imports directly from ``sktime``, or any usage.

Forecasting
^^^^^^^^^^^

* Forecasters' ``predict_proba`` pre-0.17.0 ``tensorflow`` based return will
  be replaced by ``BaseDistribution`` object based return.
  This will be phased out in two minor cycles as follows.
* until 0.18.0, forecasters' ``predict_proba`` will return ``BaseDistribution``
  by default only in cases where calling ``predict_proba`` would have raised an error,
  prior to 0.17.0, i.e., on python 3.11 and when ``tensorflow-probability``
  is not present in the python environment.
* until 0.18.0, ``BaseDistribution`` return can be enforced by setting the new argument
  ``legacy_interface=False`` in ``predict_proba``. This is useful for handling deprecation.
* from 0.18.0, the default for ``legacy_interface`` will be set to ``False``.
* from 0.19.0, the ``legacy_interface`` argument will be removed from ``predict_proba``,
  together with the option to return ``tensorflow-probability`` based returns.

Transformations
^^^^^^^^^^^^^^^

* ``DateTimeFeatures``: the default value of the ``keep_original_columns``
  parameter has changed to ``False``
* ``FourierFeatures``: the default value of the ``keep_original_columns``
  parameter has changed to ``False``

Testing framework
^^^^^^^^^^^^^^^^^

* in ``check_estimator`` and ``run_tests``, the ``return_exceptions`` argument has been
  removed. It is now fully replaced by ``raise_exceptions`` (its logical negation),
  which has been available since 0.16.0.

Enhancements
~~~~~~~~~~~~

BaseObject, BaseEstimator
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] tag manager mixin (:pr:`3630`) :user:`fkiraly`
* [ENH] Estimator config interface (:pr:`3822`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] nullable dtypes - ensure nullable columns are coerced to ``float`` dtype in ``pandas`` conversions (:pr:`4245`) :user:`fkiraly`
* [ENH] ``is_equal_index`` metadata element in checks and examples (:pr:`4312`) :user:`fkiraly`
* [ENH] granular control of mtype metadata computation, avoid computation when not needed (:pr:`4389`) :user:`fkiraly`, :user:`hoesler`
* [ENH] turn off all unnecessary input checks in current base class boilerplate (:pr:`4390`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] factor out column ensemble functionality from ``_ColumnEnsembleForecaster`` to new base mixin (:pr:`4231`) :user:`fkiraly`
* [ENH] ``ForecastKnownValues`` forecaster that forecasts prescribed known or expert forecast values (:pr:`4243`) :user:`fkiraly`
* [ENH] Improve vectorized metric calculation, deprecate ``VectorizedDF.get_iloc_indexer`` (:pr:`4228`) :user:`hoesler`
* [ENH] ``MeanAbsoluteError`` - ``evaluate_by_index`` (:pr:`4302`) :user:`fkiraly`
* [ENH] ``BaseForecastingErrorMetric`` internal interface cleanup (:pr:`4305`) :user:`fkiraly`
* [ENH] probabilistic forecasting rework part 1 - backend agnostic probability distributions (:pr:`4190`) :user:`fkiraly`
* [ENH] probabilistic forecasting rework part 2 - distribution forecast metrics log-loss, CRPS (:pr:`4276`) :user:`fkiraly`
* [ENH] probabilistic forecasting rework part 3 - forecasters (:pr:`4290`) :user:`fkiraly`
* [ENH] probabilistic forecasting rework part 4 - evaluation and tuning (:pr:`4367`) :user:`fkiraly`
* [ENH] informative error messages for forecasting pipeline constructors, for ``steps`` arg (:pr:`4371`) :user:`fkiraly`

Parameter estimators
^^^^^^^^^^^^^^^^^^^^

* [ENH] interface the seasonal package as a parameter estimator for seasonality (:pr:`4215`) :user:`blazingbhavneek`
* [ENH] parameter estimators for stationarity - ADF and KPSS (:pr:`4247`) :user:`fkiraly`
* [ENH] ``PluginParamsForecaster`` to accept any estimator, conformal tuned fast example (:pr:`4412`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] MrSQM classifier - direct interface (:pr:`4337`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] transformer interfacing ``numpy.fft`` for simple fourier transform (:pr:`4214`) :user:`blazingbhavneek`
* [ENH] ``sktime`` native column ensemble transformer (:pr:`4232`) :user:`fkiraly`
* [ENH] conditional transform (:pr:`4248`) :user:`fkiraly`
* [ENH] kinematic feature transformer (:pr:`4261`) :user:`fkiraly`
* [ENH] refactoring segmentation transformers to use ``pandas`` native data types (:pr:`4267`) :user:`fkiraly`
* [ENH] remove test for output values in ``test_FeatureUnion_pipeline`` (:pr:`4316`) :user:`fkiraly`
* [ENH] Hodrick-Prescott filter transformer (``statsmodels`` interface) (:pr:`4342`) :user:`ken-maeda`
* [ENH] turn ``BKFilter`` into a direct ``statsmodels`` interface (:pr:`4346`) :user:`fkiraly`
* [ENH] Christiano-Fitzgerald filter transformer (``statsmodels`` interface) (:pr:`4402`) :user:`ken-maeda`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] additional test parameter sets for performance metrics (:pr:`4246`) :user:`fkiraly`
* [ENH] test for ``get_test_params``, and reserved parameters (:pr:`4279`) :user:`fkiraly`
* [ENH] cleaned up probabilistic forecasting tests for quantile and interval predictions (:pr:`4393`) :user:`fkiraly`, :user:`yarnabrina`
* [ENH] cover list input case for ``test_predict_interval`` ``coverage`` and ``test_predict_quantiles`` ``alpha`` in forecaster contract tests (:pr:`4394`) :user:`yarnabrina`

Maintenance
~~~~~~~~~~~

* [MNT] address deprecation of ``pandas.DataFrame.iteritems`` (:pr:`4271`) :user:`fkiraly`
* [MNT] Fixes linting issue ``B016 Cannot raise a literal`` in ``distances`` module (:pr:`4284`) :user:`SamiAlavi`
* [MNT] add soft dependencies on python 3.11 that are 3.11 compatible (:pr:`4269`) :user:`fkiraly``
* [MNT] integrate parameter estimators with ``check_estimator`` (:pr:`4287`) :user:`fkiraly`
* [MNT] addressing ``pytest`` failure - downgrade ``dash`` to <2.9.0 (:pr:`4353`) :user:`fkiraly`
* [MNT] resolve circular imports in ``forecasting.base`` (:pr:`4329`) :user:`fkiraly`
* [MNT] isolating ``scipy`` imports, part 1 (:pr:`4005`) :user:`fkiraly`
* [MNT] Remove restrictions on branch for workflow that autodetect and updates ``CONTRIBUTORS.md`` (:pr:`4323`) :user:`achieveordie`
* [MNT] carry out forgotten deprecation for ``ContractableBOSS`` ``typed_dict`` parameter (:pr:`4331`) :user:`fkiraly`
* [MNT] except forecasters failing proba prediction tests (previously masked by buggy tests) (:pr:`4364`) :user:`fkiraly`
* [MNT] split up ``transformations.compose`` into submodules (:pr:`4368`) :user:`fkiraly`
* [MNT] replace emergency ``dash`` bound by exclusion of failing version 2.9.0 (:pr:`4415`) :user:`fkiraly`
* [MNT] remove soft dependency import warnings in modules and documented requirements to add these (:pr:`4398`) :user:`fkiraly`
* [MNT] dockerized tests (:pr:`4285`) :user:`fkiraly`, :user:`lmmentel`
* [MNT] Fix linting issues in transformations module (:pr:`4291`) :user:`SamiAlavi`
* [MNT] Fixes linting issues in ``base``, ``networks``, ``registry`` modules (:pr:`4310`) :user:`SamiAlavi`
* [MNT] resolve circular imports in ``forecasting.base`` (:pr:`4329`) :user:`fkiraly`
* [MNT] Linting ``test_croston.py``  (:pr:`4334`) :user:`ShivamPathak99`
* [MNT] except forecasters failing proba prediction tests (previously masked by buggy tests) (:pr:`4364`) :user:`fkiraly`
* [MNT] Auto-fixing linting issues (:pr:`4317`) :user:`SamiAlavi`
* [MNT] Fix linting issues in ``clustering`` module (:pr:`4318`) :user:`SamiAlavi`
* [MNT] Fix linting issues in ``forecasting`` module (:pr:`4319`) :user:`SamiAlavi`
* [MNT] Fixes linting issues in ``annotation`` module (:pr:`4309`) :user:`SamiAlavi`
* [MNT] Fix linting issues in ``series_as_features``, ``tests``, ``dist_kernels``, ``benchmarking`` modules (:pr:`4321`) :user:`SamiAlavi`
* [MNT] Fixes linting issues in ``classification`` module (:pr:`4311`) :user:`SamiAlavi`
* [MNT] Fix linting issues in ``performance_metrics`` module (:pr:`4320`) :user:`SamiAlavi`
* [MNT] Fix linting issues in ``utils`` module (:pr:`4322`) :user:`SamiAlavi`
* [MNT] replace author names by GitHub ID in author fields (:pr:`4340`) :user:`SamiAlavi`
* [MNT] address deprecation warnings from dependencies (:pr:`4423`) :user:`fkiraly`
* [MNT] 0.17.0 deprecation & change actions (:pr:`4424`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] direct documentation links to ``sktime.net`` addresses (:pr:`4241`) :user:`fkiraly`
* [DOC] improved reducer docstring formatting (:pr:`4160`) :user:`fkiraly`
* [DOC] improve docstring for ``VectorizedDF.items`` and ``.__iter__`` (:pr:`4223`) :user:`fkiraly`
* [DOC] direct documentation links to ``sktime.net`` addresses (:pr:`4241`) :user:`fkiraly`
* [DOC] update transformer extension template docstrings, reference to ``Hierarchical`` (:pr:`4250`) :user:`fkiraly`
* [DOC] API reference for parameter estimator module (:pr:`4244`) :user:`fkiraly`
* [DOC] add missing docstrings in ``PlateauFinder`` module (:pr:`4255`) :user:`ShivamPathak99`
* [DOC] docstring improvements for ``ColumnConcatenator`` (:pr:`4272`) :user:`JonathanBechtel`
* [DOC] Small docstring fixes in reducer module and tests (:pr:`4274`) :user:`danbartl`
* [DOC] clarified requirement for ``get_test_params`` in extension templates (:pr:`4289`) :user:`fkiraly`
* [DOC] developer guide for local testing (:pr:`4285`) :user:`fkiraly`
* [DOC] extension template for parameter estimators (:pr:`4288`) :user:`fkiraly`
* [DOC] refresh discord invite to new server (:pr:`4297`) :user:`fkiraly`
* [DOC] Update ``CONTRIBUTORS.md`` to most recent (:pr:`4358`) :user:`fkiraly`
* [DOC] improved method docstrings for transformers (:pr:`4328`) :user:`fkiraly`
* [DOC] ``MeanAbsoluteError`` docstring (:pr:`4302`) :user:`fkiraly`
* [DOC] updated ``dtw_distance`` docstring example to include import (:pr:`4324`) :user:`JonathanBechtel`
* [DOC] fix typo: Transforemd → Transformed (:pr:`4366`) :user:`kgeis`
* [DOC] ``TimeSeriesKMeans`` - correct ``init_algorithm`` default in docstring  (:pr:`4347`) :user:`marcosousapoza`
* [DOC] add missing import statements in numba distance docstrings (:pr:`4376`) :user:`JonathanBechtel`
* [DOC] guide for adding cython based estimators (:pr:`4388`) :user:`fkiraly`
* [DOC] add docstring example for ``ForecastX`` forecasting only some exogeneous variables (:pr:`4392`) :user:`fkiraly`
* [DOC] improvements to "invitation to contribute" paragraph in documentation (:pr:`4395`) :user:`abhisek7154`
* [DOC] README and docs update - tasks table, typos, lookup (:pr:`4414`) :user:`fkiraly`

Fixes
~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix level name handling in conversions ``nested_univ`` / ``pd-multiindex`` (:pr:`4270`) :user:`fkiraly`
* [BUG] fix incorrect inference of ``is_equally_spaced`` for unequal index ``pd-multiindex`` typed data (:pr:`4308`) :user:`noahleegithub`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``Settingwithcopywarning`` when using custom error metric in ``evaluate`` (:pr:`4294`) :user:`fkiraly`, :user:`marrov`
* [BUG] fix forecasting metrics' ``evaluate_by_index`` for hierarchical input (:pr:`4306`) :user:`fkiraly`, :user:`marrov`
* [BUG] pass user passed parameters to ``ForecastX`` to underlying estimators (:pr:`4391`) :user:`yarnabrina`
* [BUG] fix unreported probabilistic prediction bugs detected through #4393 (:pr:`4399`) :user:`fkiraly`
* [BUG] ensure forecaster ``cutoff`` has ``freq`` inferred if inferable, for single series (:pr:`4406`) :user:`fkiraly`
* [BUG] fix ``ValueError`` in ``VECM._predict_interval`` if multiple coverage values were passed (:pr:`4411`) :user:`yarnabrina`
* [BUG] temporarily skip ``test_predict_quantiles`` for ``VAR`` due to known sporadic bug #4420 (:pr:`4425`) :user:`yarnabrina`

Parameter estimators
^^^^^^^^^^^^^^^^^^^^

* [BUG] fix seasonality estimators for ``candidate_sp`` being ``int`` (:pr:`4360`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``WeightedEnsembleClassifier._predict_proba`` to work with ``pandas`` based mtypes (:pr:`4275`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix broken ``ComposableTimeSeriesRegressor`` (:pr:`4221`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [BUG] in forecasting test framework, fix ineffective assertion for correct time index check (:pr:`4361`) :user:`fkiraly`
* [BUG] Fix ``MockForecaster._predict_quantiles`` to ensure monotonicity of quantiles (:pr:`4397`) :user:`yarnabrina`
* [BUG] prevent discovery of abstract ``TimeSeriesLloyds`` by contract tests (:pr:`4225`) :user:`fkiraly`

Utilities
^^^^^^^^^

* [BUG] fix ``show_versions`` and add tests (:pr:`4421`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`abhisek7154`,
:user:`achieveordie`,
:user:`blazingbhavneek`,
:user:`danbartl`,
:user:`fkiraly`,
:user:`hoesler`,
:user:`JonathanBechtel`,
:user:`ken-maeda`,
:user:`kgeis`,
:user:`lmmentel`,
:user:`marcosousapoza`,
:user:`marrov`,
:user:`noahleegithub`,
:user:`SamiAlavi`,
:user:`ShivamPathak99`,
:user:`yarnabrina`


Version 0.16.1 - 2023-02-13
---------------------------

Highlights
~~~~~~~~~~

* Experimental python 3.11 support. Full python 3.11 support is planned with 0.17.0. (:pr:`4000`, :pr:`3631`, :pr:`4226`) :user:`fkiraly`
* Experimental benchmarking module based on ``kotsu``, forecasting sub-module (:pr:`2977`) :user:`alex-hh`, :user:`dbcerigo`
* substantial speed-ups for panel and hierarchical transformers and forecasters (:pr:`4193`, :pr:`4194`, :pr:`4195`, :pr:`4196`) :user:`hoesler`

Testing and feedback of python 3.11 support and the benchmarking module are appreciated.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sktime`` now supports python 3.11
* on python 3.11, ``numba`` is not a dependency, and a number of other packages are
  also not available as soft dependencies, mostly due to compatibility with 3.11.
* ``sktime`` and its test suite can now be used without ``numba`` installed,
  with the exception of estimators depending on ``numba``.
  ``numba`` is still a core dependency on python 3.7-3.10.
* ``numba`` will become a soft dependency, from a core dependency, in 0.18.0.
  Estimators dependent on ``numba`` will function exactly as before if ``numba``
  is present in the python environment.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Benchmarking
^^^^^^^^^^^^

* the ``kotsu``-based benchmarking module introduces a new design and syntax
  for benchmarking forecasters.

Forecasting
^^^^^^^^^^^

* forecasters will now consistently preserve the ``name`` attribute in ``pd.Series`` passed.
  Previously, named ``pd.Series`` were not fully supported.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Dependencies
^^^^^^^^^^^^

* ``numba`` will change from core dependency to soft dependency in ``sktime 0.18.0``.
  To ensure functioning of setups of ``sktime`` code dependent on ``numba`` based estimators
  going forward, ensure to install ``numba`` in the environment explicitly,
  or install the ``all_extras`` soft dependency set which will continue to contain ``numba``.
  Besides this, ``numba`` dependent estimators will function identically as before.

Enhancements
~~~~~~~~~~~~

Benchmarking
^^^^^^^^^^^^

* [ENH] Benchmarking interface v2 based on ``kotsu`` package (:pr:`2977`) :user:`alex-hh`, :user:`dbcerigo`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Improve vectorization performance (:pr:`4195`) :user:`hoesler`
* [ENH] Improve panel mtype check performance (:pr:`4196`) :user:`hoesler`, :user:`danbartl`

Forecasting
^^^^^^^^^^^

* [ENH] fixes for forecasters to retain ``name`` attribute in ``predict`` (:pr:`4161`) :user:`fkiraly`
* [ENH] improved/fixed ``scoring`` argument for forecasting tuners (:pr:`4178`) :user:`fkiraly`
* [ENH] test ``Prophet`` with ``pd.DatetimeIndex`` (:pr:`4183`) :user:`fkiraly`
* [ENH] faster test for forecasters' ``predict_residuals`` (:pr:`4156`) :user:`fkiraly`
* [ENH] test that forecasters preserve ``name`` attr of ``pd.Series`` (:pr:`4157`) :user:`fkiraly`
* [ENH] improved/fixed ``scoring`` argument for forecasting tuners (:pr:`4178`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] add native multi-index/hierarchical data support to ``Imputer`` (:pr:`4194`) :user:`hoesler`
* [ENH] Add panel support to ``ColSelect`` transformer (:pr:`4193`) :user:`hoesler`

Fixes
~~~~~

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Correct ``'StarlightCurves'`` data set identifier string, to 'StarLightCurves' (:pr:`4222`) :user:`NeuralNut`
* [BUG] fix race condition in ``tsfile`` tests (:pr:`4192`) :user:`hoesler`

Forecasting
^^^^^^^^^^^

* [BUG] fixes for forecasters to retain ``name`` attribute in ``predict`` (:pr:`4161`) :user:`fkiraly`
* [BUG] ensure ``pd.Series`` ``name`` attribute is preserved in conversion to/from ``pd.DataFrame`` and ``np.ndarray``, as ``Series`` scitype (:pr:`4150`) :user:`fkiraly`
* [BUG] ``AutoETS``, ``UnobservedComponents``: fix ``predict_interval`` for integer based index not starting at zero (:pr:`4180`) :user:`fkiraly`

Parameter estimation
^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``nlag`` logic in ``SeasonalityACF`` and ``SeasonalityACFqstat`` (:pr:`4171`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``TimeSeriesDBSCAN`` and remove strict ``BaseClusterer`` abstracts (:pr:`4227`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Fix merge conflicts and formatting in ``.all-contributorsrc`` (:pr:`4205`) :user:`fkiraly`
* [MNT] isolate ``numba`` - NB: does not make ``numba`` a soft dependency (:pr:`3631`) :user:`fkiraly`
* [MNT] isolate remaining ``numba`` references (:pr:`4226`) :user:`fkiraly`
* [MNT] python 3.11 compatibility, with ``numba`` as core dependency on 3.7-3.10 (:pr:`4000`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] Fix rendering of examples section in ``Lag`` docstring (:pr:`3960`) :user:`aiwalter`
* [DOC] improved docstring for ``dtw_distance`` (:pr:`4028`) :user:`fkiraly`, :user:`matthewmiddlehurst`
* [DOC] remove slack links in favour of discord (:pr:`4202`) :user:`fkiraly`
* [DOC] fix tables in transformer ``transform`` docstrings - change md to rst (:pr:`4199`) :user:`romanlutz`
* [DOC] remove gap between pandas and ``DataFrame`` | ``Series`` in classification notebook (#4200) (:pr:`4200`) :user:`romanlutz`
* [DOC] Fixed table in ``CI`` overview documentation (:pr:`4198`) :user:`pranavvp16`

Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`alex-hh`,
:user:`danbartl`,
:user:`dbcerigo`,
:user:`fkiraly`,
:user:`hoesler`,
:user:`matthewmiddlehurst`,
:user:`NeuralNut`,
:user:`pranavvp16`,
:user:`romanlutz`

Version 0.16.0 - 2023-01-30
---------------------------

Highlights
~~~~~~~~~~

* ``HierarchyEnsembleForecaster`` for level- or node-wise application of forecasters on panel/hierarchical data (:pr:`3905`) :user:`VyomkeshVyas`
* new transformer: ``BKFilter``, Baxter-King filter, interfaced from ``statsmodels`` (:pr:`4127`) :user:`klam-data`, :user:`pyyim``
* ``get_fitted_params`` of pipelines and other heterogeneous meta-estimators now supports parameter nesting (:pr:`4110`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``statsmodels`` is now a soft dependency. Estimators dependent on ``statsmodels``
  can be used exactly as before if ``statsmodels`` is present in the python environment.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseEstimator
^^^^^^^^^^^^^

* The method ``get_fitted_params``, of all ``BaseEstimator`` descendants
  (any estimator with ``fit``), has a new boolean argument ``deep``, default ``True``.
  Similar to the argument of the same name of ``get_params``, this allows to control
  for composite estimators, whether to return fitted parameters with or
  without estimator nesting.

Forecasting
^^^^^^^^^^^

* all forecasters: the public ``cutoff`` attribute of forecasters has changed
  to ``pd.Index`` subtype, from index element. To update previously
  functional code, replace references to ``cutoff`` by ``cutoff[0]``.


Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Dependencies
^^^^^^^^^^^^

* ``statsmodels`` has changed from core dependency to soft dependency in ``sktime 0.16.0``.
  To ensure functioning of setups of ``sktime`` code dependent on ``statsmodels`` based estimators
  going forward, ensure to install ``statsmodels`` in the environment explicitly,
  or install the ``all_extras`` soft dependency set which will continue to contain ``statsmodels``.

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``check_is_scitype``: the ``msg_legacy_interface`` argument has now been removed.
  Future behaviour is as per the default of the argument, ``msg_legacy_interface=False``.

Forecasting
^^^^^^^^^^^

* all forecasters: the public ``cutoff`` attribute of forecasters has changed
  to ``pd.Index`` subtype, from index element. To update previously
  functional code, replace references to ``cutoff`` by ``cutoff[0]``.

Transformations
^^^^^^^^^^^^^^^

* ``Catch22``: the ``transform_single_feature`` method has been removed from the ``Catch22``
  transformer
* ``FourierFeatures``: in 0.17.0, the default value of the ``keep_original_columns``
  parameter will change to ``False``

Enhancements
~~~~~~~~~~~~

BaseEstimator
^^^^^^^^^^^^^

* [ENH] ``get_fitted_params`` for pipelines and other heterogeneous meta-estimators (:pr:`4110`) :user:`fkiraly`
* [ENH] ``deep`` argument for ``get_fitted_params`` (:pr:`4113`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] significantly speed up ``nested_univ`` (nested dataframe) check for non-nested data (:pr:`4130`) :user:`danbartl`
* [ENH] refactor - localize broadcasting in ``VectorizedDF`` (:pr:`4132`) :user:`fkiraly`
* [ENH] ``get_time_index`` rework to get faster run times for grouped data (:pr:`4141`) :user:`danbartl`

Forecasting
^^^^^^^^^^^

* [ENH] ``HierarchyEnsembleForecaster`` for level- or node-wise application of forecasters on panel/hierarchical data (:pr:`3905`) :user:`VyomkeshVyas`
* [ENH] second set of test parameters for ``ARIMA`` (:pr:`4099`) :user:`fkiraly`
* [ENH] Refactor/simplify ``sktime.forecasting.model_selection._split.BaseSplitter._split_vectorized`` (:pr:`4108`) :user:`mateuja`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``PoissonHMM`` estimator (:pr:`4126`) :user:`klam-data`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Reduce repetitive code in ``test_boss.py`` and add check for string datatype in _boss.py (:pr:`4100`) :user:`erjieyong`

Time series generators
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] added ``piecewise_multinomial`` (:pr:`4079`) :user:`JonathanBechtel`
* [ENH] added ``piecewise_poisson`` (:pr:`4121`) :user:`Pyyim`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Add ``keep_original_columns`` option to ``FourierFeatures`` trafo (:pr:`4008`) :user:`KishManani`
* [ENH] Add ``BKFilter`` Transformer (:pr:`4127`) :user:`klam-data`, :user:`pyyim``

Maintenance
~~~~~~~~~~~

* [MNT] Automate updating CONTRIBUTORS.md (:pr:`3807`) :user:`achieveordie`
* [MNT] address ``pd.Series`` constructor ``dtype`` deprecation / ``FutureWarning`` - part 2 (:pr:`4111`) :user:`fkiraly`
* [MNT] 0.16.0 change/deprecation action - ``statsmodels`` as soft dependency (:pr:`3516`) :user:`fkiraly`
* [MNT] emergency fix for precommit CI failure - remove ``isort`` (:pr:`4164`) :user:`fkiraly`
* [MNT] isolate ``statsmodels`` in ``HierarchyEnsembleForecaster`` docstring (:pr:`4166`) :user:`fkiraly`
* [MNT] 0.16.0 deprecation action - change ``BaseForecaster.cutoff`` to ``pd.Index`` (:pr:`3678`) :user:`fkiraly`
* [MNT] isolate ``statsmodels`` in ``HierarchyEnsembleForecaster`` docstring - accidentally missing commit (:pr:`4168`) :user:`fkiraly`
* [MNT] 0.16.0 deprecation & change actions (:pr:`4138`) :user:`fkiraly`
* [MNT] Bump ``isort`` to ``5.12.0`` in ``pre-commit`` config (:pr:`4167`) :user:`snnbotchway`

Documentation
~~~~~~~~~~~~~

* [DOC] fixes table of contents in ``01_forecasting.ipynb`` tutorial (:pr:`4120`) :user:`fkiraly`
* [DOC] improved docstring for ``AutoETS`` (:pr:`4116`) :user:`fkiraly`
* [DOC] Added Paul Yim, Kevin Lam, and Margaret Gorlin to contributor list (:pr:`4122`) :user:`Pyyim`
* [DOC] Fix broken link to the user guide in the glossary (:pr:`4125`) :user:`romanlutz`

Fixes
~~~~~

BaseObject
^^^^^^^^^^

* [BUG] fix faulty ``BaseObject.__eq__`` and ``deep_equals`` if an attribute or nested structure contains ``float`` (:pr:`4109`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``get_fitted_params`` for forecaster tuners, missing ``best_forecaster`` etc (:pr:`4102`) :user:`fkiraly`
* [BUG] fix ``get_fitted_params`` in case of vectoriztion for forecasters (:pr:`4105`) :user:`fkiraly`
* [BUG] fix erroneous ``int`` coercion of ``TrendForecaster`` and ``PolynomialTrendForecaster`` on ``DatetimeIndex`` (:pr:`4133`) :user:`fkiraly`
* [BUG] Remove unnecessary ``freq`` error in ``_RecursiveReducer`` (:pr:`4124`) :user:`danbartl`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Diagnose and fix sporadic failures in the test suite due to ``MemoryError`` (:pr:`4036`) :user:`achieveordie`
* [BUG] fix - Callbacks cause deep learning estimators to fail (:pr:`4095`) :user:`aaronrmm`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``get_fitted_params`` in case of vectoriztion for transformers (:pr:`4105`) :user:`fkiraly`
* [BUG] Fix ``OptionalPassthrough`` ``X_inner_mtype`` tag (:pr:`4115`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`aaronrmm`,
:user:`achieveordie`,
:user:`danbartl`,
:user:`erjieyong`,
:user:`fkiraly`,
:user:`JonathanBechtel`,
:user:`KishManani`,
:user:`klam-data`,
:user:`mateuja`,
:user:`Pyyim`,
:user:`romanlutz`,
:user:`snnbotchway`,
:user:`VyomkeshVyas`

Version 0.15.1 - 2023-01-12
---------------------------

Highlights
~~~~~~~~~~

* substantial speed-ups of boilerplate for panel and hierarchical data,
  may result in 10-50x overall speed improvement on large panel/hierarchical data (:pr:`3935`, :pr:`4061`) :user:`danbartl`
* dunders for time series distances and kernels, for arithmetic composition and pipelining (:pr:`3949`) :user:`fkiraly`
* pipelines and dunders for time series clustering (:pr:`3967`) :user:`fkiraly`
* new estimators: DBSCAN clustering for time series; kernel support vector classifier for time series kernels (:pr:`3950`, :pr:`4003`) :user:`fkiraly`, :user:`josuedavalos`
* notes and troubleshooting guide for installing ``sktime`` under macOS with ARM processors (:pr:`4010`) :user:`dainelli98`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* the ``python_dependencies`` tag now allows full PEP 440 specifier strings for specifying package dependencies

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* new mtypes for time series, panels and hierarchical data that can be used when ``dask`` is installed:
  ``dask_series``, ``dask_panel``, ``dask_hierarchical``. These can be used in estimators now.
  End-to-end integration with ``dask`` is not yet available, but on the roadmap.

Distances, kernels
^^^^^^^^^^^^^^^^^^

* pairwise transformers now possess a method ``transform_diag`` which returns the diagonal of the distance/kernel matrix
* pairwise panel transformers can be composed with each other using arithmetic operations, which will result
  in the corresponding arithmetic combination of transformers, e.g., sum of distances
* pairwise panel transformers can be composed with simple transformers using the ``*`` dunder,
  which will result in a pipeline of first applying the simple transformer, then the pairwise transformer

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* time series clusterers can now be used with ``make_pipeline`` and the ``*`` dunder to
  build linear pipelines with time series transformers

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* in ``check_estimator`` and ``run_tests``, the ``return_exceptions`` argument has been deprecated,
  and will be replaced with ``raise_exceptions`` (its logical negation) in 0.17.0.
  Until 0.17.0, both arguments will work, with non-defaults being overriding.

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``dask`` mtypes - part 1, ``Series`` (:pr:`3554`) :user:`fkiraly`
* [ENH] ``dask`` mtypes - part 2, ``Panel`` and ``Hierarchical`` (:pr:`4011`) :user:`fkiraly`
* [ENH] speed up mtype check for ``pandas`` based mtypes with ``pd.PeriodIndex`` (:pr:`3991`) :user:`fkiraly`
* [ENH] improve performance of ``pandas`` based panel and hierarchical mtype checks (:pr:`3935`) :user:`danbartl`
* [ENH] Speed up hierarchical checks and unify with panel approach (:pr:`4061`) :user:`danbartl`

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [ENH] generalize ``AggrDist`` and ``FlatDist`` to allow arbitrary callables, including ``sklearn`` kernel functions (:pr:`3956`) :user:`fkiraly`
* [ENH] ``transform_diag`` method for pairwise transformers, for computing diagonal of distance/kernel matrix (:pr:`3957`) :user:`fkiraly`
* [ENH] wrapper to convert kernels to distances and distances to kernels (:pr:`3958`) :user:`fkiraly`
* [ENH] dunders for time series distances and kernels (:pr:`3949`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] add global forecasting (pooling) options to ``DirectTabularRegressionForecaster`` and ``DirectTimeSeriesRegressionForecaster`` (:pr:`3688`) :user:`danbartl`
* [ENH] forecasting benchmark function ``evaluate`` to accept list of scorers (:pr:`3883`) :user:`aiwalter`
* [ENH] add contract test for hierarchical forecasting (:pr:`3969`) :user:`fkiraly`
* [ENH] extend ``Prophet`` to allow ``pd.PeriodIndex`` (:pr:`3995`) :user:`fkiraly`
* [ENH] improve handling of ``scitype`` in ``make_reduction`` (:pr:`4022`) :user:`fkiraly`
* [ENH] ``hcrystalball`` forecaster adapter (:pr:`4040`) :user:`MichalChromcak`

Pipelines
^^^^^^^^^

* [ENH] ``sklearn`` to ``sktime`` pipeline adapter (:pr:`3970`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] kernel support vector classifier for time series kernels (:pr:`3950`) :user:`fkiraly`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] clustering pipelines and dunders (:pr:`3967`) :user:`fkiraly`
* [ENH] DBSCAN clustering for time series (:pr:`4003`) :user:`fkiraly`, :user:`josuedavalos`

Transformations
^^^^^^^^^^^^^^^

* [ENH] "typical length" constant in transformer scenarios (:pr:`3892`) :user:`fkiraly`
* [ENH] change ``DateTimeFeatures`` trafo to work with multi-index data and add option to drop columns. (:pr:`3996`) :user:`KishManani`
* [ENH] time bin aggregation transformer (:pr:`3997`) :user:`fkiraly`
* [ENH] enable ``TimeSince`` trafo to transform multiindex dataframes natively (:pr:`4006`) :user:`KishManani`
* [ENH] make ``TimeSince`` trafo faster by changing period diff calculation (:pr:`4018`) :user:`KishManani`
* [ENH] clean up ``Detrender``, extend to forecasters which require forecasting horizon in ``fit`` (:pr:`4053`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] update ``_check_soft_dependencies`` to allow PEP 440 specifier strings for version bounds (:pr:`3925`) :user:`fkiraly`
* [ENH] allow tuples/lists of package identifier strings in ``_check_soft_dependencies`` (:pr:`3955`) :user:`fkiraly`
* [ENH] ``_check_estimator_deps`` to also allows list or tuple of ``BaseObject``-s (:pr:`4002`) :user:`fkiraly`
* [ENH] extend ``sklearn_scitype`` to infer the scitype correctly from composites (:pr:`4021`) :user:`fkiraly`
* [ENH] Improve error messages in ``test_estimator_tags`` test (:pr:`4014`) :user:`fkiraly`
* [ENH] in ``check_estimator`` and ``run_tests`` replace ``return_exceptions`` arg  with ``raise_exceptions``, with deprecation (:pr:`4030`) :user:`fkiraly`
* [ENH] add test parameter sets to increase number of test parameter sets per estimator to 2 or larger (:pr:`4043`) :user:`fkiraly`

Visualisations
^^^^^^^^^^^^^^

* [ENH] Implementing plot title for ``plot_series`` (:pr:`4038`) :user:`arnavrneo`

Maintenance
~~~~~~~~~~~

* [MNT] carry out accidentally missed deprecation action for 0.15.0: in ``WEASEL`` and ``BOSS``, remove ``type_dict`` and update default ``alphabet_size=2`` (:pr:`4025`) :user:`xxl4tomxu98`
* [MNT] move ``badrmarani`` contrib to chronological order (:pr:`4029`) :user:`fkiraly`
* [MNT] skip :pr:`4033` related failures until fixed (:pr:`4034`) :user:`fkiraly`
* [MNT] skip ``LSTMFCNClassifier`` tests due to unfixed failure on ``main`` (:pr:`4037`) :user:`fkiraly`
* [MNT] explicit lower version bound on ``scipy`` (:pr:`4019`) :user:`fkiraly`
* [MNT] fix ``_check_soft_dependencies`` breaking for PEP 440 specifiers without class reference (:pr:`4044`) :user:`fkiraly`
* [MNT] downwards compatibility fixes for minimal dependency set (:pr:`4041`) :user:`fkiraly`
* [MNT] address ``pd.Series`` constructor ``dtype`` deprecation / ``FutureWarning`` (:pr:`4031`) :user:`fkiraly`
* [MNT] isolate ``statsmodels``, recent instances (:pr:`4035`) :user:`fkiraly`
* [MNT] address ``pandas`` ``astype`` deprecation / ``FutureWarning`` in ``TrendForecaster`` (:pr:`4032`) :user:`fkiraly`
* [MNT] explicit use of ``min_periods`` args inside ``WindowSummarizer`` to address deprecation message (:pr:`4052`, :pr:`4074`) :user:`arnavrneo`

Documentation
~~~~~~~~~~~~~

* [DOC] complete docstring for ``ForecastingPipeline`` (:pr:`3840`) :user:`darshitsharma`
* [DOC] updates to distances API reference page (:pr:`3852`) :user:`MatthewMiddlehurst`, :user:`fkiraly`
* [DOC] improve ``Detrender`` docstring (:pr:`3948`) :user:`fkiraly`
* [DOC] add some missing entries in API reference (:pr:`3998`) :user:`fkiraly`
* [DOC] API ref for ``pipeline`` module (:pr:`3970`) :user:`fkiraly`
* [DOC] fix the build tag in README (:pr:`4007`) :user:`badrmarani`
* [DOC] warning, notes, and troubleshooting for installing ``sktime`` with macOS ARM (:pr:`4010`) :user:`dainelli98`
* [DOC] ``all_estimators`` reference on all estimator pages (:pr:`4027`) :user:`fkiraly`, :user:`MatthewMiddlehurst`
* [DOC] remove ``make_reduction`` scitype arg in examples (:pr:`4020`) :user:`fkiraly`
* [DOC] more details on code quality and linting (:pr:`4063`) :user:`miraep8`
* [DOC] update list of core devs (:pr:`4085`) :user:`fkiraly`
* [DOC] section on new tests in ``PULL_REQUEST_TEMPLATE`` (:pr:`4093`) :user:`Aarthy153`

Fixes
~~~~~

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [BUG] fix tag logic in ``AggrDist`` and ``FlatDist`` (:pr:`3971`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``StatsForecastAutoARIMA_.predict`` incorrect in-sample start index (:pr:`3942`) :user:`tianjiqx`
* [BUG] fix ``statsmodels`` estimators when exogenous ``X`` is passed with more indices than ``fh`` (:pr:`3972`) :user:`adoherty21`
* [BUG] fix ``ReconcilerForecaster`` when not used in a pipeline with ``Aggregator`` (:pr:`3980`) :user:`ciaran-g`
* [BUG] fix logic bug in ``ForecastX`` predictions (:pr:`3987`) :user:`aiwalter`, :user:`fkiraly`
* [BUG] fix ``Prophet`` not working with non-integer forecast horizon (:pr:`3995`) :user:`fkiraly`
* [BUG] fix dropped column index in ``BaggingForecaster`` (:pr:`4001`) :user:`fkiraly`
* [BUG] fix ``TrendForecaster`` if ``regressor`` is not boolean coercible (:pr:`4047`) :user:`fkiraly`
* [BUG] fix mutation of ``regressor`` in ``PolynomialTrendForecaster._fit`` (:pr:`4057`) :user:`fkiraly`
* [BUG] fix ``ConformalIntervals`` update when ``sample_frac`` argument is not None (:pr:`4083`) :user:`bethrice44`

Governance
^^^^^^^^^^

* [GOV] code of conduct update - decision making on finances and resource allocation (:pr:`3674`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] constructor of any DL estimator to pass non-default values to underlying ``Network`` object (:pr:`4075`) :user:`achieveordie`
* [BUG] Fix BOSS based classifiers truncating class names to single character length (:pr:`4096`) :user:`erjieyong`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix default ``BaseClusterer._predict_proba`` for all mtypes (:pr:`3985`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] constructor of any DL estimator to pass non-default values to underlying ``Network`` object (:pr:`4075`) :user:`achieveordie`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``TimeSince`` check of inconsistency between ``time_index`` and ``start`` (:pr:`4015`) :user:`KishManani`
* [BUG] fix multivariate and hierarchical behaviour of ``Detrender`` (:pr:`4053`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [BUG] fix ``_check_soft_dependencies`` breaking for PEP 440 specifiers without class reference (:pr:`4044`) :user:`fkiraly`

Visualisations
^^^^^^^^^^^^^^

* [BUG] ``plot_cluster_algorithm``: fix error ``predict_series is undefined`` if ``X`` is passed as ``np.ndarray`` (:pr:`3933`) :user:`hakim89`

Contributors
~~~~~~~~~~~~

:user:`Aarthy153`,
:user:`achieveordie`,
:user:`adoherty21`,
:user:`aiwalter`,
:user:`arnavrneo`,
:user:`badrmarani`,
:user:`bethrice44`,
:user:`ciaran-g`,
:user:`dainelli98`,
:user:`danbartl`,
:user:`darshitsharma`,
:user:`erjieyong`,
:user:`fkiraly`,
:user:`hakim89`,
:user:`josuedavalos`,
:user:`KishManani`,
:user:`MatthewMiddlehurst`,
:user:`MichalChromcak`,
:user:`miraep8`,
:user:`patrickzib`,
:user:`tianjiqx`,
:user:`xxl4tomxu98`

Version 0.15.0 - 2022-12-22
---------------------------

Highlights
~~~~~~~~~~~~

* ``MLflow`` custom flavor for ``sktime`` forecasting (:pr:`3912`, :pr:`3915`) :user:`benjaminbluhm`
* compatibility with most recent versions of core dependencies ``sktime 1.2.0``and ``numpy 1.24`` (:pr:`3922`) :user:`fkiraly`
* ``TimeBinner`` transformation for temporal bin aggregation (:pr:`3745`) :user:`kcc-lion`
* E-Agglo estimator for hierarchical agglomerative cluster estimation (:pr:`3430`) :user:`KatieBuc`
* week-end dummy ``is_weekend`` in ``DateTimeFeatures`` transformation (:pr:`3844`) :user:`KishManani`
* deep learning classifiers migrated from ``sktime-dl`` to ``sktime``: ResNet, LSTM-FCN (:pr:`3714`, :pr:`3881`) :user:`nilesh05apr`, :user:`solen0id`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sktime`` is now compatible with ``numpy 1.24``, bound is relaxed to ``<1.25``
* ``sktime`` is now compatible with ``sklearn 1.2.0``, bound is relaxed to ``<1.3.0``
* ``pycatch22`` is no longer a soft dependency of ``sktime``, due to installation issues.
  ``pycatch22`` based transformers are still functional if the dependency is installed in the python environment.
* ``statsmodels`` will change from core dependency to soft dependency in ``sktime 0.16.0``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

Comparison by equality for any ``sktime`` object now compares identity of parameters,
as obtained via ``get_params``, with recursive application if objects/estimators are nested.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Dependencies
^^^^^^^^^^^^

* ``statsmodels`` will change from core dependency to soft dependency in ``sktime 0.16.0``.
  To ensure functioning of setups of ``sktime`` code dependent on ``statsmodels`` based estimators
  after the deprecation period, ensure to install ``statsmodels`` in the environment explicitly,
  or install the ``all_extras`` soft dependency set which will continue to contain ``statsmodels``.

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``datatypes.check_is_scitype``: 2nd return argument (only returned if ``return_metadata=True``)
will be changed from ``list`` to ``dict`` format (see docstring).
The ``list`` format is deprecated since 0.14.0, and replaced by ``dict`` in 0.15.0.
The format is determined by temporary additional arg ``msg_legacy_interface``, which will be
the default has now changed to ``False`` (``dict`` format).
The ``msg_legacy_interface`` argument and the option to return the legacy ``list`` format will be removed in 0.16.0.

Forecasting
^^^^^^^^^^^

* ``ExpandingWindowSplitter`` had ``start_with_window`` argument removed. From now on, ``initial_window=0`` should be used instead of ``start_with_window=False``.
* the row transformers, ``SeriesToSeriesRowTransformer`` and ``SeriesToPrimitivesRowTransformer`` have been removed.
  Row/instance vectorization functionality is natively supported by ``sktime`` since 0.11.0 and does not need to be added by these wrappers anymore.
  Both transformers will be removed in 0.15.0. To migrate, simply remove the row transformer wrappers.
  In some rarer, ambiguous vectorization cases (e.g., using wrapped functions that are vectorized, such as ``np.mean``),
  ``FunctionTransformer`` may have to be used instead of ``SeriesToPrimitivesRowTransformer``.
* change to public ``cutoff`` attribute delayed to 0.16.0:
  public ``cutoff`` attribute of forecasters will change to ``pd.Index`` subtype, from index element.

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* Delayed: the base class of ``ProbabilityThresholdEarlyClassifier`` will be changed to ``BaseEarlyClassifier`` in 0.16.0.
  This will change how classification safety decisions are made and returned, see ``BaseEarlyClassifier`` or ``TEASER`` for the new interface.

Transformations
^^^^^^^^^^^^^^^

* ``transformations.series.compose`` has been removed in favour of ``transformations.compose``.
  All estimators in the former have been moved to the latter.
* The default of ``default_fc_parameters`` in ``TSFreshFeatureExtractor`` and ``TSFreshRelevantFeatureExtractor``
  has beenchanged from ``"efficient"`` to ``"comprehensive"``.

Testing framework
^^^^^^^^^^^^^^^^^

* The general interface contract test ``test_methods_do_not_change_state`` has been renamed to ``test_non_state_changing_method_contract``

Enhancements
~~~~~~~~~~~~

MLOps & Deployment
^^^^^^^^^^^^^^^^^^

* [ENH] MLflow custom flavor for ``sktime`` forecasting (:pr:`3912`) :user:`benjaminbluhm`

BaseObject
^^^^^^^^^^

* [ENH] equality dunder for ``BaseObject`` to compare blueprint (:pr:`3862`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] Check for frequency in hierarchical data, provide utility function to set frequency for hierarchical data (:pr:`3729`) :user:`danbartl`
* [ENH] forecasting pipeline ``get_fitted_params`` (:pr:`3863`) :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] E-Agglo estimator for hierarchical agglomerative cluster estimation (:pr:`3430`) :user:`KatieBuc`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Migrate LSTM-FCN classifier  from ``sktime-dl`` to ``sktime`` (:pr:`3714`) :user:`solen0id`
* [ENH] Migrate ``ResNetClassifier`` from ``sktime-dl`` to ``sktime`` (:pr:`3881`) :user:`nilesh05apr`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``DummyRegressor`` for time series regression (:pr:`3968`) :user:`badrmarani`

Transformations
^^^^^^^^^^^^^^^

* [ENH] ``TimeBinner`` transformation for temporal bin aggregation (:pr:`3745`) :user:`kcc-lion`
* [ENH] Add ``is_weekend`` option to ``DateTimeFeatures`` trafo (:pr:`3844`) :user:`KishManani`
* [ENH] Add multiplicative option to ``Detrender`` (:pr:`3931`) :user:`KishManani`

Visualisations
^^^^^^^^^^^^^^

* [ENH] Add support for plotting intervals in ``plot_series`` (:pr:`3825`) :user:`chillerobscuro`
* [ENH] Add ``colors`` argument to ``plot_series`` (:pr:`3908`) :user:`chillerobscuro`

Fixes
~~~~~

Forecasting
^^^^^^^^^^^

* [BUG] in ``ConformalIntervals``, fix update of residuals matrix for sliding window splitter (:pr:`3914`) :user:`bethrice44`
* [BUG] fix ``start_with_window`` deprecation in ``ExpandingWindowSplitter`` (:pr:`3953`) :user:`fkiraly`
* [BUG] fix ``EnsembleForecaster`` erroneous broadcasting and attribute clash (:pr:`3964`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix unreported ``set_params`` bug in ``ClassifierPipeline`` and ``RegressorPipeline`` (:pr:`3857`) :user:`fkiraly`
* [BUG] fixes KNN estimators' ``kneighbors`` methods to work with all mtypes (:pr:`3927`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix unreported ``set_params`` bug in ``ClassifierPipeline`` and ``RegressorPipeline`` (:pr:`3857`) :user:`fkiraly`
* [BUG] fixes KNN estimators' ``kneighbors`` methods to work with all mtypes (:pr:`3927`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] ``ClearSky`` doesn't raise error for range indexes and when ``X`` has no set frequency (:pr:`3872`) :user:`ciaran-g`
* [BUG] ``sklearn 1.2.0`` compatibility - fix invalid elbow variable selection shrinkage parameter passed to ``sklearn`` ``NearestCentroid`` (:pr:`3921`) :user:`fkiraly`

Visualisations
^^^^^^^^^^^^^^

* [BUG] fix soft dependency check in ``plotting.plot_correlations`` (:pr:`3887`) :user:`dsanr`


Documentation
~~~~~~~~~~~~~

* [DOC] fixed rendering in dependencies doc (:pr:`3846`) :user:`templierw`
* [DOC] update transformers extension section in transformers tutorial (:pr:`3860`) :user:`fkiraly`
* [DOC] tidying Rocket docstrings (:pr:`3860`) :user:`TonyBagnall`
* [DOC] added post-processing in pipelines to forecasting tutorial (:pr:`3878`) :user:`nshahpazov`
* [DOC] changing import path for ``plot_cluster_algorithm`` (:pr:`3945`) :user:`GianFree`

Maintenance
~~~~~~~~~~~

* [MNT] Additional project urls in ``pyproject.toml`` (#3864) :user:`lmmentel`
* [MNT] ``sklearn 1.2.0`` compatibility - remove private ``_check_weights`` import in ``KNeighborsTimeSeriesClassifier`` and -``Regressor`` (:pr:`3918`) :user:`fkiraly`
* [MNT] ``sklearn 1.2.0`` compatibility - cover ``BaseForest`` parameter change (:pr:`3919`) :user:`fkiraly`
* [MNT] ``sklearn 1.2.0`` compatibility - decouple ``sklearn.base._pprint`` (:pr:`3923`) :user:`fkiraly`
* [MNT] ``sklearn 1.2.0`` compatibility - remove ``normalize=False`` args from ``RidgeClassifierCV`` (:pr:`3924`) :user:`fkiraly`
* [MNT] ``sklearn 1.2.0`` compatibility - ``ComposableTimeSeriesForest`` reserved attribute fix (:pr:`3926`) :user:`fkiraly`
* [MNT] remove ``pycatch22`` as a soft dependency (:pr:`3917`) :user:`fkiraly`
* [MNT] Update ``sklearn`` compatibility to ``1.2.x``, version bound to ``<1.3`` (:pr:`3922`) :user:`fkiraly`
* [MNT] bump ``numpy`` version bound to ``<1.25`` and fix compatibility issues (:pr:`3915`) :user:`aquemy`, :user:`fkiraly`
* [MNT] ``0.15.0`` deprecation actions (:pr:`3952`) :user:`fkiraly`
* [MNT] skip sporadic ``ResNetClassifier`` failures (:pr:`3974`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`aquemy`,
:user:`badrmarani`,
:user:`benjaminbluhm`,
:user:`bethrice44`,
:user:`chillerobscuro`,
:user:`ciaran-g`,
:user:`danbartl`,
:user:`dsanr`,
:user:`fkiraly`,
:user:`GianFree`,
:user:`KatieBuc`,
:user:`kcc-lion`,
:user:`KishManani`,
:user:`lmmentel`,
:user:`nilesh05apr`,
:user:`nshahpazov`,
:user:`solen0id`,
:user:`templierw`,
:user:`TonyBagnall`

Version 0.14.1 - 2022-11-30
---------------------------

Highlights
~~~~~~~~~~

* dedicated notebook tutorial for transformers and feature engineering - stay tuned for more at pydata global 2022! (:pr:`1705`) :user:`fkiraly`
* documentation & step-by-step guide to add a new dataset loader (:pr:`3805`) :user:`templierw`
* new transformer: ``Catch22Wrapper``, direct interface for ``pycatch22`` (:pr:`3431`) :user:`MatthewMiddlehurst`
* new transformer: ``TimeSince`` for feature engineering, time since fixed date/index (:pr:`3810`) :user:`KishManani`
* permutation wrapper ``Permute`` for tuning of estimator order in forecatsing pipelines (:pr:`3689`) :user:`aiwalter` :user:`fkiraly`
* all soft dependencies are now isolated in tests, all tests now run with minimal dependencies (:pr:`3760`) :user:`fkiraly`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* dunder method for variable subsetting exogeneous data: ``my_forecaster[variables]`` will create a ``ForecastingPipeline``
  that subsets the exogeneous data to ``variables``

Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] default ``get_params`` / ``set_params`` for ``_HeterogenousMetaEstimator`` & [BUG] fix infinite loop in ``get_params`` for ``FeatureUnion``, with hoesler (:pr:`3708`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] direct reducer prototype rework based on feedback (:pr:`3382`) :user:`fkiraly`
* [ENH] forecast default update warning to point to stream forecasting wrappers (:pr:`3410`) :user:`fkiraly`
* [ENH] getitem / square brackets dunder for forecasting (:pr:`3740`) :user:`fkiraly`
* [ENH] Add test for global forecasting case (:pr:`3728`) :user:`danbartl`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``Catch22Transformer`` update and ``Catch22Wrapper`` for ``pycatch22`` (:pr:`3431`) :user:`MatthewMiddlehurst`
* [ENH] ``MinirocketMultivariateVariable`` transformer, miniROCKET for unequal length time series (:pr:`3786`) :user:`michaelfeil`
* [ENH] slightly speed up the tests for ``ComposableTimeSeriesForestClassifier`` (:pr:`3762`) :user:`TonyBagnall`
* [ENH] Warning rather than error for TDE small series (:pr:`3767`) :user:`MatthewMiddlehurst`
* [ENH] Add some ``get_test_params`` values to deep learning classifiers and regressors (:pr:`3761`) :user:`TonyBagnall`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add some ``get_test_params`` values to deep learning classifiers and regressors (:pr:`3761`) :user:`TonyBagnall`

Transformations
^^^^^^^^^^^^^^^

* [ENH] better error message on transform output check fail (:pr:`3724`) :user:`fkiraly`
* [ENH] second test case for ``FeatureUnion``, construction without names (:pr:`3792`) :user:`fkiraly`
* [ENH] permutation wrapper ``Permute`` for tuning of pipeline sequence (:pr:`3689`) :user:`aiwalter` :user:`fkiraly`
* [ENH] ``fit_transform`` for ``TSFreshRelevantFeatureExtractor`` (:pr:`3785`) :user:`MatthewMiddlehurst`
* [ENH] ``TimeSince`` transformer for feature engineering, time since fixed date/index (:pr:`3810`) :user:`KishManani`

Governance
^^^^^^^^^^

* [GOV] Add :user:`achieveordie` as a core developer (:pr:`3851`) :user:`achieveordie`

Fixes
~~~~~

Data loaders
^^^^^^^^^^^^

* [BUG] remove test and add warning to ``load_solar`` (:pr:`3771`) :user:`ciaran-g`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``ColumnEnsembleForecaster`` for hierarchical ``X`` (:pr:`3768`) :user:`RikStarmans` :user:`fkiraly`
* [BUG] decouple forecasting pipeline module from registry (:pr:`3799`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] ``keras`` import quick-fix (:pr:`3744`) :user:`ltsaprounis`
* [BUG] in ``TemporalDictionaryEnsemble``, set ``Parallel`` ``prefer="threads"``, fixes #3788 (:pr:`3808`) :user:`TonyBagnall`
* [BUG] in ``DummyClassifier``, fix incorrectly set ``capability:multivariate`` tag (:pr:`3858`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix behaviour of `FourierFeatures` with `pd.DatetimeIndex` (:pr:`3606`) :user:`eenticott-shell`
* [BUG] fix infinite loop in ``get_params`` for ``FeatureUnion`` (:pr:`3708`) :user:`hoesler` :user:`fkiraly`
* [BUG] ``SupervisedIntervals`` bugfixes and clean up (:pr:`3727`) :user:`MatthewMiddlehurst`
* [BUG] Reduce size of ``MultiRocket`` test example to avoid sporadic ``MemoryError`` in testing (:pr:`3813`) :user:`TonyBagnall`
* [BUG] fix return index for transformers' ``Primitives`` output in row vectorization case (:pr:`3839`) :user:`fkiraly`
* [BUG] in ``Reconciler``, fix summation matrix bug for small hierarchies with one unique ID in outer index (:pr:`3859`) :user:`ciaran-g`

Testing framework
^^^^^^^^^^^^^^^^^

* [BUG] Update ``test_deep_estimator_full`` to incorporate new versions of ``tensorflow`` / ``keras`` (:pr:`3820`) :user:`achieveordie`

Documentation
~~~~~~~~~~~~~

* [DOC] transformers tutorial (:pr:`1705`) :user:`fkiraly`
* [DOC] Update documentation for Greedy Gaussian Segmentation (:pr:`3739`) :user:`lmmentel`
* [DOC] Compose and deep learning classifier doc tidy (:pr:`3756`) :user:`TonyBagnall`
* [DOC] added new slack link (:pr:`3747`) :user:`hadifawaz1999`
* [DOC] Updates documentation for channel selection (:pr:`3770`) :user:`haskarb`
* [DOC] Update File Format Specifications page to show list of hyperlinked formats (:pr:`3775`) :user:`achieveordie`
* [DOC] Examples webpage (:pr:`3653`) :user:`MatthewMiddlehurst`
* [DOC] Update CC and CoC and active core-devs lists in ``team.rst`` (:pr:`3733`) :user:`GuzalBulatova`
* [DOC] Improve ShapeletTransformClassifier docstring (:pr:`3737`) :user:`MatthewMiddlehurst`
* [DOC] Improve sklearn classifier docstrings (:pr:`3754`) :user:`MatthewMiddlehurst`
* [DOC] Add missing estimators to classification API page (:pr:`3742`) :user:`MatthewMiddlehurst`
* [DOC] Updates to regression API reference (:pr:`3751`) :user:`TonyBagnall`
* [DOC] Fixed doc typo in ``RocketClassifier`` docstring (:pr:`3759`) :user:`matt-wisdom`
* [DOC] Include section on unequal length data in classification notebook (:pr:`3809`) :user:`MatthewMiddlehurst`
* [DOC] documentation on workflow of adding a new dataset loader (:pr:`3805`) :user:`templierw`
* [DOC] add defaults in ``ScaledLogitTransformer`` docstring (:pr:`3845`) :user:`fkiraly`
* [DOC] Added ``ForecastByLevel`` to API docs (:pr:`3837`) :user:`aiwalter`
* [DOC] Update CONTRIBUTORS.md (:pr:`3781`) :user:`achieveordie`
* [DOC] Docstring improvements to ``TSFreshRelevantFeatureExtractor`` (:pr:`3785`) :user:`MatthewMiddlehurst`


Maintenance
~~~~~~~~~~~

* [MNT] Converted ``setup.py`` to ``pyproject.toml``. Depends on ``setuptools>61.0.0`` (:pr:`3723`) :user:`jorenham` :user:`wolph`
* [MNT] decouple forecasting pipeline module from registry (:pr:`3799`) :user:`fkiraly`
* [MNT] temporary skip of new failure ``test_deep_estimator_full[keras-adamax]`` (:pr:`3817`) :user:`fkiraly`
* [MNT] isolate soft dependencies in tests (:pr:`3760`) :user:`fkiraly`
* [MNT] fix ``pyproject.toml`` broken string (:pr:`3797`) :user:`TonyBagnall`
* [MNT] exclude ``TapNet`` from tests (:pr:`3812`) :user:`TonyBagnall`
* [MNT] test soft dependency isolation in non-suite tests (:pr:`3750`) :user:`fkiraly`
* [MNT] Address ``ContinuousIntervalTree`` and ``RandomShapeletTransform`` deprecation warnings (:pr:`3796`) :user:`MatthewMiddlehurst`
* [MNT] isolate ``statsmodels``, part 4: isolating ``statsmodels`` in non-suite tests (:pr:`3821`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`aiwalter`,
:user:`ciaran-g`,
:user:`danbartl`,
:user:`eenticott-shell`,
:user:`fkiraly`,
:user:`hadifawaz1999`,
:user:`haskarb`,
:user:`hoesler`,
:user:`jorenham`,
:user:`KishManani`,
:user:`lmmentel`,
:user:`matt-wisdom`,
:user:`MatthewMiddlehurst`,
:user:`michaelfeil`,
:user:`RikStarmans`,
:user:`templierw`,
:user:`TonyBagnall`,
:user:`wolph`

Version 0.14.0 - 2022-11-05
---------------------------

Highlights
~~~~~~~~~~

* serialization and deserialization of all ``sktime`` objects via ``save`` method & ``base.load`` (:pr:`3336`, :pr:`3425`) :user:`achieveordie` :user:`fkiraly`
* documented format specification for ``.ts`` files (:pr:`3380`) :user:`achieveordie`
* new forecaster: modular/configurable Theta forecaster (:pr:`1300`) :user:`GuzalBulatova`
* new probabilistic prediction adder for forecasters: squaring residuals (:pr:`3378`) :user:`kcc-lion`
* forecasting ``evaluate`` now supports hierarchical and panel data and parallelism via ``dask`` and ``joblib`` (:pr:`3511`, :pr:`3542`) :user:`topher-lo` :user:`fkiraly`
* ``get_fitted_params`` now supported for all estimators via defaults (:pr:`3645`) :user:`fkiraly`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject & BaseEstimator
^^^^^^^^^^^^^^^^^^^^^^^^^^

* all objects and estimators (``BaseObject`` descendants) now possess a ``save`` method for serialization to memory or file.
  Serialized objects can be deserialized by ``base.load``.
  Interface contracts on ``save`` and ``load`` are now tested by the standard test suite (e.g., ``check_estimator``).
* all fittable objects ("estimators", ``BaseEstimator`` descendants) now have a functioning default implementation of ``get_fitted_params``.
  Interface contracts on ``get_fitted_params`` are now tested by the standard test suite (e.g., ``check_estimator``).
* the extender contract for ``get_fitted_params`` has changed. For new implementations of ``sktime`` estimators,
  developers should implement ``_get_fitted_params`` rather than ``get_fitted_params`` directly, similar to ``fit`` and ``_fit``.
  The extension templates have been updated accordingly. Estimators following the old extension contract are still compatible
  for the time being and will remain compatible at least until 0.15.0.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* ``ExpandingWindowSplitter`` parameter ``start_with_window`` is deprecated and will be removed in 0.15.0.
  For continued functionality of ``start_with_window=True``, use ``start_with_window=0`` instead.
  Other values of ``start_with_window`` will behave as in the case ``start_with_window=False``.
* Isolated ``pd.timedelta`` elements should no longer be passed to splitters and ``ForecastingHorizon``,
  as ``pandas`` has deprecated ``freq`` for ``pd.delta``.
  Exceptions will be raised in corner cases where ``freq`` as not been passed and cannot be inferred.
* change to public ``cutoff`` attribute delayed to 0.15.0:
  public ``cutoff`` attribute of forecasters will change to ``pd.Index`` subtype, from index element.

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* The base class of ``ProbabilityThresholdEarlyClassifier`` will be changed to ``BaseEarlyClassifier`` in 0.15.0.
  This will change how classification safety decisions are made and returned, see ``BaseEarlyClassifier`` or ``TEASER`` for the new interface.

Transformations
^^^^^^^^^^^^^^^

* The default of ``default_fc_parameters`` in ``TSFreshFeatureExtractor`` and ``TSFreshRelevantFeatureExtractor``
  will change from ``"efficient"`` to ``"comprehensive"`` in 0.15.0.

Testing framework
^^^^^^^^^^^^^^^^^

* The name of the test ``test_methods_do_not_change_state`` will change to
  ``test_non_state_changing_method_contract`` in 0.15.0.
  For a safe transition in a case where the old name
  has been used as part of an argument in ``check_estimator``, use
  both the new and the old name (in a list) in test/fixture exclusion or inclusion.

Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] ``get_args`` default handling for keys not present (:pr:`3595`) :user:`fkiraly`
* [ENH] improve base class test docstrings and clone test (:pr:`3555`) :user:`fkiraly`
* [ENH] ``get_fitted_params`` for nested ``sklearn`` components (:pr:`3645`) :user:`fkiraly`
* [ENH] Serialization and deserialization of estimators (:pr:`3336`) :user:`fkiraly`
* [ENH] Serialization and deserialization of deep learning estimators (:pr:`3425`) :user:`achieveordie`

Data loaders
^^^^^^^^^^^^

* [ENH] support for ``@targetlabel`` identifier for ``.ts`` files in ``load_from_tsfile`` (:pr:`3436`) :user:`achieveordie`
* [ENH] refactor/integrate ``_contrib`` - ``datasets`` (:pr:`3518`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``dask`` conversion adapters for multi-indexed ``pandas.DataFrame`` (:pr:`3513`) :user:`fkiraly`
* [ENH] refactor mtype conversion extension utils into one location (:pr:`3514`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] modular/configurable Theta forecaster (:pr:`1300`) :user:`GuzalBulatova`
* [ENH] global/local recursive reduction prototype (:pr:`3333`) :user:`fkiraly`
* [ENH] Squaring residuals estimator (:pr:`3378`) :user:`kcc-lion`
* [ENH] extend recursive strategy in ``make_reduction`` to allow global pooling on panel data  (:pr:`3451`) :user:`danbartl`
* [EHN] Parallelized ``evaluate`` with ``{joblib, dask}`` (:pr:`3511`) :user:`topher-lo`
* [ENH] use ``statsmodels`` ``append`` in ``_StatsModelsAdapter._update`` (:pr:`3527`) :user:`chillerobscuro`
* [ENH] extend ``evaluate`` to hierarchical and panel data (:pr:`3542`) :user:`fkiraly`
* [ENH] ``numpy`` integer support for ``ColumnEnsembleForecaster`` (:pr:`3557`) :user:`fkiraly`
* [ENG] forecast-by-level wrapper (:pr:`3585`) :user:`fkiraly`
* [ENH] multivariate test case for ``EnsembleForecaster`` (:pr:`3637`) :user:`fkiraly`
* [ENH] extend ``ColumnEnsembleForecaster`` to allow application of multivariate forecasters (:pr:`3504`) :user:`fkiraly`
* [ENH] add forecaster test case with string columns (:pr:`3506`) :user:`fkiraly`
* [ENH] extend forecasting grid/random search to hierarchical and panel data (:pr:`3548`) :user:`fkiraly`
* [ENH] Make ``EnsembleForecaster`` work with multivariate data (:pr:`3623`) :user:`AnH0ang`
* [ENH] ``ExpandingWindowSplitter`` fix for ``initial_window=0`` and deprecating ``"start_with_window"`` (:pr:`3690`) :user:`chillerobscuro`

Parameter estimation
^^^^^^^^^^^^^^^^^^^^

* [ENH] fixed parameter setter estimator (:pr:`3639`) :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Information Gain Temporal Segmentation Estimator (:pr:`3399`) :user:`lmmentel`
* [ENH] Segmentation metrics (:pr:`3403`) :user:`lmmentel`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] TapNet DL Model for classification (:pr:`3386`) :user:`achieveordie`
* [ENH] refactor/integrate ``_contrib`` - ``diagram_code`` (:pr:`3519`) :user:`fkiraly`
* [ENH] fast test parameters for ``TapNet`` estimators and docstring/interface cleanup (:pr:`3544`) :user:`achieveordie`
* [ENH] more relevant parameters to ``CNNRegressor`` for user flexibility (:pr:`3561`) :user:`achieveordie`
* [ENH] allow ``KNeighborsTimeSeriesClassifier`` to handle distances between unequal length series (:pr:`3654`) :user:`fkiraly`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] TapNet DL Model for regression from ``sktime-dl`` (:pr:`3481`) :user:`achieveordie`
* [ENH] allow ``KNeighborsTimeSeriesRegressor`` to handle distances between unequal length series(:pr:`3654`) :user:`fkiraly`


Transformations
^^^^^^^^^^^^^^^

* [ENH] test that ``TruncationTransformer`` preserves index and column names in ``pd-multiindex`` (:pr:`3535`) :user:`fkiraly`
* [ENH] replace inplace sort by non-inplace sort in ``Reconciler`` (:pr:`3553`) :user:`fkiraly`
* [ENH] ``SupervisedIntervals`` transformer and cleaned ``numba`` functions (:pr:`3622`) :user:`MatthewMiddlehurst`
* [ENH] ``TSFreshFeatureExtractor`` cleanup, tests, and docstring (:pr:`3636`) :user:`kcc-lion`
* [ENH] Option to fit ``Clearsky`` transformer in parallel (:pr:`3652`) :user:`ciaran-g`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] tests for ``get_fitted_params`` interface contract by estimator (:pr:`3590`) :user:`fkiraly`

Governance
^^^^^^^^^^

* [GOV] add :user:`GuzalBulatova` to CC (:pr:`3505`) :user:`GuzalBulatova`
* [GOV] add :user:`miraep8` to core developers (:pr:`3610`) :user:`miraep8`
* [GOV] new CC observers role, update to role holders list (:pr:`3505`) :user:`GuzalBulatova`
* [GOV] minor clarifications of governance (:pr:`3581`) :user:`fkiraly`
* [GOV] clarifications on algorithm maintainer role (:pr:`3676`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] update docs on releasing conda packages (:pr:`3279`) :user:`lmmentel`
* [DOC] Add Format Specification for ``.ts`` files. (:pr:`3380`) :user:`achieveordie`
* [DOC] clarifications on deprecation notes (:pr:`3411`) :user:`fkiraly`
* [DOC] Update CONTRIBUTORS.md (:pr:`3503`) :user:`shagn`
* [DOC] ``sklearn`` usage examples in classifier notebook (:pr:`3523`) :user:`MatthewMiddlehurst`
* [DOC] update extension templates and docstrings for ``_get_fitted_params`` (:pr:`3589`) :user:`fkiraly`
* [DOC] Replace ``sphinx-panels`` with ``sphinx-design`` (:pr:`3575`) :user:`MatthewMiddlehurst`
* [DOC] fixes outdated points of contact in code of conduct (:pr:`3593`) :user:`fkiraly`
* [DOC] fixes incorrect coc issue reporting link in issue tracker and remaining references in coc (:pr:`3594`) :user:`fkiraly`
* [DOC] Add API documentation for the annotation subpackage (:pr:`3603`) :user:`lmmentel`
* [DOC] invite to fall dev days on website landing page (:pr:`3607`) :user:`miraep8`
* [DOC] add recommendations for ``get_test_params`` in extension templates (:pr:`3635`) :user:`achieveordie`

Maintenance
~~~~~~~~~~~

* [MNT] 0.14.0 deprecation actions (:pr:`3677`) :user:`fkiraly`
* [MNT] Bump pre-commit action from 2 to 3 (:pr:`3576`) :user:`lmmentel`
* [MNT] Bump setup-python action from 2 to 4 (:pr:`3577`) :user:`lmmentel`
* [MNT] Remove ``ABCMeta`` inheritance from ``_HeterogeneousMetaEstimator`` (:pr:`3569`) :user:`fkiraly`
* [MNT] loosen ``scipy`` bound to <2.0.0 (:pr:`3587`) :user:`fkiraly`
* [MNT] Replace deprecated ``sphinx-panels`` with ``sphinx-design`` (:pr:`3575`) :user:`MatthewMiddlehurst`
* [MNT] Bump checkout action from 2 to 3 (:pr:`3578`) :user:`lmmentel`
* [MNT] temporarily remove stochastically failing tapnet from tests (:pr:`3624`) :user:`fkiraly`
* [MNT] replace ``ARIMA`` used in tests by reducer to remove soft dependency in tests (:pr:`3552`) :user:`fkiraly`
* [MNT] replace author names by GitHub ID in author fields, linting (:pr:`3628`) :user:`fkiraly`
* [ENH] isolate ``statsmodels`` imports (:pr:`3445`) :user:`fkiraly`
* [MNT] isolate ``statsmodels`` imports, part 2 (:pr:`3515`) :user:`fkiraly`
* [MNT] isolate ``statsmodels``, part 3: replace dependent estimators in test parameters (:pr:`3632`) :user:`fkiraly`
* [MNT] replace author names by GitHub ID in author fields, linting (:pr:`3628`) :user:`fkiraly`

Refactored
~~~~~~~~~~

* [ENH] refactor remaining ``get_fitted_params`` overrides to ``_get_fitted_params`` (:pr:`3591`) :user:`fkiraly`
* [BUG] fix ``get_fitted_params`` for non-conformant estimators (:pr:`3599`) :user:`fkiraly`

Fixes
~~~~~

BaseObject
^^^^^^^^^^

* [BUG] fix ``get_fitted_params`` default for unfittable components (:pr:`3598`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [BUG] fix bug with data loading from timeseriesclassification.com when ``extract_path`` is not ``None`` (:pr:`3021`) :user:`TonyBagnall`
* [BUG] fix error in writing datasets to file in ts format (:pr:`3532`) :user:`TonyBagnall`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``pd.concat`` in stratified resampling causing error in ``check_is_scitype`` (:pr:`3546`) :user:`TonyBagnall`
* [BUG] fix ``check_estimator`` exclude arguments not working for non-base scitype tests (:pr:`3566`) :user:`fkiraly`
* [BUG] fix erroneous asserts in input checkers (:pr:`3556`) :user:`fkiraly`
* [BUG] Exclude ``np.timedelta64`` from ``is_int`` check (:pr:`3627`) :user:`khrapovs`
* [BUG] fix ``get_cutoff`` for ``numpy`` format (:pr:`3442`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] fix ``ConformalIntervals`` update does not update ``residuals_matrix`` (:pr:`3460`) :user:`bethrice44`
* [BUG] Fix side effect of ``predict_residuals`` (:pr:`3475`) :user:`aiwalter`
* [BUG] Fix residuals formula in ``NaiveForecaster.predict_var`` for non-null ``window_length`` (:pr:`3495`) :user:`topher-lo`
* [BUG] fix ``ColumnEnsembleForecaster`` for ``str`` index (:pr:`3504`) :user:`canbooo` :user:`fkiraly`
* [BUG] Fix pipeline tags for NaN values (:pr:`3549`) :user:`aiwalter`
* [BUG] fix conditional ``requires-fh-in-fit`` tag in ``EnsembleForecaster`` (:pr:`3642`) :user:`fkiraly`

Parameter estimation
^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``PluginParamsForecaster`` docstring and add dict use example (:pr:`3643`) :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fixing tags typo in ``BaseHmmLearn`` (:pr:`3563`) :user:`guzalbulatova` :user:`miraep8`

Time series clustering
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Pass all average params to kmeans (:pr:`3486`) :user:`chrisholder`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``KNeighborsTimeSeriesClassifier`` tag handling dependent on distance component (:pr:`3654`) :user:`fkiraly`
* [BUG] Add missing ``get_test_params`` to ``TapNet`` estimators (:pr:`3541`) :user:`achieveordie`
* [BUG] ``numba`` / ``np.median`` interaction raises error for large data sets run with ``n_jobs>1`` (:pr:`3602`) :user:`TonyBagnall`
* [BUG] bug in the interaction between ``numba`` and ``np.zeros`` identified in #2397 (:pr:`3618`) :user:`TonyBagnall`
* [BUG] various small bugfixes (:pr:`3706`) :user:`MatthewMiddlehurst`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fixed msm alignment path (:pr:`3484`) :user:`chrisholder`
* [BUG] TWE alignment path fix and refactor (:pr:`3485`) :user:`chrisholder`
* [BUG] Fix typo in ``set_tags`` call in ``AggrDist.__init__`` (:pr:`3562`) :user:`aiwalter`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``KNeighborsTimeSeriesRegressor`` tag handling dependent on distance component (:pr:`3654`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] ``RandomShapeletTransform``: floor the maximum number of shapelets to number of classes (:pr:`3564`) :user:`TonyBagnall`
* [BUG] ``ClearSky`` transformer: fix missing value problem after transform (:pr:`3579`) :user:`ciaran-g`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`aiwalter`,
:user:`AnH0ang`,
:user:`arampuria19`,
:user:`bethrice44`,
:user:`canbooo`,
:user:`chillerobscuro`,
:user:`chrisholder`,
:user:`ciaran-g`,
:user:`danbartl`,
:user:`fkiraly`,
:user:`GuzalBulatova`,
:user:`kcc-lion`,
:user:`khrapovs`,
:user:`lmmentel`,
:user:`MatthewMiddlehurst`,
:user:`miraep8`,
:user:`shagn`,
:user:`TonyBagnall`,
:user:`topher-lo`

Version 0.13.4 - 2022-09-27
---------------------------

Maintenance release - moved ``sktime`` repository to ``sktime`` org from ``alan-turing-institute`` org (:pr:`2926`)

Forks and links should be redirected, governance remains unchanged.

In case of any problems, please contact us via the `issue tracker <https://github.com/sktime/sktime/issues>`_ or `discussion forum <https://github.com/sktime/sktime/discussions>`_.

Version 0.13.3 - 2022-09-25
---------------------------

Highlights
~~~~~~~~~~~~

* new DL based time series classifiers: ``FCNClassifier``, ``MLPClassifier`` (:pr:`3232`, :pr:`3233`) :user:`AurumnPegasus`
* new transformers: Fourier features, DOBIN basis features (:pr:`3373`, :pr:`3374`) :user:`KatieBuc`, :user:`ltsaprounis`
* new annotation estimators: GGS, HIDAlgo, STRAY (:pr:`2744`, :pr:`3158`, :pr:`3338`) :user:`lmmentel`, :user:`KatieBuc`
* annotation: ``hmmlearn`` interface (:pr:`3362`) :user:`miraep8`
* fully documented tags in forecaster and transformer extension templates (:pr:`3334`, :pr:`3440`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sktime`` is now compatible with ``pmdarima 2.0.0``, bound is relaxed to ``<3.0.0``
* ``sktime`` is now compatible with ``pandas 1.5.0``, bound is relaxed to ``<1.6.0``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``datatypes.check_is_scitype``: 2nd return argument (only returned if ``return_metadata=True``)
will be changed from ``list`` to ``dict`` format (see docstring).
``list`` format will be deprecated from 0.14.0, and replaced by ``dict`` in 0.15.0.
The format will be determined by temporary additional arg ``msg_legacy_interface``, which will be
introduced in 0.14.0, default changed to ``False`` in 0.15.0, and removed in 0.16.0.

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] support for ``xarray`` ``DataArray`` & mtypes (:pr:`3255`) :user:`benHeid`
* [ENH] avoid metadata computation in ``scitype`` utility (:pr:`3357`) :user:`fkiraly`
* [ENH] ``check_is_scitype`` error message return changed to ``dict`` (:pr:`3466`) :user:`fkiraly`
* [ENH] soft dependency handling for mtypes (:pr:`3408`) :user:`fkiraly`
* [ENH] Optimize ``from_3d_numpy_to_nested`` converter function (:pr:`3339`) :user:`paulbauriegel`
* [ENH] simplify ``convert_to_scitype`` logic, fix export and docstring omissions in scitype converter module (:pr:`3358`) :user:`fkiraly`

Data loaders
^^^^^^^^^^^^

* [ENH] test for correct return type of ``load_basic_motions`` (:pr:`3458`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] ``pmdarima 2.0.0`` compatibility fix - use absolute index in return (:pr:`3302`) :user:`fkiraly`
* [ENH] global/local setting for ``DirectReductionForecaster`` (:pr:`3327`) :user:`fkiraly`
* [ENH] consistent ``sp`` handling in parameter estimators and ``AutoARIMA`` (:pr:`3367`) :user:`fkiraly`
* [ENH] enable default ``get_fitted_params`` for forecasters and delegated estimators (:pr:`3381`) :user:`fkiraly`
* [ENH] prevent vectorization in forecaster multiplexer (:pr:`3391`) :user:`fkiraly`
* [ENH] prevent vectorization in update wrappers and ``ForecastX`` (:pr:`3393`) :user:`fkiraly`
* [ENH] added missing data input check in forecasters (:pr:`3405`) :user:`fkiraly`
* [ENH] Add parallel ``fit`` and ``predict_residuals`` for calculation of ``residuals_matrix`` in ``ConformalIntervals`` (:pr:`3414`) :user:`bethrice44`
* [ENH] predictive variance and quantiles for naive forecaster (:pr:`3435`) :user:`topher-lo`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Greedy Gaussian Segmentation (:pr:`2744`) :user:`lmmentel`
* [ENH] HIDAlgo annotation (:pr:`3158`) :user:`KatieBuc`
* [ENH] ``hmmlearn`` interface (:pr:`3362`) :user:`miraep8`
* [ENH] STRAY anomaly detection (:pr:`3338`) :user:`KatieBuc`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Dictionary classifiers speedup (:pr:`3216`, :pr:`3360`) :user:`patrickzib`
* [ENH] new classifier: ``MLPClassifier`` (:pr:`3232`) :user:`AurumnPegasus`
* [ENH] new classifier: ``FCNClassifier`` (:pr:`3233`) :user:`AurumnPegasus`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENG] Weights in scipy distance (:pr:`1940`) :user:`stepinski`
* [ENH] distance features transformer (:pr:`3356`) :user:`fkiraly`
* [ENH] signature kernel from (Kiraly et al, 2016) (:pr:`3355`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] option to keep column names in ``Lag`` (:pr:`3343`) :user:`fkiraly`
* [ENH] ``BaseTransformer`` data memory - enabled by tag (:pr:`3307`) :user:`fkiraly`
* [ENH] Fourier features transformer (:pr:`3374`) :user:`ltsaprounis`
* [ENH] prevent vectorization in tramsformer multiplexer (:pr:`3391`) :user:`fkiraly`
* [ENH] added ``scale``, ``offset`` parameters to ``LogTransformer`` (:pr:`3354`) :user:`bugslayer-332`
* [ENH] ``pandas 1.5.0`` compatibility fix: use ``infer_freq`` in ``Lag`` if no ``freq`` passed or specified (:pr:`3456`) :user:`fkiraly`
* [ENH] refactor inheritance of ``PAA``, ``SAX``, ``SFA`` (:pr:`3308`) :user:`fkiraly`
* [ENH] DOBIN basis transformation (:pr:`3373`) :user:`KatieBuc`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] testing transformers with ``transform`` data different from ``fit`` data (:pr:`3341`) :user:`fkiraly`
* [ENH] reduce legacy logic in test framework and refactor to scenarios (:pr:`3342`) :user:`fkiraly`
* [ENH] second param sets for selected estimators (:pr:`3428`) :user:`fkiraly`

Fixes
~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] ensure ``nested_univ`` metadata inference passes for scalar columns present (:pr:`3463`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Fix default conformal intervals ``initial_window`` parameter (:pr:`3383`) :user:`bethrice44`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixing HMM last read bug (:pr:`3366`) :user:`miraep8`
* [BUG] Fix for hmm sporadic test failure (:pr:`3396`) :user:`miraep8`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixes missing ``super.__init__`` call in ``MLPNetwork`` (:pr:`3350`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fixes incorrect warning condition in ``InvertTransform`` (:pr:`3352`) :user:`fkiraly`
* [BUG] ensure ``Differencer`` always inverts properly (:pr:`3346`) :user:`fkiraly`, :user:`ilkersigirci`

Maintenance
~~~~~~~~~~~

* [MNT] skip ``CNNClassifier`` doctest (:pr:`3305`) :user:`fkiraly`
* [MNT] Retry url request after HTTPError (:pr:`3242`) :user:`khrapovs`
* [MNT] skip ``ClearSky`` doctest to avoid ``load_solar`` crash (:pr:`3376`) :user:`fkiraly`
* [MNT] skip sporadic failure in testing ``HMM`` (:pr:`3395`) :user:`fkiraly`
* [MNT] isolate soft dependency in ``MLPClassifier`` doctest (:pr:`3409`) :user:`fkiraly`
* [MNT] Small refactoring changes (:pr:`3418`) :user:`lmmentel`
* [MNT] replaces deprecated ``pandas`` ``is_monotonic`` by ``is_monotonic_increasing`` (:pr:`3455`) :user:`fkiraly`
* [MNT] update ``test_interpolate`` to be ``pandas 1.5.0`` compatible (:pr:`3467`) :user:`fkiraly`
* [MNT] ``pandas 1.5.0`` compatibility (:pr:`3457`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] updated extension templates - tags explained, soft dependencies (:pr:`3334`) :user:`fkiraly`
* [DOC] API reference for ``dists_kernels`` module (:pr:`3312`) :user:`fkiraly`
* [DOC] fix notebook/example symlinks (:pr:`3379`) :user:`khrapovs`
* [DOC] Some tips on getting virtual environments to work (:pr:`3331`) :user:`miraep8`
* [DOC] changed wrong docstring default value of ``start_with_window`` in ``SlidingWindowSplitter`` to actual default value (:pr:`3340`) :user:`bugslayer-332`
* [DOC] Correct minor typos in ``examples/AA_datatypes_and_datasets.ipynb`` (:pr:`3349`) :user:`achieveordie`
* [DOC] updated extension templates - transformer tags explained (:pr:`3377`) :user:`fkiraly`
* [DOC] correcting and clarifying ``BaseSplitter`` docstrings (:pr:`3440`) :user:`fkiraly`
* [DOC] Fix docstring of TransformerPipeline (:pr:`3401`) :user:`aiwalter`
* [DOC] Expired slack link under "Where to ask questions" (:pr:`3449`) :user:`topher-lo`
* [DOC] Instructions for how to skip tests for new soft dependencies. (:pr:`3416`) :user:`miraep8`
* [DOC] replace legacy estimator overview with links (:pr:`3407`) :user:`fkiraly`
* [DOC] Update core dev list (:pr:`3415`) :user:`aiwalter`
* [DOC] Expired slack link under "Where to ask questions" (:pr:`3449`) :user:`topher-lo`
* [DOC] Added example to ``plot_series`` & fixed example for ``plot_lags`` (:pr:`3400`) :user:`shagn`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`aiwalter`,
:user:`AurumnPegasus`,
:user:`benHeid`,
:user:`bethrice44`,
:user:`bugslayer-332`,
:user:`fkiraly`,
:user:`ilkersigirci`,
:user:`KatieBuc`,
:user:`khrapovs`,
:user:`lmmentel`,
:user:`ltsaprounis`,
:user:`miraep8`,
:user:`patrickzib`,
:user:`paulbauriegel`,
:user:`shagn`,
:user:`stepinski`,
:user:`topher-lo`

Version 0.13.2 - 2022-08-23
---------------------------

Highlights
~~~~~~~~~~

* new forecaster: ``statsmodels`` ``ARDL`` interface (:pr:`3209`) :user:`kcc-lion`
* new transformer: channel/variable selection (Dhariyal et al 2021) for multivariate time series classification (:pr:`3248`) :user:`haskarb`
* new dunders: ``trafo ** forecaster`` = apply to exogeneous data; ``-trafo`` = ``OptionalPassthrough``; ``~trafo`` = invert (:pr:`3243`, :pr:`3273`, :pr:`3274`) :user:`fkiraly`
* pairwise transformations (time series distances, kernels) are now fully integrated with the ``check_estimator`` utility (:pr:`3254`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``pmdarima`` is bounded ``<2.0.0`` until compatibility issues are resolved

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* dunder method for pipelining transformers to exogeneous data: ``my_trafo ** my_forecaster`` will create a ``ForecastingPipeline``
  Note: ``**`` has precedence over ``*`` (apply to endogeneous data)
* the default value for the ``ignores-exogeneous-X`` tag is set to the safer value ``False``.
  This does not affect ``sktime`` forecasters, but may affect ``sktime`` compatible forecasters
  in which an explicit setting of the tag has been omitted, in that ``X`` is now passed to all internal functions ``_fit``, ``predict``, etc.
  This is breaking only under the condition that (a) the tag has been erroneously omitted, (b) the internal functions are broken,
  i.e., will cause an exception only if the error (a) was masking a bug (b).

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* dunder method for pipelining ordinary transformers with pairwise transformers: ``my_trafo ** distance``
  will create a ``PwTrafoPanelPipeline``, same as "apply ``my_trafo.fit_transform`` to both inputs first, then apply ``distance``"

Transformations
^^^^^^^^^^^^^^^

* dunder method for applying ``OptionalPassthrough``: ``-my_trafo`` is the same as ``OptionalPassthrough(my_trafo)``
* dunder method for inverting transformer: ``~my_trafo`` has ``transform`` and ``inverse_transform`` switched

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Transformations
^^^^^^^^^^^^^^^

* deprecated: ``transformations.series.compose`` is deprecated in favour of ``transformations.compose``.
  All estimators in the former are moved to the latter, and will no longer be accessible in ``transformations.series.compose`` from 0.15.0.
* deprecated: the row transformers, ``SeriesToSeriesRowTransformer`` and ``SeriesToPrimitivesRowTransformer`` have been deprecated.
  Row/instance vectorization functionality is natively supported by ``sktime`` since 0.11.0 and does not need to be added by these wrappers anymore.
  Both transformers will be removed in 0.15.0. To migrate, simply remove the row transformer wrappers.
  In some rarer, ambiguous vectorization cases (e.g., using wrapped functions that are vectorized, such as ``np.mean``),
  ``FunctionTransformer`` may have to be used instead of ``SeriesToPrimitivesRowTransformer``.


Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] robustify ``BaseObject.set_tags`` against forgotten ``__init__`` (:pr:`3226`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] treat non nested cols in conversion ``nested_univ`` to ``pd-multiindex`` (:pr:`3250`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] ``statsmodels`` ``ARDL`` interface (:pr:`3209`) :user:`kcc-lion`
* [ENH] ``**`` dunder for applying transformers to exogeneous data in forecasters (:pr:`3243`) :user:`fkiraly`
* [ENH] test ``pd.Series`` with name attribute in forecasters (:pr:`3297`, :pr:`3323`) :user:`fkiraly`
* [ENH] set default ``ignores-exogeneous-X`` to ``False`` (:pr:`3260`) :user:`fkiraly`
* [ENH] forecasting pipeline test case with ``Detrender`` (:pr:`3270`) :user:`fkiraly`
* [ENH] test hierarchical forecasters with hierarchical data (:pr:`3321`) :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Data generator for annotation - normal multivariate mean shift (:pr:`3114`) :user:`KatieBuc`

Time series distances and kernels
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] MSM distance clean-up (:pr:`2964`) :user:`chrisholder`
* [ENH] panel distance from flattened tabular distance (:pr:`3249`) :user:`fkiraly`
* [ENH] test class integration for pairwise transformers (:pr:`3254`) :user:`fkiraly`
* [ENH] expose edit distances as sklearn compatible objects (:pr:`3251`) :user:`fkiraly`
* [ENH] pipeline composition for pairwise panel transformers (:pr:`3263`) :user:`fkiraly`
* [ENH] arithmetic combinations of distances/kernel transformers (:pr:`3264`) :user:`fkiraly`
* [ENH] constant distance dummy (:pr:`3266`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] channel selection (Dhariyal et al 2021) for multivariate time series classification (:pr:`3248`) :user:`haskarb`
* [ENH] channel selection (Dhariyal et al 2021) - compatibility with arbitrary distance (:pr:`3256`) :user:`fkiraly`
* [ENH] in ``Lag``, make column naming consistent between single-lag and multi-lag case (:pr:`3261`) :user:`KishManani`
* [ENH] deprecate ``transformations.series.compose`` in favour of ``transformations.compose`` (:pr:`3271`) :user:`fkiraly`
* [ENH] inversion of transformer wrapper and dunder (:pr:`3274`) :user:`fkiraly`
* [ENH] correctness test for ``OptionalPassthrough`` (:pr:`3276`) :user:`aiwalter`
* [ENH] ``OptionalPassthrough`` wrapping via ``neg`` dunder (:pr:`3273`) :user:`fkiraly`
* [ENH] refactor of ``OptionalPassthrough`` as a delegator (:pr:`3272`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] test ``super.__init__`` call in objects and estimators (:pr:`3309`) :user:`fkiraly`

Governance
^^^^^^^^^^

* [GOV] ``sktime`` as a "library", not a "curated selection" (:pr:`3155`) :user:`fkiraly`


Fixes
~~~~~

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fix ``write_ndarray_to_tsfile`` for ``classLabel = False`` (:pr:`3303`) :user:`paulbauriegel`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix failure of some conversions in ``_load_provided_dataset()`` (:pr:`3231`) :user:`achieveordie`
* [BUG] fix recurring instances of forgotten list comprehension brackets inside ``np.all`` (:pr:`3245`) :user:`achieveordie`, :user:`fkiraly`
* [BUG] fix ``_enforce_infer_freq`` private utility for short time series (:pr:`3287`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Delay trimming in ``ForecastingGridSearchCV until`` after transforming (:pr:`3132`) :user:`miraep8`
* [BUG] Fix tag in ``DirectReductionForecaster`` (:pr:`3257`) :user:`KishManani`
* [BUG] ensure that forecasters do not add ``pd.Series.name`` attribute (:pr:`3290`) :user:`fkiraly`
* [BUG] removes superfluous ``UserWarning`` in ``AutoETS.fit`` if ``auto=True`` and ``additive_only=True`` #3311 (:pr:`3317`) :user:`chillerobscuro`
* [BUG] fix ``ColumnEnsembleForecaster`` for hierarchical input (:pr:`3324`) :user:`fkiraly`
* [BUG] fix bug where default forecaster ``_update`` empties converter store (:pr:`3325`) :user:`fkiraly`
* [BUG] (temporary fix) remove hierarchical datatypes from recursive reduction forecasters (:pr:`3326`) :user:`fkiraly`

Parameter estimation
^^^^^^^^^^^^^^^^^^^^

* [BUG] fixed concat dunder for ``ParamFitterPipeline`` (:pr:`3262`) :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [BUG] ClaSP Segmentation fixes (:pr:`3217`) :user:`patrickzib`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

Transformations
^^^^^^^^^^^^^^^

* [BUG] fix ``Deseasonalizer._update`` (:pr:`3268`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Deprecation of row transformers (:pr:`2370`) :user:`fkiraly`
* [MNT] add soft dependency tag to ``CNNClassifier`` (:pr:`3252`) :user:`fkiraly`
* [MNT] bound ``pmdarima < 2.0.0`` (:pr:`3301`) :user:`fkiraly`
* [MNT] fix merge accident that deleted ``DtwDist`` export (:pr:`3304`) :user:`fkiraly`
* [MNT] move transformers in ``transformations.series.compose`` to ``transformations.compose`` (:pr:`3310`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`aiwalter`,
:user:`chillerobscuro`,
:user:`chrisholder`,
:user:`fkiraly`,
:user:`haskarb`,
:user:`KatieBuc`,
:user:`kcc-lion`,
:user:`KishManani`,
:user:`miraep8`,
:user:`patrickzib`,
:user:`paulbauriegel`

Version 0.13.1 - 2022-08-11
---------------------------

Highlights
~~~~~~~~~~

* forecasting reducers constructed via ``make_reduction`` now fully support global/hierarchical forecasting (:pr:`2486`) :user:`danbartl`
* forecasting metric classes now fully support hierarchical data and hierarchy averaging via ``multilevel`` argument (:pr:`2601`) :user:`fkiraly`
* probabilistic forecasting functionality for ``DynamicFactor``, ``VAR`` and ``VECM`` (:pr:`2925`, :pr:`3105`) :user:`AurumnPegasus`, :user:`lbventura`
* ``update`` features for ``AutoARIMA``, ``BATS``, ``TBATS``, and forecasting tuners (:pr:`3055`, :pr:`3068`, :pr:`3086`) :user:`fkiraly`, :user:`jelc53`
* new transformer: ``ClearSky`` transformer for solar irradiance time series (:pr:`3130`) :user:`ciaran-g`
* new transformer: ``Filter`` transformer for low/high-pass and band filtering, interfaces ``mne`` ``filter_data`` (:pr:`3067`) :user:`fkiraly`, :user:`sveameyer13`

Dependency changes
~~~~~~~~~~~~~~~~~~

* new soft dependency ``mne``, from ``Filter`` transformer
* new developer dependency ``pytest-randomly``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

All Estimators
^^^^^^^^^^^^^^

* ``get_fitted_params`` now has a private implementer interface ``_get_fitted_params``, similar to ``fit`` / ``_fit`` etc
* the undocumented ``_required_parameters`` parameter is no longer required (to be present in certain estimators)

Forecasting
^^^^^^^^^^^

* forecasting metric classes now fully support hierarchical data and hierarchy averaging via ``multilevel`` argument

Parameter estimation
^^^^^^^^^^^^^^^^^^^^

* new estimator type - parameter estimators, base class ``BaseParamFitter``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``ProbabilityThresholdEarlyClassifier`` has been deprecated and will be replaced by an early classifier of the same name in version 0.15.0.
    Interfaces will not be downwards compatible.

Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] remove custom ``__repr__`` from ``BaseTask``, inherit from ``BaseObject`` (:pr:`3049`) :user:`fkiraly`
* [ENH] default implementation for ``get_fitted_params`` and nested fitted params interface (:pr:`3077`) :user:`fkiraly`
* [ENH] remove ``_required_parameters`` interface point from ``BaseObject`` (:pr:`3152`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ensure unique instance index in ``sktime`` datasets (:pr:`3029`) :user:`fkiraly`
* [ENH] Rework of data loaders (:pr:`3109`) :user:`achieveordie`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] add check for unique column indices to mtype checks (:pr:`2971`) :user:`fkiraly`
* [ENH] Adapter from ``pd-multiindex`` to ``gluonts`` ``ListDataset`` (:pr:`2976`) :user:`TNTran92`
* [ENH] add check for non-duplicate indices in ``nested_univ`` mtype (:pr:`3029`) :user:`fkiraly`
* [BUG] Remove redundant computations in ``datatypes._utilities.get_cutoff`` (:pr:`3070`) :user:`shchur`

Forecasting
^^^^^^^^^^^

* [ENH] Reworked ``make_reduction`` for global forecasting (:pr:`2486`) :user:`danbartl`
* [ENH] flexible ``update`` behaviour of forecasting tuners (:pr:`3055`) :user:`fkiraly`
* [ENH] flexible ``update`` behaviour of ``AutoARIMA`` (:pr:`3068`) :user:`fkiraly`
* [ENH] Reducer prototype rework - experimental (:pr:`2833`) :user:`fkiraly`
* [ENH] better ``ForecastingHorizon`` construction error message (:pr:`3236`) :user:`fkiraly`
* [ENH] metrics rework part IV - hierarchical metrics (:pr:`2601`) :user:`fkiraly`
* [ENH] Reducer prototype rework - experimental (:pr:`2833`) :user:`fkiraly`
* [ENH] ``predict_interval`` capability for ``VECM`` (:pr:`2925`) :user:`AurumnPegasus`
* [ENH] "dont refit or update" option in ``evaluate`` (:pr:`2954`) :user:`fkiraly`
* [ENH] regular update for stream forecasting, and "no update" wrappers (:pr:`2955`) :user:`fkiraly`
* [ENH] Implement ``get_fitted_params`` for tuning forecasters  (:pr:`2975`) :user:`ZiyaoWei`
* [ENH] allow ``sp=None`` in the ``NaiveForecaster`` (:pr:`3043`) :user:`fkiraly`
* [MNT] remove custom ``__repr__`` from ``BaseSplitter`` (:pr:`3048`) :user:`fkiraly`
* [ENH] dedicated ``update`` for ``BATS`` and ``TBATS`` (:pr:`3086`) :user:`jelc53`
* [ENH] ``DynamicFactor`` ``predict_interval`` and ``predict_quantiles`` (:pr:`3105`) :user:`lbventura`
* [ENH] Added ``error_score`` to ``evaluate`` and forecasting tuners (:pr:`3135`) :user:`aiwalter`
* [ENH] Refactor ``CutoffSplitter`` using ``get_window`` function (:pr:`3145`) :user:`khrapovs`
* [ENH] Refactor ``SingleWindowSplitter`` using ``get_window`` function (:pr:`3146`) :user:`khrapovs`
* [ENH] Allow lists to be ``cutoff`` argument in ``CutoffSplitter`` (:pr:`3147`) :user:`khrapovs`
* [ENH] Adding ``VAR._predict_intervals`` (:pr:`3149`) :user:`lbventura`

Parameter estimation
^^^^^^^^^^^^^^^^^^^^

* [ENH] Parameter estimators and "plug in parameter" compositors (:pr:`3041`) :user:`fkiraly`

Time series annotation
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] HMM annotation estimator (:pr:`2855`) :user:`miraep8`
* [ENH] Data generator for annotation (:pr:`2996`) :user:`lmmentel`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] refactored ``KNeighborsTimeSeriesClassifier`` (:pr:`1998`) :user:`fkiraly`
* [ENH] move vector classifiers from ``_contrib`` to classification module (:pr:`2951`) :user:`MatthewMiddlehurst`
* [ENH] Various improvements to CNN Classifier base class (:pr:`2991`) :user:`AurumnPegasus`
* [ENH] weighted ensemble compositor for classifiers to allow users to build their own HIVE-COTE like ensembles (:pr:`3036`) :user:`fkiraly`
* [ENH] classifier ``fit_predict`` methods and default ``_predict`` (:pr:`3038`) :user:`fkiraly`
* [ENH] remove unused methods from ``ClassifierPipeline`` (:pr:`3042`) :user:`fkiraly`
* [ENH] refactor ``RocketClassifier`` to pipeline delegate (:pr:`3102`) :user:`fkiraly`
* [ENH] refactor ``Catch22Classifier`` to pipeline delegate (:pr:`3112`) :user:`fkiraly`
* [ENH] classifier runtime profiling utility (:pr:`3076`) :user:`fkiraly`
* [ENH] deprecate ``ProbabilityThresholdEarlyClassifier`` (:pr:`3133`) :user:`MatthewMiddlehurst`
* [ENH] classifier single class handling (:pr:`3140`) :user:`fkiraly`
* [ENH] classification evaluation utility (:pr:`3173`) :user:`TNTran92`

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Adding ``CNNRegressor`` and ``BaseDeepRegressor`` (:pr:`2902`) :user:`AurumnPegasus`
* [ENH] ``RocketRegressor`` (:pr:`3126`) :user:`fkiraly`
* [ENH] regressor pipelines, regressor delegators (:pr:`3126`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] refactored ``ColumnConcatenator``, rewrite using ``pd-multiindex`` inner mtype (:pr:`2379`) :user:`fkiraly`
* [ENH] ``__getitem__`` aka ``[ ]`` dunder for transformers, column subsetting (:pr:`2907`) :user:`fkiraly`
* [ENH] ``YtoX`` transformer to use transform endogeneous data as exogegneous (:pr:`2922`) :user:`fkiraly`
* [BUG] fixes ``RandomIntervalFeatureExtractor`` to have unique column names (:pr:`3001`) :user:`fkiraly`
* [BUG] fix for ``Differencer.inverse_transform`` not having access to data index ``freq`` (:pr:`3007`) :user:`fkiraly`
* [ENH] Refactor transformers in ``_deseasonalize`` module (:pr:`3040`) :user:`fkiraly`
* [ENH] ``Filter`` transformer from ``sktime-neuro`` (:pr:`3067`) :user:`fkiraly`
* [ENH] increase stateless scope of ``FunctionTransformer`` and ``TabularToSeriesAdaptor`` (:pr:`3087`) :user:`fkiraly`
* [ENH] ``ClearSky`` transformer for solar irradiance time series (:pr:`3130`) :user:`ciaran-g`
* [ENH] move simple ``ShapeletTransform`` from ``_contrib`` to ``transformations`` module (:pr:`3136`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] test that transformer output columns are unique (:pr:`2969`) :user:`fkiraly`
* [ENH] test estimator ``fit`` without soft dependencies (:pr:`3039`) :user:`fkiraly`
* [ENH] test all ``BaseObject`` descendants for sklearn compatibility (:pr:`3122`) :user:`fkiraly`
* [ENH] ``functools`` wrapper to preserve docstrings in estimators wrapped by ``make_mock_estimator`` (:pr:`3228`) :user:`ltsaprounis`
* [ENH] refactoring test params for ``FittedParamExtractor`` to ``get_test_params`` (:pr:`2995`) :user:`mariamjabara`
* [ENH] refactored test params for ``ColumnTransformer`` (:pr:`3008`) :user:`kcc-lion`
* [ENH] complete refactor of all remaining test params left in ``_config`` to ``get_test_params`` (:pr:`3123`) :user:`fkiraly`
* [ENH] partition design for test matrix to reduce test time to a third (:pr:`3137`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] expanding content in testing section of "adding estimator" developer docs (:pr:`2544`) :user:`aiwalter`
* [DOC] add multivariate CNN example from ``sktime-dl`` (:pr:`3002`) :user:`tobiasweede`
* [DOC] parameter checking and move of ``super.__init__`` in extension templates (:pr:`3010`) :user:`fkiraly`
* [DOC] proba forecasting notebook from pydata Berlin 2022 (:pr:`3016`) :user:`ciaran-g`, :user:`eenticott-shell`, :user:`fkiraly`
* [DOC] added docstring example for ``make_reduction`` (:pr:`3054`) :user:`aiwalter`
* [DOC] fix typo in ``segmentation_with_clasp.ipynb`` (:pr:`3060`) :user:`soma2000-lang`
* [DOC] improve splitters docstrings (:pr:`3075`) :user:`khrapovs`
* [DOC] code quality docs expanded with instructions for local code quality checking set-up (:pr:`3089`) :user:`fkiraly`
* [DOC] added NumFOCUS to sponsors website (:pr:`3093`) :user:`aiwalter`
* [DOC] added Python 3.10 reference to installation docs (:pr:`3098`) :user:`aiwalter`
* [DOC] improvements on local linting/precommit setup developer documentation (:pr:`3111`) :user:`C-mmon`
* [DOC] changed sktime logo on README (:pr:`3143`) :user:`aiwalter`
* [DOC] clarifications in the ``Deseasonalizer`` docstring (:pr:`3157`) :user:`fkiraly`
* [DOC] fix references (:pr:`3170`) :user:`aiwalter`
* [DOC] added docstring examples and cleaning (:pr:`3174`) :user:`aiwalter`
* [DOC] added more detail to step 4 of high-level steps to implementing an es… (:pr:`3200`) :user:`kcc-lion`
* [DOC] improved ``STLForecaster`` docstring (:pr:`3203`) :user:`fkiraly`
* [DOC] added notebook cell output for notebooks shown in website (:pr:`3215`) :user:`aiwalter`
* [DOC] hierarchical forecasting notebook from pydata London 2022 (:pr:`3227`) :user:`danbartl`, :user:`fkiraly`
* [DOC] cleaned up user docs and tutorials page (:pr:`3240`) :user:`fkiraly`

Fixes
~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix stray args in one ``from_multi_index_to_3d_numpy`` (:pr:`3239`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] fix forecaster default ``predict_quantiles`` for multivariate data (:pr:`3106`) :user:`fkiraly`
* [BUG] ``ExpandingWindowSplitter`` constructor ``sklearn`` conformance fix (:pr:`3121`) :user:`fkiraly`
* [BUG] fix override/defaulting of "prediction intervals" adders  (:pr:`3129`) :user:`bethrice44`
* [BUG] fix ``check_equal_time_index`` with numpy arrays as input (:pr:`3160`, :pr:`3167`) :user:`benHeid`
* [BUG] fix broken ``AutoEnsembleForecaster`` inverse variance method (:pr:`3208`) :user:`AnH0ang`
* [BUG] fixing bugs in metrics base classes and custom performance metric (:pr:`3225`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix HIVE-COTE2 sporadic test failure (:pr:`3094`) :user:`MatthewMiddlehurst`
* [BUG] fixes to ``BaseClassifier._predict_proba`` default and ``SklearnClassifierPipeline`` in case ``predict_proba`` is not implemented (:pr:`3104`) :user:`fkiraly`
* [BUG] allowing single class case in sklearn classifiers (trees/forests) (:pr:`3204`) :user:`fkiraly`
* [BUG] skip check for no. estimators in contracted classifiers (:pr:`3207`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] fixed inverse transform logic in transformer pipelines (:pr:`3085`) :user:`fkiraly`
* [BUG] fixed ``DateTimeFeatures`` inconsistent output type formats (:pr:`3223`) :user:`danbartl`
* [BUG] fixed ``Datetimefeatures`` ``day_of_year`` option not working (:pr:`3223`) :user:`danbartl`

Testing framework
^^^^^^^^^^^^^^^^^

* [BUG] address shadowing of ``object`` in ``_check_soft_dependencies`` (:pr:`3116`) :user:`fkiraly`
* [BUG] prevent circular imports in ``all_estimators`` (:pr:`3198`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] removal of pytest pyargs in CI/CD (:pr:`2928`) :user:`fkiraly`
* [MNT] fix broken Slack invite links (:pr:`3017`, :pr:`3066`) :user:`aiwalter`, :user:`Arvind644`
* [MNT] removed ``hcrystalball`` from ``all_extras`` dependency set (:pr:`3091`) :user:`aiwalter`
* [MNT] cleaning up CI workflow (:pr:`2896`) :user:`lmmentel`
* [MNT] add ``testdir`` to ``.gitignore`` (:pr:`3019`) :user:`Lovkush-A`
* [MNT] xfail known sporadic test failure #2368 (:pr:`3030``) :user:`fkiraly`
* [MNT] Update codecov github action from v2 to v3 (:pr:`3050`) :user:`miraep8`
* [MNT] bump MacOS GitHub actions host to MacOS-11 (:pr:`3107`) :user:`lmmentel`
* [MNT] temporarily exclude ``RandomShapeletTransform`` from tests (:pr:`3139`) :user:`fkiraly`
* [MNT] temporary fix for Mac CI failures: skip recurringly failing estimators (:pr:`3134`) :user:`fkiraly`
* [MNT] reduce test verbosity (:pr:`3074`) :user:`lmmentel`
* [MNT] isolate soft dependencies (:pr:`3081`) :user:`fkiraly`
* [MNT] reduce expected test time by making tests conditional on ``no-softdeps`` (:pr:`3092`) :user:`fkiraly`
* [MNT] temporarily exclude ``RandomShapeletTransform`` from tests (:pr:`3139`) :user:`fkiraly`
* [MNT] restrict changelog generator to changes to main branch (:pr:`3168`) :user:`lmmentel`
* [MNT] skip known failure case for ``VARMAX`` (:pr:`3178`) :user:`fkiraly`
* [MNT] added ``pytest-randomly`` (:pr:`3187`) :user:`aiwalter`
* [MNT] updated social links and badges, added LinkedIn badge (:pr:`3195`) :user:`aiwalter`
* [MNT] reactivate tests for ``TSFreshRelevantFeatureExtractor`` (:pr:`3196`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`achieveordie`,
:user:`aiwalter`,
:user:`AnH0ang`,
:user:`Arvind644`,
:user:`AurumnPegasus`,
:user:`benHeid`,
:user:`bethrice44`,
:user:`C-mmon`,
:user:`ciaran-g`,
:user:`danbartl`,
:user:`eenticott-shell`,
:user:`fkiraly`,
:user:`jelc53`,
:user:`kcc-lion`,
:user:`khrapovs`,
:user:`lbventura`,
:user:`lmmentel`,
:user:`Lovkush-A`,
:user:`ltsaprounis`,
:user:`mariamjabara`,
:user:`MatthewMiddlehurst`,
:user:`miraep8`,
:user:`shchur`,
:user:`soma2000-lang`,
:user:`sveameyer13`,
:user:`TNTran92`,
:user:`tobiasweede`,
:user:`ZiyaoWei`

Version 0.13.0 - 2022-07-14
---------------------------

Highlights
~~~~~~~~~~

* ``sktime`` is now ``python 3.10`` compatible, including the developer suite
* all forecasters and transformers can deal with multivariate data, by vectorization (:pr:`2864`, :pr:`2865`, :pr:`2867`, :pr:`2937`) :user:`fkiraly`
* ``BaggingForecaster`` for adding forecast intervals via bagging (:pr:`2248`) :user:`ltsaprounis`
* ``ReconcilerForecaster`` with more options for hierarchical reconciliation (:pr:`2940`) :user:`ciaran-g`
* new forecasters: ``VARMAX``, ``VECM``, ``DynamicFactor``
  (:pr:`2763`, :pr:`2829`, :pr:`2859`) :user:`KatieBuc` :user:`AurumnPegasus` :user:`lbventura` :user:`ris-bali`

Dependency changes
~~~~~~~~~~~~~~~~~~

* Python requirements and soft dependencies are now isolated to estimator classes where possible, see below.
* ``sktime`` now allows ``numpy 1.22``.
* ``prophet`` soft dependency now must be above 1.1, where it no longer depends on ``pystan``.
* indirect soft dependency on ``pystan`` has been removed.
* soft dependency on ``hcrystalball`` has been removed.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``VectorizedDF`` now supports vectorization over columns

Dependency handling
^^^^^^^^^^^^^^^^^^^

* Python requirements and soft dependencies are now isolated to estimator classes via the ``python_version`` and ``python_dependencies`` tags.
  This allows to bundle algorithms together with their dependency requirements.

Forecasting
^^^^^^^^^^^

* all forecasters can now make mulivariate forecasts. Univariate forecasters do so by iterating/vectorizing over variables.
  In that case, individual forecasters, for variables, are stored in the ``forecasters_`` attribute.
* ``ForecastingHorizon`` now stores frequency information in the ``freq`` attribute.
  It can be set in the constructor via the new ``freq`` argument, and is inferred/updated any time data is passed.

Transformations
^^^^^^^^^^^^^^^

* all transformers can now transform multivariate time series. Univariate transformers do so by iterating/vectorizing over variables.
  In that case, individual transformers, for variables, are stored in the ``transformers_`` attribute.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* deprecated: use of ForecastingHorizon methods with ``pd.Timestamp`` carrying ``freq``
  is deprecated and will raise exception from 0.14.0. Use of ``pd.Timestamp`` will remain possible.
  This due to deprecation of the ``freq`` attribute of ``pd.Timestamp`` in ``pandas``.
* from 0.14.0, public ``cutoff`` attribute of forecasters will change to ``pd.Index`` subtype, from index element.
* removed: class ``HCrystalBallForecaster``, see :pr:`2677`.

Performance metrics
^^^^^^^^^^^^^^^^^^^

* removed: ``func`` and ``name`` args from all performance metric constructors.
* changed: the ``greater_is_better`` property is replaced by the ``greater_is_better`` tag.

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* removed: ``"capability:early_prediction"`` tag from ``BaseClassifier`` descendants.
  Early classifiers are their own estimator type now.
  In order to search for early classifiers, use the ``early-classifier`` scitype string instead of the tag.

Transformations
^^^^^^^^^^^^^^^

* removed: ``Differencer`` - ``drop_na`` *argument* has been removed.
  Default of ``na_handling`` changed to ``fill_zero``
* removed: ``lag_config`` argument in ``WindowSummarizer``, please use ``lag_feature`` argument instead.

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``VectorizedDF`` to support vectorization across columns/variables (:pr:`2864`) :user:`fkiraly`
* [ENH] preserve ``index.freq`` in ``get_cutoff`` (:pr:`2908`) :user:`fkiraly`
* [ENH] extend ``get_cutoff`` to ``pd.Index`` input (:pr:`2939`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] ``BaggingForecaster`` for adding forecast intervals via bagging (:pr:`2248`) :user:`ltsaprounis`
* [ENH] auto-vectorization over columns for univariate estimators - forecasters (:pr:`2865`) :user:`fkiraly`
* [ENH] auto-vectorization over columns for univariate estimators - transformers (:pr:`2867`, :pr:`2937`) :user:`fkiraly`
* [ENH] turn private cutoff of forecasters into an index that carries ``freq`` (:pr:`2909`) :user:`fkiraly`
* [ENH] ``VECM`` forecasting model (:pr:`2829`) :user:`AurumnPegasus`
* [ENH] addressing ``freq`` deprecation in ``ForecastingHorizon`` (:pr:`2932`) :user:`khrapovs` :user:`fkiraly`
* [ENH] statsmodels ``DynamicFactor`` interface (:pr:`2859`) :user:`lbventura` :user:`ris-bali`
* [ENH] ``ReconcilerForecaster`` and hierarchical transformers update (:pr:`2940`) :user:`ciaran-g`
* [ENH] Avoid accessing ``.freq`` from ``pd.Timestamp`` by converting ``cutoff`` to ``pd.Index`` (:pr:`2965`) :user:`khrapovs`
* [ENH] ``statsmodels`` ``VARMAX`` adapter (:pr:`2763`) :user:`KatieBuc`
* [ENH] add check for forecast to have correct columns (:pr:`2972`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] extend ``ColumnSelect`` to work for scalar ``columns`` parameter (:pr:`2906`) :user:`fkiraly`
* [ENH] transformer vectorization: ensure unique column names if unvectorized output is multivariate (:pr:`2958`) :user:`fkiraly`

Fixes
~~~~~

Data loaders
^^^^^^^^^^^^

* [BUG] ``load_UCR_UEA_dataset`` checks for existence of files rather than just directories (:pr:`2899`) :user:`TonyBagnall`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixing ``get_time_index`` for 1D and 2D ``numpy`` formats (:pr:`2852`) :user:`fkiraly`
* [BUG] Fixing broken conversions from nested data frame (:pr:`2375`) :user:`fkiraly`
* [BUG] preserve ``pd-multiindex`` index names (:pr:`2999`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] loosen index check related tags and fix incorrect pipeline tag inference (:pr:`2842`) :user:`fkiraly`
* [BUG] remove non-standard ``score`` function in ``BaseGridSearch`` (:pr:`2752`) :user:`fkiraly`
* [BUG] fix ``Prophet`` to have correct output column names (:pr:`2973`) :user:`fkiraly`
* [BUG] fixing grid/random search broken delegation (:pr:`2945`) :user:`fkiraly`
* [BUG] forecaster vectorization for ``update`` and proba prediction, bugfixes (:pr:`2960`) :user:`fkiraly`
* [BUG] fix pipeline vectorization for univariate estimators (:pr:`2959`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix bug in verbose mode in CNN TSC models (:pr:`2882`) :user:`tobiasweede`
* [BUG] Early classification test fixes (:pr:`2980`) :user:`MatthewMiddlehurst`

Transformations
^^^^^^^^^^^^^^^

* [BUG] ensure ``IntervalSegmenter`` unique column output (:pr:`2970`) :user:`fkiraly`
* [BUG] fix NaN columns in bootstrap transformers (:pr:`2974`) :user:`fkiraly`
* [BUG] ensure ``TruncationTransformer.transform`` output now has same columns as input (:pr:`2999`) :user:`fkiraly`

Refactored
~~~~~~~~~~

* [ENH] ``NaiveForecaster``: remove manual vectorization layer in favour of base class vectorization (:pr:`2874`) :user:`fkiraly`
* [ENH] remove old ``multiindex-df`` index convention hack from ``VectorizedDF`` (:pr:`2863`) :user:`fkiraly`
* [ENH] delete duplicate classifier tests (:pr:`2912`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] upgrade the ``all`` modules to automatic retrieval (:pr:`2845`) :user:`fkiraly`
* [MNT] Upgrade ``prophet`` to >=1.1 and remove ``pystan`` from ``all_extras`` dependencies (:pr:`2887`) :user:`khrapovs`
* [MNT] Remove ``cmdstanpy`` from ``all_extras`` (:pr:`2900`) :user:`khrapovs`
* [MNT] estimator upper bound tag for selective version compatibility, test exclusion (:pr:`2660`) :user:`fkiraly`
* [MNT] python 3.10 upgrade with estimator version tag (:pr:`2661`) :user:`fkiraly`
* [MNT] package dependency tags (:pr:`2915`, :pr:`2994`) :user:`fkiraly`
* [MNT] soft dependency testing (:pr:`2920`) :user:`fkiraly`
* [MNT] remove Azure build tools and dependency handling instructions (:pr:`2917`) :user:`fkiraly`
* [MNT] Fix changelog generator (:pr:`2892`) :user:`lmmentel`
* [MNT] Update ``numpy`` version bound to ``<=1.22`` (:pr:`2979`) :user:`jlopezpena`
* [MNT] 0.13.0 deprecation actions (:pr:`2895`) :user:`fkiraly`
* [MNT] set number of ``pytest-xdist`` workers to ``auto`` (:pr:`2992`) :user:`fkiraly`
* [MNT] Remove ``hcrystalball`` dependency (:pr:`2858`) :user:`aiwalter`

Documentation
~~~~~~~~~~~~~

* [DOC] updated forecasting tutorial with multivariate vectorization (:pr:`3000`) :user:`fkiraly`
* [DOC] ``all_estimators`` authors variable (:pr:`2861`) :user:`fkiraly`
* [DOC] added missing credits in ``naive.py`` (:pr:`2876`) :user:`fkiraly`
* [DOC] add ``_is_vectorized`` to forecaster extension template exclusion list (:pr:`2878`) :user:`fkiraly`
* [DOC] replace ``AyushmaanSeth`` name with GitHub ID (:pr:`2911`) :user:`fkiraly`
* [DOC] Added docstrings code showing example of using ``metrics`` with ``evaluate`` (:pr:`2850`) :user:`TNTran92`
* [DOC] updated release process to current de-facto process (:pr:`2927`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`a-pasos-ruiz`,
:user:`aiwalter`,
:user:`AurumnPegasus`,
:user:`ciaran-g`,
:user:`fkiraly`,
:user:`haskarb`,
:user:`jlopezpena`,
:user:`KatieBuc`,
:user:`khrapovs`,
:user:`lbventura`,
:user:`lmmentel`,
:user:`ltsaprounis`,
:user:`MatthewMiddlehurst`,
:user:`ris-bali`,
:user:`TNTran92`,
:user:`tobiasweede`,
:user:`TonyBagnall`

Version 0.12.1 - 2022-06-28
---------------------------

Highlights
~~~~~~~~~~

* new ``ReconcilerForecaster`` estimator for reconciling forecasts using base model residuals  (:pr:`2830`) :user:`ciaran-g`
* ``|`` dunder for multiplexing and autoML, shorthand for ``MultiplexTransformer`` (:pr:`2810`) :user:`miraep8`
* lagging transformer ``Lag`` for easy generation of lags (:pr:`2783`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* upper bound ``prophet < 1.1`` due to ``cmdstanpy`` incompatibility

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* ``set_params`` now behaves identically to ``__init__`` call with corresponding parameters, including dynamic setting of tags.
  This is to fully comply with the ``sklearn`` interface assumption that this is the case. (:pr:`2835`) :user:`fkiraly`

Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] ``set_params`` to call ``reset``, to comply with ``sklearn`` parameter interface assumptions (:pr:`2835`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] make ``get_cutoff`` compatible with all time series formats, fix bug for ``VectorizedDF`` input (:pr:`2870`) :user:`fkiraly`
* [ENH] more informative error messages to diagnose wrong input format to forecasters (:pr:`2824`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] subsetting transformations (:pr:`2831`) :user:`fkiraly`

Fixes
~~~~~

Forecasting
^^^^^^^^^^^

* [BUG] fixed forecasters not updating ``cutoff`` when in vectorization mode (:pr:`2870`) :user:`fkiraly`
* [BUG] Fixing type conversion bug for probabilistic interval wrappers ``NaiveVariance`` and ``ConformalInterval`` (:pr:`2815`) :user:`bethrice44`
* [BUG] fix ``Lag`` transformer when ``numpy.int`` was passed as lag integers (:pr:`2832`) :user:`fkiraly`
* [ENH] fix ``get_window`` utility when ``window_length`` was ``None`` (:pr:`2866`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] Vectorization in transformers overwrote ``y`` with ``X`` if ``y`` was passed (:pr:`2844`) :user:`fkiraly`
* [BUG] output type check fix for ambiguous return types in vectorized ``Panel`` case (:pr:`2843`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] add missing ``Sajaysurya`` references (:pr:`2800`) :user:`fkiraly`
* [DOC] add missing ``TonyBagnall`` to contributors of 0.12.0 in changelog (:pr:`2803`) :user:`fkiraly`
* [DOC] adds solution to "no matches found" to troubleshoot section of install guide (:pr:`2786`) :user:`AurumnPegasus`
* [DOC] cleaning up transformer API reference (:pr:`2818`) :user:`fkiraly`
* [DOC] team update: remove ``TonyBagnall`` from CC (:pr:`2794`) :user:`fkiraly`
* [DOC] Added ``diviner`` by Databricks and ``statsforecast`` by Nixtla to related software (:pr:`2873`) :user:`aiwalter`

Maintenance
~~~~~~~~~~~

* [MNT] test univariate forecasting with ``pd.DataFrame`` input and longer ``fh`` (:pr:`2581`) :user:`fkiraly`
* [MNT] Address ``FutureWarnings`` from ``numpy`` (:pr:`2847`) :user:`khrapovs`
* [MNT] Fix loop reassignment (:pr:`2840`) :user:`khrapovs`

Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`AurumnPegasus`,
:user:`bethrice44`,
:user:`ciaran-g`,
:user:`fkiraly`,
:user:`khrapovs`,
:user:`miraep8`


Version 0.12.0 - 2022-06-12
---------------------------

Highlights
~~~~~~~~~~

* Time series classification: deep learning based algorithms, port of ``sktime-dl`` into ``sktime`` (:pr:`2447`) :user:`TonyBagnall`
* forecasting data splitters now support hierarchical data (:pr:`2599`) :user:`fkiraly`
* Updated forecasting and classification notebooks (:pr:`2620`, :pr:`2641`) :user:`fkiraly`
* frequently requested algorithm: Kalman filter transformers (:pr:`2611`) :user:`NoaWegerhoff` :user:`lielleravid`
* frequently requested algorithm: top-down reconciler based on forecast proportions (:pr:`2664`) :user:`ciaran-g`
* frequently requested algorithm: empirical and conformal prediction intervals after Stankeviciute et al, 2021 (:pr:`2542`, :pr:`2706`) :user:`bethrice44` :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* new soft dependencies: ``pykalman`` and ``filterpy`` (for Kalman filter transformers)

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* all estimators now reset and execute ``__init__`` at the start of ``fit`` (:pr:`2562`) :user:`fkiraly`.
  Pre ``fit`` initialization and checks can therefore also be written at the end of ``__init__`` now.
* all estimators now possess a ``clone`` method which is function equivalent to ``sklearn``'s' ``clone`` (:pr:`2565`) :user:`fkiraly`.

Forecasting
^^^^^^^^^^^

* ``ExpandingWindowSplitter`` with data individually added is now default ``cv`` in ``BaseForecaster.update_predict`` (:pr:`2679`) :user:`fkiraly`.
  Previously, not specifying ``cv`` would result in an error.

Performance metrics
^^^^^^^^^^^^^^^^^^^

* performance metrics have a new base class design and inheritance structure.
  See ``BaseForecastingErrorMetric`` docstring documentation.
  Changes to the interface are downwards compatible and lay the groundwork for further refactoring.

Time series regression
^^^^^^^^^^^^^^^^^^^^^^

* TSR base class was updated to an interface that parallels ``BaseClassifier`` (:pr:`2647`) :user:`fkiraly`.
  See the base class docstrings for specification details.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* removed: ``instance_index`` and ``time_index`` args from ``from_multi_index_to_3d_numpy``. Use ``convert`` or ``convert_to`` instead.

Forecasting
^^^^^^^^^^^

* removed: tag ``fit-in-predict``, now subsumed under ``fit_is_empty``
* deprecated: ``HCrystalBallForecaster``, will be removed in 0.13.0. See :pr:`2677`.

Performance metrics
^^^^^^^^^^^^^^^^^^^

* changed: set ``symmetric`` hyper-parameter default to ``True`` in all relative performance metrics.
* deprecated: ``func`` and ``name`` args will be removed from all performance metric constructors in 0.13.0.
  If these attributes are needed, they should be object or class attributes, and can be optional constructor arguments.
  However, it will no longer be required that all performance metrics have ``func`` and ``name`` as constructor arguments.
* deprecated: the ``greater_is_better`` property will be replaced by the ``greater_is_better`` tag, in 0.13.0.
  Until then, implementers should set the ``greater_is_better`` tag.
  Users can still call the ``greater_is_better`` property until 0.13.0, which will alias the ``greater_is_better`` tag, if set.

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^
* deprecated: ``"capability:early_prediction"`` will be removed in 0.13.0 from ``BaseClassifier`` descendants.
  Early classifiers should inherit from the learning task specific base class ``BaseEarlyClassifier`` instead.

Transformations
^^^^^^^^^^^^^^^

* removed: tag ``fit-in-transform``, now subsumed under ``fit_is_empty``
* removed: ``FeatureUnion``'s ``preserve_dataframe`` parameter
* removed: ``series_as_features.compose`` module, contents are in ``transformations.compose``
* removed: ``transformations.series.window_summarize`` module, contents are in ``transformations.series.summarize``
* changed: ``"drift"``, ``"mean"``, ``"median"``, ``"random"`` methods of ``Imputer`` now use the training set (``fit`` arguments)
  to compute parameters. For pre-0.12.0 behaviour, i.e., using the ``transform`` set, wrap the ``Imputer`` in the ``FitInTransform`` compositor.

Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] add `reset` at the start of all `fit` (:pr:`2562`) :user:`fkiraly`
* [ENH] move `clone` to `BaseObject` (:pr:`2565`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Add support to ``get_slice`` for multi-index and hierarchical data (:pr:`2761`) :user:`bethrice44`

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [ENH] TWE switch to use euclidean distance (:pr:`2639`) :user:`chrisholder`

Forecasting
^^^^^^^^^^^

* [ENH] early fit for ``NaiveVariance`` (:pr:`2546`) :user:`fkiraly`
* [ENH] empirical and conformal probabilistic forecast intervals (Stankeviciute et al, 2021)  (:pr:`2542` :pr:`2706`) :user:`bethrice44` :user:`fkiraly`
* [ENH] ``BaseSplitter`` extension: hierarchical data, direct splitting of series (:pr:`2599`) :user:`fkiraly`
* [ENH] Top-down reconciler based on forecast proportions (:pr:`2664`) :user:`ciaran-g`
* [ENH] ``HCrystalBallForecaster`` deprecation (:pr:`2675`) :user:`aiwalter`
* [ENH] add ``int`` handling to ``Prophet`` (:pr:`2709`) :user:`fkiraly`
* [ENH] Compositor for forecasting of exogeneous data before using in exogeneous forecaster (:pr:`2674`) :user:`fkiraly`
* [ENH] add ``ExpandingWindowSplitter`` as default cv in ``BaseForecaster.update_predict`` (:pr:`2679`) :user:`fkiraly`

Performance metrics
^^^^^^^^^^^^^^^^^^^

* [ENH] new probabilistic metrics for interval forecasts - empirical coverage, constraint violation (:pr:`2383`) :user:`eenticott-shell`
* [ENH] metrics rework part II - metrics internal interface refactor (:pr:`2500`) :user:`fkiraly`
* [ENH] metrics rework part III - folding metric mixins into intermediate class, interface consolidation (:pr:`2502`) :user:`fkiraly`
* [ENH] tests for probabilistic metrics (:pr:`2683`) :user:`eenticott-shell`

Pipelines
^^^^^^^^^

* [ENH] ``make_pipeline`` utility to create linear pipelines of any type (:pr:`2643`) :user:`fkiraly`

Time series classification and regression
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Transfer deep learning classifiers and regressors from ``sktime-dl`` (:pr:`2447`) :user:`TonyBagnall`
* [ENH] Proximity forest, removal of legacy conversion (:pr:`2518`) :user:`fkiraly`
* [ENH] update TSR base class, kNN time series regression (:pr:`2647`) :user:`fkiraly`
* [ENH] ``DummyClassifier``, naive classifier baseline (:pr:`2707`) :user:`ZiyaoWei`
* [ENH] pipeline for time series classification from sktime transformers and sklearn classifiers (:pr:`2718`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Kalman filter - transformers (:pr:`2611`) :user:`NoaWegerhoff` :user:`lielleravid`
* [ENH] transformer adaptor for `pandas` native methods (:pr:`2699`) :user:`fkiraly`
* [ENH] testing hierarchical input to transformers (:pr:`2721`) :user:`fkiraly`
* [ENH] ``MultiplexTransformer`` for multiplexing transformers (:pr:`2738`, :pr:`2778`, :pr:`2780`) :user:`miraep8`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] allow different import and package names in soft dependency check (:pr:`2545`) :user:`fkiraly`
* [ENH] option to exclude tests/fixtures in ``check_estimator`` (:pr:`2756`) :user:`fkiraly`
* [ENH] ``make_mock_estimator`` passing constructor args for the mocked class (:pr:`2686`) :user:`ltsaprounis`
* [ENH] ``test_update_predict_predicted_index`` for continuous data (:pr:`2701`) :user:`ltsaprounis`
* [ENH] interface compliance test to ensure sklearn compliance of constructor (:pr:`2732`) :user:`fkiraly`
* [ENH] ``check_estimators`` to run without soft dependencies (:pr:`2779`) :user:`fkiraly`
* [ENH] forecasting pipeline test which triggers conversions and failure condition in #2739 (:pr:`2790`) :user:`fkiraly`
* [ENH] expose estimator method iteration in ``TestAllEstimators`` as test fixture (:pr:`2781`) :user:`fkiraly`

Governance
^^^^^^^^^^

* [DOC] Add ``khrapovs`` to core devs (:pr:`2743`) :user:`khrapovs`
* [DOC] core dev & gsoc mentor contributions badges (:pr:`2684`) :user:`fkiraly`

Fixes
~~~~~

Clustering
^^^^^^^^^^

* [BUG] fixed constructor non-compliance with sklearn: ``TimeSeriesKMeans`` (:pr:`2773`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``pd.Series`` to ``pd.DataFrame`` mtype conversion in case series has a name (:pr:`2607`) :user:`fkiraly`
* [BUG] corrected ``Series`` to ``Panel`` conversion for numpy formats (:pr:`2638`) :user:`fkiraly`

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [BUG] fixed bug with distance factory 1d arrays (:pr:`2691`) :user:`chrisholder`
* [BUG] fixed constructor non-compliance with sklearn: ``ShapeDTW`` (:pr:`2773`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Fix incorrect ``update_predict`` arg default and docstring on ``cv`` arg (:pr:`2589`) :user:`aiwalter`
* [BUG] Fix ``Prophet`` with logistic growth #1079 (:pr:`2609`) :user:`k1m190r`
* [BUG] ``ignores-exogeneous-X`` tag correction for ``UnobservedComponents`` (:pr:`2666`) :user:`fkiraly`
* [BUG] fixed ``StackingForecaster`` for exogeneous data (:pr:`2667`) :user:`fkiraly`
* [BUG] fixed ``pmdarima`` interface index handling if ``X`` index set is strictly larger than ``y`` index set (:pr:`2673`) :user:`fkiraly`
* [BUG] Fix duration to ``int`` coercion for ``pd.tseries.offsets.BaseOffset`` (:pr:`2726`) :user:`khrapovs`
* [BUG] fixed overlap in ``NaiveVariance`` train/test set due to inclusive indexing for timestamp limits (:pr:`2760`) :user:`bethrice44`
* [BUG] fixed constructor non-compliance with sklearn: ``AutoETS`` (:pr:`2736`) :user:`fkiraly`
* [BUG] fixed constructor non-compliance with sklearn: ``UnobservedComponents`` (:pr:`2773`) :user:`fkiraly`
* [BUG] fixed ``sarimax_kwargs`` in ``ARIMA`` and ``AutoARIMA`` being incompliant with scikit-learn interface (:pr:`2731`, :pr:`2773`) :user:`fkiraly`
* [BUG] add patch to ensure column/name preservation in ``NaiveForecaster`` (:pr:`2793`) :user:`fkiraly`

Time series classification and regression
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixing constructor non-compliance with sklearn: ``KNeighborsTimeSeriesClassifier`` and ``KNeighborsTimeSeriesRegressor`` (:pr:`2737`, :pr:`2773`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] Fixed fit method of Imputer (:pr:`2362`) :user:`aiwalter`
* [BUG] fix typo in author variable for boxcox module (:pr:`2642`) :user:`fkiraly`
* [BUG] ``TransformerPipeline`` fix for vectorization edge cases and sklearn transformers (:pr:`2644`) :user:`fkiraly`
* [BUG] ``SummaryTransformer`` multivariate output fix and tests for series-to-primitives transform output (:pr:`2720`) :user:`fkiraly`
* [BUG] fixing constructor non-compliance with sklearn: ``PCATransformer`` (:pr:`2734`) :user:`fkiraly`


Maintenance
~~~~~~~~~~~

* [MNT] Added ``pytest`` flags to ``setup.cfg`` (:pr:`2535`) :user:`aiwalter`
* [MNT] Added deprecation warning for ``HCrystalBallForecaster`` (:pr:`2675`) :user:`aiwalter`
* [MNT] Replace deprecated argument ``squeeze`` with the method `.squeeze("columns")` in `pd.read_csv` (:pr:`2693`) :user:`khrapovs`
* [MNT] Replace ``pandas.DataFrame.append`` with ``pandas.concat`` to address future deprecation (:pr:`2723`) :user:`khrapovs`
* [MNT] Add [MNT] tag to PR template (:pr:`2727`) :user:`khrapovs`
* [MNT] Removed redundant ``todo`` from ``transformer_simple`` extension template (:pr:`2740`) :user:`NoaWegerhoff`
* [MNT] Address various future warnings from ``pandas`` and ``numpy`` (:pr:`2725`) :user:`khrapovs`
* [MNT] testing ``sktime`` without softdeps (:pr:`2719`) :user:`fkiraly`
* [MNT] remove accidental ``codecov`` overwrite from ``nosoftdeps`` (:pr:`2782`) :user:`fkiraly`
* [MNT] deprecation actions scheduled for 0.12.0 release (:pr:`2747`) :user:`fkiraly`

Refactored
~~~~~~~~~~

* [ENH] refactored dunder concatenation logic (:pr:`2575`) :user:`fkiraly`
* [ENH] ``get_test_params`` refactor for ``PyODAnnotator`` (:pr:`2755`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] Forecasting notebook update (:pr:`2620`) :user:`fkiraly`
* [DOC] Links to ``extension_templates`` folder (:pr:`2623`) :user:`Ris-Bali`
* [DOC] Classification notebook clean-up, added new pipelines (:pr:`2641`) :user:`fkiraly`
* [DOC] Text changes example notebooks (:pr:`2648`) :user:`lbventura`
* [DOC] update doc location of ``TimeSeriesForestClassifier`` from ``kernel_based`` to ``interval_based`` in ``get_started.rst`` (:pr:`2722`) :user:`dougollerenshaw`
* [DOC] ``update_predict`` docstrings corrected (:pr:`2671`) :user:`fkiraly`
* [DOC] Fixes in class description ``ExpandingWindowSplitter`` (:pr:`2676`) :user:`keepersas`
* [DOC] Fixed A Few Links on the Website (:pr:`2688`) :user:`asattiraju13`
* [DOC] updated utility API docs (:pr:`2703`) :user:`fkiraly`
* [DOC] Added list of interns to website (:pr:`2708`) :user:`aiwalter`
* [DOC] reserved variables listed in extension templates (:pr:`2769`) :user:`fkiraly`
* [DOC] Fix broken link to governance website page in governance.md (:pr:`2795`) :user:`DBCerigo`
* [DOC] cleaning up forecasting API reference (:pr:`2798`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`asattiraju13`,
:user:`bethrice44`,
:user:`chrisholder`,
:user:`ciaran-g`,
:user:`DBCerigo`,
:user:`dougollerenshaw`,
:user:`eenticott-shell`,
:user:`fkiraly`,
:user:`k1m190r`,
:user:`keepersas`,
:user:`khrapovs`,
:user:`lbventura`,
:user:`lielleravid`,
:user:`ltsaprounis`,
:user:`miraep8`,
:user:`NoaWegerhoff`,
:user:`Ris-Bali`,
:user:`TonyBagnall`,
:user:`ZiyaoWei`


Version 0.11.4 - 2022-05-13
---------------------------

Highlights
~~~~~~~~~~

* maintenance update for compatibility with recent ``scikit-learn 1.1.0`` release

Dependency changes
~~~~~~~~~~~~~~~~~

* Added defensive upper bound ``scikit-learn<1.2.0``

Maintenance
~~~~~~~~~~~

* [MNT] fix incompatibility with ``sklearn 1.1.0`` (:pr:`2632`, :pr:`2633`) :user:`fkiraly`
* [MNT] clean-up of ``test_random_state`` (:pr:`2593`) :user:`Ris-Bali`
* [MNT] fix side effects in ``check_estimator`` utility (:pr:`2597`) :user:`fkiraly`
* [MNT] ``_check_dl_dependencies`` warning option (:pr:`2627`) :user:`fkiraly`


Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] components retrieval utility and default `BaseForecaster._update(update_params=False)` for composites (:pr:`2596`) :user:`fkiraly`

Clustering
^^^^^^^^^^

* [ENH] Dynamic Time Warping Barycenter Averaging (DBA) (:pr:`2582`) :user:`chrisholder`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] more informative error message from ``mtype`` if no mtype can be identified (:pr:`2606`) :user:`fkiraly`

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [ENH] Twe distance (:pr:`2553`) :user:`chrisholder`

Forecasting
^^^^^^^^^^^

* [ENH] Extended sliding and expanding window splitters to allow timedelta forecasting horizon (:pr:`2551`) :user:`khrapovs`
* [ENH] Removed ``interval_width`` parameter of Prophet (:pr:`2630`) :user:`phershbe`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* decrease ensemble size for DrCIF (:pr:`2595`) :user:`TonyBagnall`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Created ``_DelegatedTransformer`` (:pr:`2612`) :user:`miraep8`
* [ENH] transformer reconcilers - add tests and improve (:pr:`2577`) :user:`ciaran-g`


Fixes
~~~~~

BaseObject
^^^^^^^^^^

* [BUG] ``BaseObject.reset`` to return ``self`` (:pr:`2613`) :user:`fkiraly`
* [BUG] typo fix in tag deprecation message (:pr:`2616`) :user:`fkiraly`

Clustering
^^^^^^^^^^

* [BUG] Clustering lloyds algorithm early exit incorrectly (:pr:`2572`) :user:`chrisholder`
* [BUG] fixed bug where no average params passed (:pr:`2592`) :user:`chrisholder`
* [BUG] Twe distance running slow due to numpy and numba interaction (:pr:`2605`) :user:`chrisholder`

Forecasting
^^^^^^^^^^^

* [BUG] Forecasting pipeline get/set params fixed for dunder generated pipelines (:pr:`2619`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [BUG] fixing side effects between test runs of the same test in the test suite (:pr:`2558`) :user:`fkiraly`


Contributors
~~~~~~~~~~~~

:user:`chrisholder`,
:user:`ciaran-g`,
:user:`fkiraly`,
:user:`khrapovs`,
:user:`miraep8`,
:user:`phershbe`,
:user:`Ris-Bali`,
:user:`TonyBagnall`


Version 0.11.3 - 2022-04-29
---------------------------

Highlights
~~~~~~~~~~

* ``sktime`` is now compatible with ``scipy 1.8.X`` versions (:pr:`2468`, :pr:`2474`) :user:`fkiraly`
* dunder method for forecasting pipelines: write ``trafo * forecaster * my_postproc`` for ``TransformedTargetForecaster`` pipeline (:pr:`2404`) :user:`fkiraly`
* dunder method for multiplexing/autoML: write ``forecaster1 | forecaster2 | forecaster3`` for ``MultiplexForecaster``, used in tuning over forecasters (:pr:`2540`) :user:`miraep8`
* dunders combine with existing transformer pipeline and feature union, e.g., ``trafo1 * trafo2 * forecaster`` or ``(trafo1 + trafo2) * forecaster``
* prediction intervals for ``UnobservedComponents`` forecaster (:pr:`2454`) :user:`juanitorduz`
* new argument ``return_tags`` of ``all_estimators`` allows listing estimators together with selected tags (:pr:`2410`) :user:`miraep8`

Dependency changes
~~~~~~~~~~~~~~~~~~

* Upper bound on ``scipy`` relaxed to ``scipy<1.9.0``, ``sktime`` is now compatible with ``scipy 1.8.X`` versions.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

All Estimators
^^^^^^^^^^^^^^

All estimators now have a ``reset`` method which resets objects a clean post-init state, keeping hyper-parameters.
Equivalent to ``clone`` but overwrites ``self``.

Forecasting
^^^^^^^^^^^

Forecasters have two new dunder methods. Invoke dunders for easy creation of a pipeline object:

* ``*`` with a transformer creates forecasting pipeline, e.g., ``my_trafo1 * my_forecaster * my_postproc``.
  Transformers before the forecaster are used for pre-processing in a ``TransformedTargetForecaster``.
  Transformers after the forecaster are used for post-processing in a ``TransformedTargetForecaster``.

* ``|`` with another forecaster creates a multiplexer, e.g., ``forecaster1 | forecaster2 | forecaster 3``.
  Result is of class ``MultiplexForecaster`` which can be combined with grid search for autoML style tuning.

Dunder methods are compatible with existing transformer dunders ``*`` (pipeline) and ``+`` (feature union).

Forecaster ``update_predict`` now accepts an additional boolean argument ``reset_forecaster``.
If ``reset_forecaster = True`` (default and current intended behaviour), forecaster state does not change.
If ``reset_forecaster = False``, then ``update``, ``predict`` sequence updates state.

In 0.13.0, the default will change to ``reset_forecaster = False``.

Deprecations
~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

Forecaster ``update_predict`` default behaviour will change from ``reset_forecaster = True`` to ``reset_forecaster = False``, from 0.13.0 (see above).

Transformations
^^^^^^^^^^^^^^^

``Differencer``: ``drop_na`` argument will be deprecated from 0.12.0 and removed in 0.13.0.
It will be replaced bz the ``na_handling`` argument and a default of ``"fill_zero"``.

``WindowSummarizer``: ``lag_config`` will be deprecated from 0.12.0 and removed in 0.13.0.
It will be replaced by the ``lag_feature`` argument and new specification syntax for it.


Enhancements
~~~~~~~~~~~~

BaseObject
^^^^^^^^^^

* [ENH] BaseObject ``reset`` functionality (:pr:`2531`) :user:`fkiraly`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] new ``_make_panel`` utility, separate from ``_make_panel_X``, with arbitrary return mtype (:pr:`2505`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] prediction intervals for ``UnobservedComponents`` forecaster (:pr:`2454`) :user:`juanitorduz`
* [ENH] remove error message on exogeneous ``X`` from DirRec reducer (:pr:`2463`) :user:`fkiraly`
* [ENH] replace ``np.arange`` by ``np.arghwere`` in splitters to enable time based indexing and selection (:pr:`2394`) :user:`khrapovs`
* [ENH] Test ``SingleWindowSplitter`` with Timedelta forecasting horizon (:pr:`2392`) :user:`khrapovs`
* [ENH] ``Aggregator``: remove index naming requirement (:pr:`2479`) :user:`ciaran-g`
* [ENH] ``MultiplexForecaster`` compatibility with multivariate, probabilistic and hierarchical forecasting (:pr:`2458`) :user:`fkiraly`
* [ENH] ``Differencer`` NA handling - "fill zero" parameter (:pr:`2487`) :user:`fkiraly`
* [ENH] Add ``random_state`` to ``statsmodels`` adapter and estimators (:pr:`2440`) :user:`ris-bali`
* [ENH] Added tests for ``MultiplexForecaster`` (:pr:`2520`) :user:`miraep8`
* [ENH] Added ``|`` dunder method for ``MultiplexForecaster`` (:pr:`2540`) :user:`miraep8`

Registry
^^^^^^^^

* [ENH] add new argument ``return_tags`` to ``all_estimators`` (:pr:`2410`) :user:`miraep8`

Testing framework
^^^^^^^^^^^^^^^^^

* [ENH] unequal length classifier scenario (:pr:`2516`) :user:`fkiraly`
* [ENH] Tests for multiple classifier input mtypes (:pr:`2508`, :pr:`2523`) :user:`fkiraly`
* [ENH] more forecaster scenarios for testing: using ``X`` (:pr:`2462`) :user:`fkiraly`
* [ENH] Logger update - ``__init__`` removal, private ``log`` attribute (:pr:`2533`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Added ``FitInTransform`` transformer (:pr:`2534`) :user:`aiwalter`

Fixes
~~~~~

Clustering
^^^^^^^^^^

* [BUG] Fixed medoids in kmedoids being taken across all data instead of cluster-wise (:pr:`2548`) :user:`chrisholder`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixing direct conversions from/to ``numpyflat`` mtype being overridden by indirect ones (:pr:`2517`) :user:`fkiraly`

Distances, kernels
^^^^^^^^^^^^^^^^^^

* [BUG] Distances fixed bug where bounding matrix was being rounded incorrectly (:pr:`2549`) :user:`chrisholder`

Forecasting
^^^^^^^^^^^

* [BUG] refactor ``_predict_moving_cutoff`` and bugfix, outer ``update_predict_single`` should be called (:pr:`2466`) :user:`fkiraly`
* [BUG] fix ``ThetaForecaster.predict_quantiles`` breaking on ``pd.DataFrame`` input (:pr:`2529`) :user:`fkiraly`
* [BUG] bugfix for default ``_predict_var`` implementation (:pr:`2538`) :user:`fkiraly`
* [BUG] ensure row index names are preserved in hierarchical forecasting when vectorizing (:pr:`2489`) :user:`fkiraly`
* [BUG] Fix type checking error due to pipeline type polymorphism when constructing nested pipelines  (:pr:`2456`) :user:`fkiraly`
* [BUG] fix for ``update_predict`` state handling bug, replace detached cutoff by ``deepcopy`` (:pr:`2557`) :user:`fkiraly`
* [BUG] Fixes the index name dependencies in ``WindowSummarizer`` (:pr:`2567`) :user:`ltsaprounis`
* [BUG] Fix non-compliant output of ``ColumnEnsembleForecaster.pred_quantiles``, ``pred_interval`` (:pr:`2512`) :user:`eenticott-shell`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fixed ``ColumnEnsembleClassifier`` handling of unequal length data (:pr:`2513`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] remove ``alpha`` arg from ``_boxcox``, remove private method dependencies, ensure scipy 1.8.0 compatibility (:pr:`2468`) :user:`fkiraly`
* [BUG] fix random state overwrite in ``MiniRocketMultivariate`` (:pr:`2563`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

* [BUG] fix accidental overwrite of default method/arg sequences in test scenarios (:pr:`2457`) :user:`fkiraly`

Refactored
~~~~~~~~~~

* [ENH] changed references to ``fit-in-transform`` to ``fit_is_empty`` (:pr:`2494`) :user:`fkiraly`
* [ENH] cleaning up ``_panel._convert`` module (:pr:`2519`) :user:`fkiraly`
* [ENH] Legacy test refactor - move ``test_data_processing``, mtype handling in ``test_classifier_output`` (:pr:`2506`) :user:`fkiraly`
* [ENH] ``MockForecaster`` without logging, ``MockUnivariateForecaster`` clean-up (:pr:`2539`) :user:`fkiraly`
* [ENH] metrics rework part I - output format tests (:pr:`2496`) :user:`fkiraly`
* [ENH] simplify ``load_from_tsfile``, support more mtypes (:pr:`2521`) :user:`fkiraly`
* [ENH] removing dead args and functions post ``_predict_moving_cutoff`` refactor (:pr:`2470`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] upgrade codecov uploader and cleanup coverage reporting (:pr:`2389`) :user:`tarpas`
* [MNT] fix soft dependency handling for ``esig`` imports (:pr:`2414`) :user:`fkiraly`
* [MNT] Make the contrib module private (:pr:`2422`) :user:`MatthewMiddlehurst`
* [MNT] disabling aggressive ``dtw_python`` import message (:pr:`2439`) :user:`KatieBuc`
* [MNT] loosen strict upper bound on ``scipy`` to 1.9.0 (:pr:`2474`) :user:`fkiraly`
* [MNT] Remove accidentally committed prob integration notebook  (:pr:`2476`) :user:`eenticott-shell`
* [MNT] speed up Facebook ``Prophet`` tests (:pr:`2497`) :user:`fkiraly`
* [MNT] Proximity forest faster test param settings (:pr:`2525`) :user:`fkiraly`
* [MNT] Fix tests to prevent all guaranteed ``check_estimator`` failures (:pr:`2411`) :user:`danbartl`
* [MNT] added ``pytest-timeout`` time limit of 10 minutes (:pr:`2532`, :pr:`2541`) :user:`fkiraly`
* [MNT] turn on tests for no state change in ``transform``, ``predict`` (:pr:`2536`) :user:`fkiraly`
* [MNT] switch scipy mirror to anaconda on windows to resolve ``gfortran`` ``FileNotFoundError`` in all CI/CD (:pr:`2561`) :user:`fkiraly`
* [MNT] Add a script to generate changelog in ``rst`` format (:pr:`2449`) :user:`lmmentel`

Documentation
~~~~~~~~~~~~~

* [DOC] Added clustering module to API docs (:pr:`2429`) :user:`aiwalter`
* [DOC] updated datatypes notebook (:pr:`2492`) :user:`fkiraly`
* [DOC] Broken Links in Testing Framework Doc (:pr:`2450`) :user:`Tomiiwa`
* [DOC] remove GSoC announcement from landing page after GSoC deadline (:pr:`2543`) :user:`GuzalBulatova`
* [DOC] fix typo in sktime install instructions, causes "invalid requirement error" if followed verbatim (:pr:`2503`) :user:`Samuel-Oyeneye`


Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`chrisholder`,
:user:`ciaran-g`,
:user:`danbartl`,
:user:`eenticott-shell`,
:user:`fkiraly`,
:user:`GuzalBulatova`,
:user:`juanitorduz`,
:user:`KatieBuc`,
:user:`khrapovs`,
:user:`lmmentel`,
:user:`ltsaprounis`,
:user:`MatthewMiddlehurst`,
:user:`miraep8`,
:user:`ris-bali`,
:user:`Samuel-Oyeneye`,
:user:`tarpas`,
:user:`Tomiiwa`

Version 0.11.2 - 2022-04-11
---------------------------

Fixes
~~~~~

* [BUG] temp workaround for unnamed levels in hierarchical X passed to aggregator (:pr:`2432`)  :user:`fkiraly`
* [BUG] forecasting pipeline dunder fix by (:pr:`2431`)  :user:`fkiraly`
* [BUG] fix erroneous direct passthrough in `ColumnEnsembleForecaster` (:pr:`2436`) :user:`fkiraly`
* [BUG] Incorrect indices returned by make_reduction on hierarchical data fixed by (:pr:`2438`) :user:`danbartl`

Version 0.11.1 - 2022-04-10
---------------------------

Highlights
~~~~~~~~~~

* GSoC 2022 application instructions - apply by Apr 19 for GSoC with sktime! (:pr:`2373`) :user:`lmmentel` :user:`Lovkush-A` :user:`fkiraly`
* enhancements and bugfixes for probabilistic and hierarchical forecasting features introduced in 0.11.0
* reconciliation transformers for hierarchical predictions (:pr:`2287`, :pr:`2292`) :user:`ciaran-g`
* pipeline, tuning and evaluation compatibility for probabilistic forecasting (:pr:`2234`, :pr:`2318`) :user:`eenticott-shell` :user:`fkiraly`
* interface to ``statsmodels`` ``SARIMAX`` (:pr:`2400`) :user:`TNTran92`
* reduction with transform-on-y predictors (e.g., lags, window summaries), and for hierarchical data (:pr:`2396`) :user:`danbartl`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* the ``pd-multiindex`` mtype was relaxed to allow arbitrary level names

Forecasting
^^^^^^^^^^^

* probabilistic forecasting interface now also available for auto-vectorization cases
* probabilistic forecasting interface now compatible with hierarchical forecasting interface

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] tsf loader to allow specification of return mtype (:pr:`2103`) :user:`ltsaprounis`
* [ENH] relax name rules for multiindex - fixed omission in ``from_multi_index_to_nested`` (:pr:`2384`) :user:`ltsaprounis`

Forecasting
^^^^^^^^^^^

* [ENH] require uniqueness from multiple alpha/coverage in interval/quantile forecasts (:pr:`2326`) :user:`fkiraly`
* [ENH] Adding ``fit`` parameters to ``VAR`` constructor #1850 (:pr:`2304`) :user:`TNTran92`
* [ENH] vectorization for probabilistic forecasting methods that return ``pd.DataFrame`` (:pr:`2355`) :user:`fkiraly`
* [ENH] adding compatibility with probabilistic and hierarchical forecasts to ``ForecastingPipeline`` and ``TransformedTargetForecaster`` (:pr:`2318`) :user:`fkiraly`
* [ENH] Allow ``pd.Timedelta`` values in ``ForecastingHorizon`` (:pr:`2333`) :user:`khrapovs`
* [ENH] probabilistic methods for ``ColumnEnsembleForecaster`` (except `predict_proba`) (:pr:`2356`) :user:`fkiraly`
* [ENH] ``NaiveVariance``: verbose arg and extended docstring (:pr:`2395`) :user:`fkiraly`
* [ENH] Grid search with probabilistic metrics (:pr:`2234`) :user:`eenticott-shell`
* [ENH] wrapper for stream forecasting (``update_predict`` use) to trigger regular refit (:pr:`2305`) :user:`fkiraly`
* [ENH] post-processing in ``TransformedTargetForecaster``, dunder method for (transformed `y`) forecasting pipelines (:pr:`2404`) :user:`fkiraly`
* [ENH] suppressing deprecation messages in ``all_estimators`` estimator retrieval, address dtw import message (:pr:`2418`) :user:`katiebuc`
* [ENH] improved error message in forecasters when receiving an incompatible input (:pr:`2314`) :user:`fkiraly`
* [ENH] ``NaiveVariance``: verbose arg and extended docstring (:pr:`2395`) :user:`fkiraly`
* [ENH] Prohibit incompatible splitter parameters (:pr:`2328`) :user:`khrapovs`
* [ENH] added interface to ``statsmodels`` ``SARIMAX`` (:pr:`2400`) :user:`TNTran92`
* [ENH] extending reducers to hierarchical data, adding transformation (:pr:`2396`) :user:`danbartl`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Faster classifier example parameters (:pr:`2378`) :user:`MatthewMiddlehurst`
* [ENH] `BaseObject.is_composite` utility, relax errors in `BaseClassifier` input checks to warnings for composites (:pr:`2366`) :user:`fkiraly`
* [ENH] Capability inference for transformer and classifier pipelines (:pr:`2367`) :user:`fkiraly`


Transformations
^^^^^^^^^^^^^^^

* [ENH] Implement reconcilers for hierarchical predictions - transformers (:pr:`2287`) :user:`ciaran-g`
* [ENH] Hierarchy aggregation transformer (:pr:`2292`) :user:`ciaran-g`
* [ENH] memory for ``WindowSummarizer`` to enable ``transform`` windows to reach into the ``fit`` time period (:pr:`2325`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] Remove jinja2 version (:pr:`2330`) :user:`aiwalter`
* [ENH] test generation error to raise and not return (:pr:`2298`) :user:`fkiraly`
* [ENH] Remove ``pd.Int64Index`` due to impending deprecation (:pr:`2339`, :pr:`2390`) :user:`khrapovs`
* [MNT] removing unused imports from ``tests._config`` (:pr:`2358`) :user:`fkiraly`
* [ENH] scenarios for hierarchical forecasting and tests for probabilistic forecast methods (:pr:`2359`) :user:`fkiraly`
* [MNT] fixing click/black incompatibility in CI (:pr:`2353`, :pr:`2372`) :user:`fkiraly`
* [ENH] tests for ``check_estimator``` tests passing (:pr:`2408`) :user:`fkiraly`
* [ENH] Fix tests to prevent guaranteed ``check_estimator`` failure (:pr:`2405`) :user:`danbartl`

Refactored
~~~~~~~~~~

* [ENH] remove non-compliant ``fit_params`` kwargs throughout the code base (:pr:`2343`) :user:`fkiraly`
* [ENH] Classification expected output test updates (:pr:`2295`) :user:`MatthewMiddlehurst`
* [ENH] Transformers module full refactor - part III, `panel` module (2nd batch) (:pr:`2253`) :user:`fkiraly`
* [ENH] Transformers module full refactor - part IV, `panel` module (3rd batch) (:pr:`2369`) :user:`fkiraly`
* [ENH] test parameter refactor: ``TSInterpolator`` (:pr:`2342`) :user:`NoaWegerhoff`
* [ENH] move "sktime forecaster tests" into ``TestAllForecasters`` class (:pr:`2311`) :user:`fkiraly`
* [ENH] upgrade ``BasePairwiseTransformer`` to use `datatypes` input conversions and checks (:pr:`2363`) :user:`fkiraly`
* [ENH] extend ``_HeterogeneousMetaEstimator`` estimator to allow mixed tuple/estimator list (:pr:`2406`) :user:`fkiraly`
* [MNT] test parameter refactor: forecasting reducers and ``ColumnEnsembleClassifier`` (:pr:`2223`) :user:`fkiraly`
* [ENH] refactoring ``test_all_transformers`` to test class architecture (:pr:`2252`) :user:`fkiraly`

Fixes
~~~~~

Forecasting
^^^^^^^^^^^

* [BUG] fix ``_update`` default for late ``fh`` pass case (:pr:`2362`) :user:`fkiraly`
* [ENH] Extract cached ``ForecastingHorizon`` methods to functions and avoid B019 error (:pr:`2364`) :user:`khrapovs`
* [ENH] ``AutoETS`` prediction intervals simplification (:pr:`2320`) :user:`fkiraly`
* [BUG] fixed ``get_time_index`` for most mtypes (:pr:`2380`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [BUG] ``TSInterpolator`` and ``nested_univ`` check fix (:pr:`2259`) :user:`fkiraly`
* [BUG][ENH] WindowSummarizer offset fix, easier lag specification (:pr:`2316`) :user:`danbartl`
* [BUG] ``FeatureUnion`` output column names fixed (:pr:`2324`) :user:`fkiraly`
* [ENH][BUG] fixes and implementations of missing ``inverse_transform`` in transformer compositions (:pr:`2322`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] fix 0.11.0 release note highlights formatting (:pr:`2310`) :user:`fkiraly`
* [DOC] typo fix constructor -> constructor in extension templates (:pr:`2348`) :user:`fkiraly`
* [DPC] fixed the issue with ``'docs/source/developer_guide/testing_framework.rst'`` (:pr:`2335`) :user:`0saurabh0`
* [DOC] Updated conda installation instructions (:pr:`2365`) :user:`RISHIKESHAVAN`
* [DOC] updated extension templates: link to docs and reference to `check_estimator` (:pr:`2303`) :user:`fkiraly`
* [DOC] Improved docstrings in forecasters (:pr:`2314`) :user:`fkiraly`
* [DOC] Added docstring examples to load data functions (:pr:`2393`) :user:`aiwalter`
* [DOC] Added platform badge to README (:pr:`2398`) :user:`aiwalter`
* [DOC] Add GSoC 2022 landing page and announcement (:pr:`2373`) :user:`lmmentel`
* [DOC] In interval_based_classification example notebook, use multivariate dataset for the multivariate examples (:pr:`1822`) :user:`ksachdeva`

Contributors
~~~~~~~~~~~~

:user:`0saurabh0`,
:user:`aiwalter`,
:user:`ciaran-g`,
:user:`danbartl`,
:user:`eenticott-shell`,
:user:`fkiraly`,
:user:`katiebuc`,
:user:`khrapovs`,
:user:`ksachdeva`,
:user:`lmmentel`,
:user:`ltsaprounis`,
:user:`MatthewMiddlehurst`,
:user:`NoaWegerhoff`,
:user:`RISHIKESHAVAN`,
:user:`TNTran92`


Version 0.11.0 - 2022-03-26
---------------------------

Highlights
~~~~~~~~~~

* multivariate forecasting, probabilistic forecasting section in forecasting tutorial (:pr:`2041`) :user:`kejsitake`
* hierarchical & global forecasting: forecaster and transformer interfaces are now compatible with hierarchical data, automatically vectorize over hierarchy levels (:pr:`2110`, :pr:`2115`, :pr:`2219`) :user:`danbartl` :user:`fkiraly`
* probabilistic forecasting: ``predict_var`` (variance forecast) and ``predict_proba`` (full distribution forecast) interfaces; performance metrics for interval and quantile forecasts (:pr:`2100`, :pr:`2130`, :pr:`2232`) :user:`eenticott-shell` :user:`fkiraly` :user:`kejsitake`
* dunder methods for transformer and classifier pipelines: write ``my_trafo1 * my_trafo2`` for pipeline, ``my_trafo1 + my_trafo2`` for ``FeatureUnion`` (:pr:`2090`, :pr:`2251`) :user:`fkiraly`
* Frequently requested: ``AutoARIMA`` from ``statsforecast`` package available as ``StatsforecastAutoARIMA`` (:pr:`2251`) :user:`FedericoGarza`
* for extenders: detailed `"creating sktime compatible estimator" guide <https://www.sktime.net/en/stable/developer_guide/add_estimators.html>`_
* for extenders: simplified extension templates for forecasters and transformers (:pr:`2161`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sktime`` has a new optional dependency set for deep learning, consisting of ``tensorflow`` and ``tensorflow-probability``
* new soft dependency: ``tslearn`` (required for ``tslearn`` clusterers)
* new soft dependency: ``statsforecast`` (required for ``StatsforecastAutoARIMA``)

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* new ``Hierarchical`` scientific type for hierarchical time series data, with mtype format ``pd_multiindex_hier`` (row-multiindexed series)
* new ``Table`` scientific type for "ordinary" tabular (2D data frame like) data which is not time series or sequential
* multiple mtype formats for the ``Table`` scientific type: ``numpy1D``, ``numpy2D``, ``pd_DataFrame_Table``, ``pd_Series_Table``, ``list_of_dict``
* new ``Proba`` scientific type for distributions and distribution like objects (used in probabilistic forecasting)

Forecasting
^^^^^^^^^^^

* forecasters now also accept inputs of ``Panel`` type (panel and global forecasters) and ``Hierarchical`` type (hierarchical forecasters)
* when a forecaster is given ``Panel`` or ``Hierarchical`` input, and only ``Series`` logic is defined, the forecaster will automatically loop over (series) instances
* when a forecaster is given ``Hierarchical`` input, and only ``Panel`` or ``Series`` logic is defined, the forecaster will automatically loop over (panel) instances
* new probabilistic forecasting interface for probabilistic forecasts:

    * new method ``predict_var(fh, X, cov=False)`` for variance forecasts, returns time series of predictive variances
    * new method ``predict_proba(fh, X, marginal=True)`` for distribution forecasts, returns ``tensorflow`` ``Distribution``

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* dunder method for pipelining classifier and transformers: ``my_trafo1 * my_trafo2 * my_clf`` will create a ``ClassifierPipeline`` (``sklearn`` compatible)

Transformations
^^^^^^^^^^^^^^^

* transformers now also accept inputs of ``Panel`` type (panel and global transformers) and ``Hierarchical`` type (hierarchical transformers)
* when a transformer is given ``Panel`` or ``Hierarchical`` input, and only ``Series`` logic is defined, the transformer will automatically loop over (series) instances
* when a transformer is given ``Hierarchical`` input, and only ``Panel`` or ``Series`` logic is defined, the transformer will automatically loop over (panel) instances
* ``Table`` scientific type is used as output of transformers returning "primitives"
* dunder method for pipelining transformers: ``my_trafo1 * my_trafo2 * my_trafo3`` will create a (single) ``TransformerPipeline`` (``sklearn`` compatible)
* dunder method for ``FeatureUnion`` of transformers: ``my_trafo1 + my_trafo2 + my_trafo3`` will create a (single) ``FeatureUnion`` (``sklearn`` compatible)
* transformer dunder pipeline is compatible with ``sklearn`` transformers, automatically wrapped in a ``TabularToSeriesAdaptor``

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* removed: ``check_is``, renamed to ``check_is_mtype`` (:pr:`1692`) :user:`mloning`

Forecasting
^^^^^^^^^^^

* removed: ``return_pred_int`` argument in forecaster ``predict``, ``fit_predict``, ``update_predict_single``. Replaced by ``predict_interval`` and ``predict_quantiles`` interface.
* deprecated: ``fit-in-predict`` tag is deprecated and renamed to ``fit_is_empty``. Old tag ``fit-in-predict`` can be used until 0.12.0 when it will be removed.
* deprecated: forecasting metrics ``symmetric`` argument default will be changed to ``False`` in 0.12.0. Until then the default is ``True``.

Transformations
^^^^^^^^^^^^^^^
* removed: series transformers no longer accept a `Z` argument - use first argument `X` instead (:pr:`1365`, :pr:`1730`)
* deprecated: ``fit-in-transform`` tag is deprecated and renamed to ``fit_is_empty``. Old tag ``fit-in-transform`` can be used until 0.12.0 when it will be removed.
* deprecated: old location in ``series_as_features`` of ``FeatureUnion``, has moved to ``transformations.compose``. Old location is still importable from until 0.12.0.
* deprecated: ``preserve_dataframe`` argument of ``FeatureUnion``, will be removed in 0.12.0.
* deprecated: old location in ``transformations.series.windows_summarizer`` of ``WindowSummarizer``, has moved to ``transformations.series.summarize``. Old location is still importable from until 0.12.0.

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

*  [ENH] cutoff getter for Series, Panel, and Hierarchical mtypes (:pr:`2115`) :user:`fkiraly`
*  [ENH] Gettimeindex to access index of hierarchical data (:pr:`2110`) :user:`danbartl`
*  [ENH] datatypes support for interval and quantile based probabilistic predictions (:pr:`2130`) :user:`fkiraly`
*  [ENH] sklearn typing util (:pr:`2208`) :user:`fkiraly`
*  [ENH] Relaxing `pd-multiindex` mtype to allow string instance index (:pr:`2262`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

*  [ENH] hierarchical mtype generator  (:pr:`2093`) :user:`ltsaprounis`


Clustering
^^^^^^^^^^

*  [ENH] ``tslearn`` added as soft dependency and used to add new clusterers. (:pr:`2048`) :user:`chrisholder`
*  [ENH] Add user option to determine return type in single problem clustering/classification problems (:pr:`2139`) :user:`TonyBagnall`


Distances, kernels
^^^^^^^^^^^^^^^^^^

*  [ENH] minor changes to Lcss distance (:pr:`2119`) :user:`TonyBagnall`
*  [ENH] factory to add 3D capability to all distances exported by distances module (:pr:`2051`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

*  [ENH] Add ``AutoARIMA`` from StatsForecast (:pr:`2251`) :user:`FedericoGarza`
*  [ENH] Naive variance prediction estimator/wrapper (:pr:`1865`) :user:`IlyasMoutawwakil`
*  [ENH] ``predict_proba`` for forecasters, `tensorflow-probability` dependency (:pr:`2100`) :user:`fkiraly`
*  [ENH] Probabilistic forecasting metrics (:pr:`2232`) :user:`eenticott-shell`
*  [ENH] ``_predict_fixed_cutoff`` for ``Hierarchical`` data  (:pr:`2094`) :user:`danbartl`
*  [ENH] Change default of percentage error functions to ``symmetric=False`` (:pr:`2069`) :user:`ciaran-g`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

*  [ENH] Add user option to determine return type in single problem clustering/classification problems (:pr:`2139`) :user:`TonyBagnall`
*  [ENH] TEASER early classification implementation (:pr:`2162`) :user:`MatthewMiddlehurst`
*  [ENH] Classifier pipeline and dunder method (:pr:`2164`) :user:`fkiraly`
*  [ENH] Introduce ``classifier_type`` tag (:pr:`2165`) :user:`MatthewMiddlehurst`
*  [ENH] sklearn model selection tests for classification (:pr:`2180`) :user:`MatthewMiddlehurst`
*  [ENH] Rocket transformer: changed precision to float32 (:pr:`2135`) :user:`RafaAyGar`

Transformations
^^^^^^^^^^^^^^^

*  [ENH] Univariate time series bootstrapping (:pr:`2065`) :user:`ltsaprounis`
*  [ENH] changed `FunctionTransformer._fit` to common signature (:pr:`2205`) :user:`fkiraly`
*  [ENH] Upgrade of ``BaseTransformer`` to use vectorization utility, hierarchical mtype compatibility (:pr:`2219`) :user:`fkiraly`
*  [ENH] ``WindowSummarizer`` to deal with hierarchical data (:pr:`2154`) :user:`danbartl`
*  [ENH] Transformer pipeline and dunder method (:pr:`2090`) :user:`fkiraly`
*  [ENH] Tabular transformer adaptor "fit in transform" parameter (:pr:`2209`) :user:`fkiraly`
*  [ENH] dunder pipelines sklearn estimator support (:pr:`2210`) :user:`fkiraly`

Testing framework
^^^^^^^^^^^^^^^^^

*  [ENH] test framework: refactor to test classes (:pr:`2142`) :user:`fkiraly`
*  [ENH] one-stop estimator validity checker (:pr:`1993`) :user:`fkiraly`

Governance
^^^^^^^^^^

*  added :user:`danbartl` to core developer list
*  added :user:`ltsaprounis` to core developer list (:pr:`2236`) :user:`ltsaprounis`


Fixed
~~~~~

*  [BUG] fixed state change caused by `ThetaForecaster.predict_quantiles` (:pr:`2108`) :user:`fkiraly`
*  [BUG] ``_make_hierarchical`` is renamed to ``_make_hierarchical`` (typo/bug) issue #2195 (:pr:`2196`) :user:`Vasudeva-bit`
*  [BUG] fix wrong output type of ``PaddingTransformer._transform`` (:pr:`2217`) :user:`fkiraly`
*  [BUG] fixing ``nested_dataframe_has_nans`` (:pr:`2216`) :user:`fkiraly`
*  [BUG] Testing vectorization for forecasters, plus various bugfixes (:pr:`2188`) :user:`fkiraly`
*  [BUG] fixed ``ignores-exogeneous-X`` tag for forecasting reducers (:pr:`2230`) :user:`fkiraly`
*  [BUG] fixing ``STLBootstrapTransformer`` error message and docstrings (:pr:`2260`) :user:`fkiraly`
*  [BUG] fix conversion interval->quantiles in `BaseForecaster`, and fix `ARIMA.predict_interval` (:pr:`2281`) :user:`fkiraly`
*  [DOC] fix broken link to CoC (:pr:`2104`) :user:`mikofski`
*  [BUG] Fix windows bug with index freq in ``VectorizedDF.__getitem__`` (:pr:`2279`) :user:`ltsaprounis`
*  [BUG] fixes duplication of Returns section in ``_predict_var`` docstring (:pr:`2306`) :user:`fkiraly`
*  [BUG] Fixed bug with ``check_pdmultiindex_panel`` (:pr:`2092`) :user:`danbartl`
*  [BUG] Fixed crash of kmeans, medoids when empty clusters are generated (:pr:`2060`) :user:`chrisholder`
*  [BUG] Same cutoff typo-fix (:pr:`2193`) :user:`cdahlin`
*  [BUG] Addressing doc build issue due to failed soft dependency imports (:pr:`2170`) :user:`fkiraly`

*  Deprecation handling: sklearn 1.2 deprecation warnings (:pr:`2190`) :user:`hmtbgc`
*  Deprecation handling: Replacing normalize by use of StandardScaler (:pr:`2167`) :user:`KishenSharma6`


Documentation
~~~~~~~~~~~~~

*  [DOC] forecaster tutorial: multivariate forecasting, probabilistic forecasting (:pr:`2041`) :user:`kejsitake`
*  [DOC] New estimator implementation guide (:pr:`2186`) :user:`fkiraly`
*  [DOC] simplified extension templates for transformers and forecasters (:pr:`2161`) :user:`fkiraly`
*  [DOC] contributing page: concrete initial steps (:pr:`2227`) :user:`fkiraly`
*  [DOC] adding "troubleshooting" link in sktime installation instructions (:pr:`2121`) :user:`eenticott-shell`
*  [DOC] enhance distance doc strings (:pr:`2122`) :user:`TonyBagnall`
*  [DOC] updated soft dependency docs with two tier check (:pr:`2182`) :user:`fkiraly`
*  [DOC] replace gitter mentions by appropriate links, references (:pr:`2187`) :user:`TonyBagnall`
*  [DOC] updated the environments doc with python version for sktime, added python 3.9 (:pr:`2199`) :user:`Vasudeva-bit`
*  [DOC] Replaced youtube link with recent PyData Global (:pr:`2191`) :user:`aiwalter`
*  [DOC] extended & cleaned docs on dependency handling (:pr:`2189`) :user:`fkiraly`
*  [DOC] migrating mentoring form to sktime google docs (:pr:`2222`) :user:`fkiraly`
*  [DOC] add scitype/mtype register pointers to docstrings in datatypes (:pr:`2160`) :user:`fkiraly`
*  [DOC] improved docstrings for HIVE-COTE v1.0 (:pr:`2239`) :user:`TonyBagnall`
*  [DOC] typo fix and minor clarification in estimator implementation guide (:pr:`2241`) :user:`fkiraly`
*  [DOC] numpydoc compliance fix of simple forecasting extension template (:pr:`2284`) :user:`fkiraly`
*  [DOC] typos in ``developer_guide.rst`` (:pr:`2131`) :user:`theanorak`
*  [DOC] fix broken link to CoC (:pr:`2104`) :user:`mikofski`
*  [DOC] minor update to tutorials (:pr:`2114`) :user:`ciaran-g`
*  [DOC] various minor doc issues (:pr:`2168`) :user:`aiwalter`

Maintenance
~~~~~~~~~~~

*  [MNT] Update release drafter (:pr:`2096`) :user:`lmmentel`
*  speed up EE tests and ColumnEnsemble example (:pr:`2124`) :user:`TonyBagnall`
*  [MNT] add xfails in `test_plotting` until #2066 is resolved (:pr:`2144`) :user:`fkiraly`
*  [MNT] add skips to entirety of `test_plotting` until #2066 is resolved (:pr:`2147`) :user:`fkiraly`
*  [ENH] improved ``deep_equals`` return message if ``dict``\ s are discrepant (:pr:`2107`) :user:`fkiraly`
*  [BUG] Addressing doc build issue due to failed soft dependency imports (:pr:`2170`) :user:`fkiraly`
*  [ENH] extending `deep_equals` for `ForecastingHorizon` (:pr:`2225`) :user:`fkiraly`
*  [ENH] unit tests for `deep_equals` utility (:pr:`2226`) :user:`fkiraly`
*  [MNT] Faster docstring examples - `ForecastingGridSearchCV`, `MultiplexForecaster` (:pr:`2229`) :user:`fkiraly`
*  [BUG] remove test for StratifiedGroupKFold (:pr:`2244`) :user:`TonyBagnall`
*  [ENH] Classifier type hints (:pr:`2246`) :user:`MatthewMiddlehurst`
*  Updated pre-commit link and also grammatically updated Coding Style docs (:pr:`2285`) :user:`Tomiiwa`
*  Update .all-contributorsrc (:pr:`2286`) :user:`Tomiiwa`
*  [ENH] Mock estimators and mock estimator generators for testing (:pr:`2197`) :user:`ltsaprounis`
*  [MNT] Deprecation removal 0.11.0 (:pr:`2271`) :user:`fkiraly`
*  [BUG] fixing pyproject and jinja2 CI failures (:pr:`2299`) :user:`fkiraly`
*  [DOC] Update PULL_REQUEST_TEMPLATE.md so PRs should start with [ENH], [DOC] or [BUG] in title (:pr:`2293`) :user:`aiwalter`
*  [MNT] add skips in `test_plotting` until #2066 is resolved (:pr:`2146`) :user:`fkiraly`

Refactored
~~~~~~~~~~

*  [ENH] Clustering experiment save results formatting (:pr:`2156`) :user:`TonyBagnall`
*  [ENH] replace ``np.isnan`` by ``pd.isnull`` in ``datatypes`` (:pr:`2220`) :user:`fkiraly`
*  [ENH] renamed ``fit-in-transform`` and ``fit-in-predict`` to ``fit_is_empty`` (:pr:`2250`) :user:`fkiraly`
*  [ENH] refactoring `test_all_classifiers` to test class architecture (:pr:`2257`) :user:`fkiraly`
*  [ENH] test parameter refactor: all classifiers (:pr:`2288`) :user:`MatthewMiddlehurst`
*  [ENH] test parameter refactor: ``Arsenal`` (:pr:`2273`) :user:`dionysisbacchus`
*  [ENH] test parameter refactor: ``RocketClassifier`` (:pr:`2166`) :user:`dionysisbacchus`
*  [ENH] test parameter refactor: ``TimeSeriesForestClassifier`` (:pr:`2277`) :user:`lielleravid`
*  [ENH] ``FeatureUnion`` refactor - moved to ``transformations``, tags, dunder method (:pr:`2231`) :user:`fkiraly`
*  [ENH] ``AutoARIMA`` from ``statsforecast`` to ``StatsForecastAutoARIMA`` (:pr:`2272`) :user:`FedericoGarza`

Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`cdahlin`,
:user:`chrisholder`,
:user:`ciaran-g`,
:user:`danbartl`,
:user:`dionysisbacchus`,
:user:`eenticott-shell`,
:user:`FedericoGarza`,
:user:`fkiraly`,
:user:`hmtbgc`,
:user:`IlyasMoutawwakil`,
:user:`kejsitake`,
:user:`KishenSharma6`,
:user:`lielleravid`,
:user:`lmmentel`,
:user:`ltsaprounis`,
:user:`MatthewMiddlehurst`,
:user:`mikofski`,
:user:`RafaAyGar`,
:user:`theanorak`,
:user:`Tomiiwa`,
:user:`TonyBagnall`,
:user:`Vasudeva-bit`,


[0.10.1] - 2022-02-20
---------------------

Highlights
~~~~~~~~~~

* This release is mainly a maintenance patch which upper bounds ``scipy<1.8.0`` to prevent bugs due to interface changes in ``scipy``.
* Once ``sktime`` is compatible with ``scipy 1.8.0``, the upper bound will be relaxed
* New forecaster: ``STLForecaster`` (:pr:`1963`) :user:`aiwalter`
* New transformer: lagged window summarizer transformation (:pr:`1924`) :user:`danbartl`
* Loaders for ``.tsf`` data format (:pr:`1934`) :user:`rakshitha123`

Dependency changes
~~~~~~~~~~~~~~~~~~
* Introduction of bound ``scipy<1.8.0``, to prevent bugs due to interface changes in ``scipy``
* Once ``sktime`` is compatible with ``scipy 1.8.0``, the upper bound will be relaxed

Added
~~~~~

Documentation
^^^^^^^^^^^^^

* [DOC] improvements to the forecasting tutorial (:pr:`1834)` :user:`baggiponte`
* [DOC] Fix wrong conda command to install packages (:pr:`1973`) :user:`schettino72``
* [DOC] Removed gitter from README (:pr:`2025`) :user:`aiwalter`
* [DOC] Fix minor documentation issues (:pr:`2035`) :user:`Saransh-cpp`
* [DOC] Fixed link from README to classification notebook (:pr:`2042`) :user:`Rubiel1`
* [DOC] Added merlion as related software (:pr:`2050`) :user:`aiwalter`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Added loaders for ``.tsf`` data format (:pr:`1934`) :user:`rakshitha123`
* [ENH] Added ``.tsf`` dataset for unit testing (:pr:`1996`) :user:`rakshitha123`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``convert`` store reset/freeze behaviour & fix of bug 1976 (:pr:`1977`) :user:`fkiraly`
* [ENH] new ``Table`` mtypes: ``pd.Series`` based, ``list`` of ``dict`` (as used in bag of words transformers) (:pr:`2076`) :user:`fkiraly``

Forecasting
^^^^^^^^^^^

* [ENH] Added ``STLForecaster`` (:pr:`1963`) :user:`aiwalter`
* [ENH] moving forecaster test params from ``_config`` into classes - all forecasters excluding reduction (:pr:`1902`) :user:`fkiraly`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Lagged window summarizer transformation (:pr:`1924`) :user:`danbartl`

Maintenance
~~~~~~~~~~~

* [MNT] Update wheels CI/CD workflow after dropping C extensions and Cython (:pr:`1972`) :user:`lmmentel`
* [MNT] Rename classification notebooks (:pr:`1980`) :user:`TonyBagnall`
* [MNT] hotfix: scipy upper bound from ``1.8.0`` (:pr:`1995`) :user:`fkiraly`
* [MNT] replace deprecated ``np.str`` and ``np.float`` (:pr:`1997`) :user:`fkiraly`
* [MNT] Remove ``pytest-xdist`` from CI-CD, un-skip `test_multiprocessing_idempotent` (:pr:`2004`) :user:`fkiraly`
* [MNT] Changing function names in datatypes check to lower_snake_case (:pr:`2014`) :user:`chicken-biryani`
* [MNT] verbose output for ``linux`` and ``mac`` tests (:pr:`2045`) :user:`Saransh-cpp`
* [MNT] GitHub Actions: cancel old but running workflows of a PR when pushing again (:pr:`2063`) :user:`RishiKumarRay`

Fixed
~~~~~
* [BUG] remove MrSEQL notebook in docs (:pr:`1974`) :user:`TonyBagnall`
* [BUG] fix import on clustering extension template (:pr:`1978`) :user:`schettino72`
* [BUG] HC2 component bugfixes (:pr:`2020`) :user:`MatthewMiddlehurst`
* [BUG] Fix a bug in ``PeriodIndex`` arithmetic (:pr:`1981`) :user:`khrapovs`
* [BUG] fix conversion of ``nested_univ`` to ``pd-multiindex`` mtype if series have names (:pr:`2000`) :user:`fkiraly`
* [BUG] ``MiniRocket`` to comply with sklearn init specification, fix ``random_state`` modification in ``__init__`` (:pr:`2027`) :user:`fkiraly`
* [BUG] naive forecaster window error (:pr:`2047`) :user:`eenticott-shell`
* [BUG] Fix silent bug in ``ColumnsEnsembleForecaster._predict`` (:pr:`2083`) :user:`aiwalter`

Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`baggiponte`,
:user:`chicken-biryani`,
:user:`danbartl`,
:user:`eenticott-shell`,
:user:`fkiraly`,
:user:`khrapovs`,
:user:`lmmentel`,
:user:`MatthewMiddlehurst`,
:user:`rakshitha123`,
:user:`RishiKumarRay`,
:user:`Rubiel1`,
:user:`Saransh-cpp`,
:user:`schettino72`,


[0.10.0] - 2022-02-02
---------------------

Highlights
~~~~~~~~~~

* ``sktime`` now supports python 3.7-3.9. Python 3.6 is no longer supported, due to end of life. Last ``sktime`` version to support python 3.6 was 0.9.0.
* ``sktime`` now supports, and requires, ``numpy>=1.21.0`` and ``statsmodels>=0.12.1``
* overhaul of docs for installation and first-time developers (:pr:`1707`) :user:`amrith-shell`
* all probabilistic forecasters now provide ``predict_interval`` and ``predict_quantiles`` interfaces
  (:pr:`1842`, :pr:`1874`, :pr:`1879`, :pr:`1910`, :pr:`1961`) :user:`fkiraly` :user:`k1m190r` :user:`kejsitake`
* new transformation based pipeline classifiers (:pr:`1721`) :user:`MatthewMiddlehurst`
* developer install for ``sktime`` no longer requires C compilers and ``cython`` (:pr:`1761`, :pr:`1847`, :pr:`1932`, :pr:`1927`) :user:`TonyBagnall`
* CI/CD moved completely to GitHub actions (:pr:`1620`, :pr:`1920`) :user:`lmmentel`


Dependency changes
~~~~~~~~~~~~~~~~~~
* ``sktime`` now supports ``python`` 3.7-3.9 on windows, mac, and unix-based systems
* ``sktime`` now supports, and requires, ``numpy>=1.21.0`` and ``statsmodels>=0.12.1``
* ``sktime`` ``Prophet`` interface now uses ``prophet`` instead of deprecated ``fbprophet``
* developer install for ``sktime`` no longer requires C compilers and ``cython``

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

New probabilistic forecasting interface for quantiles and predictive intervals:

* for all forecasters with probabilistic forecasting capability, i.e., ``capability:pred_int`` tag
* new method ``predict_interval(fh, X, coverage)`` for interval forecasts
* new method ``predict_quantiles(fh, X, alpha)`` for quantile forecasts
* both vectorized in ``coverage``, ``alpha`` and applicable to multivariate forecasting
* old ``return_pred_int`` interface is deprecated and will be removed in 0.11.0
* see forecaster base API and forecaster extension template

Convenience method to return residuals:

* all forecasters now have a method ``predict_residuals(y, X, fh)``
* if ``fh`` is not passed, in-sample residuals are computed

Transformations
^^^^^^^^^^^^^^^

Base interface refactor rolled out to series transformers (:pr:`1790`, :pr:`1795`):

* ``fit``, ``transform``, ``fit_transform`` now accept both ``Series`` and ``Panel`` as argument
* if ``Panel`` is passed to a series transformer, it is applied to all instances
* all transformers now have signature ``transform(X, y=None)`` and ``inverse_transform(X, y=None)``. This is enforced by the new base interface.
* ``Z`` (former first argument) aliases ``X`` until 0.11.0 in series transformers, will then be removed
* ``X`` (former second argument) was not used in those transformers, was changed to ``y``
* see transformer base API and transformer extension template

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* deprecated, scheduled for removal in 0.11.0: ``check_is`` renamed to ``check_is_mtype``, ``check_is`` to be removed in 0.11.0 (:pr:`1692`) :user:`mloning`

Forecasting
^^^^^^^^^^^

* deprecated, scheduled for removal in 0.11.0: ``return_pred_int`` argument in forecaster ``predict``, ``fit_predict``, ``update_predict_single``. Replaced by ``predict_interval`` and ``predict_quantiles`` interface.


Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* Removed: ``MrSEQL`` time series classifier (:pr:`1548`) :user:`TonyBagnall`
* Removed ``RISF`` and shapelet classifier (:pr:`1907`) :user:`TonyBagnall`
* ``data.io`` module moved to `datasets` (:pr:`1907`) :user:`TonyBagnall`

Transformations
^^^^^^^^^^^^^^^

* deprecated, scheduled for removal in 0.11.0: series transformers will no longer accept a `Z` argument - first argument `Z` replaced by `X` (:pr:`1365`, :pr:`1730`)

Added
~~~~~

Documentation
^^^^^^^^^^^^^

* [DOC] updates to forecaster and transformer extension template (:pr:`1774`, :pr:`1853`) :user:`fkiraly`
* [DOC] Update Prophet and ETS docstrings (:pr:`1698`) :user:`mloning`
* [DOC] updated ``get_test_params`` extension template docs regarding imports	(:pr:`1811`) :user:`fkiraly`
* [DOC] reformatted the documentation structure (:pr:`1707`) :user:`amrith-shell`
* [DOC] Added VAR to API docs (:pr:`1964`) :user:`aiwalter`
* [DOC] Updated classification notebook (:pr:`1885`) :user:`TonyBagnall`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``check_is_scitype``, cleaning up dists_kernels input checks/conversions (:pr:`1704`) :user:`fkiraly`
* [ENH] `Table` scitype and refactor of ``convert`` module (:pr:`1745`) :user:`fkiraly`
* [ENH] estimator scitype utility (:pr:`1838`) :user:`fkiraly`
* [ENH] experimental: hierarchical time series scitype	hierarchical_scitype (:pr:`1786`) :user:`fkiraly`
* [ENH] upgraded ``mtype_to_scitype`` to list-like args (:pr:`1807`) :user:`fkiraly`
* [ENH] ``check_is_mtype`` to return scitype (:pr:`1789`) :user:`fkiraly`
* [ENH] vectorization/iteration utility for `sktime` time series formats (:pr:`1806`) :user:`fkiraly`

Data sets and data loaders
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Update dataset headers (:pr:`1752`) :user:`tonybagnall`
* [ENH] Classification dataset tidy-up (:pr:`1785`) :user:`tonybagnall`
* [ENH] polymorphic data loader in contrib (:pr:`1840`) :user:`tonybagnall`
* [ENH] move functions and tests from `utils/data_io` to `datasets/_data_io` (:pr:`1777`) :user:`tonybagnall`

Clustering
^^^^^^^^^^

* [ENH] Clustering module refactor (:pr:`1864`) :user:`chrisholder`
* [ENH] ``fit`` repeated initialization in Lloyd's algorithm (:pr:`1897`) :user:`chrisholder`


Distances, kernels
^^^^^^^^^^^^^^^^^^

* [ENH] Composable distances interface prototype for numba distance module (:pr:`1858`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] Scaled Logit Transformer (:pr:`1913`, :pr:`1965`) :user:`ltsaprounis`.
* [ENH] add ``fit`` parameters to `statsmodels` Holt-Winters exponential smoothing interface (:pr:`1849`) :user:`fkiraly`
* [ENH] Add ``predict_quantiles`` to FBprophet (:pr:`1910`) :user:`kejsitake`
* [ENH] Add ```predict_quantiles`` to ets, pmdarima adapter (:pr:`1874`) :user:`kejsitake`
* [ENH] Defaults for ``_predict_interval`` and ``_predict_coverage`` (:pr:`1879`, :pr:`1961`) :user:`fkiraly`
* [ENH] refactored column ensemble forecaster (:pr:`1764`) :user:`Aparna-Sakshi`
* [ENH] Forecaster convenience method to return forecast residuals (:pr:`1770`) :user:`fkiraly`
* [ENH] Update extension template for predict_quantiles (:pr:`1780`) :user:`kejsitake`
* [ENH] Prediction intervals refactor: BATS/TBATS; bugfix for #1625; base class updates on ``predict_quantiles`` (:pr:`1842`) :user:`k1m190r`
* [ENH] Change ``_set_fh`` to a ``_check_fh`` that returns `self._fh` (:pr:`1823`) :user:`fkiraly`
* [ENH] Generalize splitters to accept timedeltas (equally spaced) (:pr:`1758`) :user:`khrapovs`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] New transformation based pipeline classifiers (:pr:`1721`) :user:`MatthewMiddlehurst`
* [ENH] ``FreshPRINCE`` params moved from `_config` into estimator (:pr:`1944`) :user:`fkiraly`
* [ENH] user selected return for classification problems data loading functions (:pr:`1799`) :user:`tonybagnall`
* [ENH] TSC refactor: ``compose`` sub-module (:pr:`1852`) :user:`tonybagnall`
* [ENH] TSC refactor: TSC column ensemble (:pr:`1859`) :user:`tonybagnall`
* [ENH] TSC refactor: TSF, RSF (:pr:`1851`) :user:`tonybagnall`
* [ENH] Replace C extensions and Cython with numba based distance calculations (:pr:`1761`, :pr:`1847`, :pr:`1932`, :pr:`1927`) :user:`TonyBagnall`.
* [ENH] introduce msm distance and adapt KNN classifier to use it (:pr:`1926`) :user:`tonybagnall`
* [ENH] Efficiency improvements for HC2	interval_speedup (:pr:`1754`) :user:`MatthewMiddlehurst`
* [ENH] classifier tests: removes replace_X_y, comments, and add contracting tests (:pr:`1800`) :user:`MatthewMiddlehurst`

Transformations
^^^^^^^^^^^^^^^

* [ENH] Transformers module full refactor - part I, ``series`` module	(:pr:`1795`) :user:`fkiraly`
* [ENH] Transformer base class DRY-ing, and ``inverse_transform``	(:pr:`1790`) :user:`fkiraly`
* [ENH] transformer base class to allow multivariate output if input is always univariate (:pr:`1706`) :user:`fkiraly`

Testing module
^^^^^^^^^^^^^^

* [ENH] Test refactor with scenarios (:pr:`1833`) :user:`fkiraly`
* [ENH] Test scenarios for advanced testing	(:pr:`1819`) :user:`fkiraly`
* [ENH] pytest conditional fixtures	(:pr:`1839`) :user:`fkiraly`
* [ENH] Test enhancements documentation (:pr:`1922`) :user:`fkiraly`
* [ENH] split tests in series_as_features into classification and regression (:pr:`1959`) :user:`tonybagnall`
* [ENH] Testing for metadata returns of ``check_is_mtype`` (:pr:`1748`) :user:`fkiraly`
* [ENH] Extended deep_equals, with precise indication of why equality fails	(:pr:`1844`) :user:`fkiraly`
* [ENH] test for ``test_create_test_instances_and_names``	fixture generation method (:pr:`1829`) :user:`fkiraly`
* [ENH] Utils module housekeeping varia	utils-housekeeping (:pr:`1820`) :user:`fkiraly`
* [ENH] Extend testing framework to test multiple instance fixtures per estimator (:pr:`1732`) :user:`fkiraly`

Governance
^^^^^^^^^^

* new CC composition, updated codeowners (:pr:`1796`)
* Add core developer: :user:`lmmentel` (:pr:`1836`)
* updated core developer list (:pr:`1841`) :user:`sumit-158`

Maintenance
^^^^^^^^^^^

* [MNT] Switch the extra dependency from `fbprophet` to `prophet` (:pr:`1958`) :user:`lmmentel`
* [MNT] Updated code dependency version, i.e. `numpy` and `statsmodels` to reduce dependency conflicts (:pr:`1921`) :user:`lmmentel`
* [MNT] Move all the CI/CD workflows over to github actions and drop azure pipelines and appveyor (:pr:`1620`, :pr:`1920`) :user:`lmemntel`
* [MNT] Refactor legacy test config	(:pr:`1792`) :user:`lmmentel`
* [FIX] Add missing init files (:pr:`1695`) :user:`mloning`
* [MNT] Add shellcheck to pre-commit (:pr:`1703`) :user:`mloning`
* [MNT] Remove assign-contributor workflow (:pr:`1702`) :user:`mloning`
* [MNT] Fail CI on missing init files (:pr:`1699`) :user:`mloning`
* [ENH] replace deprecated ``np.int``, ``np.float`` (:pr:`1734`) :user:`fkiraly`
* [MNT] Correct the bash error propagation for running notebook examples (:pr:`1816`) :user:`lmmentel`

Fixed
~~~~~

* [DOC] Fixed a typo in transformer extension template (:pr:`1901`) :user:`rakshitha123`
* [DOC] Fix typo in Setting up a development environment section (:pr:`1872`) :user:`shubhamkarande13`
* [BUG] Fix incorrect "uses `X`" tag for ARIMA and ``TrendForecaster`` (:pr:`1895`) :user:`ngupta23`
* [BUG] fix error when concatenating train and test (:pr:`1892`) :user:`tonybagnall`
* [BUG] Knn bugfix to allow GridsearchCV and usage with column ensemble (:pr:`1903`) :user:`tonybagnall`
* [BUG] Fixes various bugs in DrCIF, STSF, MUSE, Catch22 (:pr:`1869`) :user:`MatthewMiddlehurst`
* [BUG] fixing mixup of internal variables in detrender	(:pr:`1863`) :user:`fkiraly`
* [BUG] transformer base class changes and bugfixes	(:pr:`1855`) :user:`fkiraly`
* [BUG] fixed erroneous index coercion in ``convert_align_to_align_loc`` (:pr:`1911`) :user:`fkiraly`
* [BUG] bugfixes for various bugs discovered in scenario testing (:pr:`1846`) :user:`fkiraly`
* [BUG] 1523 fixing ``ForecastHorizon.to_absolute`` for freqs with anchorings	(:pr:`1830`) :user:`eenticott-shell`
* [BUG] remove duplicated input checks from ``BaseClassifier.score`` (:pr:`1813`) :user:`fkiraly`
* [BUG] fixed mtype return field in ``check_is_scitype`` (:pr:`1805`) :user:`fkiraly`
* [BUG] fix fh -> self.fh in ``predict_interval`` and ``predict_quantiles``	(:pr:`1775`) :user:`fkiraly`
* [BUG] fix incorrect docstrings and resolving confusion unequal length/spaced in panel metadata inference (:pr:`1768`) :user:`fkiraly`
* [BUG] hotfix for bug when passing multivariate `y` to boxcox transformer (:pr:`1724`) :user:`fkiraly`
* [BUG] fixes CIF breaking with CIT, added preventative test (:pr:`1709`) :user:`MatthewMiddlehurst`
* [BUG] Correct the `examples/catch22.ipynb` call to ``transform_single_feature``	(:pr:`1793`) :user:`lmmentel`
* [BUG] Fixes prophet bug concerning the internal change of exogenous X	 (:pr:`1711`) :user:`kejsitake`
* [BUG] Fix DeprecationWarning of ``pd.Series`` in sktime/utils/tests/test_datetime.py:21	(:pr:`1743`) :user:`khrapovs`
* [BUG] bugfixes in ``BaseClassifier``, updated base class docstrings (:pr:`1804`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`amrith-shell`,
:user:`Aparna-Sakshi`,
:user:`AreloTanoh`,
:user:`chrisholder`,
:user:`eenticott-shell`,
:user:`fkiraly`,
:user:`k1m190r`,
:user:`kejsitake`,
:user:`khrapovs`,
:user:`lmmentel`,
:user:`ltsaprounis`,
:user:`MatthewMiddlehurst`,
:user:`MrPr3ntice`,
:user:`mloning`,
:user:`ngupta23`,
:user:`rakshitha123`,
:user:`RNKuhns`,
:user:`shubhamkarande13`,
:user:`sumit-158`,
:user:`TonyBagnall`,

[0.9.0] - 2021-12-08
--------------------

Highlights
~~~~~~~~~~

* frequently requested: AutoARIMA ``get_fitted_params`` access for fitted order and seasonal order (:pr:`1641`) :user:`AngelPone`
* Numba distance module - efficient time series distances (:pr:`1574`) :user:`chrisholder`
* Transformers base interface refactor - default vectorization to panel data :user:`fkiraly`
* new experimental module: Time series alignment, dtw-python interface (:pr:`1264`) :user:`fkiraly`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``check_is`` renamed to ``check_is_mtype``, ``check_is`` to be deprecated in 0.10.0 (:pr:`1692`) :user:`mloning`


Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* time series classifiers now accept 2D ``np.ndarray`` by conversion to 3D rather than throwing exception (:pr:`1604`) :user:`TonyBagnall`

Transformations
^^^^^^^^^^^^^^^

Base interface refactor (:pr:`1365`, :pr:`1663`, :pr:`1706`):

* ``fit``, ``transform``, ``fit_transform`` now accept both ``Series`` and ``Panel`` as argument
* if ``Panel`` is passed to a series transformer, it is applied to all instances
* all transformers now use `X` as their first argument, `y` as their second argument. This is enforced by the new base interface.
* This was inconsistent previously between types of transformers: the series-to-series transformers were using `Z` as first argument, `X` as second argument.
* `Z` (former first argument) aliases `X` until 0.10.0 in series transformers, will then be deprecated
* `X` (former second argument) was not used in those transformers where it changed to `y`
* see new transformer extension template
* these changes will gradually be rolled out to all transformers through 0.9.X versions


New deprecations for 0.10.0
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``check_is`` renamed to ``check_is_mtype``, ``check_is`` to be deprecated in 0.10.0 (:pr:`1692`) :user:`mloning`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* MrSEQL time series classifier (:pr:`1548`) :user:`TonyBagnall`

Transformations
^^^^^^^^^^^^^^^

* series transformers will no longer accept a `Z` argument - first argument `Z` replaced by `X` (:pr:`1365`)

Added
~~~~~

Documentation
^^^^^^^^^^^^^

* [DOC] Windows installation guide for sktime development with Anaconda and PyCharm by (:pr:`1640`) :user:`jasonlines`
* [DOC] Update installation.rst (:pr:`1636`) :user:`MrPr3ntice`
* [DOC] additions to forecaster extension template (:pr:`1535`) :user:`fkiraly`
* [DOC] Add missing classes to API reference (:pr:`1571`) :user:`RNKuhns`
* [DOC] Add toggle button to make examples easy to copy (:pr:`1572`) :user:`RNKuhns`
* [DOC] Update docs from roadmap planning sessions (:pr:`1527`) :user:`mloning`
* [DOC] STLTransformer docstring and attribute (:pr:`1611`) :user:`aiwalter`
* [DOC] typos in user documentation (:pr:`1671`) :user:`marcio55afr`
* [DOC] Add links to estimator overview to README (:pr:`1691`) :user:`mloning`
* [DOC] Update Time series forest regression docstring (:pr:`800`) :user:`thayeylolu`
* [DOC] fix docstring in Feature Union (:pr:`1470`) :user:`AreloTanoh`
* [DOC] Update Prophet and ETS docstrings (:pr:`1698`) :user:`mloning`
* [DOC] Added new contributors (:pr:`1602` :pr:`1559`) :user:`Carlosbogo` :user:`freddyaboulton`

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] added ``check_is_scitype`` for scitype checks, cleaning up dists_kernels input checks/conversions (:pr:`1704`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [ENH] Auto-ETS checks models to select from based on non-negativity of data (:pr:`1615`) :user:`chernika158`
* [DOC] meta-tuning examples for docstring of ``ForecastingGridSearchCV`` (:pr:`1656`) :user:`aiwalter`

Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [ENH] new module: time series alignment; alignment distances (:pr:`1264`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Classifier test speed ups (:pr:`1599`) :user:`MatthewMiddlehurst`
* [ENH] Experiments tidy-up by (:pr:`1619`) :user:`TonyBagnall`
* [ENH] MiniRocket and MultiRocket as options for RocketClassifier (:pr:`1637`) :user:`MatthewMiddlehurst`
* [ENH] Updated classification base class typing (:pr:`1633`) :user:`chrisholder`
* [ENH] Integrate multi-rocket (:pr:`1567`) :user:`fstinner`
* TSC refactor: Interval based classification package(:pr:`1583`) :user:`MatthewMiddlehurst`
* TSC refactor: Distance based classification package (:pr:`1584`) :user:`MatthewMiddlehurst`
* TSC refactor: Feature based classification package (:pr:`1545`) :user:`MatthewMiddlehurst`


Time series distances
^^^^^^^^^^^^^^^^^^^^^

* [ENH] Numba distance module - efficient time series distances (:pr:`1574`) :user:`chrisholder`
* [ENH] Distance metric refactor (:pr:`1664`) :user:`chrisholder`

Governance
^^^^^^^^^^

* eligibility and end of tenure clarification (:pr:`1573`) :user:`fkiraly`

Maintenance
^^^^^^^^^^^

* [MNT] Update release script (:pr:`1562`) :user:`mloning`
* [MNT] Delete release-drafter.yml (:pr:`1561`) :user:`mloning`
* [MNT] Fail CI on missing init files (:pr:`1699`) :user:`mloning`


Fixed
~~~~~

Estimator registry
^^^^^^^^^^^^^^^^^^

* [BUG] Fixes to registry look-up, test suite for registry look-up (:pr:`1648`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* [BUG] Facebook prophet side effects on exogenous data X (:pr:`1711`) :user:`kejsitake`
* [BUG] fixing bug for ``_split``, accidental removal of `pandas.Index` support (:pr:`1582`) :user:`fkiraly`
* [BUG] Fix ``convert`` and ``_split`` for Numpy 1D input (:pr:`1650`) :user:`fkiraly`
* [BUG] issue with update_y_X when we refit forecaster by (:pr:`1595`) :user:`ltsaprounis`

Performance metrics, evaluation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] missing clone in `evaluate` by (:pr:`1670`) :user:`ltsaprounis`
* [BUG] fixing display via `repr` (:pr:`1566`) :user:`RNKuhns`
* [BUG] Fix `test_wilcoxon` compatibility between pandas versions (:pr:`1653`) :user:`lmmentel`


Time series alignment
^^^^^^^^^^^^^^^^^^^^^

* [BUG] missing alignment fixtures (:pr:`1661`) :user:`fkiraly`


Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Fixes :issue:`1234` (:pr:`1600`) :user:`Carlosbogo`
* [BUG] load from UCR fix (:pr:`1610`) :user:`TonyBagnall`
* [BUG] TimeSeriesForest Classifier Fix (:pr:`1588`) :user:`OliverMatthews`
* [BUG] fix parameter mismatch in ShapeDTW by (:pr:`1638`) :user:`TonyBagnall`

Transformations
^^^^^^^^^^^^^^^

* [BUG] Fix Imputer. Added Imputer tests (:pr:`1666`) :user:`aiwalter`
* [BUG] Fix `ColumnwiseTransformer` example (:pr:`1681`) :user:`mloning`
* [BUG] Fix `FeatureUnion` test failure (:pr:`1665`) :user:`lmmentel`
* [BUG] Refactor the `_diff_transform` function to be compatible with pandas 1.3.4 (:pr:`1644`) :user:`lmmentel`


Maintenance
^^^^^^^^^^^

* [MNT] fixing version clask between Numba and numpy (:pr:`1623`) :user:`TonyBagnall`
* [MNT] Fix appveyor (:pr:`1669`) :user:`mloning`
* [MNT] testing framework: replace `time.time` with time.perf_counter (:pr:`1680`) :user:`mloning`
* [MNT] Add missing init files (:pr:`1695`) :user:`mloning`


Contributors
~~~~~~~~~~~~

:user:`aiwalter`,
:user:`AngelPone`,
:user:`AreloTanoh`,
:user:`Carlosbogo`,
:user:`chernika158`,
:user:`chrisholder`,
:user:`fstinner`,
:user:`fkiraly`,
:user:`freddyaboulton`,
:user:`kejsitake`,
:user:`lmmentel`,
:user:`ltsaprounis`,
:user:`MatthewMiddlehurst`,
:user:`marcio55afr`,
:user:`MrPr3ntice`,
:user:`mloning`,
:user:`OliverMatthews`,
:user:`RNKuhns`,
:user:`thayeylolu`,
:user:`TonyBagnall`,


Full changelog
~~~~~~~~~~~~~~
https://github.com/sktime/sktime/compare/v0.8.1...v0.9.0


[0.8.1] - 2021-10-28
--------------------

Highlights
~~~~~~~~~~

* main forecasting pipelines now support multivariate forecasting - tuning, pipelines, imputers (:pr:`1376`) :user:`aiwalter`
* collection of new transformers - date-time dummies, statistical summaries, STL transform, transformer from function (:pr:`1329` :pr:`1356` :pr:`1463` :pr:`1498`) :user:`boukepostma` :user:`eyalshafran` :user:`danbartl` :user:`RNKuhns`
* new interface points for probabilistic forecasting, :code:`predict_interval` and :code:`predict_quantiles` (:pr:`1421`) :user:`SveaMeyer13`
* experimental interface for time series segmentation (:pr:`1352`) :user:`patrickzib`


New deprecations for 0.10.0
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* current prediction intervals interface in :code:`predict` via :code:`return_pred_int` will be deprecated and replaced by the new interface points :code:`predict_interval` and :code:`predict_quantiles`


Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Forecasting
^^^^^^^^^^^

* new interface points for probabilistic forecasting, :code:`predict_interval` and :code:`predict_quantiles` (:pr:`1421`) :user:`SveaMeyer13`
* changed forecasting :code:`univariate-only` tag to :code:`ignores-exogeneous-X` (:pr:`1358`) :user:`fkiraly`


Added
~~~~~

BaseEstimator/BaseObject
^^^^^^^^^^^^^^^^^^^^^^^^

* Error handling for `get_tag` (:pr:`1450`) :user:`fkiraly`

Forecasting
^^^^^^^^^^^

* statsmodels VAR interface (:pr:`1083`, :pr:`1491`) :user:`thayeylolu` :user:`fkiraly`
* multivariate :code:`TransformedTargetForecaster`, :code:`ForecastingPipeline`, :code:`BaseGridSearch`, :code:`MultiplexForecaster` (:pr:`1376`) :user:`aiwalter`
* prediction intervals for statsmodels interface :code:`_StatsModelsAdapter` (:pr:`1489`) :user:`eyalshafran`
* geometric mean based forecasting metrics  (:pr:`1472`, :pr:`837`) :user:`RNKuhns`

* new multivariate forecasting dataset, statsmodels macroeconomic data (:pr:`1553`) :user:`aiwalter` :user:`SinghShreya05`


Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* HIVE-COTE 2.0 Classifier (:pr:`1504`) :user:`MatthewMiddlehurst`
* Auto-generate d classifier capabilities summary :pr:`997` (:pr:`1229`) :user:`BINAYKUMAR943`

Transformers
^^^^^^^^^^^^

* date-time dummy feature transformer :code:`DateTimeFeatures` (:pr:`1356`) :user:`danbartl`
* statistical summary transformer, :code:`SummaryTransformer` (:pr:`1329`) :user:`RNKuhns`
* transformer factory from function, :code:`FunctionTransformer` (:pr:`1498`) :user:`boukepostma`
* STL transformation, :code:`STLTransformer` (:pr:`1463`) :user:`eyalshafran`
* Multivariate imputer (:pr:`1461`) :user:`aiwalter`

Annotation: change-points, segmentation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Clasp for time series segmentation (CIKM'21 publication) (:pr:`1352`) :user:`patrickzib`

Documentation
^^^^^^^^^^^^^

* Add badge to track pypi downloads to README (:pr:`1506`) :user:`RNKuhns`
* [DOC] Add deprecation guide (:pr:`1552`) :user:`mloning`
* [DOC] Add coverage consideration to reviewer guide (:pr:`1403`) :user:`mloning`
* [DOC] Update to TSC extension template (:pr:`1525`) :user:`TonyBagnall`

Governance
^^^^^^^^^^

* Governance change: clearer timelines and conditions for decision making (:pr:`1110`) :user:`fkiraly`
* :user:`aiwalter` joined community council (:pr:`1532`)
* :user:`SveaMeyer13`, :user:`GuzalBulatova`, and :user:`freddyaboulton` joined core devs (:pr:`1444`)

Testing framework
^^^^^^^^^^^^^^^^^

* Tests refactor: using `pytest_generate_tests` instead of loops (:pr:`1407`) :user:`fkiraly`
* Tests refactor: Adding get_test_params method to extension template (:pr:`1395`) :user:`Aparna-Sakshi`
* Changed defaults in `make_forecasting_problem` (:pr:`1477`) :user:`aiwalter`

Fixed
~~~~~

* Refactor TSC: base class (:pr:`1517`) :user:`TonyBagnall`
* Refactor TSC: Hybrid/kernel based classification package (:pr:`1557`) :user:`MatthewMiddlehurst`
* Refactor TSC: Dictionary based classification package (:pr:`1544`) :user:`MatthewMiddlehurst`
* Refactor TSC: Time series classifiers refactor/Shape_DTW (:pr:`1554`) :user:`Piyush1729`
* Refactor TSC: :code:`_muse` classifier (:pr:`1359`) :user:`BINAYKUMAR943`
* Refactor TSC: :code:`ShapeletTransformClassifier`, documentation for HC2 (:pr:`1490`) :user:`MatthewMiddlehurst`
* Refactor TSC: catch22 (:pr:`1487`) :user:`RavenRudi`
* Refactor TSC: tsfresh classifier (:pr:`1473`) :user:`kejsitake`

* Refactor forecasting: forecaster x/y checks (:pr:`1436`) :user:`fkiraly`

* [MNT] Fix appveyor failure (:pr:`1541`) :user:`freddyaboulton`
* [MNT] Fix macOS CI (:pr:`1511`) :user:`mloning`
* [MNT] Deprecate manylinux2010 (:pr:`1379`) :user:`mloning`
* [MNT] Added pre-commit hook to sort imports (:pr:`1465`) :user:`aiwalter`
* [MNT] add :code:`max_requirements`, bound statsmodels (:pr:`1479`) :user:`fkiraly`
* [MNT] Hotfix tag scitype:y typo (:pr:`1449`) :user:`aiwalter`
* [MNT] Add :code:`pydocstyle` to precommit (:pr:`890`) :user:`mloning`

* [BUG] incorrect/missing weighted geometric mean in forecasting ensemble (:pr:`1370`) :user:`fkiraly`
* [BUG] :pr:`1469`: stripping names of index X and y  (:pr:`1493`) :user:`boukepostma`
* [BUG] W-XXX frequency bug from :pr:`866` (:pr:`1409`) :user:`xiaobenbenecho`
* [BUG] Pandas.NA for unpredictable insample forecasts in AutoARIMA (:pr:`1442`) :user:`IlyasMoutawwakil`
* [BUG] missing :code:`extract_path` in :code:`_data_io` (:pr:`1475`) :user:`yairbeer`
* [BUG] Refactor sktime/.../_panels/_examples.py for tsai compatibility (:pr:`1453`) :user:`bobbys-dev`
* [BUG] Grid/random search tag fix (:pr:`1455`) :user:`fkiraly`
* [BUG] model_selection/split passed the entire DataFrame as index if DataFrame was provided (:pr:`1456`) :user:`fkiraly`
* [BUG] multivariate :code:`NaiveForecaster` was missing :code:`update` (:pr:`1457`) :user:`fkiraly`

* [DOC] docstring fixes in :code:`_proximity_forest.py` (:pr:`1531`) :user:`TonyBagnall`
* [DOC] fixes to landing page links (:pr:`1429`) :user:`Aparna-Sakshi`
* [DOC] Add DataChef blog post to community showcase (:pr:`1464`) :user:`myprogrammerpersonality`
* [DOC] Fixes broken links/estimator overview (:pr:`1445`) :user:`afzal442`
* [DOC] Remove license info from docstrings (:pr:`1437`) :user:`ronnie-llamado`


All contributors: :user:`Aparna-Sakshi`, :user:`BINAYKUMAR943`, :user:`IlyasMoutawwakil`, :user:`MatthewMiddlehurst`, :user:`Piyush1729`, :user:`RNKuhns`, :user:`RavenRudi`, :user:`SveaMeyer13`, :user:`TonyBagnall`, :user:`afzal442`, :user:`aiwalter`, :user:`bobbys-dev`, :user:`boukepostma`, :user:`danbartl`, :user:`eyalshafran`, :user:`fkiraly`, :user:`freddyaboulton`, :user:`kejsitake`, :user:`mloning`, :user:`myprogrammerpersonality`, :user:`patrickzib`, :user:`ronnie-llamado`, :user:`xiaobenbenecho`, :user:`SinghShreya05`, and :user:`yairbeer`



[0.8.0] - 2021-09-17
--------------------

Highlights
~~~~~~~~~~

* Python 3.9 support for linux/osx (:pr:`1255`) :user:`freddyaboulton`
* :code:`conda-forge` metapackage for installing `sktime` with all extras :user:`freddyaboulton`
* framework support for multivariate forecasting (:pr:`980` :pr:`1195` :pr:`1286` :pr:`1301` :pr:`1306` :pr:`1311` :pr:`1401` :pr:`1410`) :user:`aiwalter` :user:`fkiraly` :user:`thayeylolu`
* consolidated lookup of estimators and tags using :code:`registry.all_estimators` and :code:`registry.all_tags` (:pr:`1196`) :user:`fkiraly`
* [DOC] major overhaul of :code:`sktime`'s `online documentation <https://www.sktime.net/en/latest/>`_
* [DOC] `searchable, auto-updating estimators register <https://www.sktime.net/en/latest/estimator_overview.html>`_ in online documentation (:pr:`930` :pr:`1138`) :user:`afzal442` :user:`mloning`
* [MNT] working Binder in-browser notebook showcase (:pr:`1266`) :user:`corvusrabus`
* [DOC] tutorial notebook for in-memory data format conventions, validation, and conversion (:pr:`1232`) :user:`fkiraly`
* easy conversion functionality for estimator inputs, series and panel data (:pr:`1061` :pr:`1187` :pr:`1201` :pr:`1225`) :user:`fkiraly`
* consolidated tags system, dynamic tagging (:pr:`1091` :pr:`1134`) :user:`fkiraly`


Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseEstimator/BaseObject
^^^^^^^^^^^^^^^^^^^^^^^^

* estimator (class and object) capabilities are inspectable by :code:`get_tag` and :code:`get_tags` interface
* list all tags applying to an estimator type by :code:`registry/all_tags`
* list all estimators of a specific type, with certain tags, by :code:`registry/all_estimators`

In-memory data types
^^^^^^^^^^^^^^^^^^^^

* introduction of m(achine)types and scitypes for defining in-memory format conventions across all modules, see `in-memory data types tutorial <https://github.com/sktime/sktime/blob/main/examples/AA_datatypes_and_datasets.ipynb>`_
* loose conversion methods now in :code:`_convert` files in :code:`datatypes` will no longer be publicly accessible in 0.10.0

Forecasting
^^^^^^^^^^^

* Forecasters can now be passed :code:`pd.DataFrame`, :code:`pd.Series`, :code:`np.ndarray` as :code:`X` or :code:`y`, and return forecasts of the same type as passed for :code:`y`
* :code:`sktime` now supports multivariate forecasters, with all core interface methods returning sensible return types in that case
* whether forecaster can deal with multivariate series can be inspected via :code:`get_tag("scitype:y")`, which can return :code:`"univariate"`, :code:`"multivariate"`, or :code:`"both"`
* further tags have been introduced, see :code:`registry/all_tags`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* tags have been introduced, see :code:`registry/all_tags`


Added
~~~~~

Forecasting
^^^^^^^^^^^

* Multivariate :code:`ColumnEnsembleForecaster` (:pr:`1082` :pr:`1349`) :user:`fkiraly` :user:`GuzalBulatova`
* Multivariate :code:`NaiveForecaster` (:pr:`1401`) :user:`aiwalter`
* :code:`UnobservedComponents` :code:`statsmodels` wrapper (:pr:`1394`) :user:`juanitorduz`
* :code:`AutoEnsembleForecaster` (:pr:`1220`) :user:`aiwalter`
* :code:`TrendForecaster` (using :code:`sklearn` regressor for value vs time index) (:pr:`1209`) :user:`tensorflow-as-tf`
* Multivariate moving cutoff formatting (:pr:`1213`) :user:`fkiraly`
* Prophet custom seasonalities (:pr:`1378`) :user:`IlyasMoutawwakil`
* Extend aggregation functionality in :code:`EnsembleForecaster` (:pr:`1190`) :user:`GuzalBulatova`
* :code:`plot_lags` to plot series against its lags (:pr:`1330`) :user:`RNKuhns`
* Added :code:`n_best_forecasters` summary to grid searches (:pr:`1139`) :user:`aiwalter`
* Forecasting grid search: cloning more tags (:pr:`1360`) :user:`fkiraly`
* :code:`ForecastingHorizon` supporting more input types, :code:`is_relative` detection on construction from index type (:pr:`1169`) :user:`fkiraly`

Time series classification
^^^^^^^^^^^^^^^^^^^^^^^^^^

* Rotation forest time series classifier (:pr:`1391`) :user:`MatthewMiddlehurst`
* Transform classifiers (:pr:`1180`) :user:`MatthewMiddlehurst`
* New Proximity forest version (:pr:`733`) :user:`moradabaz`
* Enhancement on RISE (:pr:`975`) :user:`whackteachers`


Transformers
^^^^^^^^^^^^

* :code:`ColumnwiseTransformer` (multivariate transformer compositor) (:pr:`1044`) :user:`SveaMeyer13`
* :code:`Differencer` transformer (:pr:`945`) :user:`RNKuhns`
* :code:`FeatureSelection` transformer (:pr:`1347`) :user:`aiwalter`
* :code:`ExponentTransformer` and :code:`SqrtTransformer` (:pr:`1127`) :user:`RNKuhns`


Benchmarking and evaluation
^^^^^^^^^^^^^^^^^^^^^^^^^^^

* Critical Difference Diagrams (:pr:`1277`) :user:`SveaMeyer13`
* Classification experiments (:pr:`1260`) :user:`TonyBagnall`
* Clustering experiments (:pr:`1221`) :user:`TonyBagnall`
* change to classification experiments (:pr:`1137`) :user:`TonyBagnall`

Documentation
^^^^^^^^^^^^^

* Update documentation backend and reduce warnings in doc creation (:pr:`1199`) (:pr:`1205`) :user:`mloning`
* [DOC] Development community showcase page (:pr:`1337`) :user:`afzal442`
* [DOC] additional clarifying details to documentation guide (in developer's guide) (:pr:`1315`) :user:`RNKuhns`
* [DOC] Add annotation ext template (:pr:`1151`) :user:`mloning`
* [DOC] roadmap document (:pr:`1145`) :user:`mloning`

Testing framework
^^^^^^^^^^^^^^^^^

* unit test for absence of side effects in estimator methods (:pr:`1078`) :user:`fkiraly`


Fixed
~~~~~

* Refactor forecasting: :code:`StackingForecaster` (:pr:`1220`) :user:`aiwalter`

* Refactor TSC: DrCIF and CIF to new interface (:pr:`1269`) :user:`MatthewMiddlehurst`
* Refactor TSC: TDE additions and documentation for HC2 (:pr:`1357`) :user:`MatthewMiddlehurst`
* Refactor TSC: Arsenal additions and documentation for HC2 (:pr:`1305`) :user:`MatthewMiddlehurst`
* Refactor TSC: _cboss (:pr:`1295`) :user:`BINAYKUMAR943`
* Refactor TSC: rocket classifier (:pr:`1239`) :user:`victordremov`
* Refactor TSC: Dictionary based classifiers (:pr:`1084`) :user:`MatthewMiddlehurst`

* Refactor tests: estimator test parameters with the estimator (:pr:`1361`) :user:`Aparna-Sakshi`

* Update _data_io.py (:pr:`1308`) :user:`TonyBagnall`
* Data io (:pr:`1248`) :user:`TonyBagnall`

* [BUG] checking of input types in plotting (:pr:`1197`) :user:`fkiraly`
* [BUG] :code:`NaiveForecaster` behaviour fix for trailing NaN values (:pr:`1130`) :user:`Flix6x`
* [BUG] Fix :code:`all_estimators` when extras are missing. (:pr:`1259`) :user:`xloem`
* [BUG] Contract test fix (:pr:`1392`) :user:`MatthewMiddlehurst`
* [BUG] Data writing updates and JapaneseVowels dataset fix (:pr:`1278`) :user:`MatthewMiddlehurst`
* [BUG] Fixed ESTIMATOR_TEST_PARAMS reference in :code:`test_all_estimators` (:pr:`1406`) :user:`fkiraly`
* [BUG] remove incorrect exogeneous and return_pred_int errors (:pr:`1368`) :user:`fkiraly`
* [BUG] - broken binder and test_examples check (:pr:`1343`) :user:`fkiraly`
* [BUG] Fix minor silent issues in :code:`TransformedTargetForecaster` (:pr:`845`) :user:`aiwalter`
* [BUG] Troubleshooting for C compiler after pytest failed (:pr:`1262`) :user:`tensorflow-as-tf`
* [BUG] bugfix in tutorial documentation of univariate time series classification. (:pr:`1140`) :user:`BINAYKUMAR943`
* [BUG] removed format check from index test (:pr:`1193`) :user:`fkiraly`
* [BUG] bugfix - convertIO broken references to np.ndarray (:pr:`1191`) :user:`fkiraly`
* [BUG] STSF test fix (:pr:`1170`) :user:`MatthewMiddlehurst`
* [BUG] :code:`set_tags` call in :code:`BaseObject.clone_tags` used incorrect signature (:pr:`1179`) :user:`fkiraly`

* [DOC] Update transformer docstrings Boss (:pr:`1320`) :user:`thayeylolu`
* [DOC] Updated docstring of exp_smoothing.py (:pr:`1339`) :user:`mathco-wf`
* [DOC] updated the link in CONTRIBUTING.md (:pr:`1428`) :user:`Aparna-Sakshi`
* [DOC] Correct typo in contributing guidelines (:pr:`1398`) :user:`juanitorduz`
* [DOC] Fix community repo link (:pr:`1400`) :user:`mloning`
* [DOC] Fix minor typo in README (:pr:`1416`) :user:`justinshenk`
* [DOC] Fixed a typo in citation page (:pr:`1310`) :user:`AreloTanoh`
* [DOC] EnsembleForecaster and AutoEnsembleForecaster docstring example (:pr:`1382`) :user:`aiwalter`
* [DOC] multiple minor fixes to docs (:pr:`1328`) :user:`mloning`
* [DOC] Docstring improvements for bats, tbats, arima, croston (:pr:`1309`) :user:`Lovkush-A`
* [DOC] Update detrend module docstrings (:pr:`1335`) :user:`SveaMeyer13`
* [DOC] updated extension templates - object tags (:pr:`1340`) :user:`fkiraly`
* [DOC] Update ThetaLinesTransformer's docstring (:pr:`1312`) :user:`GuzalBulatova`
* [DOC] Update ColumnwiseTransformer and TabularToSeriesAdaptor docstrings (:pr:`1322`) :user:`GuzalBulatova`
* [DOC] Update transformer docstrings (:pr:`1314`) :user:`RNKuhns`
* [DOC] Description and link to cosine added (:pr:`1326`) :user:`AreloTanoh`
* [DOC] naive foreasting docstring edits (:pr:`1333`) :user:`AreloTanoh`
* [DOC] Update .all-contributorsrc (:pr:`1336`) :user:`pul95`
* [DOC] Typo in transformations.rst fixed (:pr:`1324`) :user:`AreloTanoh`
* [DOC] Add content to documentation guide for use in docsprint (:pr:`1297`) :user:`RNKuhns`
* [DOC] Added slack and google calendar to README (:pr:`1283`) :user:`aiwalter`
* [DOC] Add binder badge to README (:pr:`1285`) :user:`mloning`
* [DOC] docstring fix for distances/series extension templates (:pr:`1256`) :user:`fkiraly`
* [DOC] adding binder link to readme (landing page) (:pr:`1282`) :user:`fkiraly`
* [DOC] Update contributors (:pr:`1243`) :user:`mloning`
* [DOC] add conda-forge max dependency recipe to installation and readme (:pr:`1226`) :user:`fkiraly`
* [DOC] Adding table of content in the forecasting tutorial (:pr:`1200`) :user:`bilal-196`
* [DOC] Complete docstring of EnsembleForecaster  (:pr:`1165`) :user:`GuzalBulatova`
* [DOC] Add annotation to docs (:pr:`1156`) :user:`mloning`
* [DOC] Add funding (:pr:`1173`) :user:`mloning`
* [DOC] Minor update to See Also of BOSS Docstrings (:pr:`1172`) :user:`RNKuhns`
* [DOC] Refine the Docstrings for BOSS Classifiers (:pr:`1166`) :user:`RNKuhns`
* [DOC] add examples in docstrings in classification (:pr:`1164`) :user:`ltoniazzi`
* [DOC] adding example in docstring of KNeighborsTimeSeriesClassifier (:pr:`1155`) :user:`ltoniazzi`
* [DOC] Update README  (:pr:`1024`) :user:`fkiraly`
* [DOC] rework of installation guidelines (:pr:`1103`) :user:`fkiraly`

* [MNT] Update codecov config (:pr:`1396`) :user:`mloning`
* [MNT] removing tests for data downloader dependent on third party website, change in test dataset for test_time_series_neighbors (:pr:`1258`) :user:`TonyBagnall`
* [MNT] Fix appveyor CI (:pr:`1253`) :user:`mloning`
* [MNT] Update feature_request.md (:pr:`1242`) :user:`aiwalter`
* [MNT] Format setup files (:pr:`1236`) :user:`TonyBagnall`
* [MNT] Fix pydocstyle config (:pr:`1149`) :user:`mloning`
* [MNT] Update release script (:pr:`1135`) :user:`mloning`

All contributors: :user:`Aparna-Sakshi`, :user:`AreloTanoh`, :user:`BINAYKUMAR943`, :user:`Flix6x`, :user:`GuzalBulatova`, :user:`IlyasMoutawwakil`, :user:`Lovkush-A`, :user:`MatthewMiddlehurst`, :user:`RNKuhns`, :user:`SveaMeyer13`, :user:`TonyBagnall`, :user:`afzal442`, :user:`aiwalter`, :user:`bilal-196`, :user:`corvusrabus`, :user:`fkiraly`, :user:`freddyaboulton`, :user:`juanitorduz`, :user:`justinshenk`, :user:`ltoniazzi`, :user:`mathco-wf`, :user:`mloning`, :user:`moradabaz`, :user:`pul95`, :user:`tensorflow-as-tf`, :user:`thayeylolu`, :user:`victordremov`, :user:`whackteachers` and :user:`xloem`


[0.7.0] - 2021-07-12
--------------------

Added
~~~~~
* new module (experimental): Time Series Clustering (:pr:`1049`) :user:`TonyBagnall`
* new module (experimental): Pairwise transformers, kernels/distances on tabular data and panel data - base class, examples, extension templates (:pr:`1071`) :user:`fkiraly` :user:`chrisholder`
* new module (experimental): Series annotation and PyOD adapter (:pr:`1021`) :user:`fkiraly` :user:`satya-pattnaik`
* Clustering extension templates, docstrings & get_fitted_params (:pr:`1100`) :user:`fkiraly`
* New Classifier: Implementation of signature based methods.  (:pr:`714`) :user:`jambo6`
* New Forecaster: Croston's method (:pr:`730`) :user:`Riyabelle25`
* New Forecaster: ForecastingPipeline for pipelining with exog data (:pr:`967`) :user:`aiwalter`
* New Transformer: Multivariate Detrending (:pr:`1042`) :user:`SveaMeyer13`
* New Transformer: ThetaLines transformer (:pr:`923`) :user:`GuzalBulatova`
* sktime registry (:pr:`1067`) :user:`fkiraly`
* Feature/information criteria get_fitted_params (:pr:`942`) :user:`ltsaprounis`
* Add plot_correlations() to plot series and acf/pacf (:pr:`850`) :user:`RNKuhns`
* Add doc-quality tests on changed files (:pr:`752`) :user:`mloning`
* Docs: Create add_dataset.rst (:pr:`970`) :user:`Riyabelle25`
* Added two new related software packages (:pr:`1019`) :user:`aiwalter`
* Added orbit as related software (:pr:`1128`) :user:`aiwalter`
* adding fkiraly as codeowner for forecasting base classes (:pr:`989`) :user:`fkiraly`
* added mloning and aiwalter as forecasting/base code owners (:pr:`1108`) :user:`fkiraly`

Changed
~~~~~~~
* Update metric to handle y_train (:pr:`858`) :user:`RNKuhns`
* TSC base template refactor (:pr:`1026`) :user:`fkiraly`
* Forecasting refactor: base class refactor and extension template (:pr:`912`) :user:`fkiraly`
* Forecasting refactor: base/template docstring fixes, added fit_predict method (:pr:`1109`) :user:`fkiraly`
* Forecasters refactor: NaiveForecaster (:pr:`953`) :user:`fkiraly`
* Forecasters refactor: BaseGridSearch, ForecastingGridSearchCV, ForecastingRandomizedSearchCV (:pr:`1034`) :user:`GuzalBulatova`
* Forecasting refactor: polynomial trend forecaster (:pr:`1003`) :user:`thayeylolu`
* Forecasting refactor: Stacking, Multiplexer, Ensembler and TransformedTarget Forecasters (:pr:`977`) :user:`thayeylolu`
* Forecasting refactor: statsmodels and  theta forecaster (:pr:`1029`) :user:`thayeylolu`
* Forecasting refactor: reducer (:pr:`1031`) :user:`Lovkush-A`
* Forecasting refactor: ensembler, online-ensembler-forecaster and descendants (:pr:`1015`) :user:`thayeylolu`
* Forecasting refactor: TbatAdapter (:pr:`1017`) :user:`thayeylolu`
* Forecasting refactor: PmdArimaAdapter (:pr:`1016`) :user:`thayeylolu`
* Forecasting refactor: Prophet (:pr:`1005`) :user:`thayeylolu`
* Forecasting refactor: CrystallBall Forecaster (:pr:`1004`) :user:`thayeylolu`
* Forecasting refactor: default tags in BaseForecaster; added some new tags (:pr:`1013`) :user:`fkiraly`
* Forecasting refactor: removing _SktimeForecaster and horizon mixins (:pr:`1088`) :user:`fkiraly`
* Forecasting tutorial rework (:pr:`972`) :user:`fkiraly`
* Added tuning tutorial to forecasting example notebook - fkiraly suggestions on top of :pr:`1047` (:pr:`1053`) :user:`fkiraly`
* Classification: Kernel based refactor (:pr:`875`) :user:`MatthewMiddlehurst`
* Classification: catch22 Remake (:pr:`864`) :user:`MatthewMiddlehurst`
* Forecasting: Remove step_length hyper-parameter from reduction classes (:pr:`900`) :user:`mloning`
* Transformers: Make OptionalPassthrough to support multivariate input (:pr:`1112`) :user:`aiwalter`
* Transformers: Improvement to Multivariate-Detrending (:pr:`1077`) :user:`SveaMeyer13`
* Update plot_series to handle pd.Int64 and pd.Range index uniformly (:pr:`892`) :user:`Dbhasin1`
* Including floating numbers as a window length (:pr:`827`) :user:`thayeylolu`
* update docs on loading data (:pr:`885`) :user:`SveaMeyer13`
* Update docs (:pr:`887`) :user:`mloning`
* [DOC] Updated docstrings to inform that methods accept ForecastingHorizon (:pr:`872`) :user:`julramos`

Fixed
~~~~~
* Fix use of seasonal periodicity in naive model with mean strategy (from PR :pr:`917`) (:pr:`1124`) :user:`mloning`
* Fix ForecastingPipeline import (:pr:`1118`) :user:`mloning`
* Bugfix - forecasters should use internal interface _all_tags for self-inspection, not _has_tag (:pr:`1068`) :user:`fkiraly`
* bugfix: Prophet adapter fails to clone after setting parameters (:pr:`911`) :user:`Yard1`
* Fix seeding issue in Minirocket Classifier (:pr:`1094`) :user:`Lovkush-A`
* fixing soft dependencies link (:pr:`1035`) :user:`fkiraly`
* Fix minor typos in docstrings (:pr:`889`) :user:`GuzalBulatova`
* Fix manylinux CI (:pr:`914`) :user:`mloning`
* Add limits.h to ensure pip install on certain OS's (:pr:`915`) :user:`tombh`
* Fix side effect on input for Imputer and HampelFilter (:pr:`1089`) :user:`aiwalter`
* BaseCluster class issues resolved (:pr:`1075`) :user:`chrisholder`
* Cleanup metric docstrings and fix bug in _RelativeLossMixin (:pr:`999`) :user:`RNKuhns`
* minor clarifications in forecasting extension template preamble (:pr:`1069`) :user:`fkiraly`
* Fix fh in imputer method based on in-sample forecasts (:pr:`861`) :user:`julramos`
* Arsenal fix, extended capabilities and HC1 unit tests (:pr:`902`) :user:`MatthewMiddlehurst`
* minor bugfix - setting _is_fitted to False before input checks in forecasters (:pr:`941`) :user:`fkiraly`
* Properly process random_state when fitting Time Series Forest ensemble in parallel (:pr:`819`) :user:`kachayev`
* bump nbqa (:pr:`998`) :user:`MarcoGorelli`
* datetime: Construct Timedelta from parsed pandas frequency (:pr:`873`) :user:`ckastner`

All contributors: :user:`Dbhasin1`, :user:`GuzalBulatova`, :user:`Lovkush-A`, :user:`MarcoGorelli`, :user:`MatthewMiddlehurst`, :user:`RNKuhns`, :user:`Riyabelle25`, :user:`SveaMeyer13`, :user:`TonyBagnall`, :user:`Yard1`, :user:`aiwalter`, :user:`chrisholder`, :user:`ckastner`, :user:`fkiraly`, :user:`jambo6`, :user:`julramos`, :user:`kachayev`, :user:`ltsaprounis`, :user:`mloning`, :user:`thayeylolu` and :user:`tombh`


[0.6.1] - 2021-05-14
--------------------

Fixed
~~~~~
* Exclude Python 3.10 from manylinux CI (:pr:`870`) :user:`mloning`
* Fix AutoETS handling of infinite information criteria (:pr:`848`) :user:`ltsaprounis`
* Fix smape import (:pr:`851`) :user:`mloning`

Changed
~~~~~~~
* ThetaForecaster now works with initial_level (:pr:`769`) :user:`yashlamba`
* Use joblib to parallelize ensemble fitting for Rocket classifier (:pr:`796`) :user:`kachayev`
* Update maintenance tools (:pr:`829`) :user:`mloning`
* Undo pmdarima hotfix and avoid pmdarima 1.8.1 (:pr:`831`) :user:`aaronreidsmith`
* Hotfix pmdarima version (:pr:`828`) :user:`aiwalter`

Added
~~~~~
* Added Guerrero method for lambda estimation to BoxCoxTransformer (:pr:`778`) (:pr:`791`) :user:`GuzalBulatova`
* New forecasting metrics (:pr:`801`) :user:`RNKuhns`
* Implementation of DirRec reduction strategy (:pr:`779`) :user:`luiszugasti`
* Added cutoff to BaseGridSearch to use any grid search inside evaluate… (:pr:`825`) :user:`aiwalter`
* Added pd.DataFrame transformation for Imputer and HampelFilter (:pr:`830`) :user:`aiwalter`
* Added default params for some transformers (:pr:`834`) :user:`aiwalter`
* Added several docstring examples (:pr:`835`) :user:`aiwalter`
* Added skip-inverse-transform tag for Imputer and HampelFilter (:pr:`788`) :user:`aiwalter`
* Added a reference to alibi-detect (:pr:`815`) :user:`satya-pattnaik`

All contributors: :user:`GuzalBulatova`, :user:`RNKuhns`, :user:`aaronreidsmith`, :user:`aiwalter`, :user:`kachayev`, :user:`ltsaprounis`, :user:`luiszugasti`, :user:`mloning`, :user:`satya-pattnaik` and :user:`yashlamba`


[0.6.0] - 2021-04-15
--------------------

Fixed
~~~~~
* Fix counting for Github's automatic language discovery (:pr:`812`) :user:`xuyxu`
* Fix counting for Github's automatic language discovery (:pr:`811`) :user:`xuyxu`
* Fix examples CI checks (:pr:`793`) :user:`mloning`
* Fix TimeSeriesForestRegressor (:pr:`777`) :user:`mloning`
* Fix Deseasonalizer docstring (:pr:`737`) :user:`mloning`
* SettingWithCopyWarning in Prophet with exogenous data (:pr:`735`) :user:`jschemm`
* Correct docstrings for check_X and related functions (:pr:`701`) :user:`Lovkush-A`
* Fixed bugs mentioned in :pr:`694`  (:pr:`697`) :user:`AidenRushbrooke`
* fix typo in CONTRIBUTING.md (:pr:`688`) :user:`luiszugasti`
* Fix duplicacy in the contribution's list (:pr:`685`) :user:`afzal442`
* HIVE-COTE 1.0 fix (:pr:`678`) :user:`MatthewMiddlehurst`

Changed
~~~~~~~
* Update sklearn version (:pr:`810`) :user:`mloning`
* Remove soft dependency check for numba (:pr:`808`) :user:`mloning`
* Modify tests for forecasting reductions (:pr:`756`) :user:`Lovkush-A`
* Upgrade nbqa (:pr:`794`) :user:`MarcoGorelli`
* Enhanced exception message of splitters (:pr:`771`) :user:`aiwalter`
* Enhance forecasting model selection/evaluation (:pr:`739`) :user:`mloning`
* Pin PyStan version (:pr:`751`) :user:`mloning`
* master to main conversion in docs folder closes :pr:`644` (:pr:`667`) :user:`ayan-biswas0412`
* Update governance (:pr:`686`) :user:`mloning`
* remove MSM from unit tests for now (:pr:`698`) :user:`TonyBagnall`
* Make update_params=true by default (:pr:`660`) :user:`pabworks`
* update dataset names (:pr:`676`) :user:`TonyBagnall`

Added
~~~~~
* Add support for exogenous variables to forecasting reduction (:pr:`757`) :user:`mloning`
* Added forecasting docstring examples (:pr:`772`) :user:`aiwalter`
* Added the agg argument to EnsembleForecaster (:pr:`774`) :user:`Ifeanyi30`
* Added OptionalPassthrough transformer (:pr:`762`) :user:`aiwalter`
* Add doctests (:pr:`766`) :user:`mloning`
* Multiplexer forecaster (:pr:`715`) :user:`koralturkk`
* Upload source tarball to PyPI during releases (:pr:`749`) :user:`dsherry`
* Create developer guide (:pr:`734`) :user:`mloning`
* Refactor TSF classifier into TSF regressor (:pr:`693`) :user:`luiszugasti`
* Outlier detection with HampelFilter (:pr:`708`) :user:`aiwalter`
* changes to contributing.md to include directions to installation (:pr:`695`) :user:`kanand77`
* Evaluate (example and fix) (:pr:`690`) :user:`aiwalter`
* Knn unit tests (:pr:`705`) :user:`TonyBagnall`
* Knn transpose fix (:pr:`689`) :user:`TonyBagnall`
* Evaluate forecaster function (:pr:`657`) :user:`aiwalter`
* Multioutput reduction strategy for forecasting (:pr:`659`) :user:`Lovkush-A`

All contributors: :user:`AidenRushbrooke`, :user:`Ifeanyi30`, :user:`Lovkush-A`, :user:`MarcoGorelli`, :user:`MatthewMiddlehurst`, :user:`TonyBagnall`, :user:`afzal442`, :user:`aiwalter`, :user:`ayan-biswas0412`, :user:`dsherry`, :user:`jschemm`, :user:`kanand77`, :user:`koralturkk`, :user:`luiszugasti`, :user:`mloning`, :user:`pabworks` and :user:`xuyxu`


[0.5.3] - 2021-02-06
--------------------

Fixed
~~~~~
* Fix reduced regression forecaster reference (:pr:`658`) :user:`mloning`
* Address Bug :pr:`640` (:pr:`642`) :user:`patrickzib`
* Ed knn (:pr:`638`) :user:`TonyBagnall`
* Euclidean distance for KNNs (:pr:`636`) :user:`goastler`

Changed
~~~~~~~
* Pin NumPy 1.19 (:pr:`643`) :user:`mloning`
* Update CoC committee (:pr:`614`) :user:`mloning`
* Benchmarking issue141 (:pr:`492`) :user:`ViktorKaz`
* Catch22 Refactor & Multithreading (:pr:`615`) :user:`MatthewMiddlehurst`

Added
~~~~~
* Create new factory method for forecasting via reduction (:pr:`635`) :user:`Lovkush-A`
* Feature ForecastingRandomizedSearchCV (:pr:`634`) :user:`pabworks`
* Added Imputer for missing values (:pr:`637`) :user:`aiwalter`
* Add expanding window splitter (:pr:`627`) :user:`koralturkk`
* Forecasting User Guide (:pr:`595`) :user:`Lovkush-A`
* Add data processing functionality to convert between data formats (:pr:`553`) :user:`RNKuhns`
* Add basic parallel support for `ElasticEnsemble` (:pr:`546`) :user:`xuyxu`

All contributors: :user:`Lovkush-A`, :user:`MatthewMiddlehurst`, :user:`RNKuhns`, :user:`TonyBagnall`, :user:`ViktorKaz`, :user:`aiwalter`, :user:`goastler`, :user:`koralturkk`, :user:`mloning`, :user:`pabworks`, :user:`patrickzib` and :user:`xuyxu`

[0.5.2] - 2021-01-13
--------------------

Fixed
~~~~~
* Fix ModuleNotFoundError issue (:pr:`613`) :user:`Hephaest`
* Fixes _fit(X) in KNN (:pr:`610`) :user:`TonyBagnall`
* UEA TSC module improvements 2 (:pr:`599`) :user:`TonyBagnall`
* Fix sktime.classification.frequency_based not found error (:pr:`606`) :user:`Hephaest`
* UEA TSC module improvements 1 (:pr:`579`) :user:`TonyBagnall`
* Relax numba pinning (:pr:`593`) :user:`dhirschfeld`
* Fix fh.to_relative() bug for DatetimeIndex (:pr:`582`) :user:`aiwalter`

All contributors: :user:`Hephaest`, :user:`MatthewMiddlehurst`, :user:`TonyBagnall`, :user:`aiwalter` and :user:`dhirschfeld`

[0.5.1] - 2020-12-29
--------------------

Added
~~~~~
* Add ARIMA (:pr:`559`) :user:`HYang1996`
* Add fbprophet wrapper (:pr:`515`) :user:`aiwalter`
* Add MiniRocket and MiniRocketMultivariate (:pr:`542`) :user:`angus924`
* Add Cosine, ACF and PACF transformers (:pr:`509`) :user:`afzal442`
* Add example notebook Window Splitters (:pr:`555`) :user:`juanitorduz`
* Add SlidingWindowSplitter visualization on doctrings (:pr:`554`) :user:`juanitorduz`

Fixed
~~~~~
* Pin pandas version to fix pandas-related AutoETS error on Linux  (:pr:`581`) :user:`mloning`
* Fixed default argument in docstring in SlidingWindowSplitter (:pr:`556`) :user:`ngupta23`

All contributors: :user:`HYang1996`, :user:`TonyBagnall`, :user:`afzal442`, :user:`aiwalter`, :user:`angus924`, :user:`juanitorduz`, :user:`mloning` and :user:`ngupta23`

[0.5.0] - 2020-12-19
--------------------

Added
~~~~~
* Add tests for forecasting with exogenous variables (:pr:`547`) :user:`mloning`
* Add HCrystalBall wrapper (:pr:`485`) :user:`MichalChromcak`
* Tbats (:pr:`527`) :user:`aiwalter`
* Added matrix profile using stumpy  (:pr:`471`) :user:`utsavcoding`
* User guide (:pr:`377`) :user:`mloning`
* Add GitHub workflow for building and testing on macOS (:pr:`505`) :user:`mloning`
* [DOC] Add dtaidistance (:pr:`502`) :user:`mloning`
* Implement the `feature_importances_` property for RISE (:pr:`497`) :user:`AaronX121`
* Add scikit-fda to the list of related software (:pr:`495`) :user:`vnmabus`
* [DOC] Add roadmap to docs (:pr:`467`) :user:`mloning`
* Add parallelization for `RandomIntervalSpectralForest` (:pr:`482`) :user:`AaronX121`
* New Ensemble Forecasting Methods  (:pr:`333`) :user:`magittan`
* CI run black formatter on notebooks as well as Python scripts (:pr:`437`) :user:`MarcoGorelli`
* Implementation of catch22 transformer, CIF classifier and dictionary based clean-up (:pr:`453`) :user:`MatthewMiddlehurst`
* Added write dataset to ts file functionality (:pr:`438`) :user:`whackteachers`
* Added ability to load from csv containing long-formatted data (:pr:`442`) :user:`AidenRushbrooke`
* Transform typing (:pr:`420`) :user:`mloning`

Changed
~~~~~~~
* Refactoring utils and transformer module (:pr:`538`) :user:`mloning`
* Update README (:pr:`454`) :user:`mloning`
* Clean up example notebooks (:pr:`548`) :user:`mloning`
* Update README.rst (:pr:`536`) :user:`aiwalter`
* [Doc]Updated load_data.py (:pr:`496`) :user:`Afzal-Ind`
* Update forecasting.py (:pr:`487`) :user:`raishubham1`
* update basic motion description (:pr:`475`) :user:`vollmersj`
* [DOC] Update docs in benchmarking/data.py (:pr:`489`) :user:`Afzal-Ind`
* Edit Jupyter Notebook 01_forecasting (:pr:`486`) :user:`bmurdata`
* Feature & Performance improvements of SFA/WEASEL (:pr:`457`) :user:`patrickzib`
* Moved related software from wiki to docs (:pr:`439`) :user:`mloning`

Fixed
~~~~~
* Fixed issue outlined in issue 522 (:pr:`537`) :user:`ngupta23`
* Fix plot-series (:pr:`533`) :user:`gracewgao`
* added mape_loss and cosmetic fixes to notebooks (removed kernel) (:pr:`500`) :user:`tch`
* Fix azure pipelines (:pr:`506`) :user:`mloning`
* [DOC] Fix broken docstrings of `RandomIntervalSpectralForest` (:pr:`473`) :user:`AaronX121`
* Add back missing bibtex reference to classifiers (:pr:`468`) :user:`whackteachers`
* Avoid seaborn warning (:pr:`472`) :user:`davidbp`
* Bump pre-commit versions, run again on notebooks (:pr:`469`) :user:`MarcoGorelli`
* Fix series validation (:pr:`463`) :user:`mloning`
* Fix soft dependency imports (:pr:`446`) :user:`mloning`
* Fix bug in AutoETS (:pr:`445`) :user:`HYang1996`
* Add ForecastingHorizon class to docs (:pr:`444`) :user:`mloning`

Removed
~~~~~~~
* Remove manylinux1 (:pr:`458`) :user:`mloning`

All contributors: :user:`AaronX121`, :user:`Afzal-Ind`, :user:`AidenRushbrooke`, :user:`HYang1996`, :user:`MarcoGorelli`, :user:`MatthewMiddlehurst`, :user:`MichalChromcak`, :user:`TonyBagnall`, :user:`aiwalter`, :user:`bmurdata`, :user:`davidbp`, :user:`gracewgao`, :user:`magittan`, :user:`mloning`, :user:`ngupta23`, :user:`patrickzib`, :user:`raishubham1`, :user:`tch`, :user:`utsavcoding`, :user:`vnmabus`, :user:`vollmersj` and :user:`whackteachers`

[0.4.3] - 2020-10-20
--------------------

Added
~~~~~
* Support for 3d numpy array (:pr:`405`) :user:`mloning`
* Support for downloading dataset from UCR UEA time series classification data set repository (:pr:`430`) :user:`Emiliathewolf`
* Univariate time series regression example to TSFresh notebook (:pr:`428`) :user:`evanmiller29`
* Parallelized TimeSeriesForest using joblib. (:pr:`408`) :user:`kkoziara`
* Unit test for multi-processing (:pr:`414`) :user:`kkoziara`
* Add date-time support for forecasting framework (:pr:`392`) :user:`mloning`

Changed
~~~~~~~
* Performance improvements of dictionary classifiers (:pr:`398`) :user:`patrickzib`

Fixed
~~~~~
* Fix links in Readthedocs and Binder launch button (:pr:`416`) :user:`mloning`
* Fixed small bug in performance metrics (:pr:`422`) :user:`krumeto`
* Resolved warnings in notebook examples (:pr:`418`) :user:`alwinw`
* Resolves :pr:`325` ModuleNotFoundError for soft dependencies (:pr:`410`) :user:`alwinw`

All contributors: :user:`Emiliathewolf`, :user:`alwinw`, :user:`evanmiller29`, :user:`kkoziara`, :user:`krumeto`, :user:`mloning` and :user:`patrickzib`


[0.4.2] - 2020-10-01
--------------------

Added
~~~~~
* ETSModel with auto-fitting capability (:pr:`393`) :user:`HYang1996`
* WEASEL classifier (:pr:`391`) :user:`patrickzib`
* Full support for exogenous data in forecasting framework (:pr:`382`) :user:`mloning`, (:pr:`380`) :user:`mloning`
* Multivariate dataset for US consumption over time (:pr:`385`) :user:`SebasKoel`
* Governance document (:pr:`324`) :user:`mloning`, :user:`fkiraly`

Fixed
~~~~~
* Documentation fixes (:pr:`400`) :user:`brettkoonce`, (:pr:`399`) :user:`akanz1`, (:pr:`404`) :user:`alwinw`

Changed
~~~~~~~
* Move documentation to ReadTheDocs with support for versioned documentation (:pr:`395`) :user:`mloning`
* Refactored SFA implementation (additional features and speed improvements) (:pr:`389`) :user:`patrickzib`
* Move prediction interval API to base classes in forecasting framework (:pr:`387`) :user:`big-o`
* Documentation improvements (:pr:`364`) :user:`mloning`
* Update CI and maintenance tools (:pr:`394`) :user:`mloning`

All contributors: :user:`HYang1996`, :user:`SebasKoel`, :user:`fkiraly`, :user:`akanz1`, :user:`alwinw`, :user:`big-o`, :user:`brettkoonce`, :user:`mloning`, :user:`patrickzib`


[0.4.1] - 2020-07-09
--------------------

Added
~~~~~
- New sktime logo :user:`mloning`
- TemporalDictionaryEnsemble (:pr:`292`) :user:`MatthewMiddlehurst`
- ShapeDTW (:pr:`287`) :user:`Multivin12`
- Updated sktime artwork (logo) :user:`mloning`
- Truncation transformer (:pr:`315`) :user:`ABostrom`
- Padding transformer (:pr:`316`) :user:`ABostrom`
- Example notebook with feature importance graph for time series forest (:pr:`319`) :user:`HYang1996`
- ACSF1 data set (:pr:`314`) :user:`BandaSaiTejaReddy`
- Data conversion function from 3d numpy array to nested pandas dataframe (:pr:`304`) :user:`vedazeren`

Changed
~~~~~~~
- Replaced gunpoint dataset in tutorials, added OSULeaf dataset (:pr:`295`) :user:`marielledado`
- Updated macOS advanced install instructions (:pr:`306`) (:pr:`308`) :user:`sophijka`
- Updated contributing guidelines (:pr:`301`) :user:`Ayushmaanseth`

Fixed
~~~~~
- Typos (:pr:`293`) :user:`Mo-Saif`, (:pr:`285`) :user:`Pangoraw`, (:pr:`305`) :user:`hiqbal2`
- Manylinux wheel building (:pr:`286`) :user:`mloning`
- KNN compatibility with sklearn (:pr:`310`) :user:`Cheukting`
- Docstrings for AutoARIMA (:pr:`307`) :user:`btrtts`

All contributors: :user:`Ayushmaanseth`, :user:`Mo-Saif`, :user:`Pangoraw`, :user:`marielledado`,
:user:`mloning`, :user:`sophijka`, :user:`Cheukting`, :user:`MatthewMiddlehurst`, :user:`Multivin12`,
:user:`ABostrom`, :user:`HYang1996`, :user:`BandaSaiTejaReddy`, :user:`vedazeren`, :user:`hiqbal2`, :user:`btrtts`


[0.4.0] - 2020-06-05
--------------------

Added
~~~~~
- Forecasting framework, including: forecasting algorithms (forecasters),
  tools for composite model building (meta-forecasters), tuning and model
  evaluation
- Consistent unit testing of all estimators
- Consistent input checks
- Enforced PEP8 linting via flake8
- Changelog
- Support for Python 3.8
- Support for manylinux wheels


Changed
~~~~~~~
- Revised all estimators to comply with common interface and to ensure scikit-learn compatibility

Removed
~~~~~~~
- A few redundant classes for the series-as-features setting in favour of scikit-learn's implementations: :code:`Pipeline` and :code:`GridSearchCV`
- :code:`HomogeneousColumnEnsembleClassifier` in favour of more flexible :code:`ColumnEnsembleClassifier`

Fixed
~~~~~
- Deprecation and future warnings from scikit-learn
- User warnings from statsmodels
