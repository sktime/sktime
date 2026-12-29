.. note::

   The class ``ExpandingWindowSplitter`` has been moved from
   ``sktime.forecasting.model_selection`` to ``sktime.split``.

   Please update your imports accordingly:

   ::

       from sktime.split import ExpandingWindowSplitter




.. _forecasting_ref:

Forecasting
===========

The :mod:`sktime.forecasting` module contains algorithms and composition tools for forecasting.

All forecasters in ``sktime`` can be listed using the ``sktime.registry.all_estimators`` utility,
using ``estimator_types="forecaster"``, optionally filtered by tags.

Valid tags are listed in :ref:`the forecaster tags API reference <forecaster_tags>`,
and can be listed using ``sktime.registry.all_tags``.

A full table with tag based search is also available on the
:doc:`Estimator Search Page </estimator_overview>`
(select "forecaster" in the "Estimator type" dropdown).


Base
----

.. currentmodule:: sktime.forecasting.base

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    BaseForecaster
    ForecastingHorizon

Pipeline composition
--------------------

Compositors for building forecasting pipelines.
Pipelines can also be constructed using ``*``, ``**``, ``+``, and ``|`` dunders.

.. currentmodule:: sktime.pipeline

.. autosummary::
    :toctree: auto_generated/
    :template: function.rst

    make_pipeline

.. currentmodule:: sktime.forecasting.compose

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TransformedTargetForecaster
    ForecastingPipeline
    ColumnEnsembleForecaster
    MultiplexForecaster
    ForecastX
    ForecastByLevel
    TransformSelectForecaster
    GroupbyCategoryForecaster
    HierarchyEnsembleForecaster
    Permute
    FhPlexForecaster
    IgnoreX
    FallbackForecaster

Reduction
---------

Reduction forecasters that use ``sklearn`` regressors or ``sktime``
time series regressors to make forecasts.

Concurrent tabular strategy
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses exogeneous data at the same time stamp - simple reduction strategy.

.. currentmodule:: sktime.forecasting.compose

.. autosummary::
    :toctree: auto_generated/
    :template: function.rst


    YfromX


Direct and recursive - ``sktime`` native 1st generation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1st generation direct and recursive reduction forecasters, ``numpy`` based.

Different strategies can be constructed via  ``make_reduction`` for easy specification.

.. currentmodule:: sktime.forecasting.compose

.. autosummary::
    :toctree: auto_generated/
    :template: function.rst

    make_reduction

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    DirectTabularRegressionForecaster
    DirectTimeSeriesRegressionForecaster
    MultioutputTabularRegressionForecaster
    MultioutputTimeSeriesRegressionForecaster
    RecursiveTabularRegressionForecaster
    RecursiveTimeSeriesRegressionForecaster
    DirRecTabularRegressionForecaster
    DirRecTimeSeriesRegressionForecaster


Direct and recursive - ``sktime`` native 2nd generation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

2nd generation rearchitecture of direct and recursive reduction forecasters,
``pandas`` based.

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    DirectReductionForecaster
    RecursiveReductionForecaster

Direct and recursive - 3rd party
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: sktime.forecasting.compose

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    SkforecastAutoreg
    SkforecastRecursive

.. currentmodule:: sktime.forecasting.darts

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    DartsRegressionModel
    DartsLinearRegressionModel
    DartsXGBModel

Probabilistic reduction forecasters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Meta-algorithms that wrap probabilistic tabular regressors (e.g., from ``skpro``)
to produce probabilistic forecasts via reduction.

.. currentmodule:: sktime.forecasting.compose

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    MCRecursiveProbaReductionForecaster
    DirectTabularRegressionForecaster

Naive forecasters
-----------------

.. currentmodule:: sktime.forecasting.naive

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    NaiveForecaster

.. currentmodule:: sktime.forecasting.dummy

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ForecastKnownValues

.. currentmodule:: sktime.forecasting.dummy_global

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    DummyGlobalForecaster

Prediction intervals
--------------------

Wrappers that add prediction intervals to any forecaster.

.. currentmodule:: sktime.forecasting.squaring_residuals

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    SquaringResiduals

.. currentmodule:: sktime.forecasting.naive

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    NaiveVariance

.. currentmodule:: sktime.forecasting.conformal

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ConformalIntervals

.. currentmodule:: sktime.forecasting.compose

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    BaggingForecaster

.. currentmodule:: sktime.forecasting.enbpi

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    EnbPIForecaster


Calibration and bias adjustment
-------------------------------

.. currentmodule:: sktime.forecasting.boxcox_biasadj

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    BoxCoxBiasAdjustedForecaster


Trend forecasters
-----------------

.. currentmodule:: sktime.forecasting.trend

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TrendForecaster
    PolynomialTrendForecaster
    STLForecaster
    CurveFitForecaster
    ProphetPiecewiseLinearTrendForecaster
    SplineTrendForecaster

.. currentmodule:: sktime.forecasting.statsforecast

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    StatsForecastMSTL

Exponential smoothing based forecasters
---------------------------------------

.. currentmodule:: sktime.forecasting.exp_smoothing

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ExponentialSmoothing

.. currentmodule:: sktime.forecasting.ets

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    AutoETS

.. currentmodule:: sktime.forecasting.statsforecast

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    StatsForecastAutoETS
    StatsForecastAutoCES

.. currentmodule:: sktime.forecasting.theta

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ThetaForecaster
    ThetaModularForecaster

.. currentmodule:: sktime.forecasting.statsforecast

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    StatsForecastAutoTheta

AR/MA type forecasters
----------------------

Forecasters with AR or MA component.

All "ARIMA" and "Auto-ARIMA" models below include SARIMAX capability.

(V)AR(I)MAX models
~~~~~~~~~~~~~~~~~~

.. currentmodule:: sktime.forecasting.auto_reg

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    AutoREG

.. currentmodule:: sktime.forecasting.arima

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ARIMA
    StatsModelsARIMA

.. currentmodule:: sktime.forecasting.sarimax

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    SARIMAX

.. currentmodule:: sktime.forecasting.pyfable_arima

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    PyFableARIMA

.. currentmodule:: sktime.forecasting.var

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    VAR

.. currentmodule:: sktime.forecasting.var_reduce

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    VARReduce

.. currentmodule:: sktime.forecasting.varmax

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    VARMAX

.. currentmodule:: sktime.forecasting.vecm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    VECM

Auto-ARIMA models
~~~~~~~~~~~~~~~~~

.. currentmodule:: sktime.forecasting.arima

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    AutoARIMA

.. currentmodule:: sktime.forecasting.statsforecast

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    StatsForecastAutoARIMA

.. currentmodule:: sktime.forecasting.arar

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ARARForecaster


ARCH models
-----------

.. currentmodule:: sktime.forecasting.arch

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    StatsForecastARCH
    StatsForecastGARCH
    ARCH

Structural time series models
-----------------------------

.. currentmodule:: sktime.forecasting.ardl

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ARDL

.. currentmodule:: sktime.forecasting.bats

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    BATS

.. currentmodule:: sktime.forecasting.tbats

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TBATS

.. currentmodule:: sktime.forecasting.statsforecast

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    StatsForecastAutoTBATS

.. currentmodule:: sktime.forecasting.fbprophet

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    Prophet

.. currentmodule:: sktime.forecasting.prophetverse

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    Prophetverse
    HierarchicalProphet

.. currentmodule:: sktime.forecasting.structural

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    UnobservedComponents

.. currentmodule:: sktime.forecasting.dynamic_factor

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    DynamicFactor

.. currentmodule:: sktime.forecasting.greykite

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    GreykiteForecaster

Decline curve analysis forecasts
--------------------------------

.. currentmodule:: sktime.forecasting.arps_dca

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ArpsExponential
    ArpsHyperbolic
    ArpsHarmonic

Deep learning based forecasters
-------------------------------

Deep learning forecasters, excluding pre-trained models and foundation models.
See next section for foundation models.

.. currentmodule:: sktime.forecasting.ltsf

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    LTSFLinearForecaster
    LTSFDLinearForecaster
    LTSFNLinearForecaster
    LTSFTransformerForecaster

.. currentmodule:: sktime.forecasting.xlstm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    XLSTMForecaster

.. currentmodule:: sktime.forecasting.neuralprophet

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    NeuralProphet

.. currentmodule:: sktime.forecasting.scinet

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    SCINetForecaster

.. currentmodule:: sktime.forecasting.convtimenet

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ConvTimeNetForecaster

.. currentmodule:: sktime.forecasting.cinn

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    CINNForecaster

.. currentmodule:: sktime.forecasting.neuralforecast

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    NeuralForecastRNN
    NeuralForecastLSTM
    NeuralForecastTCN
    NeuralForecastGRU
    NeuralForecastDilatedRNN

.. currentmodule:: sktime.forecasting.pytorchforecasting

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    PytorchForecastingTFT
    PytorchForecastingDeepAR
    PytorchForecastingNHiTS
    PytorchForecastingNBeats

.. currentmodule:: sktime.forecasting.pykan

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    PyKANForecaster

.. currentmodule:: sktime.forecasting.hypertrees

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    HyperTreeNetARForecaster

.. currentmodule:: sktime.forecasting.rbf

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    RBFForecaster

.. currentmodule:: sktime.forecasting.es_rnn

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ESRNNForecaster


Pre-trained and foundation models
---------------------------------

Domain agnostic foundation models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: sktime.forecasting.chakrats

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ChakraTSForecaster

.. currentmodule:: sktime.forecasting.chronos

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ChronosForecaster

.. currentmodule:: sktime.forecasting.chronos2

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    Chronos2Forecaster

.. currentmodule:: sktime.forecasting.chronos3

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    Chronos3Forecaster

.. currentmodule:: sktime.forecasting.cisco_tsm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    CiscoTSMForecaster

.. currentmodule:: sktime.forecasting.ci_proto

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    CIProtoForecaster

.. currentmodule:: sktime.forecasting.falcon_tst

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    FalconTSTForecaster

.. currentmodule:: sktime.forecasting.falcon_x

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    FalconXForecaster

.. currentmodule:: sktime.forecasting.flowstate

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    FlowStateForecaster

.. currentmodule:: sktime.forecasting.hf_transformers

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    HFTransformersForecaster

.. currentmodule:: sktime.forecasting.kumo

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    KumoForecaster

.. currentmodule:: sktime.forecasting.lagllama

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    LagLlamaForecaster

.. currentmodule:: sktime.forecasting.mantis

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    MantisForecaster

.. currentmodule:: sktime.forecasting.moirai

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    MOIRAIForecaster

.. currentmodule:: sktime.forecasting.moirai2

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    Moirai2Forecaster

.. currentmodule:: sktime.forecasting.momentfm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    MomentFMForecaster

.. currentmodule:: sktime.forecasting.patch_tsmixer

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    PatchTSMixerForecaster

.. currentmodule:: sktime.forecasting.patch_tst

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    PatchTSTForecaster

.. currentmodule:: sktime.forecasting.patchtst_fm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    PatchTSTFMForecaster

.. currentmodule:: sktime.forecasting.sundial

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    SundialForecaster

.. currentmodule:: sktime.forecasting.t0

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    T0Forecaster

.. currentmodule:: sktime.forecasting.tabby

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TabbyForecaster

.. currentmodule:: sktime.forecasting.tabicl

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TabICLForecaster

.. currentmodule:: sktime.forecasting.simons

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    SimonsForecaster

.. currentmodule:: sktime.forecasting.tafsut

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TafsutForecaster

.. currentmodule:: sktime.forecasting.tempo

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TEMPOForecaster

.. currentmodule:: sktime.forecasting.tempopfn

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TempoPFNForecaster

.. currentmodule:: sktime.forecasting.time_llm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimeLLMForecaster

.. currentmodule:: sktime.forecasting.timemoe

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimeMoEForecaster

.. currentmodule:: sktime.forecasting.timer

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimerForecaster

.. currentmodule:: sktime.forecasting.timer_s1

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimerS1Forecaster

.. currentmodule:: sktime.forecasting.timeh2o

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimeH2OForecaster

.. currentmodule:: sktime.forecasting.timesfm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimesFMForecaster

.. currentmodule:: sktime.forecasting.timesfm2

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimesFM2Forecaster

.. currentmodule:: sktime.forecasting.timesfm3

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimesFM3Forecaster

.. currentmodule:: sktime.forecasting.timestral

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TimestralForecaster

.. currentmodule:: sktime.forecasting.ttm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TinyTimeMixerForecaster

.. currentmodule:: sktime.forecasting.tirex

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TiRexForecaster

.. currentmodule:: sktime.forecasting.tirex2

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TiRex2Forecaster

.. currentmodule:: sktime.forecasting.toto

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TotoForecaster

.. currentmodule:: sktime.forecasting.toto2

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    Toto2Forecaster


Multimodal foundation models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The multimodal foundation models below are domain-agnostic, but can also
use multimodal input, e.g., additional text or image data.

.. currentmodule:: sktime.forecasting.aurora

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    AuroraForecaster


Domain specific foundation models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Domain specific foundation models are intended for specific domains,
e.g., energy, weather, or specific finance tasks.

.. currentmodule:: sktime.forecasting.kronos

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    KronosForecaster

.. currentmodule:: sktime.forecasting.mira

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    MIRAForecaster

.. currentmodule:: sktime.forecasting.windfm

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    WindFMForecaster

Intermittent time series forecasters
------------------------------------

.. currentmodule:: sktime.forecasting.croston

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    Croston

.. currentmodule:: sktime.forecasting.statsforecast

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    StatsForecastADIDA

.. currentmodule:: sktime.forecasting.tsb

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    TSB

Ensembles and stacking
----------------------

.. currentmodule:: sktime.forecasting.compose

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    EnsembleForecaster
    AutoEnsembleForecaster
    StackingForecaster

.. currentmodule:: sktime.forecasting.residual_booster

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ResidualBoostingForecaster

.. currentmodule:: sktime.forecasting.autots

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    AutoTS

.. currentmodule:: sktime.forecasting.mapa

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    MAPAForecaster

.. currentmodule:: sktime.forecasting.hypertrees

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    HyperTreeARForecaster
    HyperTreeNetARForecaster


Causal Forecasting
------------------

.. currentmodule:: sktime.forecasting.causal

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    DoubleMLForecaster

Hierarchical reconciliation
---------------------------

.. currentmodule:: sktime.forecasting.reconcile

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ReconcilerForecaster

Online and stream forecasting
-----------------------------

.. currentmodule:: sktime.forecasting.online_learning

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    OnlineEnsembleForecaster
    NormalHedgeEnsemble
    NNLSEnsemble

.. currentmodule:: sktime.forecasting.stream

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    UpdateEvery
    UpdateRefitsEvery
    DontUpdate

Adapters to other forecasting framework packages
------------------------------------------------

Generic framework adapters that expose other frameworks in the ``sktime`` interface.

.. currentmodule:: sktime.forecasting.adapters

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    HCrystalBallAdapter

Model selection and tuning
--------------------------

.. currentmodule:: sktime.forecasting.model_selection

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    ForecastingGridSearchCV
    ForecastingRandomizedSearchCV
    ForecastingOptCV
    ForecastingSkoptSearchCV
    ForecastingOptunaSearchCV

Agentic Forecasting
-------------------

Forecasters that use generative AI and/or agentic reasoning to decide how to forecast.

.. currentmodule:: sktime.forecasting.agentic

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    AutoResearchForecaster

Model Evaluation (Backtesting)
------------------------------

.. currentmodule:: sktime.forecasting.model_evaluation

.. autosummary::
    :toctree: auto_generated/
    :template: function.rst

    evaluate

Time index splitters
--------------------

Evaluation and tuning can be customized using time index based splitters,
for a list of these consult the :ref:`splitter API <split_ref>`
