"""Contextual Time-series Neural Regressor for TSC."""

__all__ = ["CNTCRegressor"]
import numpy as np
from sklearn.utils import check_random_state

from sktime.networks.cntc import CNTCNetwork
from sktime.regression.deep_learning.base import BaseDeepRegressor


class CNTCRegressor(BaseDeepRegressor):
    """Contextual Time-series Neural Regressor (CNTC), as described in [1].

    Adapted from the implementation from Fullah et. al
    https://github.com/AmaduFullah/CNTC_MODEL/blob/master/cntc.ipynb

    Parameters
    ----------
    n_epochs : int, default = 2000
        the number of epochs to train the model
    batch_size : int, default = 16
        the number of samples per gradient update.
    filter_sizes : tuple of shape (2), default = (16, 8)
        filter sizes for CNNs in CCNN arm.
    kernel_sizes : two-tuple, default = (1, 1)
        the length of the 1D convolution window for
        CNNs in CCNN arm.
    rnn_size : int, default = 64
        number of rnn units in the CCNN arm.
    lstm_size : int, default = 8
        number of lstm units in the CLSTM arm.
    dense_size : int, default = 64
        dimension of dense layer in CNTC.
    dropout : float or tuple of floats, default = (0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1)
        dropout rate(s), in the range [0, 1).
        If a single float is provided, the same dropout rate is applied to all layers.
        If a tuple is provided, it should have 7 values corresponding to:
        (conv1_dropout, rnn1_dropout, conv2_dropout, lstm_dropout,
         avg_dropout, att_dropout, mlp_dropout)
        where mlp_dropout is applied to both MLP layers.
    random_state : int or None, default=None
        Seed for random number generation.
    verbose : boolean, default = False
        whether to output extra information
    loss : string, default="mean_squared_error"
        fit parameter for the keras model
    optimizer : keras.optimizer, default=keras.optimizers.Adam(),
    metrics : list of strings, default=["accuracy"],
    activation : string, default="linear",
        activation function for the output layer
        List of available activation functions: https://keras.io/api/layers/activations/
    activation_hidden : string, default="relu",
        activation function for the hidden layers
        List of available activation functions: https://keras.io/api/layers/activations/
    activation_attention : string, default="sigmoid",
        activation function for the attention layer
        List of available activation functions: https://keras.io/api/layers/activations/

    References
    ----------
    .. [1] Network originally defined in:
        @article{FULLAHKAMARA202057,
        title = {Combining contextual neural networks for time series classification},
        journal = {Neurocomputing},
        volume = {384},
        pages = {57-66},
        year = {2020},
        issn = {0925-2312},
        doi = {https://doi.org/10.1016/j.neucom.2019.10.113},
        url = {https://www.sciencedirect.com/science/article/pii/S0925231219316364},
        author = {Amadu {Fullah Kamara} and Enhong Chen and Qi Liu and Zhen Pan},
        keywords = {Time series classification, Contextual convolutional neural
            networks, Contextual long short-term memory, Attention, Multilayer
            perceptron},
       }

    Examples
    --------
    Fit on eight univariate time series with the mean of each series as
    its target. Predict one value for each of the four held-out series.
    Fitting and prediction require TensorFlow.

    >>> import numpy as np
    >>> from sktime.regression.deep_learning.cntc import CNTCRegressor
    >>> rng = np.random.default_rng(42)
    >>> X = rng.normal(size=(12, 1, 8))
    >>> y = X.mean(axis=(1, 2))
    >>> reg = CNTCRegressor(n_epochs=1, batch_size=4)  # doctest: +SKIP
    >>> _ = reg.fit(X[:8], y[:8])  # doctest: +SKIP
    >>> reg.predict(X[8:]).shape  # doctest: +SKIP
    (4,)
    """

    _tags = {
        "authors": [
            "AmaduFullah",
            "James-Large",
            "Withington",
            "AurumnPegasus",
            "TonyBagnall",
            "noxthot",
        ],
        "maintainers": ["James-Large", "Withington", "AurumnPegasus", "nilesh05apr"],
        "python_dependencies": ["tensorflow"],
        # CI and test tags
        # ----------------
        "tests:vm": True,
        "tests:libs": ["sktime.networks.cntc._cntc_tf"],
        "tests:skip_by_name": [
            "test_fit_idempotent",  # fails with `AssertionError`, see #3616
            "test_persistence_via_pickle",  # fails with `AssertionError`, see #8059
            "test_save_estimators_to_file",
        ],
    }

    def __init__(
        self,
        n_epochs=2000,
        batch_size=16,
        filter_sizes=(16, 8),
        kernel_sizes=(1, 1),
        rnn_size=64,
        lstm_size=8,
        dense_size=64,
        dropout=(0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1),
        callbacks=None,
        verbose=False,
        loss="mean_squared_error",
        metrics=None,
        random_state=0,
        activation="linear",
        activation_hidden="relu",
        activation_attention="sigmoid",
    ):
        self.activation = activation
        self.activation_hidden = activation_hidden
        self.activation_attention = activation_attention
        self.kernel_sizes = kernel_sizes  # used plural
        self.filter_sizes = filter_sizes  # used plural
        self.rnn_size = rnn_size
        self.lstm_size = lstm_size
        self.dense_size = dense_size
        self.dropout = dropout
        self.callbacks = callbacks
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.verbose = verbose
        self.loss = loss
        self.metrics = metrics
        self.random_state = random_state

        super().__init__()

    def __post_init__(self):
        """Post-init constructor logic, can be used by inheriting classes.

        This method should be used for:

        * parameter validation
        * initialization logic beyond self.param = param
        * any soft dependency imports in the constructor
        """
        self._network = CNTCNetwork(
            activation=self.activation_hidden,
            activation_attention=self.activation_attention,
            random_state=self.random_state,
            dropout=self.dropout,
        )

        super().__post_init__()

    def build_model(self, input_shape, **kwargs):
        """Construct a compiled, un-trained, keras model that is ready for training.

        In sktime, time series are stored in numpy arrays of shape (d,m), where d
        is the number of dimensions, m is the series length.

        Parameters
        ----------
        input_shape : tuple
            The shape of the data fed into the input layer, should be (d,m)

        Returns
        -------
        output : a compiled Keras Model
        """
        from tensorflow import keras

        metrics = ["accuracy"] if self.metrics is None else self.metrics
        input_layer, output_layer = self._network.build_network(input_shape, **kwargs)

        output_layer = keras.layers.Dense(
            activation=self.activation,
            units=1,
        )(output_layer)

        model = keras.models.Model(inputs=input_layer, outputs=output_layer)
        model.compile(
            loss=self.loss,
            optimizer=keras.optimizers.Adam(),
            metrics=metrics,
        )
        return model

    def prepare_input(self, X):
        """
        Prepare input for the CLSTM arm of the model.

        According to the paper:
            "
                Time series data is fed into a CLSTM and CCNN networks simultaneously
                and is perceived differently. In the CLSTM block, the input data is
                viewed as a multivariate time series with a single time stamp. In
                contrast, the CCNN block receives univariate data with numerous time
                stamps
            "

        Arguments
        ---------
        X: tuple of shape = (series_length (m), n_dimensions (d))
            The shape of the data fed into the model.

        Returns
        -------
        trainX: tuple,
            The input to be fed to the two arms of CNTC.
        """
        import numpy as np
        import pandas as pd
        from tensorflow import keras

        if X.shape[2] == 1:
            # Converting data to pandas
            trainX1 = X.reshape([X.shape[0], X.shape[1]])
            pd_trainX = pd.DataFrame(trainX1)

            # Taking rolling window
            window = pd_trainX.rolling(window=3).mean()
            window = window.fillna(0)

            trainX2 = np.concatenate((trainX1, window), axis=1)
            trainX2 = keras.backend.variable(trainX2)
            trainX2 = keras.layers.Dense(
                trainX1.shape[1], input_shape=(trainX2.shape[1:])
            )(trainX2)
            trainX2 = keras.backend.eval(trainX2)
            trainX = trainX2.reshape((trainX2.shape[0], trainX2.shape[1], 1))
        else:
            trainXs = []
            for i in range(X.shape[2]):
                trainX1 = X[:, :, i]
                pd_trainX = pd.DataFrame(trainX1)

                window = pd_trainX.rolling(window=3).mean()
                window = window.fillna(0)

                trainX2 = np.concatenate((trainX1, window), axis=1)
                trainX2 = keras.backend.variable(trainX2)
                trainX2 = keras.layers.Dense(
                    trainX1.shape[1], input_shape=(trainX2.shape[1:])
                )(trainX2)
                trainX2 = keras.backend.eval(trainX2)

                trainX = trainX2.reshape((trainX2.shape[0], trainX2.shape[1], 1))
                trainXs.append(trainX)

            trainX = np.concatenate(trainXs, axis=2)
        return trainX

    def _fit(self, X, y):
        """Fit the regressor on the training set (X, y).

        Parameters
        ----------
        X : np.ndarray of shape = (n_instances (n), n_dimensions (d), series_length (m))
            The training input samples.
        y : np.ndarray of shape n
            The training data class labels.

        Returns
        -------
        self : object
        """
        if self.callbacks is None:
            self._callbacks = []

        check_random_state(self.random_state)
        self.input_shape = X.shape[1:]
        self.model_ = self.build_model(self.input_shape)
        X2 = self.prepare_input(X)
        if self.verbose:
            self.model_.summary()
        self.history = self.model_.fit(
            [X2, X, X],
            y,
            batch_size=self.batch_size,
            epochs=self.n_epochs,
            verbose=self.verbose,
            callbacks=self._callbacks,
        )
        return self

    def _predict(self, X, **kwargs):
        """Find regression estimate for all cases in X.

        Parameters
        ----------
        X : an np.ndarray of shape = (n_instances, n_dimensions, series_length)
            The training input samples.

        Returns
        -------
        output : array of shape = [n_instances, n_classes] of probabilities
        """
        X2 = self.prepare_input(X)
        preds = self.model_.predict([X2, X, X], self.batch_size, **kwargs)
        preds = np.squeeze(preds, axis=-1)
        return preds

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return ``"default"`` set.
            For classifiers, a "default" set of parameters should be provided for
            general testing, and a "results_comparison" set for comparing against
            previously recorded results if the general set does not produce suitable
            probabilities to compare against.

        Returns
        -------
        params : dict or list of dict, default={}
            Parameters to create testing instances of the class.
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            ``MyClass(**params)`` or ``MyClass(**params[i])`` creates a valid test
            instance.
            ``create_test_instance`` uses the first (or only) dictionary in ``params``.
        """
        param1 = {
            "n_epochs": 10,
            "random_state": 0,
        }

        param2 = {
            "n_epochs": 12,
            "batch_size": 6,
            "kernel_sizes": (2, 2),
            "random_state": 42,
        }
        test_params = [param1, param2]

        return test_params

    @staticmethod
    def _get_keras_custom_objects():
        """Return custom Keras objects required to deserialize the fitted model.

        Returns
        -------
        dict of str to type, mapping names to classes
        """
        from sktime.libs._keras_self_attention import SeqSelfAttention

        return SeqSelfAttention.get_custom_objects()
