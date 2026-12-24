"""SAND, streaming subsequence anomaly detection.

Implements the algorithm of Boniol et al., PVLDB 14(10), 2021. Equation, algorithm
and section numbers in comments refer to that paper.
"""

__author__ = ["anupamkr1708"]
__all__ = ["SAND"]

from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import irfft, next_fast_len, rfft
from scipy.linalg import eigh
from sklearn.utils import check_random_state

from sktime.detection.base import BaseDetector
from sktime.utils.warnings import warn

# rows processed at once, bounds the size of temporary arrays
_BLOCK = 1024
# tolerance on shape-based distances, which lie in [0, 2], to absorb rounding
_SBD_TOL = 1e-10
# z-normalised distances are scale free, so an absolute tolerance is meaningful
_STD_TOL = 1e-8


class SAND(BaseDetector):
    """SAND streaming subsequence anomaly detector.

    SAND [1]_ summarises the recurring shapes of a univariate series by a weighted set
    of cluster centroids, and scores every subsequence of length ``window_length`` by
    its weighted distance to these centroids. The series is consumed in batches of
    ``batch_size`` points. Each batch is clustered with k-Shape [2]_, the clusters are
    merged into, or added to, the model, and the model weights are updated.
    Only observations from the incomplete batch are buffered.

    ``fit`` initialises the model from the first ``batch_size`` points of ``X`` (all of
    ``X`` if it is shorter), and consumes the rest of ``X`` as in ``update``.
    ``update`` treats ``X`` as the next observations of the stream, the index of ``X``
    is not used. For a fixed initial fit and observation order, buffering updates
    into batches of ``batch_size`` preserves the model across different splits
    of the stream into ``update`` calls.

    ``predict`` and ``transform_scores`` do not change the model. They score ``X`` with
    the current model, and standardise the scores with the running mean and standard
    deviation of the consumed batches. The score of a point is the mean score of the
    subsequences of ``X`` that contain it. It hence depends on up to
    ``window_length - 1`` later points, and on fewer subsequences at the two ends of
    ``X``. If ``X`` is shorter than ``window_length``, the scores are ``NaN`` and no
    anomaly is reported.

    Calling ``update_predict`` on consecutive full batches updates the model
    before scoring each batch. Scoring separate chunks can give different
    results near their boundaries because only subsequences within the supplied
    input are considered.

    Clusters are never removed. The model retains a scatter matrix for each
    cluster and a pairwise distance matrix between centroids. For ``K`` clusters
    and centroid length ``L``, these require ``O(K * L**2 + K**2)`` memory.
    The number of clusters can grow with the stream length on noisy data.

    Parameters
    ----------
    window_length : int
        Length of the scored subsequences, the expected length of an anomaly.
        At least 2.
    centroid_length : int, default=None
        Length of the clustered subsequences and centroids, larger than
        ``window_length``. If None, ``3 * window_length``.
    n_clusters : int, default=6
        Number of clusters k-Shape looks for in each batch.
    alpha : float, default=0.5
        Update rate in [0, 1] of the cluster weights and of the score statistics.
    batch_size : int, default=5000
        Number of points per model update, at least
        ``centroid_length + n_clusters - 1``.
    threshold : float, default=3.0
        A point is reported as anomaly if its standardised score exceeds this value.
        [1]_ ranks subsequences instead of thresholding them, the default is the
        common three standard deviations rule and should be tuned.
    random_state : int, RandomState instance or None, default=None
        Seeds the initialisation of k-Shape.

    Attributes
    ----------
    model_ : NamedTuple
        State of the model, including ``centroids`` of shape
        ``(n_clusters_, centroid_length)`` and the cluster ``weights``.
    n_clusters_ : int
        Number of clusters currently in the model.

    References
    ----------
    .. [1] Boniol, P., Paparrizos, J., Palpanas, T. and Franklin, M. J.,
       "SAND: Streaming Subsequence Anomaly Detection", PVLDB 14(10), 2021.
    .. [2] Paparrizos, J. and Gravano, L., "k-Shape: Efficient and Accurate
       Clustering of Time Series", SIGMOD 2015.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sktime.detection.sand import SAND
    >>> values = np.sin(2 * np.pi * np.arange(600) / 30)
    >>> values[450:480] = 0.0
    >>> X = pd.Series(values)
    >>> detector = SAND(window_length=30, batch_size=200, random_state=0)
    >>> detector = detector.fit(X.iloc[:400])
    >>> anomalies = detector.update_predict(X.iloc[400:])
    """

    _tags = {
        "authors": ["anupamkr1708"],
        "task": "anomaly_detection",
        "learning_type": "unsupervised",
        "capability:multivariate": False,
        "capability:missing_values": False,
        "capability:update": True,
        "capability:random_state": True,
        "property:randomness": "derandomized",
        "X_inner_mtype": "pd.Series",
        "fit_is_empty": False,
        "tests:specific": ["sktime.detection.tests.test_sand"],
    }

    # the model is the memory of the detector, storing the stream is not needed
    _config = {"remember_data": False}

    def __init__(
        self,
        window_length,
        centroid_length=None,
        n_clusters=6,
        alpha=0.5,
        batch_size=5000,
        threshold=3.0,
        random_state=None,
    ):
        self.window_length = window_length
        self.centroid_length = centroid_length
        self.n_clusters = n_clusters
        self.alpha = alpha
        self.batch_size = batch_size
        self.threshold = threshold
        self.random_state = random_state

        super().__init__()

    def _fit(self, X, y=None):
        """Initialise the model from the first batch of X, then consume the rest.

        Parameters
        ----------
        X : pd.Series
            Training series.
        y : ignored

        Returns
        -------
        self : reference to self
        """
        centroid_length = self._check_params()
        x = _as_1d(X)

        n_init = min(len(x), self.batch_size)
        min_init = centroid_length + self.n_clusters - 1
        if n_init < min_init:
            raise ValueError(
                f"{type(self).__name__} needs at least centroid_length + n_clusters "
                f"- 1 = {min_init} points to fit, but X has {len(x)}."
            )

        seed = check_random_state(self.random_state).randint(2**31 - 1)
        model = _Model.empty(centroid_length, seed)
        model = self._assimilate(model, x[:n_init])
        self._consume(model, np.empty(0), x[n_init:])
        return self

    def _update(self, X, y=None):
        """Add the observations in X to the stream.

        Parameters
        ----------
        X : pd.Series
            New observations, following those seen so far.
        y : ignored

        Returns
        -------
        self : reference to self
        """
        self._consume(self.model_, self._buffer, _as_1d(X))
        return self

    def _consume(self, model, buffer, x):
        """Assimilate all complete batches of buffer and x, buffer the remainder."""
        pending = np.concatenate([buffer, x])
        n_used = len(pending) - len(pending) % self.batch_size
        for start in range(0, n_used, self.batch_size):
            model = self._assimilate(model, pending[start : start + self.batch_size])

        # assigned last, so that a failure leaves the previous state in place
        self.model_ = model
        self.n_clusters_ = len(model.centroids)
        self._buffer = pending[n_used:].copy()

    def _assimilate(self, model, batch):
        """Return the model updated with one batch, Algorithm 1 of the paper."""
        centroid_length = model.centroids.shape[1]
        # seeding per batch, so that no generator state has to be carried along
        rng = np.random.RandomState([model.seed, model.n_batches])
        windows = _znormalize(sliding_window_view(batch, centroid_length))
        labels, centroids = _kshape(windows, self.n_clusters, rng)
        model = _update_clusters(model, windows, labels, centroids, len(batch))
        model = _update_weights(model, self.alpha, len(batch))

        # Eq. 6, running statistics of the subsequence scores
        distances = _window_distances(batch, model, self.window_length)
        mean, std = distances.mean(), distances.std()
        if model.n_batches > 0:
            mean = self.alpha * mean + (1 - self.alpha) * model.mean
            std = self.alpha * std + (1 - self.alpha) * model.std

        return model._replace(
            mean=float(mean), std=float(std), n_batches=model.n_batches + 1
        )

    def _score_points(self, X):
        """Return one standardised anomaly score per observation of X."""
        x = _as_1d(X)
        if len(x) < self.window_length:
            warn(
                f"X has {len(x)} points, fewer than window_length="
                f"{self.window_length}, so no subsequence can be scored.",
                obj=self,
            )
            return np.full(len(x), np.nan)

        model = self.model_
        scores = _window_distances(x, model, self.window_length) - model.mean
        # a zero standard deviation, e.g., after constant data, disables scaling
        if model.std > _STD_TOL:
            scores = scores / model.std
        return _windows_to_points(scores, self.window_length)

    def _predict(self, X):
        """Return the ilocs of the points scoring above the threshold.

        Parameters
        ----------
        X : pd.Series, pd.DataFrame or np.ndarray
            Univariate series.

        Returns
        -------
        y : pd.Series of int, ilocs of anomalous points in X
        """
        scores = self._score_points(X)
        return pd.Series(np.flatnonzero(scores > self.threshold), dtype="int64")

    def _predict_scores(self, X):
        """Return the scores of the points returned by ``_predict``.

        Parameters
        ----------
        X : pd.Series
            Univariate series.

        Returns
        -------
        scores : pd.DataFrame with column "scores", one row per anomaly
        """
        scores = self._score_points(X)
        return pd.DataFrame({"scores": scores[scores > self.threshold]})

    def _transform_scores(self, X):
        """Return the anomaly score of every point of X.

        Parameters
        ----------
        X : pd.Series
            Univariate series.

        Returns
        -------
        scores : pd.DataFrame with column "scores" and the index of X
        """
        scores = self._score_points(X)
        return pd.DataFrame({"scores": scores}, index=X.index)

    def _check_params(self):
        """Validate hyper-parameters and return the resolved centroid length."""
        _check_int(self.window_length, "window_length", 2)
        centroid_length = self.centroid_length
        if centroid_length is None:
            centroid_length = 3 * self.window_length
        _check_int(centroid_length, "centroid_length", self.window_length + 1)
        _check_int(self.n_clusters, "n_clusters", 1)
        _check_int(self.batch_size, "batch_size", centroid_length + self.n_clusters - 1)

        if not isinstance(self.alpha, Real) or not 0 <= self.alpha <= 1:
            raise ValueError(f"alpha must be in [0, 1], but found {self.alpha!r}.")
        if not isinstance(self.threshold, Real) or np.isnan(self.threshold):
            raise ValueError(f"threshold must be a number, found {self.threshold!r}.")
        return centroid_length

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return.

        Returns
        -------
        params : list of dict
            Parameters to create testing instances of the class.
        """
        params0 = {
            "window_length": 3,
            "n_clusters": 2,
            "batch_size": 20,
            "random_state": 0,
        }
        params1 = {
            "window_length": 4,
            "centroid_length": 8,
            "n_clusters": 3,
            "alpha": 0.2,
            "batch_size": 25,
            "threshold": 2.0,
            "random_state": 1,
        }
        return [params0, params1]


class _Model(NamedTuple):
    """State of the normal model, one entry per cluster in the array fields."""

    centroids: np.ndarray  # (n_clusters, centroid_length)
    scatter: tuple  # one (centroid_length, centroid_length) matrix per cluster
    thresholds: np.ndarray  # mean member distance, tau in Section 3.3.1
    sizes: np.ndarray  # number of subsequences assimilated
    last_seen: np.ndarray  # stream position of the latest member
    distances: np.ndarray  # pairwise shape-based distances of the centroids
    weights: np.ndarray
    mean: float  # running statistics of the subsequence scores
    std: float
    n_seen: int
    n_batches: int
    seed: int

    @classmethod
    def empty(cls, centroid_length, seed):
        return cls(
            centroids=np.empty((0, centroid_length)),
            scatter=(),
            thresholds=np.empty(0),
            sizes=np.empty(0, dtype=np.int64),
            last_seen=np.empty(0, dtype=np.int64),
            distances=np.empty((0, 0)),
            weights=np.empty(0),
            mean=0.0,
            std=0.0,
            n_seen=0,
            n_batches=0,
            seed=seed,
        )


def _check_int(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, but found {value!r}.")


def _as_1d(X):
    """Coerce univariate input to a float array and reject non-finite values.

    ``predict_points`` passes the user input on without conversion, so this accepts
    all series types, not only ``X_inner_mtype``.
    """
    x = np.asarray(X, dtype=float)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1:
        raise ValueError(f"SAND is univariate, but X has shape {x.shape}.")
    if not np.isfinite(x).all():
        raise ValueError("SAND does not support missing or infinite values.")
    return x


def _znormalize(rows):
    """Z-normalise along the last axis, rows constant up to rounding become zero."""
    # Scale by a power of two before computing the range and mean to avoid overflow.
    magnitude, exponent = np.frexp(np.abs(rows).max(axis=-1, keepdims=True))
    rows = np.ldexp(rows, -exponent)

    spread = np.ptp(rows, axis=-1, keepdims=True)
    is_constant = spread <= 16 * np.finfo(float).eps * magnitude

    centred = rows - rows.mean(axis=-1, keepdims=True)
    centred = np.where(is_constant, 0.0, centred)
    # dividing by the peak first avoids under- and overflow in the squares
    peak = np.abs(centred).max(axis=-1, keepdims=True)
    centred = centred / np.where(peak > 0, peak, 1.0)
    rms = np.sqrt(np.mean(centred**2, axis=-1, keepdims=True))
    return centred / np.where(rms > 0, rms, 1.0)


def _sbd(references, rows):
    """Shape-based distance of each row to each reference, and the aligning shifts.

    Returns two arrays of shape ``(len(references), len(rows))``. Inputs must be
    z-normalised or zero. Two zero (constant) sequences have distance 0, a zero and
    a non-zero sequence have distance 1.
    """
    length = rows.shape[1]
    n_fft = next_fast_len(2 * length - 1, real=True)
    reference_fft = rfft(references, n_fft, axis=1)
    reference_norms = np.linalg.norm(references, axis=1)
    distances = np.empty((len(references), len(rows)))
    shifts = np.empty((len(references), len(rows)), dtype=np.int64)

    for start in range(0, len(rows), _BLOCK):
        block = rows[start : start + _BLOCK]
        block_fft = np.conj(rfft(block, n_fft, axis=1))
        block_norms = np.linalg.norm(block, axis=1)
        for i, reference_norm in enumerate(reference_norms):
            cc = irfft(reference_fft[i] * block_fft, n_fft, axis=1)
            # reorder circular output to lags -(length - 1), ..., length - 1
            cc = np.concatenate((cc[:, n_fft - length + 1 :], cc[:, :length]), axis=1)
            norms = reference_norm * block_norms
            ncc = cc / np.where(norms > 0, norms, 1.0)[:, None]
            ncc[norms == 0] = 0.0

            best = ncc.argmax(axis=1)
            distance = 1.0 - ncc[np.arange(len(block)), best]
            if reference_norm == 0:
                distance[~block.any(axis=1)] = 0.0
            distances[i, start : start + _BLOCK] = np.maximum(distance, 0.0)
            shifts[i, start : start + _BLOCK] = best - (length - 1)

    return distances, shifts


def _align(rows, shifts):
    """Shift each row by its shift, padding with zeros."""
    length = rows.shape[1]
    source = np.arange(length) - shifts[:, None]
    valid = (source >= 0) & (source < length)
    shifted = np.take_along_axis(rows, np.clip(source, 0, length - 1), axis=1)
    return np.where(valid, shifted, 0.0)


def _shape(scatter, members):
    """Shape extraction of k-Shape, Eq. 1, from a scatter matrix of aligned members."""
    if not members.any():
        return np.zeros(len(scatter))

    # Q' S Q with Q = I - 1/n is the double centring of S, computed in O(n^2)
    centred = scatter - scatter.mean(axis=0) - scatter.mean(axis=1)[:, None]
    centred += scatter.mean()
    top = len(scatter) - 1
    shape = eigh(centred, subset_by_index=[top, top])[1][:, 0]

    # the sign of an eigenvector is arbitrary, pick the one closer to the members
    to_plus = np.linalg.norm(members - shape, axis=1).sum()
    to_minus = np.linalg.norm(members + shape, axis=1).sum()
    if to_minus < to_plus:
        shape = -shape
    return _znormalize(shape)


def _kshape(windows, n_clusters, rng, max_iter=100):
    """Cluster z-normalised windows with k-Shape, stopping when labels are stable.

    Returns the labels and the centroids, some of which may have no member.
    """
    initial = rng.choice(len(windows), n_clusters, replace=False)
    centroids = windows[initial].copy()

    def _assign():
        distances, shifts = _sbd(centroids, windows)
        return distances.argmin(axis=0), shifts

    labels, shifts = _assign()
    for _ in range(max_iter):
        for j in range(n_clusters):
            is_member = labels == j
            if is_member.any():
                aligned = _align(windows[is_member], shifts[j, is_member])
                centroids[j] = _shape(aligned.T @ aligned, aligned)
        new_labels, shifts = _assign()
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

    return new_labels, centroids


def _update_clusters(model, windows, labels, centroids, batch_length):
    """Merge the clusters of a batch into the model, Algorithms 2 and 3."""
    n_old = len(model.centroids)
    merged = {}  # index of existing cluster -> batch clusters matched to it
    new = []

    for j in np.unique(labels):
        is_member = labels == j
        centroid = centroids[j]
        members = windows[is_member]
        latest = model.n_seen + np.flatnonzero(is_member).max()
        distance, shifts = _sbd(centroid[None], members)
        cluster = (centroid, members, distance[0], shifts[0], latest)
        if n_old == 0:
            new.append(cluster)
            continue
        # matched against the clusters present before this batch only
        distance = _sbd(centroid[None], model.centroids)[0][0]
        is_match = distance <= model.thresholds + _SBD_TOL
        if is_match.any():
            nearest = np.where(is_match, distance, np.inf).argmin()
            merged.setdefault(int(nearest), []).append(cluster)
        else:
            new.append(cluster)

    centroid_list = list(model.centroids)
    scatter = list(model.scatter)
    thresholds = model.thresholds.copy()
    sizes = model.sizes.copy()
    last_seen = model.last_seen.copy()

    for i, clusters in merged.items():
        members = np.concatenate([c[1] for c in clusters])
        aligned = _align(members, _sbd(centroid_list[i][None], members)[1][0])
        scatter[i] = scatter[i] + aligned.T @ aligned  # Eq. 3
        centroid_list[i] = _shape(scatter[i], aligned)
        total = sum(c[2].sum() for c in clusters)
        thresholds[i] = (sizes[i] * thresholds[i] + total) / (sizes[i] + len(members))
        sizes[i] += len(members)
        last_seen[i] = max(last_seen[i], *[c[4] for c in clusters])

    for centroid, members, _, shifts, _ in new:
        aligned = _align(members, shifts)
        centroid_list.append(centroid)
        scatter.append(aligned.T @ aligned)

    centroid_array = np.array(centroid_list)
    n_clusters = len(centroid_array)

    # only distances involving a changed or new centroid need to be recomputed
    distances = np.zeros((n_clusters, n_clusters))
    distances[:n_old, :n_old] = model.distances
    changed = [*merged, *range(n_old, n_clusters)]
    if changed:
        rows = _sbd(centroid_array[changed], centroid_array)[0]
        rows[rows < _SBD_TOL] = 0.0
        distances[changed] = rows
        distances[:, changed] = rows.T
        np.fill_diagonal(distances, 0.0)

    return model._replace(
        centroids=centroid_array,
        scatter=tuple(scatter),
        thresholds=np.append(thresholds, [c[2].mean() for c in new]),
        sizes=np.append(sizes, [len(c[1]) for c in new]).astype(np.int64),
        last_seen=np.append(last_seen, [c[4] for c in new]).astype(np.int64),
        distances=distances,
        n_seen=model.n_seen + batch_length,
    )


def _update_weights(model, alpha, batch_length):
    """Cluster weights with time decay, Eq. 2 and Eq. 4."""
    centrality = model.distances.sum(axis=1)
    if not centrality.all():  # a single cluster, or identical centroids
        centrality = np.ones_like(centrality)
    current = model.sizes.astype(float) ** 2 / centrality
    current /= current.sum()

    n_old = len(model.weights)
    decay = np.maximum(1, model.n_seen - model.last_seen[:n_old] - batch_length)
    weights = current.copy()
    weights[:n_old] = (1 - alpha) * model.weights + alpha * current[:n_old] / decay
    return model._replace(weights=weights / weights.sum())


def _window_distances(x, model, window_length):
    """Weighted distance of each subsequence of x to the model, Eq. 5."""
    references = [
        _znormalize(sliding_window_view(centroid, window_length))
        for centroid in model.centroids
    ]
    views = sliding_window_view(x, window_length)
    total = np.zeros(len(views))

    for start in range(0, len(views), _BLOCK):
        block = _znormalize(views[start : start + _BLOCK])
        block_norms = np.sum(block**2, axis=1)[:, None]
        for reference, weight in zip(references, model.weights):
            squared = block_norms + np.sum(reference**2, axis=1)
            squared -= 2.0 * block @ reference.T
            # the expansion above locates the nearest neighbour, but cancels badly
            # near zero, so its distance is recomputed from the difference
            nearest = reference[squared.argmin(axis=1)]
            total[start : start + _BLOCK] += weight * np.linalg.norm(
                block - nearest, axis=1
            )

    return total


def _windows_to_points(window_scores, window_length):
    """Average, for each point, the scores of the subsequences containing it."""
    ones = np.ones(window_length)
    totals = np.convolve(window_scores, ones)
    counts = np.convolve(np.ones_like(window_scores), ones)
    return totals / counts
