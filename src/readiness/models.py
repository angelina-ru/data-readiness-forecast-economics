"""The eight models, their search spaces, and the search, fit and prediction of one fold.

Every model gets the same search budget. Leaf sizes reach far above the usual defaults
because the search samples hold hundreds of thousands of records. The target is fitted on
log1p by squared error and transformed back, which comes close to the conditional median where
the errors on the log scale are symmetric.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import MinMaxScaler

from . import config, folds


# The prediction before it is held within the range of the training target.
UNBOUNDED_LOG = "Predicted before bounds [log1p kWh]"
UNBOUNDED = "Predicted before bounds [kWh]"

# LightGBM fitted on the absolute error; early stopping then follows it as well.
ABSOLUTE_ERROR = {"objective": "l1"}


@dataclass
class Candidate:
    """A model together with the space its configuration is drawn from."""

    name: str
    build: callable
    space: dict
    needs_scaling: bool = True
    stops_early: bool = False    # `fit` takes the market locations and holds some out
    search_fraction: float = config.SEARCH_SAMPLE_FRACTION
    train_fraction: float = 1.0
    # Settings that differ between the search and the final fit (ensemble size).
    search_overrides: dict = field(default_factory=dict)
    final_overrides: dict = field(default_factory=dict)
    notes: str = ""


# Estimators

def _ridge(seed: int):
    """Ridge regression; the penalty is searched and may approach zero."""
    from sklearn.linear_model import Ridge
    return Ridge(random_state=seed)


def _knn(seed: int):
    from sklearn.neighbors import KNeighborsRegressor
    return KNeighborsRegressor(n_jobs=-1)


def _tree(seed: int):
    from sklearn.tree import DecisionTreeRegressor
    return DecisionTreeRegressor(random_state=seed)


def _forest(seed: int):
    """Random forest. The number of trees is fixed, not searched: more trees never cost
    accuracy. A smaller ensemble ranks the configurations (`search_overrides`).
    """
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=config.RF_TREES_FINAL,
                                 random_state=seed, n_jobs=-1)


def _svr(seed: int):
    from sklearn.svm import SVR
    return SVR(cache_size=3000)    # MB of kernel values kept; saves time, not a setting


class _EarlyStoppingBooster(BaseEstimator, RegressorMixin):
    """Gradient boosting (LightGBM or XGBoost) that stops when the error on held-out market
    locations stops improving.

    The locations are drawn inside `fit`, so in the search they come from the training fold and in
    the final fit from the training years; the number of rounds is not searched.
    """

    def __init__(self, library="lgbm", seed=config.RANDOM_SEED, **params):
        self.library = library
        self.seed = seed
        self.params = params

    def get_params(self, deep=True):
        return {"library": self.library, "seed": self.seed, **self.params}

    def set_params(self, **params):
        for key in ("library", "seed"):
            if key in params:
                setattr(self, key, params.pop(key))
        self.params.update(params)
        return self

    def _make(self):
        if self.library == "lgbm":
            from lightgbm import LGBMRegressor
            return LGBMRegressor(
                n_estimators=config.BOOSTING_MAX_ROUNDS, random_state=self.seed,
                verbose=-1, n_jobs=-1, **self.params)
        from xgboost import XGBRegressor
        return XGBRegressor(
            n_estimators=config.BOOSTING_MAX_ROUNDS, random_state=self.seed,
            objective="reg:squarederror", verbosity=0, n_jobs=-1,
            early_stopping_rounds=config.EARLY_STOPPING_ROUNDS, **self.params)

    def fit(self, X, y, locations):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        fit, stop = folds.stopping_split(np.asarray(locations), self.seed)
        X_fit, X_stop, y_fit, y_stop = X[fit], X[stop], y[fit], y[stop]

        self.model_ = self._make()
        if self.library == "lgbm":
            import lightgbm as lgb
            self.model_.fit(
                X_fit, y_fit, eval_set=[(X_stop, y_stop)],
                callbacks=[lgb.early_stopping(config.EARLY_STOPPING_ROUNDS, verbose=False)])
            self.rounds_ = self.model_.best_iteration_
        else:
            self.model_.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
            self.rounds_ = self.model_.best_iteration
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(np.asarray(X, dtype=float))).ravel()


def _lgbm(seed: int):
    return _EarlyStoppingBooster(library="lgbm", seed=seed)


def _xgb(seed: int):
    return _EarlyStoppingBooster(library="xgb", seed=seed)


class NeuralRegressor(BaseEstimator, RegressorMixin):
    """A feed-forward network (Keras) with the scikit-learn estimator interface.

    Training stops when the error on held-out market locations stops improving.
    """

    def __init__(self, hidden_layers=2, units=64, dropout=0.0, learning_rate=1e-3,
                 epochs=config.DNN_MAX_EPOCHS, batch_size=config.DNN_BATCH_SIZE,
                 patience=config.DNN_PATIENCE, random_state=config.RANDOM_SEED):
        self.hidden_layers = hidden_layers
        self.units = units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.random_state = random_state

    def _build(self, n_features: int):
        from tensorflow import keras

        keras.utils.set_random_seed(self.random_state)
        model = keras.Sequential([keras.layers.Input((n_features,))])
        for _ in range(int(self.hidden_layers)):
            model.add(keras.layers.Dense(int(self.units), activation="relu"))
            if self.dropout:
                model.add(keras.layers.Dropout(float(self.dropout)))
        model.add(keras.layers.Dense(1))
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=float(self.learning_rate)),
            loss="mse",
        )
        return model

    def fit(self, X, y, locations):
        from tensorflow import keras

        X = np.asarray(X, dtype="float32")
        y = np.asarray(y, dtype="float32").ravel()
        self.n_features_in_ = X.shape[1]
        self.model_ = self._build(self.n_features_in_)
        fit, stop = folds.stopping_split(np.asarray(locations), self.random_state)
        self.model_.fit(
            X[fit], y[fit],
            epochs=int(self.epochs),
            batch_size=int(self.batch_size),
            validation_data=(X[stop], y[stop]),
            verbose=0,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=int(self.patience),
                restore_best_weights=True)],
        )
        return self

    def predict(self, X):
        X = np.asarray(X, dtype="float32")
        return self.model_.predict(X, verbose=0, batch_size=4096).ravel()


def _dnn(seed: int):
    return NeuralRegressor(random_state=seed)


# Search spaces

# Support vector regression is quadratic in the number of rows: it searches on a twentieth
# and trains on a fifth of the training years. The network searches on a twentieth.
SVR_SEARCH_FRACTION = 0.05
SVR_TRAIN_FRACTION = 0.20
DNN_SEARCH_FRACTION = 0.05

CANDIDATES: dict[str, Candidate] = {
    "LR": Candidate("LR", _ridge, {
        "alpha": loguniform(1e-3, 1e3),
    }),
    "kNN": Candidate("kNN", _knn, {
        "n_neighbors": [5, 10, 20, 50, 100, 200],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    }),
    "DT": Candidate("DT", _tree, {
        "max_depth": [None, 8, 12, 16, 20, 30],
        "min_samples_leaf": [1, 5, 20, 50, 100, 200],
        "min_samples_split": [2, 10, 50, 200],
        "max_features": [None, 0.7, 0.5, "sqrt"],
    }, needs_scaling=False),
    "RF": Candidate("RF", _forest, {
        "max_depth": [None, 12, 20, 30],
        "min_samples_leaf": [1, 5, 20, 50, 100],
        # Weighted towards large shares: the signal sits in a handful of columns.
        "max_features": [1.0, 0.7, 0.5, 0.3, "sqrt"],
        # Share of rows each tree is grown on.
        "max_samples": [1.0, 0.5, 0.3],
    }, needs_scaling=False,
        search_overrides={"n_estimators": config.RF_TREES_SEARCH},
        final_overrides={"n_estimators": config.RF_TREES_FINAL}),
    "LGBM": Candidate("LGBM", _lgbm, {
        "learning_rate": loguniform(0.01, 0.3),
        "num_leaves": [15, 31, 63, 127, 255],
        "min_child_samples": [20, 50, 100, 200, 500],
        "colsample_bytree": uniform(0.5, 0.5),
        "subsample": uniform(0.6, 0.4),
        "subsample_freq": [1],
        "reg_alpha": loguniform(1e-8, 10),
        "reg_lambda": loguniform(1e-8, 10),
    }, needs_scaling=False, stops_early=True),
    "XGB": Candidate("XGB", _xgb, {
        "max_depth": randint(4, 13),
        "learning_rate": loguniform(0.01, 0.3),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.5, 0.5),
        "min_child_weight": loguniform(1, 100),
        "reg_alpha": loguniform(1e-8, 10),
        "reg_lambda": loguniform(1e-8, 10),
    }, needs_scaling=False, stops_early=True),
    "SVR": Candidate("SVR", _svr, {
        "C": loguniform(0.1, 100),
        # The width of errors left out of the loss, against a target scaled to [0, 1].
        "epsilon": loguniform(1e-3, 1e-1),
        "kernel": ["rbf", "linear"],
        "gamma": ["scale", "auto"],
    },
        search_fraction=SVR_SEARCH_FRACTION,
        train_fraction=SVR_TRAIN_FRACTION,
        notes="quadratic in sample size; searched and trained on a reduced sample"),
    "DNN": Candidate("DNN", _dnn, {
        "hidden_layers": [1, 2, 3, 4],
        "units": [32, 64, 128, 256],
        "dropout": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        "learning_rate": loguniform(1e-4, 1e-2),
    }, stops_early=True, search_fraction=DNN_SEARCH_FRACTION),
}

@dataclass
class FoldResult:
    """Everything one fitted fold produces."""

    predictions: pd.DataFrame
    record: dict = field(default_factory=dict)
    bound_share: float = 0.0    # share of predictions held at the training range, unrounded


def scaled_features(candidate: Candidate, X_train: pd.DataFrame,
                    X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both matrices scaled to [0, 1] on the training rows where the model needs it, with a
    fresh index."""
    if not candidate.needs_scaling:
        return X_train.reset_index(drop=True), X_test.reset_index(drop=True)
    scaler = MinMaxScaler().fit(X_train)
    return (pd.DataFrame(scaler.transform(X_train), columns=X_train.columns),
            pd.DataFrame(scaler.transform(X_test), columns=X_test.columns))


def location_arguments(candidate: Candidate, locations: np.ndarray) -> dict:
    """The further argument of `fit` for a model that stops early."""
    return {"locations": locations} if candidate.stops_early else {}


def inner_folds(seed: int) -> GroupKFold:
    """The inner split of the search: market locations assigned to the folds at random, each
    with all its records, so a configuration is scored on customers it has not seen."""
    return GroupKFold(n_splits=config.SEARCH_CV_FOLDS, shuffle=True, random_state=seed)


def search(candidate: Candidate, X: pd.DataFrame, y: np.ndarray, locations: np.ndarray,
           seed: int, search_seed: int, absolute_error: bool = False) -> dict:
    """The best of `config.SEARCH_N_ITER` random configurations by inner cross-validated
    squared error, or by the absolute error where the model is fitted on that."""
    searcher = candidate.build(seed)
    if absolute_error:
        searcher.set_params(**ABSOLUTE_ERROR)
    if candidate.search_overrides:
        searcher.set_params(**candidate.search_overrides)
    found = RandomizedSearchCV(
        searcher,
        candidate.space,
        n_iter=config.SEARCH_N_ITER,
        cv=inner_folds(seed),
        scoring="neg_mean_absolute_error" if absolute_error else "neg_mean_squared_error",
        random_state=search_seed,
        n_jobs=1 if candidate.name == "DNN" else -1,
        refit=False,
    )
    found.fit(X, y, groups=locations, **location_arguments(candidate, locations))
    return found.best_params_


def on_fitted_scale(model, X: pd.DataFrame, target_scaler: MinMaxScaler) -> np.ndarray:
    """Predictions with the target scaling undone, but not the log."""
    scaled = np.asarray(model.predict(X)).reshape(-1, 1)
    return target_scaler.inverse_transform(scaled).ravel()


def smearing_factor(log_actual: np.ndarray, log_predicted: np.ndarray) -> float:
    """Mean of the exponentiated residuals (Duan 1983): the factor that turns exp of a log
    prediction into an estimate of the mean."""
    return float(np.mean(np.exp(log_actual - log_predicted)))


def predict(model, X: pd.DataFrame, target_scaler: MinMaxScaler,
            bounds: tuple[float, float],
            log_target: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Predictions on the kWh scale, held within `bounds` (the training target, on the
    fitted scale) before the log is undone; the same on the fitted scale without the bounds;
    and the share that was held."""
    unbounded = on_fitted_scale(model, X, target_scaler)
    bounded = np.clip(unbounded, *bounds)
    binding = float(np.mean(unbounded != bounded))
    return (np.expm1(bounded) if log_target else bounded), unbounded, binding


def fit_fold(
    candidate: Candidate,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    locations: np.ndarray,
    search_index: np.ndarray | None = None,
    hyperparameters: dict | None = None,
    seed: int = config.RANDOM_SEED,
    search_seed: int | None = None,
    log_target: bool = True,
    absolute_error: bool = False,
) -> FoldResult:
    """Search on `search_index` of the training rows, refit on all of them, predict.

    `locations` names the market location of each training row; no location is split between
    fitting and scoring or stopping.

    With `hyperparameters` the search is skipped (a repeat takes the configuration of the base
    seed). `search_seed` sets which configurations are drawn; it varies by fold. Scaling and the
    target transform are fitted on the training rows. The prediction is clipped to the range of
    the training target before it is transformed back; the share of clipped predictions is
    recorded, as is the smearing factor of the training residuals. `absolute_error` fits, stops
    and searches on the absolute instead of the squared error (LightGBM only).
    """
    if absolute_error and candidate.name != "LGBM":
        raise ValueError("the absolute error is implemented for LGBM only")
    X_fit, X_eval = scaled_features(candidate, X_train, X_test)

    # The target is fitted on a log scale unless `log_target` is False.
    target = y_train.to_numpy(float).reshape(-1, 1)
    if log_target:
        target = np.log1p(target)
    target_scaler = MinMaxScaler().fit(target)
    y_fit = target_scaler.transform(target).ravel()
    low, high = float(target.min()), float(target.max())

    search_seconds = 0.0
    if hyperparameters is None:
        subset = np.arange(len(X_fit)) if search_index is None else search_index
        start = time.perf_counter()
        hyperparameters = search(candidate, X_fit.iloc[subset], y_fit[subset],
                                 locations[subset], seed,
                                 seed if search_seed is None else search_seed,
                                 absolute_error)
        search_seconds = time.perf_counter() - start

    model = candidate.build(seed)
    model.set_params(**hyperparameters)
    if candidate.final_overrides:
        model.set_params(**candidate.final_overrides)
    if absolute_error:
        model.set_params(**ABSOLUTE_ERROR)

    start = time.perf_counter()
    model.fit(X_fit, y_fit, **location_arguments(candidate, locations))
    fit_seconds = time.perf_counter() - start
    rounds = getattr(model, "rounds_", None)

    start = time.perf_counter()
    predicted, unbounded, binding = predict(model, X_eval, target_scaler, (low, high), log_target)
    predict_seconds = time.perf_counter() - start

    # From the residuals of the training rows; only a log fit needs it.
    start = time.perf_counter()
    smearing = None
    if log_target:
        smearing = smearing_factor(target.ravel(),
                                   on_fitted_scale(model, X_fit, target_scaler))
    smearing_seconds = time.perf_counter() - start

    predictions = pd.DataFrame({
        "Actual [kWh]": y_test.to_numpy(float),
        "Predicted [kWh]": predicted,
        UNBOUNDED_LOG if log_target else UNBOUNDED: unbounded,
    })

    return FoldResult(
        predictions=predictions,
        record={
            "hyperparameters": {k: (v.item() if hasattr(v, "item") else v)
                                for k, v in hyperparameters.items()},
            "search_seconds": round(search_seconds, 2),
            "fit_seconds": round(fit_seconds, 2),
            "predict_seconds": round(predict_seconds, 2),
            "boosting_rounds": int(rounds) if rounds is not None else None,
            "smearing_seconds": round(smearing_seconds, 2),
            "smearing_factor": smearing,
            "bound_share": round(binding, 6),
            "train_rows": int(len(X_fit)),
            "search_rows": int(len(X_fit) if search_index is None else len(search_index)),
            "test_rows": int(len(X_eval)),
            "features": int(X_fit.shape[1]),
        },
        bound_share=binding,
    )
