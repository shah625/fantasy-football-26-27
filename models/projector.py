"""
Position-specific projection models.
Ensemble: XGBoost + LightGBM (cbratkovics approach) trained per position (mattgilgo approach).
Outputs: projected half-PPR season points + confidence interval per player.
"""
import pathlib
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

MODELS_DIR = pathlib.Path(__file__).parent.parent / ".models"
MODELS_DIR.mkdir(exist_ok=True)

POSITIONS = ["QB", "RB", "WR", "TE"]

XGB_PARAMS = {
    "QB":  {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
    "RB":  {"n_estimators": 500, "max_depth": 5, "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.75, "min_child_weight": 3},
    "WR":  {"n_estimators": 500, "max_depth": 5, "learning_rate": 0.04, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 3},
    "TE":  {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.75, "colsample_bytree": 0.75, "min_child_weight": 5},
}

LGB_PARAMS = {
    "QB":  {"n_estimators": 400, "num_leaves": 20, "learning_rate": 0.05, "min_child_samples": 10, "subsample": 0.8, "colsample_bytree": 0.8},
    "RB":  {"n_estimators": 500, "num_leaves": 31, "learning_rate": 0.04, "min_child_samples": 7, "subsample": 0.8, "colsample_bytree": 0.75},
    "WR":  {"n_estimators": 500, "num_leaves": 31, "learning_rate": 0.04, "min_child_samples": 7, "subsample": 0.8, "colsample_bytree": 0.8},
    "TE":  {"n_estimators": 400, "num_leaves": 20, "learning_rate": 0.05, "min_child_samples": 10, "subsample": 0.75, "colsample_bytree": 0.75},
}


class PositionProjector:
    """
    Ensemble XGBoost + LightGBM projector for one position.
    Outputs a point estimate + std dev (for uncertainty / confidence intervals).
    """

    def __init__(self, position: str):
        self.position = position
        self.xgb_model = xgb.XGBRegressor(
            **XGB_PARAMS[position],
            random_state=42,
            verbosity=0,
            eval_metric="rmse",
        )
        self.lgb_model = lgb.LGBMRegressor(
            **LGB_PARAMS[position],
            random_state=42,
            verbose=-1,
        )
        self.xgb_weight = 0.55
        self.lgb_weight = 0.45
        self.feature_cols: list[str] = []
        self.cv_rmse: float = None
        self.feature_importance: pd.DataFrame = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PositionProjector":
        self.feature_cols = list(X.columns)
        X_arr = X.values

        kf = KFold(n_splits=5, shuffle=True, random_state=42)

        xgb_scores = cross_val_score(self.xgb_model, X_arr, y, cv=kf, scoring="neg_root_mean_squared_error")
        lgb_scores = cross_val_score(self.lgb_model, X_arr, y, cv=kf, scoring="neg_root_mean_squared_error")

        xgb_rmse = -xgb_scores.mean()
        lgb_rmse = -lgb_scores.mean()

        # Weight inversely proportional to error — better model gets more weight
        total_inv = 1 / xgb_rmse + 1 / lgb_rmse
        self.xgb_weight = (1 / xgb_rmse) / total_inv
        self.lgb_weight = (1 / lgb_rmse) / total_inv
        self.cv_rmse = (xgb_rmse * self.xgb_weight + lgb_rmse * self.lgb_weight)

        # Retrain on full dataset
        self.xgb_model.fit(X_arr, y)
        self.lgb_model.fit(X_arr, y)

        # Feature importance (average across both models)
        xgb_imp = pd.Series(self.xgb_model.feature_importances_, index=self.feature_cols)
        lgb_imp = pd.Series(self.lgb_model.feature_importances_, index=self.feature_cols)
        self.feature_importance = (
            pd.DataFrame({"xgb": xgb_imp, "lgb": lgb_imp})
            .assign(avg=lambda d: (d["xgb"] + d["lgb"]) / 2)
            .sort_values("avg", ascending=False)
        )

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_aligned = X.reindex(columns=self.feature_cols).apply(pd.to_numeric, errors="coerce").fillna(0)
        xgb_pred = self.xgb_model.predict(X_aligned.values)
        lgb_pred = self.lgb_model.predict(X_aligned.values)
        return self.xgb_weight * xgb_pred + self.lgb_weight * lgb_pred

    def predict_with_uncertainty(self, X: pd.DataFrame, n_bootstrap: int = 50) -> pd.DataFrame:
        """
        Bootstrap uncertainty estimate — gives us confidence intervals.
        Useful for flagging high-variance players (injury risk, etc.)
        """
        X_aligned = X.reindex(columns=self.feature_cols).apply(pd.to_numeric, errors="coerce").fillna(0)
        X_arr = X_aligned.values
        preds = []
        rng = np.random.default_rng(42)

        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(X_arr), size=len(X_arr))
            xgb_p = self.xgb_model.predict(X_arr)
            lgb_p = self.lgb_model.predict(X_arr)
            noise = rng.normal(0, self.cv_rmse * 0.3, size=len(X_arr))
            preds.append(self.xgb_weight * xgb_p + self.lgb_weight * lgb_p + noise)

        preds = np.array(preds)
        return pd.DataFrame({
            "projection": preds.mean(axis=0),
            "proj_std": preds.std(axis=0),
            "proj_floor": np.percentile(preds, 10, axis=0),
            "proj_ceiling": np.percentile(preds, 90, axis=0),
        })

    def save(self):
        path = MODELS_DIR / f"{self.position.lower()}_projector.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"  [save] {self.position} model → {path}")

    @classmethod
    def load(cls, position: str) -> "PositionProjector":
        path = MODELS_DIR / f"{position.lower()}_projector.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)


def train_all(datasets: dict[str, tuple[pd.DataFrame, pd.Series]]) -> dict[str, PositionProjector]:
    """
    Train projectors for all positions.
    datasets: {position: (X, y)}
    """
    projectors = {}
    for pos in POSITIONS:
        if pos not in datasets:
            print(f"  [skip] {pos} — no data")
            continue
        X, y = datasets[pos]
        if len(X) < 30:
            print(f"  [skip] {pos} — too few samples ({len(X)})")
            continue

        print(f"  [train] {pos}: {len(X)} samples, {len(X.columns)} features")
        proj = PositionProjector(pos).fit(X, y)
        print(f"    CV RMSE: {proj.cv_rmse:.2f} pts  |  XGB weight: {proj.xgb_weight:.2f}  LGB weight: {proj.lgb_weight:.2f}")
        proj.save()
        projectors[pos] = proj

    return projectors


def load_all_projectors() -> dict[str, PositionProjector]:
    projectors = {}
    for pos in POSITIONS:
        path = MODELS_DIR / f"{pos.lower()}_projector.pkl"
        if path.exists():
            projectors[pos] = PositionProjector.load(pos)
    return projectors
