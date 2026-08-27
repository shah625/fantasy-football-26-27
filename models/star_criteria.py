"""
Star Criteria — inspired by mattgilgo/fantasy_football.
Classifies whether a player will finish as an elite at their position:
  RB:  top 12 finisher (RB1/RB2)
  WR:  top 12 finisher (WR1/WR2)
  QB:  top 8 finisher
  TE:  top 6 finisher (TE1)

Outputs: elite_prob (0-1), bust_prob (0-1), star_grade (S/A/B/C/D)
This is what mattgilgo used to identify breakout candidates and avoid duds.
"""
import pathlib
import pickle
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

MODELS_DIR = pathlib.Path(__file__).parent.parent / ".models"
MODELS_DIR.mkdir(exist_ok=True)

ELITE_THRESHOLDS = {"QB": 8, "RB": 12, "WR": 12, "TE": 6}
BUST_THRESHOLDS = {"QB": 24, "RB": 36, "WR": 36, "TE": 18}

STAR_GRADE_CUTOFFS = [0.70, 0.50, 0.30, 0.15]  # S, A, B, C, D
STAR_GRADE_LABELS  = ["S", "A", "B", "C", "D"]


def grade(prob: float) -> str:
    for cutoff, label in zip(STAR_GRADE_CUTOFFS, STAR_GRADE_LABELS):
        if prob >= cutoff:
            return label
    return "D"


class StarPredictor:
    """
    Dual classifier: elite finish probability + bust probability.
    Ensemble of calibrated XGBoost + LightGBM (same pattern as PositionProjector).
    """

    def __init__(self, position: str):
        self.position = position
        self.elite_threshold = ELITE_THRESHOLDS[position]
        self.bust_threshold = BUST_THRESHOLDS[position]
        self.feature_cols: list[str] = []
        self.elite_auc: float = None
        self.bust_auc: float = None

        self._elite_xgb = CalibratedClassifierCV(
            xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.8, use_label_encoder=False,
                               eval_metric="logloss", random_state=42, verbosity=0),
            cv=3, method="isotonic",
        )
        self._elite_lgb = CalibratedClassifierCV(
            lgb.LGBMClassifier(n_estimators=300, num_leaves=20, learning_rate=0.05,
                                min_child_samples=10, random_state=42, verbose=-1),
            cv=3, method="isotonic",
        )
        self._bust_xgb = CalibratedClassifierCV(
            xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                               subsample=0.8, use_label_encoder=False,
                               eval_metric="logloss", random_state=42, verbosity=0),
            cv=3, method="isotonic",
        )
        self._bust_lgb = CalibratedClassifierCV(
            lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05,
                                min_child_samples=10, random_state=42, verbose=-1),
            cv=3, method="isotonic",
        )

    def _make_labels(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        pos_sorted = df.sort_values("fantasy_pts", ascending=False)
        ranks = pos_sorted["fantasy_pts"].rank(ascending=False, method="min")
        elite = (ranks <= self.elite_threshold).astype(int)
        bust = (ranks > self.bust_threshold).astype(int)
        return elite.values, bust.values

    def fit(self, X: pd.DataFrame, df_with_pts: pd.DataFrame) -> "StarPredictor":
        self.feature_cols = list(X.columns)
        X_arr = X.values

        elite_y, bust_y = self._make_labels(df_with_pts)

        if elite_y.sum() < 5 or (1 - elite_y).sum() < 5:
            print(f"    [warn] {self.position} star classifier: not enough elite samples")
            return self

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        try:
            # Elite models
            elite_xgb_auc = cross_val_score(self._elite_xgb, X_arr, elite_y, cv=skf, scoring="roc_auc").mean()
            elite_lgb_auc = cross_val_score(self._elite_lgb, X_arr, elite_y, cv=skf, scoring="roc_auc").mean()
            self.elite_auc = max(elite_xgb_auc, elite_lgb_auc)

            # Bust models
            bust_xgb_auc = cross_val_score(self._bust_xgb, X_arr, bust_y, cv=skf, scoring="roc_auc").mean()
            bust_lgb_auc = cross_val_score(self._bust_lgb, X_arr, bust_y, cv=skf, scoring="roc_auc").mean()
            self.bust_auc = max(bust_xgb_auc, bust_lgb_auc)

            # Retrain on full data
            self._elite_xgb.fit(X_arr, elite_y)
            self._elite_lgb.fit(X_arr, elite_y)
            self._bust_xgb.fit(X_arr, bust_y)
            self._bust_lgb.fit(X_arr, bust_y)
        except Exception as e:
            print(f"    [warn] star classifier fit error: {e}")

        return self

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        X_aligned = X.reindex(columns=self.feature_cols).apply(pd.to_numeric, errors="coerce").fillna(0).values
        try:
            elite_prob = (
                self._elite_xgb.predict_proba(X_aligned)[:, 1] * 0.5
                + self._elite_lgb.predict_proba(X_aligned)[:, 1] * 0.5
            )
            bust_prob = (
                self._bust_xgb.predict_proba(X_aligned)[:, 1] * 0.5
                + self._bust_lgb.predict_proba(X_aligned)[:, 1] * 0.5
            )
        except Exception:
            elite_prob = np.full(len(X_aligned), 0.2)
            bust_prob = np.full(len(X_aligned), 0.3)

        return pd.DataFrame({
            "elite_prob": np.round(elite_prob, 3),
            "bust_prob": np.round(bust_prob, 3),
            "star_grade": [grade(p) for p in elite_prob],
        })

    def save(self):
        path = MODELS_DIR / f"{self.position.lower()}_star.pkl"
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, position: str) -> "StarPredictor":
        path = MODELS_DIR / f"{position.lower()}_star.pkl"
        with open(path, "rb") as f:
            return pickle.load(f)


def train_star_predictors(
    datasets: dict[str, tuple[pd.DataFrame, pd.DataFrame]]
) -> dict[str, "StarPredictor"]:
    """
    datasets: {position: (X, full_df_with_fantasy_pts)}
    """
    preds = {}
    for pos, (X, df) in datasets.items():
        print(f"  [star] {pos}: {len(X)} samples  |  elite top-{ELITE_THRESHOLDS[pos]}")
        sp = StarPredictor(pos).fit(X, df)
        if sp.elite_auc:
            print(f"    Elite AUC: {sp.elite_auc:.3f}  |  Bust AUC: {sp.bust_auc:.3f}")
        sp.save()
        preds[pos] = sp
    return preds


def load_all_star_predictors() -> dict[str, "StarPredictor"]:
    preds = {}
    for pos in ["QB", "RB", "WR", "TE"]:
        path = MODELS_DIR / f"{pos.lower()}_star.pkl"
        if path.exists():
            preds[pos] = StarPredictor.load(pos)
    return preds
