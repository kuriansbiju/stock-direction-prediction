"""Model definitions."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import RANDOM_STATE


def build_models(random_state: int = RANDOM_STATE) -> dict:
    """Return the models to compare, keyed by short name."""
    return {
        "RF": RandomForestClassifier(n_estimators=100, random_state=random_state),
        # Logistic Regression is sensitive to feature scale, so scale inside a
        # pipeline: the scaler is fitted on training data only.
        "LR": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        "XGB": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            random_state=random_state,
            eval_metric="logloss",
        ),
    }
