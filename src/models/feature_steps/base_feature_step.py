# src/models/feature_steps/base_feature_step.py
from sklearn.base import BaseEstimator, TransformerMixin


class BaseFeatureStep(BaseEstimator, TransformerMixin):
    """
    A transformation of feature vectors (n_samples, n_features) fitted on the
    training data only: fit(X, y) then transform(X), sklearn's transformer
    interface, so it composes in sklearn pipelines and grid searches.
    """
