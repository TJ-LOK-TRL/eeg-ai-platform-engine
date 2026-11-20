# src/models/selectors/base_selector.py
from src.models.feature_steps.base_feature_step import BaseFeatureStep


class BaseSelector(BaseFeatureStep):
    """Base class for all framework selectors: feature steps that keep a subset of the features."""
