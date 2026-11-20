# src/models/search_splits/search_split.py
"""
How a hyperparameter search scores each candidate inside the training data:
splitters passed as the cv of a grid search.
"""
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


class SearchSplit:
    """Base of the splitters a grid search can use: sklearn cross-validators."""


class StratifiedFolds(SearchSplit, StratifiedKFold):
    """
    Stratified k-fold over the training data: every candidate is fitted n_splits
    times and scored on each held-out fold in turn. shuffle=False keeps the data
    order (seed is then unused).
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = False, seed: int = 42):
        self.seed = seed
        super().__init__(n_splits=n_splits, shuffle=shuffle, random_state=seed if shuffle else None)

    def __repr__(self) -> str:
        return f'StratifiedFolds(n_splits={self.n_splits}, shuffle={self.shuffle}, seed={self.seed})'


class StratifiedHoldout(SearchSplit, StratifiedShuffleSplit):
    """
    One stratified train/dev split of the training data: every candidate is fitted
    once on the rest and scored on the test_size fraction.
    """

    def __init__(self, test_size: float = 0.25, seed: int = 42):
        self.seed = seed
        super().__init__(n_splits=1, test_size=test_size, random_state=seed)

    def __repr__(self) -> str:
        return f'StratifiedHoldout(test_size={self.test_size}, seed={self.seed})'
