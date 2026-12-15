"""Importable transformer so fitted SVM pipelines can be reloaded by joblib."""

from sklearn.base import BaseEstimator, TransformerMixin, clone


class LeafEncoder(TransformerMixin, BaseEstimator):
    """Return the leaf ID of each tree, without using the forest's predictions."""

    def __init__(self, forest):
        self.forest = forest

    def fit(self, x, y):
        self.forest_ = clone(self.forest).fit(x, y)
        return self

    def transform(self, x):
        return self.forest_.apply(x)
