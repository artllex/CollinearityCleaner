# Authors: Arkadiusz Pajda
# License: BSD 3 clause

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class EncoderSelector(BaseEstimator, TransformerMixin):
    def __init__(self, cardinality_threshold=10, list_cat_features=None):
        """
        Parameters:
          - cardinality_threshold: liczba unikalnych wartości,
          która oddziela kolumny o niskiej kardynalności
            (do One Hot Encoding) od kolumn o wysokiej kardynalności
            (do k-fold Target Encoding).
          - list_cat_features: opcjonalna lista kolumn kategorycznych
          do rozważenia. Jeśli jest None, transformacja obejmie
          wszystkie kolumny typu obiektowego lub kategorycznego.
        """
        self.cardinality_threshold = cardinality_threshold
        self.list_cat_features = list_cat_features

    def fit(self, X, y=None):
        self.onehot_encoding_cols_ = []
        self.target_encoding_cols_ = []
        for col in X.columns:
            if self.list_cat_features is not None and (
                col not in self.list_cat_features
            ):
                continue
            if pd.api.types.is_object_dtype(X[col]) or (
                isinstance(X[col].dtype, pd.CategoricalDtype)
            ):
                unique_count = X[col].nunique()
                if unique_count <= self.cardinality_threshold:
                    self.onehot_encoding_cols_.append(col)
                else:
                    self.target_encoding_cols_.append(col)
        return self

    def transform(self, X):
        return X
