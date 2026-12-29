# Authors: Arkadiusz Pajda <arkadiusz.pajda.97@onet.pl>
# License: BSD 3 clause

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class EncoderSelector(BaseEstimator, TransformerMixin):
    def __init__(
            self, 
            cardinality_threshold = 10, 
            list_cat_features=None
            ):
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
            if self.list_cat_features is not None and (col not in 
                                                       self.list_cat_features):
                continue
            if pd.api.types.is_object_dtype(X[col]) or (
                pd.api.types.is_categorical_dtype(X[col])
                ):
                unique_count = X[col].nunique()
                if unique_count <= self.cardinality_threshold:
                    self.onehot_encoding_cols_.append(col)
                else:
                    self.target_encoding_cols_.append(col)
        return self

    def transform(self, X):
        return X


# Przykłady użycia:
if __name__ == "__main__":
    import numpy as np
    import pandas as pd
    from data_classes.encoder_selector import EncoderSelector

    np.random.seed(42)
    
    # Tworzenie przykładowego DataFrame z 100 wierszami:
    # - Kolumna 'color' oraz 'brand' mają niską kardynalność.
    # - Kolumna 'high_card' ma wysoką kardynalność.
    # - 'numeric' to kolumna numeryczna.
    df = pd.DataFrame({
        'color': np.random.choice(['red', 'green', 'blue'], size=100),
        'brand': np.random.choice(['A', 'B', 'C'], size=100),
        'high_card': [f'val_{i}' for i in range(100)],
        'numeric': np.random.randn(100)
    })
    
    print("Przykładowy DataFrame:")
    print(df.head())
    
    # Określenie, kolumn kategorycznych.
    list_cat_cols = df.select_dtypes(include=['object', 'category']).columns
    
    # Inicjalizacja EncoderSelector z progiem kardynalności równym 5
    encoder_selector = (
        EncoderSelector(
            cardinality_threshold=5, list_cat_features=list_cat_cols
            )
        )
    
    # Dopasowanie transformera do danych
    encoder_selector.fit(df)
    
   # Kolumny, które będą kodowane metodą One Hot Encoding
    print("\nKolumny do One Hot Encoding (niska kardynalność):")
    print(encoder_selector.onehot_encoding_cols_)
    
    # Kolumny, które będą kodowane metodą Target Encoding
    print("\nKolumny do Target Encoding (wysoka kardynalność):")
    print(encoder_selector.target_encoding_cols_)
