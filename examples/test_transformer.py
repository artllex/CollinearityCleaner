import runpy
from pathlib import Path
import pandas as pd
import numpy as np


def test_example():
    runpy.run_path(str(Path(__file__).with_name("example.py")))


def test_unseen_rows():
    from colinearity import CollinearityCleaner

    rng = np.random.default_rng(7)
    a = rng.normal(size=120)
    X = pd.DataFrame(
        dict(a=a, b=a + rng.normal(0, 0.01, len(a)), c=rng.normal(size=len(a)))
    )
    m = CollinearityCleaner(
        vif_threshold=5,
        hidden_cols=[],
        list_cat_features=[],
        list_num_features=list(X),
        seed=7,
        verbose=False,
    )
    m.fit(X.iloc[:100], pd.Series(a[:100] > 0, dtype=int))
    test = X.iloc[100:]
    assert m.transform(test).equals(test.drop(columns=m.removed_columns_))
