import numpy as np
import pandas as pd
from colinearity import CollinearityCleaner

rng = np.random.default_rng(42)
x = rng.normal(size=160)
X = pd.DataFrame({"a": x, "b": x + rng.normal(0, 0.01, 160), "c": rng.normal(size=160)})
y = pd.Series((x > 0).astype(int))
model = CollinearityCleaner(
    vif_threshold=5,
    hidden_cols=[],
    list_cat_features=[],
    list_num_features=list(X),
    seed=42,
    verbose=False,
)
out = model.fit_transform(X, y)
print(out.shape, model.removed_columns_)
assert out.shape == (160, 2) and "c" in out
