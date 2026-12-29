# CollinearityCleaner

Identify redundant predictors using variance inflation factors, correlations and impurity statistics.

## How to use it

The cleaner preprocesses the training data, evaluates redundancy and stores removed_columns_ for later use. The original standalone Imputer and EncoderSelector modules are bundled here to make the example self-contained. Inspect the retained columns before interpreting coefficients.

## Selection rule

Among features above the VIF threshold, choose the largest VIF and find its most correlated partner. Compare their weighted Gini impurity or entropy relative to the label. Remove the higher-impurity feature and update the statistics before the next iteration. Because this step uses the label, fit it inside each training fold.

## Reproduce the example

Use Python 3.11 in a fresh virtual environment. All inputs are synthetic.

```sh
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```

Two noisy copies of the same signal compete at a VIF threshold of five. The example verifies that the independent feature survives. A second test checks removal on held-out rows.

[Implementation](colinearity.py) · [Example](example.py) · [Tests](test_transformer.py)

## Scope

Standalone research code adapted from a larger Python workflow. The tests cover the cases above. The implementation retains the original Polish technical notes.

Arkadiusz Pajda · BSD-3-Clause
