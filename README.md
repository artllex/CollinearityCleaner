# CollinearityCleaner

**[Original source · colinearity.py](colinearity.py)**

Identify redundant predictors using variance inflation factors, correlations and impurity statistics.

The linked file preserves the historical implementation, comments and any embedded examples unchanged. The original [Imputer](data_classes/imputer.py) and [EncoderSelector](data_classes/encoder_selector.py) are included under their original import paths. It may depend on the original project environment.

## Standalone example

The [adapted implementation and usage notes](examples/README.md) live separately in `examples/`. The dependency list, synthetic demo and tests in that directory apply to the adapted implementation.

```bash
cd examples
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```
