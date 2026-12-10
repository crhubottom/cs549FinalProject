## Standard GRU

Baseline deep learning model for the project: a GRU that uses only past
traffic speeds (no time features). Owner: Ryan Nasir.

## Files

- `dataset.py` - loads the data, scales speeds using training data only
- `model.py` - the GRU model
- `train.py` - trains one model, scores it on validation, writes a submission
- `tune.py` - runs the tuning sweep
- `tuning_results.csv` - results of the sweep
- `test_standard_gru.py` - quick checks that everything runs
- `REPORT_CONTRIBUTION.md` - my section of the report

## How to Run
From the repo root:

```
python standard_gru/test_standard_gru.py   # quick checks
python standard_gru/train.py               # train the final model
python standard_gru/tune.py                # rerun the full sweep (slow)
```

`train.py` saves validation predictions to
`predictions/gru_standard_val.npy` and the model, test submission and
results to `outputs/gru_standard/`.

## Final setup

1 GRU layer, 256 hidden units, Adam (lr 0.001), batch size 64,
gradient clipping 1.0, masked MAE loss, up to 30 epochs with early
stopping (patience 5).

Validation MAE: 3.2801 mph averaged over seeds 42, 123 and 999.
