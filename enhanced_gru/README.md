
# Temporal Feature-Enhanced GRU for Traffic Forecasting

**Course:** CS549 — Machine Learning  
**Project:** METR-LA Traffic Forecasting  
**Team:** Group 3  
**Contributor:** Fadhil Al Salihi  

## 1. Overview

This module investigates whether explicit temporal features
improve multi-step traffic speed forecasting using Gated
Recurrent Units (GRUs).

The implementation extends a standard GRU by incorporating
cyclical time-of-day features and one-hot day-of-week
features. A controlled ablation study evaluates the individual
and combined contributions of these temporal representations.

The forecasting task uses 12 historical observations to
predict the next 12 observations across 207 traffic sensors,
corresponding to a 60-minute forecasting horizon.

## 2. Temporal Feature Engineering

### Time-of-Day (TOD)

Time-of-day is represented using two cyclical features:

- sin(2π × minute_of_day / 1440)
- cos(2π × minute_of_day / 1440)

This representation preserves the continuity between the
end and beginning of each day.

### Day-of-Week (DOW)

Day-of-week is represented using seven one-hot encoded
features corresponding to Monday through Sunday.

Temporal features are generated for each historical time
step using the provided timestamps and five-minute sampling
intervals.

The implementation assumes that each sample timestamp
corresponds to the final historical observation.

### Experimental Configurations

| Configuration | TOD | DOW | Input Features |
|---|---|---|---:|
| Standard GRU | No | No | 207 |
| GRU + TOD | Yes | No | 209 |
| GRU + DOW | No | Yes | 214 |
| Enhanced GRU | Yes | Yes | 216 |

## 3. Data Preprocessing

- Global normalization statistics are calculated exclusively
  from finite historical observations in the training split.
- Per-sensor normalization is also supported.
- Missing historical observations are replaced with zero
  after normalization, corresponding to mean imputation.
- The same training statistics are applied to validation
  and test data.
- Invalid target entries are excluded from the training loss
  and evaluation using the provided validity mask.
- Validation and test sample ordering is preserved.
- Predictions are inverse-transformed into miles per hour
  and clipped to the range [0, 70] for official evaluation
  and submission.

## 4. Model Architecture

The model uses a joint-sensor GRU architecture followed by
a fully connected prediction layer.

    Historical Traffic + Temporal Features
                    |
                    v
         GRU (256 hidden units)
                    |
                    v
           Final Hidden State
                    |
                    v
         Fully Connected Layer
             256 -> 2484
                    |
                    v
       Reshape to (Batch, 12, 207)
                    |
                    v
        Multi-Horizon Predictions

All 12 future observations are predicted directly rather
than recursively.

### Model Complexity

| Configuration | Trainable Parameters |
|---|---:|
| Standard GRU | 995,508 |
| GRU + TOD | 997,044 |
| GRU + DOW | 1,000,884 |
| Enhanced GRU | 1,002,420 |

## 5. Training Configuration

The main training hyperparameters are aligned with the
team's tuned standard GRU architecture.

| Hyperparameter | Value |
|---|---|
| Hidden size | 256 |
| GRU layers | 1 |
| Dropout | 0.0 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 30 |
| Early stopping patience | 5 |
| Gradient clipping | 1.0 |
| Normalization | Global |
| Training loss | Masked MAE |
| Random seeds | 42, 123, 999 |
| Device | CPU |
| CPU threads | 4 |

Checkpoint selection uses unclipped validation MAE.
Official evaluation is performed after restoring the best
checkpoint, inverse normalization, and prediction clipping.

## 6. Installation

Run the following commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The experiments were conducted using Python 3.12 and
PyTorch 2.15.0 on CPU.

The provided dataset files must be available in the
repository's data directory.

## 7. Reproducing the Experiments

### Train the Selected TOD Model

```powershell
python -m enhanced_gru.train --experiment tod --epochs 30 --batch-size 64 --lr 0.001 --hidden-size 256 --num-layers 1 --dropout 0.0 --patience 5 --grad-clip 1.0 --normalization global --seed 123 --device cpu --threads 4
```

### Evaluate the Selected Model

```powershell
python -m enhanced_gru.predict --checkpoint enhanced_gru/results/tod_seed123/best_model.pt --split validation --device cpu --threads 4
```

### Reproduce All 12 Ablation Experiments

```powershell
$experiments = @("standard", "tod", "dow", "enhanced")
$seeds = @(42, 123, 999)

foreach ($seed in $seeds) {
    foreach ($experiment in $experiments) {

        python -m enhanced_gru.train `
            --experiment $experiment `
            --epochs 30 `
            --batch-size 64 `
            --lr 0.001 `
            --hidden-size 256 `
            --num-layers 1 `
            --dropout 0.0 `
            --patience 5 `
            --grad-clip 1.0 `
            --normalization global `
            --seed $seed `
            --device cpu `
            --threads 4

        if ($LASTEXITCODE -ne 0) {
            throw "Training failed: $experiment seed $seed"
        }

        python -m enhanced_gru.predict `
            --checkpoint "enhanced_gru/results/${experiment}_seed${seed}/best_model.pt" `
            --split validation `
            --device cpu `
            --threads 4

        if ($LASTEXITCODE -ne 0) {
            throw "Evaluation failed: $experiment seed $seed"
        }
    }
}
```

Training protects existing experiment directories from
accidental overwriting. Run these commands in a fresh
results directory or preserve existing results before
repeating an experiment.

Exact numerical reproducibility may vary across hardware,
operating systems, and dependency versions.

## 8. Experimental Results

Each configuration was evaluated using three random seeds.
The reported standard deviation is the sample standard
deviation calculated across these three runs.

### Multi-Seed Validation Results

| Model | MAE Mean ± SD | Mean RMSE | Mean MAPE |
|---|---:|---:|---:|
| Standard GRU | 3.2793 ± 0.0054 | 6.2306 | 9.1858% |
| GRU + TOD | **3.2641 ± 0.0004** | **6.1820** | **9.0887%** |
| GRU + DOW | 3.2833 ± 0.0055 | 6.2028 | 9.1799% |
| Enhanced GRU | 3.2711 ± 0.0029 | 6.2109 | 9.2220% |

MAE and RMSE are measured in miles per hour.
Lower values indicate better forecasting performance.

### MAE by Random Seed

| Model | Seed 42 | Seed 123 | Seed 999 |
|---|---:|---:|---:|
| Standard GRU | 3.273236 | 3.281399 | 3.283403 |
| GRU + TOD | 3.264566 | 3.263835 | 3.263978 |
| GRU + DOW | 3.277065 | 3.285521 | 3.287275 |
| Enhanced GRU | 3.269292 | 3.269523 | 3.274464 |

### Main Findings

- TOD achieved the lowest validation MAE across all
  three random seeds.
- TOD reduced mean MAE by approximately 0.464% compared
  with the matched standard GRU.
- TOD improved mean MAE by approximately 15.64% compared
  with the persistence benchmark of 3.8694 mph.
- TOD reduced observed MAE variability across the three
  seeds by approximately 92.81%.
- TOD required only 1,536 additional trainable parameters,
  representing approximately 0.154% parameter overhead.
- DOW alone did not improve mean MAE.
- Combining TOD and DOW improved mean MAE relative to
  the standard GRU but did not outperform TOD alone.

### Forecast Horizon Analysis

The standard GRU achieved the lowest mean MAE for
forecasting horizons of 5, 10, and 15 minutes.

GRU + TOD achieved the lowest mean MAE at every
forecasting horizon from 20 to 60 minutes.

This suggests that explicit daily temporal information
may be particularly useful for longer forecasting horizons.

### Model Comparison

![Model comparison](report_artifacts/model_comparison.png)

### Forecast Horizon Comparison

![Horizon comparison](report_artifacts/horizon_comparison.png)

### Validation Learning Curves

![Training curves](report_artifacts/training_curves.png)

## 9. Best Model Selection

The selected candidate is GRU + TOD with random seed 123,
based exclusively on official validation MAE.

| Property | Value |
|---|---|
| Experiment | TOD |
| Random seed | 123 |
| Validation MAE | 3.263835 |
| Validation RMSE | 6.193077 |
| Validation MAPE | 9.138779% |
| Best epoch | 5 |
| Trainable parameters | 997,044 |

The selected checkpoint is generated at:

    enhanced_gru/results/tod_seed123/best_model.pt

This is the best candidate within this ablation study.
Final team-wide model selection requires comparison with
the other team members' models.

## 10. Generate Competition Submission

After training the selected model, execute:

```powershell
python -m enhanced_gru.predict --checkpoint enhanced_gru/results/tod_seed123/best_model.pt --split test_features --device cpu --threads 4 --submission
```

Generated files:

    enhanced_gru/results/tod_seed123/test_predictions.npy
    enhanced_gru/results/tod_seed123/submission.csv

The complete prediction tensor has shape:

    (713, 12, 207)

The official submission contains 1,517,292 predictions
corresponding to valid sample-sensor-horizon combinations.

The generated submission was independently verified for:

- Correct CSV columns and row count.
- Exact ID matching and ordering.
- No duplicate IDs.
- No NaN or infinite predictions.
- Predictions within the range of 0–70 mph.
- Correct prediction tensor dimensions.
- Consistency with the provided validity mask.

Hidden test labels were not used during training,
validation, or model selection.

## 11. Reproduce Statistical Analysis

After completing all 12 experiments, execute:

```powershell
python -m enhanced_gru.analyze_results
```

The analysis module generates:

- Individual experimental results.
- Multi-seed statistical summaries.
- Horizon-level MAE summaries.
- Model comparison figures.
- Forecast horizon comparison figures.
- Validation learning curves.
- Validation-based best model selection metadata.

Generated analysis files are stored in:

    enhanced_gru/results/analysis/

Report-ready copies are included in:

    enhanced_gru/report_artifacts/

## 12. Verification Tests

Run the following modules from the repository root:

```powershell
python -m enhanced_gru.test_temporal_features
python -m enhanced_gru.test_preprocessing
python -m enhanced_gru.test_dataset
python -m enhanced_gru.test_losses
python -m enhanced_gru.test_model
python -m enhanced_gru.test_train
python -m enhanced_gru.test_predict
```

The verification modules cover feature generation,
normalization, dataset alignment, masked loss calculations,
model dimensions, gradient propagation, training,
checkpoint restoration, and prediction correctness.

The training and prediction verification modules may
require locally generated smoke-test artifacts. Refer to
the test implementations for their prerequisites.

## 13. Module Structure

    enhanced_gru/
    |-- __init__.py
    |-- temporal_features.py
    |-- preprocessing.py
    |-- dataset.py
    |-- losses.py
    |-- model.py
    |-- train.py
    |-- predict.py
    |-- analyze_results.py
    |-- test_temporal_features.py
    |-- test_preprocessing.py
    |-- test_dataset.py
    |-- test_losses.py
    |-- test_model.py
    |-- test_train.py
    |-- test_predict.py
    |-- report_artifacts/
    |-- results/ (generated locally, Git ignored)
    |-- README.md

Large model checkpoints, prediction arrays, and submission
files are excluded from version control. They can be
regenerated using the documented commands or transferred
separately to authorized team members.

## 14. Limitations

- The experiments use three random seeds on a single
  validation dataset.
- The observed MAE improvements are relatively small.
- The reported standard deviations describe training-seed
  variability rather than statistical confidence intervals.
- Generalization to other traffic networks and temporal
  distributions has not been established.
- The timestamp interpretation is an implementation
  assumption that should be confirmed against the dataset
  specification.
- Additional temporal features do not necessarily improve
  forecasting accuracy.

## 15. Individual Contributions

Fadhil Al Salihi contributed:

- Cyclical time-of-day feature engineering.
- One-hot day-of-week feature engineering.
- Traffic normalization and missing-value handling.
- Temporal-aware PyTorch datasets and DataLoaders.
- Masked MAE training loss.
- Configurable multi-horizon GRU architecture.
- Training, early stopping, and checkpoint management.
- Prediction and official evaluation pipeline.
- Twelve controlled ablation experiments.
- Multi-seed statistical and horizon-level analysis.
- Validation-based model selection.
- Submission generation and integrity verification.
- Verification tests and reproducibility documentation.


## 16. Acknowledgments and AI Disclosure

### Individual Responsibilities

The contributor was responsible for:

- Configuring and maintaining the development environment.
- Managing the individual GitHub branch and commit history.
- Integrating temporal feature representations.
- Implementing and testing the forecasting pipeline with
  AI-assisted code development.
- Coordinating architecture and training configurations
  with team members.
- Conducting 12 controlled ablation experiments.
- Executing verification tests and reviewing their results.
- Evaluating model performance across three random seeds.
- Comparing temporal feature configurations.
- Selecting the best model based on validation MAE.
- Generating and verifying competition predictions.
- Organizing research artifacts and experimental results.
- Preparing reproducibility documentation.

### AI-Assisted Development

OpenAI ChatGPT was used as a supplementary development
and learning tool to provide technical guidance, generate
and refine Python code, assist with debugging, develop
verification tests, support experimental planning and
statistical interpretation, and draft technical
documentation and report sections.

### Research Integrity

This implementation uses the course-provided dataset,
starter utilities, evaluation metrics, and submission
formatting tools.

The experimental architecture and major training
hyperparameters were aligned with the team's tuned
standard GRU implementation.

All reported experimental metrics were obtained from
actual training and evaluation runs conducted by the
contributor.

No experimental results were fabricated. No hidden test
labels or leaderboard feedback were used for model
selection.
