# CS549 Final Project - Traffic Forecasting

## Group 3 | Fall 2026

> Original assignment instructions: [COURSE_README.md](COURSE_README.md).

---

## 1. Project Overview

### 1.1 Problem Statement

Traffic forecasting is an important problem in intelligent transportation systems. Accurate traffic speed predictions can help with route planning, congestion management, and transportation efficiency.

In this project, our group uses the METR-LA dataset to predict future traffic speeds across 207 sensors. Given 12 historical traffic observations, our goal is to predict the next 12 observations, covering a forecasting period of 60 minutes.

### 1.2 Project Objectives

- Implement and evaluate traditional forecasting baselines.
- Develop a standard GRU model for multi-step traffic forecasting.
- Investigate whether temporal features improve GRU performance.
- Compare forecasting accuracy across different prediction horizons.
- Combine complementary models to improve overall performance.
- Generate a valid competition submission using the provided test dataset.

## 2. Team Members and Responsibilities

| Team Member | Assigned Responsibility |
|---|---|
| Jonathan Wilson | Data preparation and exploration |
| Chase Rhubottom | Traditional machine learning baselines |
| Ryan Nasir | Standard GRU and hyperparameter tuning |
| Fadhil Al Salihi | Temporal feature engineering and enhanced GRU |
| Hosna Hyat | Model evaluation, visualizations, and ensemble learning |

## 3. Dataset and Preprocessing

### 3.1 METR-LA Dataset

The dataset contains historical traffic speed measurements from 207 sensors in the Los Angeles metropolitan area. Traffic observations are recorded at five-minute intervals.

| Property | Value |
|---|---:|
| Traffic sensors | 207 |
| Historical time steps | 12 |
| Forecasting time steps | 12 |
| Sampling interval | 5 minutes |
| Historical window | 60 minutes |
| Forecasting horizon | 60 minutes |

### 3.2 Training, Validation, and Test Splits

| Split | Samples | Input Shape |
|---|---:|---|
| Training | 20,549 | (20549, 12, 207) |
| Validation | 428 | (428, 12, 207) |
| Testing | 713 | (713, 12, 207) |

The training and validation datasets contain target traffic speeds. The test dataset contains historical observations without future target values.

### 3.3 Missing Data Handling

For the GRU models, missing historical observations are replaced with zero after normalization, which corresponds to mean imputation.

The provided validity mask is used to exclude invalid target entries during training and evaluation. Validation and test sample ordering is preserved.

### 3.4 Data Normalization

Normalization statistics for the GRU models are calculated using finite historical observations from the training dataset only. The same statistics are applied to validation and test data.

Predictions are converted back to miles per hour before evaluation.

Additional dataset information is available in [DATA_DESCRIPTION.md](DATA_DESCRIPTION.md).

## 4. Repository Structure

```text
cs549FinalProject/
├── baselines/
├── blended_model/
├── data/
├── enhanced_gru/
│   ├── report_artifacts/
│   ├── README.md
│   └── REPORT_CONTRIBUTION.md
├── evaluation/
├── examples/
├── notebooks/
│   └── data_prep.ipynb
├── standard_gru/
│   ├── README.md
│   └── REPORT_CONTRIBUTION.md
├── starter_code/
├── report_artifacts/
├── COURSE_README.md
├── DATA_DESCRIPTION.md
├── PROJECT_DESCRIPTION.md
├── RULES.md
├── requirements.txt
└── README.md
```

The repository contains the model implementations, data preparation notebooks, evaluation utilities, verification tests, experimental results, and supporting documentation.

Large model checkpoints and generated prediction files are excluded from version control and can be regenerated using the provided instructions.


## 5. Installation and Environment Setup

### 5.1 Requirements

The project uses the following main libraries:

- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- PyTorch
- XGBoost
- Jupyter

The temporal GRU experiments were conducted using Python 3.12 and PyTorch 2.15.0 on CPU.

### 5.2 Virtual Environment

From the repository root, create and activate a virtual environment.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 5.3 Dependency Installation

```bash
python -m pip install -r requirements.txt
python -m pip check
```

Make sure the provided dataset files are available in the `data/` directory before running the experiments.

## 6. Implemented Models

### 6.1 Traditional Baselines

Our group implemented several traditional forecasting approaches.

| Model | Description |
|---|---|
| Persistence | Uses the most recent observed speed for all future time steps. |
| Historical Average | Uses average traffic speeds as forecasts. |
| Linear Regression | Learns a linear relationship between historical and future traffic observations. |
| Random Forest | Uses an ensemble of decision trees to predict future traffic speeds. |
| XGBoost | Uses gradient-boosted decision trees for traffic forecasting. |

The implementations are available in the `baselines/` directory.

### 6.2 Standard GRU

The standard GRU uses historical traffic speeds from all 207 sensors to predict the next 12 time steps.

The selected architecture uses one GRU layer with 256 hidden units, followed by a fully connected prediction layer.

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
| Loss function | Masked MAE |

See [Standard GRU documentation](standard_gru/README.md).

### 6.3 Temporal Feature-Enhanced GRU

To investigate whether temporal information improves forecasting accuracy, we extended the standard GRU with two types of temporal features:

- Time-of-day (TOD): two cyclical features using sine and cosine.
- Day-of-week (DOW): seven one-hot encoded features.

Four configurations were evaluated.

| Configuration | TOD | DOW | Input Features |
|---|---|---|---:|
| Standard GRU | No | No | 207 |
| GRU + TOD | Yes | No | 209 |
| GRU + DOW | No | Yes | 214 |
| GRU + TOD + DOW | Yes | Yes | 216 |

Each configuration was trained using three random seeds: 42, 123, and 999. This resulted in 12 controlled experiments.

See [Enhanced GRU documentation](enhanced_gru/README.md).

### 6.4 Horizon-Adaptive Ensemble

The ensemble combines Linear Regression and the selected temporal GRU model.

Instead of using the same combination for every forecast horizon, different blending weights are selected for each of the 12 prediction steps.

This allows the ensemble to use more information from Linear Regression for short-term forecasts and more information from the GRU for longer-term forecasts.

Leave-one-day-out validation was used to evaluate the blending procedure.

See [Ensemble implementation](blended_model/blend.py).

## 7. Experimental Results

The models were evaluated using the provided validation dataset and official masked evaluation metrics.

MAE and RMSE are measured in miles per hour. MAPE is reported as a percentage.

### 7.1 Overall Model Comparison

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Persistence | 3.8694 | 7.5340 | 9.5766% |
| Historical Average | 4.5523 | 8.3179 | 13.2228% |
| Linear Regression | 3.8408 | 6.8767 | 10.4536% |
| Random Forest | 3.6876 | 6.7253 | 10.0758% |
| XGBoost | 3.6464 | 6.7286 | 10.0173% |
| Standard GRU (matched, seed 123) | 3.2814 | 6.2576 | 9.2206% |
| Temporal GRU (TOD, seed 123) | 3.2638 | 6.1931 | 9.1388% |
| **Horizon-Adaptive Ensemble** | **3.1682** | **5.9748** | **8.8168%** |

The horizon-adaptive ensemble achieved the lowest reported validation MAE among all eight model entries. Compared with Random Forest and XGBoost, the ensemble reduced MAE by approximately 14.08% and 13.11%, respectively.

The independently trained standard GRU achieved a mean validation MAE of 3.2801 mph across three random seeds.

### 7.2 Temporal Feature Ablation Study

| Model | Mean MAE ± SD | Mean RMSE | Mean MAPE |
|---|---:|---:|---:|
| Standard GRU | 3.2793 ± 0.0054 | 6.2306 | 9.1858% |
| GRU + TOD | **3.2641 ± 0.0004** | **6.1820** | **9.0887%** |
| GRU + DOW | 3.2833 ± 0.0055 | 6.2028 | 9.1799% |
| GRU + TOD + DOW | 3.2711 ± 0.0029 | 6.2109 | 9.2220% |

Time-of-day features achieved the lowest mean MAE across the four configurations. The improvement over the matched standard GRU was approximately 0.46%.

Day-of-week features alone did not improve mean MAE. Combining both temporal features improved performance compared with the standard GRU but did not outperform TOD alone.

![Temporal Feature Ablation](enhanced_gru/report_artifacts/model_comparison.png)

### 7.3 Forecast Horizon Analysis

| Model | 5 min | 15 min | 30 min | 60 min |
|---|---:|---:|---:|---:|
| Persistence | 2.6512 | 3.2888 | 3.8353 | 4.8805 |
| Historical Average | 4.5519 | 4.5974 | 4.5624 | 4.5436 |
| Linear Regression | 2.4603 | 3.1387 | 3.8498 | 4.9499 |
| Standard GRU | 2.8183 | 3.0715 | 3.2919 | 3.6596 |
| Temporal GRU | 2.8367 | 3.0863 | 3.2742 | 3.6134 |
| **Ensemble** | **2.3966** | **2.9241** | **3.2339** | **3.6068** |

The results show that Linear Regression performs well for short-term predictions, while the GRU models maintain better accuracy at longer forecasting horizons.

The ensemble achieved the lowest MAE at all 12 horizons among the six evaluated models.

![Forecast Horizon Comparison](report_artifacts/horizon_mae.png)

### 7.4 Statistical Analysis

A day-level bootstrap analysis with 2,000 resamples was used to examine the variability of validation MAE.

The paired MAE difference between the ensemble and the selected temporal GRU was approximately -0.0956 mph, with a 95% bootstrap confidence interval of [-0.1153, -0.0749].

These results support the observed ensemble improvement on the validation dataset. However, they do not establish generalization to unseen traffic networks or independent datasets.

![Bootstrap Confidence Intervals](report_artifacts/bootstrap_mae_ci.png)

### 7.5 Error Analysis

We also compared model performance under different traffic conditions, including stable free-flow traffic, congestion, sudden slowdowns, and traffic recovery.

Forecasting errors were generally higher during traffic transitions than during stable free-flow conditions.

Although the ensemble performed well overall, it did not outperform every individual model under every traffic condition.

![Traffic Regime Analysis](report_artifacts/mae_by_regime.png)

### 7.6 Main Findings

- The GRU models improved forecasting accuracy compared with the evaluated traditional baselines.
- Time-of-day features provided a small but consistent improvement across three training seeds.
- Day-of-week features did not provide an additional improvement over TOD alone.
- Linear Regression was useful for short-term predictions.
- The horizon-adaptive ensemble reduced validation MAE by approximately 18.12% compared with persistence.
- The ensemble reduced validation MAE by approximately 2.93% compared with the selected temporal GRU.

## 8. Reproducing the Experiments

All commands should be executed from the repository root with the virtual environment activated.

### 8.1 Data Inspection

The following notebooks can be used to explore the dataset and review data preparation:

- [Getting Started](examples/getting_started.ipynb)
- [Data Preparation and Exploration](notebooks/data_prep.ipynb)

The data loading utilities are available in `starter_code/load_data.py`.

### 8.2 Traditional Baseline Models

Run the following command to generate persistence, historical average, and Linear Regression validation predictions:

```bash
python evaluation/save_baseline_predictions.py
```

The remaining tree-based baseline implementations are available in the `baselines/` directory.

### 8.3 Standard GRU Training

```bash
python standard_gru/train.py
```

To reproduce the hyperparameter tuning experiments:

```bash
python standard_gru/tune.py
```

See [Standard GRU instructions](standard_gru/README.md).

### 8.4 Temporal GRU Training and Ablation

Train the selected TOD model:

```bash
python -m enhanced_gru.train --experiment tod --epochs 30 --batch-size 64 --lr 0.001 --hidden-size 256 --num-layers 1 --dropout 0.0 --patience 5 --grad-clip 1.0 --normalization global --seed 123 --device cpu --threads 4
```

Generate validation and test predictions:

```bash
python -m enhanced_gru.predict --checkpoint enhanced_gru/results/tod_seed123/best_model.pt --split both --device cpu --threads 4
```

The instructions for reproducing all 12 ablation experiments are available in [enhanced_gru/README.md](enhanced_gru/README.md).

After completing all ablation experiments, run:

```bash
python -m enhanced_gru.analyze_results
```

Existing experiment directories should be preserved before repeating training.

### 8.5 Horizon-Adaptive Ensemble

After generating the selected temporal GRU predictions, prepare the prediction files using PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path predictions, results

Copy-Item enhanced_gru/results/tod_seed123/validation_predictions.npy predictions/gru_temporal_val.npy

Copy-Item enhanced_gru/results/tod_seed123/test_predictions.npy predictions/gru_temporal_test.npy
```

Run the ensemble:

```bash
python -m blended_model.blend --gru gru_temporal --submission
```

### 8.6 Evaluation and Visualization

To reproduce the matched standard GRU comparison, first train and evaluate the standard configuration with seed 123 using the enhanced GRU reproduction instructions.

Copy its validation predictions:

```powershell
Copy-Item enhanced_gru/results/standard_seed123/validation_predictions.npy predictions/gru_standard_val.npy
```

Run the comparative evaluation:

```bash
python -m evaluation.run_comparison --n-boot 2000
```

The evaluation tools generate performance tables, horizon comparisons, statistical summaries, and error analysis figures.

Report-ready results are included in `report_artifacts/` and `enhanced_gru/report_artifacts/`.

## 9. Final Model and Leaderboard Submission

### 9.1 Model Selection

Based on the completed validation comparison, the horizon-adaptive ensemble is our leading submission candidate.

| Metric | Value |
|---|---:|
| Validation MAE | 3.168246 |
| Validation RMSE | 5.974801 |
| Validation MAPE | 8.816808% |

The reported ensemble MAE is based on leave-one-day-out evaluation of the blending weights.

### 9.2 Horizon-Adaptive Blending

The final blending weights fitted using the full validation dataset are shown below.

| Horizon | Linear Regression | Temporal GRU |
|---|---:|---:|
| 5 min | 75% | 25% |
| 10 min | 60% | 40% |
| 15 min | 45% | 55% |
| 20 min | 35% | 65% |
| 25 min | 25% | 75% |
| 30 min | 20% | 80% |
| 35 min | 15% | 85% |
| 40 min | 15% | 85% |
| 45 min | 10% | 90% |
| 50 min | 10% | 90% |
| 55 min | 5% | 95% |
| 60 min | 5% | 95% |

### 9.3 Test Predictions

The ensemble generates a complete prediction tensor with shape:

```text
(713, 12, 207)
```

The prediction tensor is saved to:

```text
predictions/blend_lr_gru_test.npy
```

### 9.4 Submission Generation

The official course-provided submission utility is used to generate predictions for the required competition IDs.

The generated submission is located at:

```text
blended_model/blend_submission.csv
```

The CSV contains the columns `Id` and `Prediction`.

### 9.5 Submission Validation

| Verification | Result |
|---|---|
| Prediction rows | 1,517,292 |
| Correct CSV columns | Pass |
| Exact ID matching and ordering | Pass |
| Finite predictions | Pass |
| Minimum predicted speed | 1.0445 mph |
| Maximum predicted speed | 73.5963 mph |
| Official plausible speed range | Pass |
| Regenerated submission hash | Exact match |

The submission was regenerated from the saved ensemble prediction tensor using the official utility. Both CSV files produced the same SHA-256 hash.

Hidden test labels were not used during model training or selection.

## 10. Testing and Verification

### 10.1 Environment and Dependency Verification

```bash
python -m pip check
```

The development environment and installed dependencies were verified before running the experiments.

### 10.2 Standard GRU Tests

```bash
python standard_gru/test_standard_gru.py
```

### 10.3 Temporal GRU Tests

```bash
python -m enhanced_gru.test_temporal_features
python -m enhanced_gru.test_preprocessing
python -m enhanced_gru.test_dataset
python -m enhanced_gru.test_losses
python -m enhanced_gru.test_model
python -m enhanced_gru.test_train
python -m enhanced_gru.test_predict
```

These tests cover temporal features, normalization, dataset alignment, masked loss, model dimensions, training, checkpoint restoration, and prediction generation.

The training and prediction tests may require smoke-test artifacts. Refer to the individual test implementations for their prerequisites.

### 10.4 Research Artifact Integrity

The generated evaluation artifacts were copied into the report artifact directories and verified using file hashes.

### 10.5 Submission Integrity

The ensemble prediction tensor and generated CSV were verified using the official submission utility. Regenerating the CSV produced an exact SHA-256 match with the original file.

## 11. Limitations

### 11.1 Dataset Limitations

Our experiments use a single traffic dataset and validation split. The results may not generalize to other cities, sensor networks, or traffic distributions.

Missing traffic observations also introduce challenges for forecasting.

### 11.2 Model Limitations

The GRU models do not explicitly represent the road network as a spatial graph.

The improvements from temporal features were relatively small. Adding more temporal information did not always improve performance.

The timestamp interpretation used for temporal feature generation is an implementation assumption.

Although leave-one-day-out validation reduces blending-weight selection bias, the underlying temporal GRU was selected using the validation dataset. Therefore, the ensemble results should not be interpreted as fully independent test performance.

### 11.3 Future Improvements

Possible extensions include:

- Incorporating road network connectivity using graph neural networks.
- Investigating attention-based forecasting models.
- Including weather, holidays, and other external information.
- Evaluating models across additional traffic datasets.
- Improving forecasting during sudden traffic transitions.

## 12. Individual Contributions

### 12.1 Jonathan Wilson

Contributed dataset exploration and data preparation through the data preparation notebook.

The notebook is available at [notebooks/data_prep.ipynb](notebooks/data_prep.ipynb).

### 12.2 Chase Rhubottom

Contributed traditional baseline implementations, including Random Forest and XGBoost.

Final experimental results and contribution details are pending confirmation.

### 12.3 Ryan Nasir

Developed the standard GRU model, training pipeline, hyperparameter tuning experiments, and verification tests.

See [Standard GRU report contribution](standard_gru/REPORT_CONTRIBUTION.md).

### 12.4 Fadhil Al Salihi

Developed and evaluated the temporal feature-enhanced GRU pipeline with AI-assisted development.

Contributions include temporal feature engineering, normalization, dataset preparation, masked MAE training, model development, verification tests, 12 ablation experiments, statistical analysis, model selection, and reproducibility documentation.

Also contributed to final repository integration and submission verification.

See [Enhanced GRU report contribution](enhanced_gru/REPORT_CONTRIBUTION.md).

### 12.5 Hosna Hyat

Contributed comparative model evaluation, forecast horizon analysis, statistical analysis, traffic regime analysis, visualizations, and the horizon-adaptive ensemble.

Final contribution details are pending confirmation.

## 13. AI and External Code Disclosure

### 13.1 AI-Assisted Development

Generative AI tools were used to support portions of this project.

OpenAI ChatGPT was used in the temporal GRU component to provide technical guidance, generate and refine substantial portions of Python code and verification tests, assist with debugging and experimental planning, interpret results, and prepare documentation and report drafts.

Google Gemini was used to assist with standard GRU code development, debugging, review, and hyperparameter tuning scripts.

ChatGPT also assisted with drafting the integrated project documentation.

Additional team member disclosures will be included after confirmation.

### 13.2 External Resources

The project uses the course-provided METR-LA dataset, starter code, evaluation utilities, and submission formatting tools.

The implementations also use standard open-source Python machine learning and scientific computing libraries.

Any additional external code, papers, or resources used by team members will be acknowledged in the final report.

### 13.3 Research Integrity

The reported experimental metrics are based on actual training and evaluation runs.

Model selection was based on validation performance rather than hidden test labels or leaderboard feedback.

The group is responsible for reviewing the implementation, experimental results, documentation, and final submission.

## 14. Course Documentation

- [Original Course README](COURSE_README.md)
- [Project Description](PROJECT_DESCRIPTION.md)
- [Dataset Description](DATA_DESCRIPTION.md)
- [Collaboration and Integrity Rules](RULES.md)
- [Standard GRU Documentation](standard_gru/README.md)
- [Enhanced GRU Documentation](enhanced_gru/README.md)

---

CS549 - Machine Learning | Group 3 | Fall 2026