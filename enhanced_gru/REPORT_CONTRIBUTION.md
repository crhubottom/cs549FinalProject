
# CS549 - Individual Report Contribution

**Project:** METR-LA Traffic Forecasting  
**Team:** Group 3  
**Contributor:** Fadhil Al Salihi  
**Focus:** Temporal Feature Engineering and Enhanced GRU

## 1. Methodology

### A. Temporal Feature Engineering

Traffic patterns are influenced by recurring daily and
weekly activities. To investigate whether explicit temporal
information improves traffic forecasting, two feature
representations were introduced: cyclical time-of-day (TOD)
and one-hot day-of-week (DOW) encoding.

TOD was represented using two cyclical features:

- x_sin = sin(2πm / 1440)
- x_cos = cos(2πm / 1440)

where m denotes the number of minutes elapsed since
midnight. This encoding preserves temporal continuity
across midnight.

DOW was represented using a seven-dimensional one-hot
vector. Temporal features were concatenated with the
historical traffic observations, resulting in four
configurations: standard GRU (207 features), GRU + TOD
(209), GRU + DOW (214), and GRU + TOD + DOW (216).

### B. Enhanced GRU Architecture

The forecasting architecture consists of a single-layer
GRU with 256 hidden units, followed by a fully connected
layer with 2,484 output units. The output is reshaped into
a 12 × 207 matrix, directly predicting traffic speeds
across 207 sensors for the next 60 minutes.

Global normalization statistics were calculated exclusively
from finite training observations. Missing historical
values were replaced with zero after normalization,
while invalid target entries were excluded using the
provided validity mask.

### C. Experimental Design

A controlled ablation study was conducted using consistent
major training hyperparameters across all four configurations.
Models were trained using Adam with a learning rate of
0.001, batch size of 64, masked MAE loss, gradient clipping
at 1.0, and a maximum of 30 epochs with early stopping
patience of five epochs.

Each configuration was evaluated using three random seeds
(42, 123, and 999), resulting in 12 experiments. Checkpoints
were selected using unclipped validation MAE. Predictions
were inverse-normalized and clipped to [0, 70] mph before
official evaluation.

## 2. Results and Discussion

### A. Temporal Feature Ablation

TABLE I — MULTI-SEED VALIDATION PERFORMANCE

| Model | MAE (Mean ± SD) | RMSE | MAPE |
|---|---:|---:|---:|
| Standard GRU | 3.2793 ± 0.0054 | 6.2306 | 9.1858% |
| GRU + TOD | **3.2641 ± 0.0004** | **6.1820** | **9.0887%** |
| GRU + DOW | 3.2833 ± 0.0055 | 6.2028 | 9.1799% |
| GRU + TOD + DOW | 3.2711 ± 0.0029 | 6.2109 | 9.2220% |

MAE and RMSE are measured in mph. Standard deviations
represent sample standard deviations across three seeds.

The TOD configuration achieved the lowest mean MAE, RMSE,
and MAPE among all four configurations. Compared with the
matched standard GRU, TOD reduced mean MAE by 0.464% while
introducing only 1,536 additional trainable parameters
(0.154% overhead).

TOD consistently outperformed the other configurations
across all three seeds and reduced observed MAE variability
by approximately 92.8%. It also achieved a 15.64% reduction
in mean MAE relative to the persistence benchmark.

DOW alone increased mean MAE by 0.120%, while combining
TOD and DOW improved MAE by 0.252% relative to the standard
GRU. These findings indicate that additional temporal
features do not necessarily improve forecasting accuracy.

![Model comparison](report_artifacts/model_comparison.png)

Fig. 1. Validation performance across four GRU
configurations. Error bars represent one sample standard
deviation across three random seeds.

### B. Forecast Horizon Analysis

The standard GRU achieved the lowest mean MAE for
forecasting horizons of 5–15 minutes, whereas TOD achieved
the lowest mean MAE at every horizon from 20 to 60 minutes.

At the 60-minute horizon, TOD reduced mean MAE from
3.6480 to 3.6118 mph, representing an improvement of
approximately 0.99%.

These results suggest that explicit daily temporal
information may be particularly beneficial for longer
forecasting horizons.

![Horizon comparison](report_artifacts/horizon_comparison.png)

Fig. 2. Mean validation MAE across twelve forecasting
horizons. Shaded regions represent one sample standard
deviation across three random seeds.

### C. Model Selection

The TOD model trained with seed 123 was selected based
exclusively on official validation MAE. It achieved an
MAE of 3.263835 mph, RMSE of 6.193077 mph, and MAPE of
9.138779%, with 997,044 trainable parameters.

The resulting test submission contained 1,517,292 valid
predictions and passed independent submission integrity
checks. This model represents the best candidate within
the temporal feature ablation study.

## 3. Conclusion and Limitations

The experimental findings demonstrate that cyclical
time-of-day encoding improved validation forecasting
performance consistently across the evaluated seeds,
with minimal additional computational complexity.

However, the absolute improvement was relatively small,
and day-of-week encoding did not independently improve
MAE. The experiments were limited to three random seeds
and a single validation split. Consequently, the findings
do not establish statistical significance or generalization
to other traffic networks.

The implementation also assumes that each sample timestamp
represents the final historical observation.

Future work could investigate alternative temporal
representations and evaluation under distribution shifts.

## 4. Individual Contribution

Fadhil Al Salihi contributed to temporal feature engineering,
data preprocessing, enhanced GRU development, verification
testing, experimental design, and performance analysis
through AI-assisted development.

Individual responsibilities included conducting 12 ablation
experiments, evaluating forecasting performance, selecting
the best validation model, verifying competition predictions,
coordinating with team members, managing GitHub contributions,
and preparing reproducibility documentation.

## 5. AI Usage Disclosure

The contributor was responsible for model development and
integration, experimental planning and execution, verification
testing, performance evaluation, statistical analysis,
technical documentation, and preparation of the individual
report contribution, with AI assistance in these activities.

OpenAI ChatGPT provided technical guidance, generated and
refined substantial portions of the Python implementation
and verification tests, assisted with debugging and
experimental planning, supported statistical interpretation,
and assisted with documentation and report drafting.

All reported experimental results were obtained from actual
training and evaluation runs conducted by the contributor
using the course-provided dataset and evaluation utilities.
No hidden test labels or leaderboard feedback were used
for model selection.
