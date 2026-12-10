# CS549 – Individual Report Contribution

**Project:** METR-LA Traffic Forecasting  
**Team:** Group 3  
**Contributor:** Ryan Nasir  
**Focus:** Standard GRU Training and Tuning

## 1. Methodology

### A. Standard GRU

The standard GRU is our main deep learning baseline. It predicts future traffic using only past traffic speeds, with no time-of-day or day-of-week features.

For each prediction, the model takes the last 12 speed readings (the past 60 minutes) from all 207 highway sensors at once (`[batch, 12, 207]`). A GRU layer reads through that 60-minute history, and a linear layer turns the final hidden state into predictions for all 207 sensors across the next 12 five-minute steps (the next 60 minutes).

To keep the comparison with the enhanced GRU completely fair, the standard GRU uses the exact same data setup:

- **Scaling:** All speeds are scaled using only the training set's mean (`58.585 mph`) and standard deviation (`12.811 mph`) so no validation or test information leaks into training.
- **Missing inputs:** Any missing input readings are replaced with `0` after scaling (which equals the training average).
- **Masking:** Invalid sensor/sample entries are ignored in both training loss and evaluation using the provided `valid_mask`.
- **Loss function:** Masked MAE, which directly matches the competition's scoring metric.
- **Speed cap:** Final predictions are converted back to mph and capped between `0` and `70 mph`, since recorded speeds never exceed 70 mph.

### B. Tuning

Every run used the Adam optimizer, batch size 64, gradient clipping at `1.0`, up to 30 epochs, and early stopping if validation MAE did not improve for 5 epochs in a row.

All runs were trained on an Apple Silicon MacBook using the PyTorch MPS backend.

Tuning was done in two steps:

1. **One-at-a-time sweep:** Starting from a base model (hidden size 128, 2 layers, dropout 0.1, learning rate 0.001), I changed one setting at a time—hidden size, number of layers, learning rate, dropout, batch size, and weight decay—to see what actually helped.
2. **Multi-seed check:** I re-ran the top two setups with three different random seeds (`42`, `123`, and `999`) to make sure the winner was not just one lucky run.

## 2. Results

**Table I – Standard GRU Tuning (Validation MAE, mph)**

| Setup | Seeds | Val MAE (mph) |
|---|---:|---:|
| Hidden 256, 1 layer | 3 | **3.2801 ± 0.0056** |
| Hidden 256, 2 layers, dropout 0.1 | 3 | 3.3127 ± 0.0088 |
| Hidden 128, 1 layer | 1 | 3.3339 |
| Base + weight decay 1e-4 | 1 | 3.3443 |
| Base (hidden 128, 2 layers) | 1 | 3.3673 |
| Base + batch size 128 | 1 | 3.3737 |
| Base + learning rate 0.003 | 1 | 3.3738 |
| Base + dropout 0.2 | 1 | 3.3805 |
| Base + learning rate 0.0003 | 1 | 3.4139 |
| Hidden 64, 2 layers | 1 | 3.4463 |

For comparison, simply repeating the last observed speed (persistence) scores `3.8694 mph`, and the provided linear regression baseline scores `3.8408 mph`.

The best model was a **1-layer GRU with 256 hidden units** (`995,508` parameters). It beat the 2-layer model on every random seed and improved on persistence by about **15.2%**. Overall, larger hidden sizes worked better (`64 < 128 < 256`), a learning rate of `0.001` gave the best balance, and adding more dropout or increasing the batch size did not help.

## 3. Conclusion and Limitations

A 1-layer GRU with 256 hidden units gave the lowest validation error and became our shared baseline for testing temporal features.

Some limits to keep in mind:

- Because I tuned one setting at a time, I didn't test every possible combination.
- Most single-setting runs used only one random seed, and the validation set has only 428 samples, so very small differences between runs may be noise.

## 4. Individual Contribution

Ryan Nasir built, trained, and tuned the standard GRU. This included the data loading and scaling code, model definition, training script, hyperparameter sweep, and 3-seed verification, as well as aligning the final settings with the team so the standard and enhanced GRUs could be compared fairly.

## 5. AI Usage Disclosure

Gemini (Google) was used as a coding and writing assistant to help draft parts of the code and review Python code, fix bugs, and simplify the tuning script. 

All numbers in this report come from real training runs on the course dataset using the official evaluation code. No hidden test labels or leaderboard scores were used to tune or choose the model.
