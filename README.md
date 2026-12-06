# CIFAR-10: can we trust the model's confidence?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/iai-logo-dark.svg">
  <img align="right" src="assets/iai-logo.svg" alt="Institute of Artificial Intelligence logo" width="210">
</picture>

Project 2 (uncertainty and calibration) for the Trustworthy AI seminar, winter 2026/27<br>
Institute of Artificial Intelligence, TU Braunschweig<br>
Group 2 · Anas Brahim, Bassem Khayati and Elyes Chouikha

**Question.** How well calibrated are an MLP, logistic regression and their ensemble on CIFAR-10 features, and how much does temperature scaling improve the MLP's calibration?

If a model says it is 90% sure, it should be right about 90% of the time on those predictions. We compare a small MLP, logistic regression, and an ensemble that averages their probabilities. All three use the same 512 features per image from a frozen ImageNet-pretrained ResNet-18. We then fit temperature scaling to the MLP and test every difference with a bootstrap.

## Results (official test set, n = 10,000, seed 0)

| Model | Accuracy | ECE [95% interval] | NLL | Brier |
|---|---:|---:|---:|---:|
| MLP | 0.883 | 0.026 [0.022, 0.033] | 0.356 | 0.174 |
| MLP + temperature (T = 1.235) | 0.883 | 0.009 [0.007, 0.016] | 0.344 | 0.172 |
| Logistic regression (C = 0.01) | 0.875 | 0.007 [0.006, 0.015] | 0.365 | 0.181 |
| Ensemble (MLP + logistic regression, 50/50) | 0.882 | 0.008 [0.007, 0.016] | 0.346 | 0.171 |

Lower is better for ECE, NLL and Brier. Intervals are bootstrap intervals over test examples (1,000 resamples, drawn once and reused for every model and comparison), so they describe evaluation variability, not training variability.

**What we found**

1. **The MLP is mildly overconfident, and temperature scaling reduces the overconfidence.** ECE drops from 0.026 to 0.009, and NLL and Brier improve too. The bootstrap intervals for all three improvements exclude 0. Accuracy stays the same, but that is expected and not a finding: dividing logits by T never changes the predicted class.
2. **The ensemble matched the temperature-scaled MLP, without needing a calibration set.** We found no difference between them on any metric (all three intervals include 0). This does not show that they are equivalent, only that our test set cannot tell them apart.
3. **Looking only at ECE would pick the wrong model.** Logistic regression has the lowest ECE, but clearly worse NLL and Brier than the temperature-scaled MLP (both intervals exclude 0), because it is less accurate. ECE only measures the binned gap between confidence and accuracy, while NLL and Brier also reward getting the answer right.
4. **Training choices did a lot of the work before temperature scaling.** Picking the MLP epoch by validation NLL (early stopping) and using stronger regularisation for logistic regression removed most of the overconfidence. Our first baseline MLP, trained for a fixed 20 epochs, had a validation ECE of 0.066. Its validation NLL starts rising after epoch 3 to 6 while accuracy stays flat.
5. **A calibrated model can still be confidently wrong.** Both models make some validation errors with near-certainty, for example image #26288, an automobile called a truck at 99.7%. Temperature scaling barely changes the risk-coverage curve. It keeps each image's predicted class but can slightly reorder confidences across images: at 50% coverage, 37 of the 5,000 kept test images change and accuracy moves from 99.28% to 99.30%.

Main differences (test set, A − B, 95% bootstrap interval; positive means A is worse):

| Comparison | ECE | NLL | Brier |
|---|---|---|---|
| MLP − MLP + temperature | +0.017 [+0.009, +0.022] | +0.012 [+0.009, +0.015] | +0.002 [+0.001, +0.003] |
| MLP − ensemble | +0.018 [+0.011, +0.021] | +0.010 [+0.006, +0.015] | +0.002 [+0.000, +0.004] |
| MLP + temperature − ensemble | +0.001 [−0.005, +0.006] | −0.002 [−0.005, +0.001] | +0.000 [−0.001, +0.002] |
| MLP + temperature − logistic regression | +0.002 [−0.004, +0.007] | −0.021 [−0.026, −0.015] | −0.010 [−0.013, −0.007] |

Extension (selective prediction): if we keep only the 50% most confident test images, accuracy is 0.993 for the MLP, 0.993 with temperature scaling, 0.988 for logistic regression and 0.990 for the ensemble. The full curve is in `outputs/figures/B_risk_coverage.png`.

All numbers are also in `outputs/results_test.json`.

## How to run

From the repository root, install the exact library versions of the official run. The second line installs Jupyter, which you need to open the notebook; skip it if you already have Jupyter or VS Code with the Python and Jupyter extensions.

```bash
pip install -r requirements.txt
pip install jupyter
```

Then open `combined_notebook.ipynb` and choose *Run All*. It runs the whole pipeline in about half a minute of compute on a laptop CPU. It also works in Google Colab, where the first cell clones this repository before anything else.

The notebook's first cell runs `get_data.py`, so the data is downloaded automatically; you only need to run `python get_data.py` yourself if you want to download it in advance. It fetches three files into the right folders, skips any that are already there, and checks them:

- `features/train.npy` (50,000 × 512) and `features/test.npy` (10,000 × 512): the ResNet-18 features, extracted once and shared, so every model uses exactly the same inputs and nobody has to rerun the ResNet.
- `data/cifar-10-python.tar.gz`: a copy of the official CIFAR-10 archive, used for the labels and for showing images. It is checked against the official MD5 checksum `c58f30108f718f92721af3b95e74349a`, so it is byte-for-byte the original.

All three are hosted on Dropbox. The training features (102 MB) are over GitHub's 100 MB file limit, and datasets should not be committed to the repository anyway. The CIFAR-10 archive is mirrored because the original server at the University of Toronto is very slow: downloading the 170 MB archive from it took over 10 minutes for us.

The features were extracted in `first_baseline_run.ipynb` (Cell 3): torchvision's `ResNet18_Weights.IMAGENET1K_V1` with the final layer removed, images resized from 32 × 32 to 224 × 224, ImageNet normalisation.

## Data roles

The split file `outputs/splits_seed0.npz` is in git. Its keys `fit`, `val` and `cal` hold indices into the official CIFAR-10 training set (stratified, seed 0).

| Set | Size | Used for |
|---|---:|---|
| Fit | 40,000 | training both models; the feature scaler is fitted on this split only |
| Validation | 5,000 | choosing the MLP candidate and epoch, choosing C, failure cases |
| Calibration | 5,000 | fitting the temperature T |
| Test | 10,000 (official) | final evaluation only, once, after all settings were frozen |

## Settings

- **MLP:** 512 → hidden → 10 with ReLU, Adam (learning rate 1e-3, weight decay 1e-4), batch 256, 20 epochs, trained on the CPU for determinism. Grid: 256 units, 512 units, 256 units with dropout 0.2. For each candidate we keep the epoch with the lowest validation NLL. **Selected: 256 units with dropout 0.2, epoch 6 (validation NLL 0.340).** Checkpoint: `outputs/mlp_selected_checkpoint.pt` (weights, configuration and the scaler's mean and scale).
- **Logistic regression:** scikit-learn `LogisticRegression` (lbfgs, `max_iter=2000`) on the same scaled features. Grid C ∈ {0.001, 0.003, 0.01, 0.1, 1}, chosen by validation NLL. **Selected: C = 0.01.** The first grid (0.01 to 1) had its best value at the edge, so we extended it; NLL now rises on both sides of 0.01.
- **Ensemble:** average of the MLP and logistic regression probabilities (same class order 0 to 9, checked).
- **Temperature scaling:** one T > 0 fitted on the calibration set by minimising the MLP's NLL (bounded search over log T). **T = 1.235.** On the calibration set, ECE goes from 0.024 to 0.011.
- **Metrics** (`metrics.py`, shared by all notebooks):
  - ECE: top-label, 15 equal-width bins on [0, 1], each bin weighted by its share of examples; bin counts are shown in the reliability diagrams.
  - Brier: sum over the 10 classes of (probability − one-hot label)², averaged over examples (range 0 to 2; we do not divide by the number of classes).
  - NLL: natural log, averaged over examples; computed from logits for the MLP, otherwise from probabilities with a floor of 1e-12.
  - `python metrics.py` checks every metric against a hand-worked example, and the notebook also checks NLL and accuracy against scikit-learn.
- **Seed:** 0 everywhere (Python, NumPy, PyTorch, the bootstrap).

## What produces what

All of these come from `combined_notebook.ipynb`:

| Section | Output |
|---|---|
| 1 Metric checks | hand-worked and scikit-learn checks |
| 3 MLP | MLP grid table; `outputs/mlp_{val,cal,test}_logits.npy`, `mlp_{val,cal,test}_probs.npy`, `mlp_selected_checkpoint.pt` |
| 4 Logistic regression and ensemble | C grid table, validation table; `logreg_*_probs.npy`, `ens_*_probs.npy`; `outputs/figures/B_validation_examples.png` |
| 5 Temperature scaling | `outputs/temperature.json`, `mlp_ts_*_probs.npy` |
| 6 Test evaluation | results table, bootstrap differences; `outputs/figures/C_reliability_mlp_before_after_test.png` |
| 7 Risk-coverage | `outputs/figures/B_risk_coverage.png`, coverage table |
| 8 Summary | `outputs/results_test.json` (results, settings, environment, runtimes) |

The role notebooks `A_mlp_data_preparation_and_training.ipynb`, `B_logreg_ensemble.ipynb` and `C_metrics_temperature.ipynb` contain the same steps as they were developed, and `first_baseline_run.ipynb` contains the feature extraction (section "2. First Baseline Run", step "3. features from the frozen ResNet-18") and the first baseline.

## Compute report

- **Hardware for the official run:** MacBook Air M4 (16 GB), macOS, CPU. Python 3.14.8, PyTorch 2.11.0, NumPy 2.5.4, scikit-learn 1.8.0, SciPy 1.17.1; exact versions in `requirements.txt`. No cluster was used.
- **Runtime of the official run (`combined_notebook.ipynb`):** MLP grid (3 candidates × 20 epochs) 6.8 s, logistic regression grid (5 values) 6.8 s, test evaluation with 1,000 bootstrap resamples 9.1 s.
- **One-off feature extraction:** 2.1 min for all 60,000 images on the same Mac's GPU (MPS), in `first_baseline_run.ipynb` (step "3. features from the frozen ResNet-18").
- **All runs, including discarded ones:** see `compute_log.md`. In short: a first baseline with fixed settings; the logistic regression grid on Linux and on the Mac (identical selection, probabilities equal up to about 1e-9); the extended C grid; an MLP run on Google Colab (GPU), replaced by a CPU rerun on the Mac for reproducibility; dry runs of the evaluation code on validation data; and the final combined run.
- **Reproducibility:** rerunning `combined_notebook.ipynb` on the same machine reproduced every saved prediction file byte for byte. A rerun on Linux (CPU, seed 0) selected the same models (MLP with 256 units and dropout, epoch 6; logistic regression C = 0.01), and all 12 bootstrap intervals agreed on whether they include 0. Individual values can still differ slightly between machines (for example, test ECE after temperature scaling was 0.006 on Linux and 0.009 on the Mac) because of floating-point differences between maths libraries. All reported numbers come from the official Mac run.

## Limitations

- We trained with one seed only. The intervals cover which test images we happened to get, not what would change if we retrained the models.
- ECE depends on the binning. For well-calibrated models the interval sits mostly above the point value, because resampling noise tends to make the binned gaps larger, not smaller.
- NLL and Brier also reward accuracy, so they are not pure calibration measures.
- The ResNet-18 backbone was pretrained on ImageNet, which may contain images similar to CIFAR-10.
- All results are in-distribution. Calibration under dataset shift (for example CIFAR-10-C) was not tested.

## Reference

Guo, Pleiss, Sun and Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017.

Libraries: PyTorch and torchvision (ResNet-18 weights), scikit-learn, NumPy, SciPy, Matplotlib.
