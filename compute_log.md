# Compute log

| Who | Machine | Run | Time for fit and validation scoring | Seed | Outcome |
|---|---|---|---:|---:|---|
| Bassem (assisted) | Linux x86_64 CPU, 2 BLAS threads, scikit-learn 1.8.0 | Logistic grid, C = 0.01 / 0.1 / 1 | 2.55 / 3.19 / 4.53 s | 0 | All converged. Selected C = 0.01 by validation NLL. |
| Bassem (assisted) | Same | Reproduction after removing pandas dependency, same grid | 2.33 / 3.14 / 4.58 s | 0 | Same validation scores and selection. Exported val/cal/test probabilities. |
| Elyes | MacBook Air M4 (macOS, CPU), scikit-learn 1.8.0 | Logistic grid extended, C = 0.001 / 0.003 / 0.01 / 0.1 / 1 | 0.79 / 1.00 / 1.15 / 1.60 / 2.26 s | 0 | All converged. C = 0.01 confirmed (NLL higher on both sides). |
| Elyes (rerun of Role A) | MacBook Air M4, CPU, PyTorch 2.11.0 | MLP grid 256 / 512 / 256+dropout 0.2, 20 epochs, best epoch by val NLL | 1.8 / 2.4 / 2.4 s | 0 | Selected MLP_256_dropout, epoch 6 (val NLL 0.340). Re-exported val/cal/test logits and probabilities; replaces the earlier Colab GPU export. |
| Anas | Google Colab (GPU) | MLP grid 256 / 512 / 256+dropout 0.2, 20 epochs, best epoch by val NLL | not recorded | 0 | Discarded: replaced by the CPU rerun on the official machine (notebook had been saved without outputs). |