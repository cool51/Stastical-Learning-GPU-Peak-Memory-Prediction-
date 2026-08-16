# GPU Peak Memory Prediction in Production AI/ML Clusters

A statistical learning methods to predicting per-task peak GPU memory consumption in production ML clusters, using the Alibaba PAI cluster trace v2020.

## Problem

GPU cluster schedulers place jobs based on user-declared resource requests, not actual usage. Users routinely over-request GPU memory to avoid out-of-memory (OOM) crashes, which wastes cluster capacity. If peak memory usage could be predicted accurately from information available at job *submission time* (before execution), a scheduler could safely co-locate jobs and flag under-requested jobs at risk of OOM  without needing any during-execution telemetry.

This project asks: **how accurately can we predict a task's peak GPU memory (`max_gpu_wrk_mem`) using only submission-time features?**

## Data

[Alibaba PAI cluster trace v2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020)  production telemetry from a 6,500+ GPU cluster (NVIDIA T4, P100, V100, V100M32) over July–August 2020, spanning seven joined tables (job, task, instance, sensor, group tag, machine spec, machine metric; ~12M total records).

After filtering to completed GPU tasks with a valid target (`plan_gpu > 0`, status `Terminated`/`Failed`, non-null `max_gpu_wrk_mem`, `plan_mem > 0`), the final modeling dataset is **810,901 task-level rows**.

The raw CSVs are not included in this repo (they're large and licensed separately by Alibaba). The notebook expects them at a Google Drive path and converts them to Parquet on first run  see [Reproducing](#reproducing) below.

## Approach

- **Target:** `max_gpu_wrk_mem` (GB), transformed with `log(1 + y)` to handle heavy right-skew.
- **Features:** 39 submission-time-only features across six categories  resource request ratios, job scale, historical statistics (per-`group` and per-user, computed causally), cyclical time encodings, job structure (role/distribution), and hardware/workload type.
- **Multicollinearity:** VIF-driven feature pruning reduced max VIF from 1057 to 17 (dropping redundant `plan_*`/`cap_*` columns in favor of ratios, keeping medians over means for historical stats).
- **Validation:** `GroupKFold` (grouped by the job's recurring-job `group` tag) to prevent leakage from repeated runs of the same job across folds, plus a `GroupShuffleSplit` 20%-of-groups held-out test set evaluated only once, after model selection.
- **Models compared:** Linear Regression, Ridge, LASSO, Elastic Net, PCA Regression, Random Forest, XGBoost, and a feedforward neural network (30→256→128→64→1)  all under nested GroupKFold hyperparameter tuning where applicable.

## Results

| Model | Test MSE (GB²) | Test RMSE (GB) | Test MAE (GB) | Test MedAE (GB) | Test R²(log) |
|---|---|---|---|---|---|
| Linear (39 feat) | 199.48 | 14.12 | 1.47 | 0.35 | 0.639 |
| LASSO (28 active) | 167.34 | 12.94 | 1.42 | 0.36 | 0.628 |
| PCA Regression (K=5) | 33.88 | 5.82 | 1.41 | 0.42 | 0.505 |
| Random Forest Tuned (30 feat) | 29.04 | 5.39 | 0.64 | 0.06 | 0.859 |
| **XGBoost Tuned (30 feat)** | **26.48** | **5.15** | **0.64** | **0.07** | **0.851** |
| Neural Network (30 feat) | 29.90 | 5.47 | 0.69 | 0.09 | 0.841 |

**Key findings:**
- Tree ensembles substantially outperform linear models (R²(log) ≈ 0.85 vs. ≈ 0.61), indicating the submission-time → peak-memory relationship is meaningfully nonlinear.
- `group_hist_median` (median peak memory of prior runs of the same recurring job) alone accounts for ~41% of XGBoost's feature importance  consistent with the high job-recurrence rates reported in production ML cluster literature (Weng et al., NSDI 2022).
- New/cold-start jobs use systematically more peak memory than recurring jobs, suggesting configurations get tuned down over repeated runs.
- Errors are heavy-tailed: XGBoost's median absolute error is ~73 MB, but the mean absolute error is ~640 MB  the model is near-perfect on typical jobs but occasionally misses badly on outliers.

See the notebook for full EDA, VIF diagnostics, coefficient tables, LASSO stability selection, and per-model tuning grids.



## Reproducing

The notebook was built and run on **Google Colab with a T4 GPU**, using [cuDF](https://docs.rapids.ai/api/cudf/stable/) to GPU-accelerate loading and joining the ~12M raw trace rows (a step that takes hours on CPU with pandas, minutes on GPU). If cuDF is unavailable it falls back to pandas automatically.

1. Download the seven trace CSVs from the [Alibaba cluster-trace-gpu-v2020 repo](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020).
2. Place them under a `cluster-trace-gpu-v2020/` folder (the notebook expects it on Google Drive at `./drive/MyDrive/Colab Notebooks/cluster-trace-gpu-v2020/`; adjust `DATA_DIR` if running elsewhere).
3. Run the "Data Preparation (Run First-Time Only)" cells to build and cache `master_df.parquet`  needed only once.
4. Run the rest of the notebook from "Loading Pre-Processed Data" onward.

Core dependencies: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `statsmodels` (for VIF), and optionally `cudf`/`cupy` (RAPIDS) for GPU acceleration.

## Limitations & Future Work

- Models were trained with symmetric loss (MSE/MAE), but the real operational cost is asymmetric underprediction risks an OOM crash, overprediction only wastes memory. Quantile regression at high percentiles (90th/95th) is a natural next step.
- The heavy-tailed error distribution (mean error ~9x the median) hasn't been separately diagnosed; future work would characterize which jobs drive the tail.

## References

1. Weng, Q. et al. (2022). *MLaaS in the Wild: Workload Analysis and Scheduling in Large-Scale Heterogeneous GPU Clusters.* NSDI '22.
2. Alibaba Cluster Trace Program (2020). *PAI cluster trace v2020.* [GitHub](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020).
3. Meinshausen, N., & Bühlmann, P. (2010). *Stability Selection.* JRSS-B, 72(4), 417-473.
4. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why Do Tree-Based Models Still Outperform Deep Learning on Typical Tabular Data?* NeurIPS 35.
5. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning with Applications in R.* Springer.

## License

MIT  see [LICENSE](LICENSE).
