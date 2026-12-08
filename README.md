# MACCS

MACCS (Multi-dimensional Assessment with Consistency, Certainty, and Semantics) assesses the quality of multi-class 3D brain tumor segmentations from repeated predictions. It averages three scores that measure perturbation consistency, boundary-aware certainty, and semantic plausibility. Reference annotations are used for evaluation and threshold calibration.

![Overview of the MACCS segmentation quality-assessment framework](assets/fig1.png)

## This repository includes

- [1. TTA inference](#1-tta-inference) generates 24 aligned masks and probability maps per scan with nnU-Net v2.
- [2. MACCS scoring](#2-maccs-scoring) fuses the predictions and computes consistency, certainty, semantic plausibility, and the final quality score.
- [3. Comparison methods](#3-comparison-methods) computes FQCfuzzy, VC, Ulabelled, IoU, and Dpw from the shared predictions.
- [4. Evaluation](#4-evaluation) measures segmentation accuracy and evaluates the quality scores and thresholds.

## Data sources

The case counts refer to the scans included in this study. Download each dataset from its original repository.

| Dataset | Study cohort | Scans | Download |
| --- | --- | ---: | --- |
| UCSF-BMSR | Joint dataset | 324 | [UCSF Imaging Datasets](https://imagingdatasets.ucsf.edu/dataset/1) |
| UCSF-PDGM | Joint dataset | 36 | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/) |
| UPenn-GBM | Joint dataset | 21 | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/upenn-gbm/) |
| BraTS2023-MEN | Joint dataset | 1,000 | [BraTS 2023 on Synapse](https://www.synapse.org/brats2023) |
| BraTS2023-PED | Joint dataset | 99 | [BraTS 2023 on Synapse](https://www.synapse.org/brats2023) |
| BraTS2023-SSA | Joint dataset | 60 | [BraTS 2023 on Synapse](https://www.synapse.org/brats2023) |
| Pretreat-MetsToBrain-Masks | Joint dataset | 200 | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/pretreat-metstobrain-masks/) |
| UTSW-Glioma | Independent external validation | 332 | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/utsw-glioma/) |
| PROTEAS | Independent external validation | 45 | [Zenodo](https://zenodo.org/records/17253793) |

The joint dataset contains 1,740 scans. The two independent external cohorts contain 377 scans.

## Requirements

Use Python 3.10 or later and install the dependencies in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

Step 1 also requires PyTorch for your device and nnU-Net v2. Download the pretrained BAMF model and use the extracted trained-model folder that contains `dataset.json`, `plans.json`, and the fold directories. [PyTorch installation](https://pytorch.org/get-started/locally/) · [BAMF nnU-Net v2 weights](https://zenodo.org/records/11582627)

```bash
python -m pip install nnunetv2==2.5.2
```

## 1. TTA inference

| File | Role |
| --- | --- |
| [experiment_common.py](scripts/experiment_common.py) | Loads the pretrained nnU-Net v2 model, applies the study's 24 TTA transformations, and uses inverse transforms to align masks and class probabilities to the original MRI grid. |

```bash
python scripts/experiment_common.py \
  --modalities T1.nii.gz T1c.nii.gz T2.nii.gz FLAIR.nii.gz \
  --nnunet-model path/to/nnUNetTrainer__nnUNetPlans__3d_fullres \
  --device cuda:0 --output predictions.npz
```

Supply four co-registered MRI volumes in the indicated order. The script loads the study's [24 TTA transformations](configs/tta_k24.json) by default. To use predictions from another segmentation model, start at step 2 with an NPZ archive on the original MRI grid.

| NPZ key | Shape | Contents |
| --- | --- | --- |
| `masks` | `(K, X, Y, Z)` | Categorical masks with background 0, NCR 1, ED 2, and ET 4. |
| `probabilities` | `(K, 4, X, Y, Z)` | Class probabilities in background, NCR, ED, and ET order. |
| `affine` | `(4, 4)` | Shared NIfTI affine. |

## 2. MACCS scoring

| File | Role |
| --- | --- |
| [optimized_compute.py](scripts/optimized_compute.py) | Runs fuzzy fusion and pairwise consistency, calls certainty and semantic scoring, and averages the three scores to compute MACCS. |
| [legacy_scoring_core.py](scripts/legacy_scoring_core.py) | Provides the PRS certainty calculation, including partitioning and distance grouping, and the fuzzy uncertainty calculation shared with FQCfuzzy. |
| [semantic_rules.py](scripts/semantic_rules.py) | Computes connectivity, adjacency, volume proportion, and core compactness. |

```bash
python scripts/optimized_compute.py --predictions predictions.npz \
  --output maccs_scores.json --fused-mask fused.nii.gz
```

The JSON gives certainty (`C`), consistency (`I`), semantics (`S`), and `MACCS`. This step uses prediction masks and class probabilities only.

![Workflow for certainty analysis using partition reference surfaces](assets/fig2.png)

The background MRI in both figures is an axial T1c slice from BraTS2021_00002, also identified as BraTS-GLI-00002-000. Baid et al. released the source MRI through The Cancer Imaging Archive. The authors cropped the slice and added segmentation and probability overlays. [BraTS 2021 dataset](https://doi.org/10.7937/jc8x-9874) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## 3. Comparison methods

| File | Role |
| --- | --- |
| [LiteratureUncertaintyCalculator.py](scripts/LiteratureUncertaintyCalculator.py) | Computes FQCfuzzy, VC, Ulabelled, IoU, and Dpw, and aggregates all five methods into case-level scores. |
| [legacy_scoring_core.py](scripts/legacy_scoring_core.py) | Supplies the TTA-only FQCfuzzy calculation using the fused mask and shared probabilities. |

```bash
python scripts/LiteratureUncertaintyCalculator.py --predictions predictions.npz \
  --output baseline_scores.json
```

## 4. Evaluation

| File | Role |
| --- | --- |
| [main_results.py](scripts/main_results.py) | Computes Macro Dice and Micro Dice, Pearson and Spearman correlations, ROC AUC, patient-cluster bootstrap intervals, five-fold calibration, and independent external evaluation with fixed thresholds. |

Create a manifest with one row per scan and paths relative to the CSV.

```csv
dataset,case_id,patient_id,reference_mask,fused_mask,maccs_scores,baseline_scores
example,scan001,patient001,reference.nii.gz,fused.nii.gz,maccs_scores.json,baseline_scores.json
```

```bash
python scripts/main_results.py --manifest development.csv \
  --output-dir development_results --dice-cutoff 0.80 --calibrate --bootstrap 5000

python scripts/main_results.py --manifest external.csv \
  --output-dir external_results --thresholds development_results/thresholds.json --bootstrap 5000
```

1. Compute Macro Dice and Micro Dice by comparing each fused segmentation with its reference annotation.
2. Compute Pearson and Spearman correlations and ROC AUC for MACCS and the five comparison methods. Estimate 95% confidence intervals using patient-cluster bootstrap.
3. Define high-quality segmentations as Macro Dice ≥ 0.80. Use patient-level five-fold cross-validation to evaluate the Youden-based and specificity-prioritized thresholds.
4. Fit the final thresholds on the full joint dataset and apply them to the independent external cohorts without recalibration.


## Citation

Shuwei Xu, Yuanfang Chen, Wanxu Chen, et al. *MACCS: A Ground-Truth-Free and Model-Agnostic Algorithm for Multi-Class Brain Tumor Segmentation Quality Assessment*.
