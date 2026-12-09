# CaHCL

Official PyTorch implementation of **CaHCL: piRNA-disease association prediction based on large-scale model-guided semantic alignment and propensity-guided graph reweighting**.

CaHCL stands for **Cross-modal alignment-guided Heterogeneous Contrastive Learning**. This release contains the main five-fold evaluation pipeline, prepared inputs for both datasets, and the internal-validation model-selection procedure used by the revised implementation.

## Overview

CaHCL combines sequence and disease-text representations with graph representation learning:

- **Semantic guidance:** precomputed DNABERT-2 piRNA sequence features and PubMedBERT disease-text features are projected into a shared latent space. The pretrained encoders are frozen during offline feature extraction; the projection MLPs are trained jointly with the graph model.
- **Propensity-guided graph reweighting:** a learned pairwise scoring network produces mean-normalized inverse weights for message passing over observed fitting edges. Smith-Waterman sequence similarities and Disease Ontology similarities provide the student-stream inputs.
- **Cross-modal alignment and association prediction:** CMMA aligns the projected semantic and topological representations. Association prediction uses a dot-product decoder and dynamically sampled unobserved pairs.

The release reads the supplied precomputed language-model features directly. Training does not require downloading or running DNABERT-2 or PubMedBERT.

## Repository structure

```text
.
|-- main.py                         # Training, inner selection, and five-fold evaluation
|-- protocol.py                     # Data alignment, frozen splits, thresholds, and export
|-- requirements.txt                # Pinned training dependencies
|-- dataset_manifest.json           # Input file sizes and SHA256 checksums
|-- models/
|   `-- cahcl_final.py               # CaHCL architecture and cross-modal alignment
|-- layers/
|   `-- causal_ipw.py                # Weighted graph-convolution layers
|-- utils/
|   `-- propensity_policy.py        # Clipped and unclipped scoring policies
|-- data/
|   |-- MNDR/
|   `-- PIRDISEASE/
`-- splits/
    |-- mndr_5fold_balanced_outer_splits.npz
    `-- pirdisease_5fold_balanced_outer_splits.npz
```

`protocol.py`, `utils/propensity_policy.py`, and `splits/` are required components of the main experiment. They implement the evaluation protocol, the selected clipping policy, and the fixed outer test partitions, respectively.

## Environment and installation

The reference environment uses Python **3.9.19**, PyTorch **1.13.1**, and the CUDA **11.6** PyTorch build. The pinned Python dependencies are:

| Package | Version |
| --- | --- |
| torch | 1.13.1 |
| torch-geometric | 2.6.1 |
| numpy | 1.26.4 |
| pandas | 2.2.2 |
| scikit-learn | 1.4.2 |
| scipy | 1.13.0 |
| openpyxl | 3.1.5 |

Create and activate an environment:

```bash
conda create -n cahcl python=3.9.19 pip -y
conda activate cahcl
```

From the repository root, install the CUDA 11.6 build and the remaining dependencies:

```bash
python -m pip install "torch==1.13.1+cu116" --extra-index-url https://download.pytorch.org/whl/cu116
python -m pip install -r requirements.txt
```

For a CPU-only installation, replace the first installation command with:

```bash
python -m pip install "torch==1.13.1+cpu" --extra-index-url https://download.pytorch.org/whl/cpu
```

These PyTorch build options follow the [official instructions for previous PyTorch versions](https://pytorch.org/get-started/previous-versions/). The script automatically selects CUDA when available and otherwise runs on CPU.

## Prepared datasets

The prepared benchmark inputs have the following dimensions:

| Dataset | Configuration name | piRNAs | Diseases | Recorded positive associations |
| --- | --- | ---: | ---: | ---: |
| MNDR | `MNDR` | 8,178 | 15 | 9,502 |
| piRDisease | `PIRDISEASE` | 4,349 | 21 | 4,981 |

Each dataset directory contains the source association matrix, sequence and disease-description files, and a `processed/` directory:

```text
data/<DATASET>/
|-- adj.csv
|-- piRNA_seq.csv
|-- disease_desc.xlsx
`-- processed/
    |-- all_pos_edges.pt
    |-- p2p_smith.csv
    |-- d2d_do.csv
    |-- piRNA_llm_feat2.npy
    |-- disease_llm_feat.npy
    `-- disease_llm_feat_names.csv
```

MNDR additionally includes `processed/piRNA.csv` and `processed/DiseaseName.csv` as node maps. For piRDisease, the loader obtains node names from `piRNA_seq.csv` and `disease_desc.xlsx`.

The cached language-model feature matrices have shapes `(number_of_piRNAs, 768)` and `(number_of_diseases, 768)`. Preserve the supplied node names, row order, similarity-matrix axes, association files, and split files together. The loader checks their alignment before training. Input file sizes and SHA256 checksums are recorded in [dataset_manifest.json](dataset_manifest.json).

**Large data files:** the two `p2p_smith.csv` matrices exceed GitHub's 100 MiB regular-file limit. They need Git LFS or a separate data download when distributing this package on GitHub; see [GitHub's large-file guidance](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). Place the complete data files in the layout above before running the experiment.

## Quick start

### 1. Select datasets in `main.py`

Both datasets run sequentially by default:

```python
DATASETS_TO_RUN = ['MNDR', 'PIRDISEASE']
```

For MNDR only, use:

```python
DATASETS_TO_RUN = ['MNDR']
```

For piRDisease only, use:

```python
DATASETS_TO_RUN = ['PIRDISEASE']
```

The main training settings are defined in the same file:

```python
EPOCHS = 300
LEARNING_RATE = 0.001
HIDDEN_DIM = 128
```

Dataset paths are resolved relative to the repository root through `DATASET_ZOO` in `protocol.py`. Keeping the directory structure above allows the whole project to be moved without editing absolute paths.

### 2. Run the experiment

In **PyCharm**, open the project, select the configured Python interpreter, and run **`main.py`** directly. Dataset selection is controlled by the variables above.

Alternatively, run from the repository root:

```bash
python main.py
```

## Evaluation and model selection

For each dataset, the experiment uses the supplied frozen five-fold outer splits. Each outer fold contains approximately 80% of the recorded positives for training and 20% for testing; the outer test positives and negatives have a **1:1** ratio.

Within each outer training partition:

1. Split its positive edges into approximately **90% fitting** and **10% internal validation**. Use one fixed inner holdout per outer fold, with an equal number of sampled validation negatives.
2. Construct the propagation graph from the internal fitting positives. At every training epoch, resample unobserved pairs at a **1:1** ratio to the active fitting positives. Sampling is with replacement and excludes all recorded positives and that fold's validation/test negative pairs.
3. Select `prop_weight`, `cl_weight`, and `propensity_bounds`, in that order, through **one coordinate-search pass**. At each stage, keep the other settings at their current values. Compare candidates by validation AUC, then validation AUPR; exact ties retain the incumbent model.
4. Retain the selected trained model and determine its classification threshold using **Youden J** on the internal validation set.
5. Freeze the configuration and threshold, then score the outer test pairs once.

Each candidate is trained for 300 epochs. The learning-rate scheduler monitors total training loss. The selected model is retained without refitting on the complete outer training partition.

The predefined candidate sets are:

| Parameter | MNDR candidates | piRDisease candidates |
| --- | --- | --- |
| `prop_weight` | 0.1, 0.3, 0.5, 0.7, 0.9, 1.0 | 0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.5 |
| `cl_weight` | 0.01, 0.05, 0.1, 0.15, 0.2, 0.3 | 0.01, 0.05, 0.1, 0.15, 0.2, 0.3 |
| `propensity_bounds` | `[0.01, 0.99]`, `[0.05, 0.95]`, `[0.10, 0.90]`, `None` | Same as MNDR |

`None` selects the unclipped scoring policy. Initial settings and fixed dataset-specific switches are:

| Dataset | Initial `prop_weight` | Initial `cl_weight` | Initial clipping bounds | ID embeddings | Edge dropout | Run seed |
| --- | ---: | ---: | --- | --- | --- | ---: |
| MNDR | 0.7 | 0.05 | `[0.05, 0.95]` | Enabled | Enabled | 42 |
| piRDisease | 0.05 | 0.1 | `[0.05, 0.95]` | Disabled | Disabled | 0 |

The selected weights and clipping policy can differ between folds and are printed and saved. Training uses unweighted `BCEWithLogitsLoss` for association prediction, with an effective positive-class weight of 1.

With these candidate sets, each outer fold trains 14 candidate models on MNDR or 15 on piRDisease. A full five-fold run therefore trains 70 or 75 candidate models, respectively.

## Saved results

After all five folds of a dataset finish, the script writes one compressed prediction archive and one metrics CSV into a separate timestamped directory:

```text
results/
|-- MNDR_<timestamp>/
|   |-- CaHCL_MNDR_predictions.npz
|   `-- CaHCL_MNDR_metrics.csv
`-- PIRDISEASE_<timestamp>/
    |-- CaHCL_PIRDISEASE_predictions.npz
    `-- CaHCL_PIRDISEASE_metrics.csv
```

The **CSV** contains AUC, AUPR, Accuracy, F1, Precision, Sensitivity, and the classification threshold for each fold, followed by `mean` and `std` rows. AUPR is computed with `sklearn.metrics.average_precision_score`; the standard deviation is the sample standard deviation (`ddof=1`). Fold metrics and the final mean and standard deviation are also printed in the terminal.

The **NPZ** combines all five folds in one file, including:

- Test pairs, labels, prediction scores, and validation-selected thresholds.
- Raw per-fold ROC/PR coordinates and interpolated mean curves.
- Fitting, validation, and outer-test pair coordinates and node identifiers.
- Selected configurations, candidate-selection records, validation predictions, and selected-model training losses.
- Fitting-edge weights, raw propensity scores, run settings, and recorded source/input/split fingerprints.

Per-fold NPZ keys use zero-based prefixes (`fold_0_` through `fold_4_`); the CSV and terminal use fold numbers 1 through 5. The selected configurations can be read as follows after replacing the example path with an actual output directory:

```python
import json
import numpy as np

with np.load('results/MNDR_<timestamp>/CaHCL_MNDR_predictions.npz',
             allow_pickle=False) as results:
    configurations = json.loads(results['selected_configurations_json'].item())
    first_fold_scores = results['fold_0_score']
    first_fold_labels = results['fold_0_label']
```

## Reproducibility

The dataset seed is set once at the start of each complete dataset run. Random states then advance continuously across candidates and folds. The supplied outer splits are loaded and validated on every run. Reproducing the same procedure requires preserving the input files, candidate order, training settings, and full run sequence. Numerical results can vary across software and hardware environments.
