# Face Verification Using Vision Transformer and Triplet Loss

A research project for **1:1 face verification** using a Vision Transformer (ViT) backbone and cosine-based triplet learning. The project studies how different negative-mining strategies affect the quality of face embeddings and evaluates a selective verification mechanism that can abstain when the similarity score is uncertain.

> This repository is part of an undergraduate thesis project. It is intended for research and experimentation, not as a production-ready biometric authentication system.

## Overview

Face verification answers the question: **Do these two face images belong to the same person?** Unlike closed-set face recognition, the task does not require the model to identify a person from a fixed list of identities. Instead, it compares two face images and determines whether they represent the same identity.

This project uses a metric-learning approach. A face image is mapped to a feature embedding, and two embeddings are compared using cosine similarity. During training, triplet learning encourages images of the same identity to have higher similarity than images of different identities.

The main experimental components are:

- **Backbone:** Vision Transformer Base/16 (ViT-B/16), initialized with ImageNet-pretrained weights.
- **Embedding representation:** a projection head maps the ViT features to a 256-dimensional, L2-normalized embedding.
- **Training objective:** cosine-based triplet loss.
- **Negative-mining strategies:** Random, Semi-hard, and Hard negative mining.
- **Training dataset:** VGGFace2.
- **Verification evaluation:** an internal CelebA pair test set and the Labeled Faces in the Wild (LFW) benchmark.
- **Selective prediction:** two similarity thresholds are used to produce `SAME`, `DIFFERENT`, or `UNCERTAIN` decisions.
- **Computational analysis:** model parameters and floating-point operation estimates are examined separately from verification performance.

## Method

### 1. Model architecture

The model follows this general pipeline:

```text
Input face image
      |
      v
ViT-B/16 feature extractor
      |
      v
Projection head
      |
      v
256-dimensional embedding
      |
      v
L2 normalization
      |
      v
Cosine similarity between two embeddings
      |
      v
Verification decision
```

The ViT-B/16 backbone extracts image features. A projection head converts the extracted representation into a compact embedding space. The embedding is L2-normalized before cosine similarity is calculated.

For two normalized embeddings, the cosine similarity is:

\[
 s(a,b) = \frac{a \cdot b}{\|a\|_2\|b\|_2}
\]

A higher cosine similarity indicates that the two embeddings are more similar.

### 2. Cosine triplet loss

Training uses triplets consisting of:

- **Anchor (A):** a reference face image.
- **Positive (P):** another image of the same identity as the anchor.
- **Negative (N):** an image belonging to a different identity.

The cosine-based triplet loss used in the experiments is expressed as:

\[
L = \max(0, s(A,N) - s(A,P) + m)
\]

where:

- \(s(A,P)\) is the cosine similarity between the anchor and positive embeddings.
- \(s(A,N)\) is the cosine similarity between the anchor and negative embeddings.
- \(m\) is the margin that separates positive and negative similarities.

The objective is to make the anchor-positive similarity greater than the anchor-negative similarity by at least the specified margin.

### 3. Negative-mining strategies

The experiments compare three approaches to selecting negative samples during training:

| Strategy | Description |
| --- | --- |
| Random | Selects a negative sample from an identity different from the anchor identity. |
| Semi-hard | Selects a negative whose similarity is lower than the anchor-positive similarity but remains within the triplet margin. |
| Hard | Selects a highly similar negative sample, making it difficult to distinguish from the anchor. |

Comparing these strategies helps examine how negative selection influences the learned embedding space and verification performance.

## Datasets

### Training and validation: VGGFace2

VGGFace2 is used as the source of face images for training and validation. It provides multiple images for each identity, which is required to construct anchor-positive-negative triplets.

### Internal verification evaluation: CelebA

An internal test set is built from a CelebA partition. It contains face-image pairs labeled as either the same identity or different identities. The pair list used by the experiment is identified in the notebook code, for example by the filename `celeba_partition2_test_pairs_seed123.csv`.

### External verification evaluation: LFW

Labeled Faces in the Wild (LFW) is used as an external evaluation dataset. It provides a separate benchmark for assessing how the learned embeddings perform on face pairs outside the training dataset.

**Dataset availability:** The datasets and pair-list files must be made available in the execution environment. The notebooks use dataset paths that may be specific to a Kaggle environment. Update those paths to match the location of your own dataset files. Dataset files are not assumed to be included in this repository.

## Verification and evaluation

For a pair of face images, the model produces two embeddings and calculates their cosine similarity. The similarity score is then evaluated against a decision threshold or a pair of thresholds, depending on the evaluation being performed.

The experiments use verification metrics that include:

- **ROC-AUC:** measures the model's ability to distinguish genuine and impostor pairs across decision thresholds.
- **EER (Equal Error Rate):** the error rate at the operating point where FAR and FRR are equal.
- **TAR at specified FAR values:** measures the true accept rate at selected false accept rate targets.
- **FAR (False Accept Rate):** the proportion of impostor pairs incorrectly accepted as genuine.
- **FRR (False Reject Rate):** the proportion of genuine pairs incorrectly rejected as impostors.

Results should be interpreted separately for the internal CelebA evaluation and the external LFW evaluation. The two datasets represent different evaluation settings and should not be treated as interchangeable test sets.

## Selective verification with an uncertainty region

In addition to binary verification, the project investigates a selective decision mechanism. Instead of forcing a decision for every pair, it uses a lower threshold and an upper threshold to define an uncertainty region.

For a cosine similarity score `s`:

| Condition | Decision |
| --- | --- |
| `s > T_upper` | `SAME` |
| `s < T_lower` | `DIFFERENT` |
| `T_lower <= s <= T_upper` | `UNCERTAIN` |

The `UNCERTAIN` outcome represents pairs for which the model abstains from making a definitive decision. This separates decision reliability from the number of pairs for which the system is willing to make a decision.

Selective evaluation includes:

- **Coverage:** the proportion of pairs receiving a definitive `SAME` or `DIFFERENT` decision.
- **Selective accuracy:** accuracy calculated only over pairs that receive a definitive decision.
- **Uncertain proportion:** the proportion of pairs assigned the `UNCERTAIN` label.
- **Risk-coverage analysis:** examines how selective error changes as the system makes decisions on a larger or smaller proportion of pairs.

The thresholds are selected during the experiment's validation procedure. They should not be assumed to be universal values for other datasets or deployments.

## Computational cost analysis

The `computational_cost_notebook` directory contains the computational-cost analysis. The analysis is intended to complement verification metrics by examining model complexity, including parameter counts and estimated floating-point operations (FLOPs).

FLOPs and parameter counts describe aspects of computational complexity. They are not equivalent to measured inference latency, memory consumption, or end-to-end application response time. Hardware, software versions, input dimensions, and batch size can affect actual runtime.

## Repository structure

```text
Face-Verification-using-ViT-and-Triplet-Loss/
│
├── computational_cost_notebook/
│   └── Notebooks for computational-cost analysis
│
├── interface_kode/
│   └── Interface-related project code
│
├── testing_notebook/
│   └── Notebooks for face-verification evaluation and testing
│
└── train_and_val_notebooks/
    └── Notebooks for model training and validation
```

The descriptions above summarize the purpose indicated by the directory names and project workflow. Refer to the notebooks and source files in each directory for the exact implementation and execution order.

## Environment and dependencies

The model implementation uses the PyTorch and Torchvision ecosystem. The notebooks also use common Python libraries for data handling, image processing, evaluation, and visualization. The computational-cost analysis uses `fvcore`.

A starting point for setting up a Python environment is:

```bash
pip install torch torchvision numpy pandas pillow scikit-learn matplotlib
```

For the computational-cost notebook, install `fvcore` as well:

```bash
pip install fvcore
```

These commands provide the principal libraries used by the research workflow. They are not a substitute for a version-pinned environment file. For reproducible results, use compatible PyTorch and Torchvision versions and record the exact package versions, CUDA version, and hardware used in each experiment.

## Running the project

The repository is organized around notebooks and supporting interface code rather than a single command-line training entry point. A typical research workflow is:

1. Clone the repository:

   ```bash
   git clone https://github.com/jordiabrar/Face-Verification-using-ViT-and-Triplet-Loss.git
   cd Face-Verification-using-ViT-and-Triplet-Loss
   ```

2. Set up a Python environment and install the dependencies required by the notebook you intend to run.

3. Download or attach the required datasets to your environment. Make sure the VGGFace2, CelebA pair-list, and LFW paths match the paths configured in the notebooks.

4. Open the notebooks in `train_and_val_notebooks` and run the training and validation workflow. Check the notebook configuration before starting a full training run.

5. Open the notebooks in `testing_notebook` to evaluate the trained checkpoints on the internal CelebA pairs and the external LFW pairs.

6. Open the notebooks in `computational_cost_notebook` to inspect model parameters and estimated computational operations.

7. Refer to `interface_kode` for the interface-related implementation.

Notebook filenames and execution order should be taken from the current contents of each directory. Paths, checkpoint locations, and experiment settings may need to be adjusted for a local machine or a different cloud environment.

## Reproducibility notes

For a reproducible experiment, record at least:

- The dataset version, identity selection, pair-list files, and random seed.
- The ViT-B/16 initialization and the exact model configuration.
- The triplet margin, optimizer settings, batch construction, and negative-mining strategy.
- The training and validation split configuration.
- The checkpoint used for each evaluation.
- The verification thresholds and the procedure used to select them.
- The Python, PyTorch, Torchvision, CUDA, and GPU versions.

Do not compare results from different runs without checking that their datasets, pair construction, checkpoint selection, and evaluation protocols are consistent.

## Research scope and limitations

This project focuses on evaluating learned face embeddings for 1:1 verification. Its experimental results depend on the selected datasets, pair construction, training configuration, and threshold-selection procedure. Performance on CelebA or LFW does not establish reliability for every population, capture condition, or real-world application.

The `UNCERTAIN` decision is an abstention mechanism. It does not guarantee that every accepted decision is correct, and its effectiveness depends on the validation data and threshold-selection protocol.

## Author

**Jordi Abrar Satria**

Repository: <https://github.com/jordiabrar/Face-Verification-using-ViT-and-Triplet-Loss>
