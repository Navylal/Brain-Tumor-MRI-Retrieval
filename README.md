# Brain Tumor MRI Retrieval

**Deep Learning Embeddings and Relevance Feedback for Similar Brain Tumor MRI Case Retrieval**

Given a query brain MRI slice, the system returns a ranked list of similar slices from a collection. Results are judged relevant when they show the same tumor class as the query (glioma, meningioma, or pituitary). An interactive Streamlit demo is included.

> **Disclaimer:** this is a research and learning project, not a medical device. It must not be used for diagnosis.

## Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Methods](#methods)
- [Experimental setup](#experimental-setup)
- [Results](#results)
- [Limitations](#limitations)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Technologies](#technologies)
- [Author](#author)

## Overview

This is a **retrieval** task, not a classification task: the output is a ranking, not a label. Three approaches are compared:

| Model | Description |
|---|---|
| Model 1 | Frozen pretrained feature extractors (ResNet-50, DINOv2, BiomedCLIP) with cosine similarity |
| Model 2 | ResNet-50 fine-tuned with batch-hard triplet loss (128-D embedding) |
| Model 3 | Model 2 with Rocchio relevance feedback for re-ranking |

Each model is evaluated under three preprocessing/augmentation scenarios using Precision@K, Recall@K, and mAP, with splits made per patient.

## Dataset

**Brain Tumor Dataset (Cheng):** [figshare, doi:10.6084/m9.figshare.1512427.v5](https://doi.org/10.6084/m9.figshare.1512427.v5)

| Class | Images |
|---|---|
| Glioma | 1,426 |
| Meningioma | 708 |
| Pituitary | 930 |
| **Total** | **3,064** (233 patients, T1-weighted contrast-enhanced) |

Because one patient contributes many slices, a random split by image would put near-duplicate slices of the same patient in both the query set and the collection. This project therefore splits **by patient**: 60/20/20 train/validation/test, stratified by class, with five random splits. Each split has 47 test patients (553 to 610 test images). When ranking, images of the query's own patient are excluded.

The dataset is not included in this repository. Download it from the link above.

## Methods

**Model 1: frozen features.** ResNet-50 (ImageNet, 2048-D), DINOv2 ViT-B/14 (768-D), and BiomedCLIP ViT-B/16 (512-D). Embeddings are L2-normalized and ranked by cosine similarity. No training.

**Model 2: triplet-loss fine-tuning.** ResNet-50 with a 128-D projection head, batch-hard triplet loss (margin 0.2), AdamW, batches of 3 classes × 16 images, and early stopping on validation mAP (maximum 30 epochs, patience 6).

**Model 3: relevance feedback.** Model 2 embeddings are re-ranked with Rocchio:

```
q' = alpha * q0 + beta * mean(relevant) - gamma * mean(non-relevant)
```

Rocchio parameters are tuned on the validation set. The selected setting is 3 rounds, beta = 1.0, gamma = 0.5 (alpha = 1, 10 judged results per round). Feedback is simulated from class labels, and evaluation uses the residual collection (already-judged images are removed).

**Reproduction of Deepak and Ameer (2020).** A simplified reproduction (GoogLeNet features, a small MLP to a 2-D space, contrastive loss) is evaluated on the same patient-level protocol for comparison.

## Experimental setup

| Scenario | Description |
|---|---|
| 1. Original | 8-bit conversion and resize to 224×224 only |
| 2. Augmentation | Rotation (±15°), horizontal flip, brightness/contrast (±20%) for training; test-time augmentation for the frozen Model 1 |
| 3. Preprocessing + augmentation | Brain crop (Otsu), 1–99 percentile normalization, CLAHE (clip 2.0, 8×8 tiles), then augmentation as in scenario 2 |

**Metrics:** Precision@K and Recall@K (K = 5, 10, 20) and mAP, averaged across the three classes (macro) and reported as mean ± standard deviation over five splits.

## Results

Scenario 1 (original images), mean ± std over five patient-level splits:

| Model | P@5 (%) | P@10 (%) | P@20 (%) | mAP (%) |
|---|---|---|---|---|
| Model 1a (ResNet-50, frozen) | 70.2 ± 3.6 | 67.9 ± 3.5 | 64.3 ± 3.3 | 47.5 ± 1.3 |
| Model 1b (DINOv2, frozen) | 67.8 ± 3.7 | 65.0 ± 3.2 | 61.2 ± 2.6 | 45.1 ± 1.4 |
| Model 1c (BiomedCLIP, frozen) | 74.8 ± 4.6 | 71.5 ± 4.7 | 67.7 ± 4.1 | 52.3 ± 2.5 |
| Model 2 (triplet loss, full collection) | 88.6 ± 4.6 | 88.6 ± 4.9 | 88.5 ± 5.0 | 88.4 ± 5.6 |
| Model 2 (residual collection) | 85.2 ± 6.5 | 86.0 ± 6.5 | 86.8 ± 6.3 | 87.2 ± 6.5 |
| **Model 3 (Rocchio, residual collection)** | **91.0 ± 5.4** | **90.5 ± 5.7** | **89.9 ± 6.1** | **89.1 ± 6.5** |

Model 3 must be compared with Model 2 on the same residual collection. The full-collection row is not directly comparable to Model 3.

**Per class (Model 3, scenario 1, mAP):** glioma 93.4 ± 4.6, meningioma 76.7 ± 13.4, pituitary 97.1 ± 3.4.

### Figures

Mean mAP per model and scenario:

![Mean mAP per model and scenario](Docs/figures/Gambar_mAP_per_model.png)

Model 2 training curves (training triplet loss and validation mAP):

![Model 2 training curves](Docs/figures/Gambar_kurva_pelatihan_model2.png)

Example retrieval results, scenario 1 (green border = same class as the query):

![Example retrieval results](Docs/figures/Gambar_contoh_retrieval_sc1.png)

### Key findings

- Fine-tuning with triplet loss raises mAP from 47.5% (frozen ResNet-50) to 88.4%, on all 15 split/scenario combinations.
- Rocchio feedback adds about 1 to 3 mAP points over Model 2 on the same residual collection, in the same direction in all 15 combinations. The gain is small relative to the variation across splits.
- Among the frozen extractors, BiomedCLIP is best and DINOv2 is lower than ResNet-50, so a foundation model did not automatically beat the CNN here.
- Preprocessing and augmentation have a small effect (about 1 to 2 mAP points on Model 1). For Models 2 and 3 no scenario is consistently better, and scenario 3 is lower on average without being lower on every split.
- Recall@K is low by construction, because the number of relevant images per query is much larger than K.

### Comparison with Deepak and Ameer

Their reported P@10 is 97.7%, but their evaluation protocol was not verified in this study, so the numbers are not directly comparable. Under this project's patient-level protocol, the simplified reproduction reaches P@10 75.5 ± 2.3% and mAP 73.5 ± 2.3%, compared with 90.5 ± 5.7% P@10 for Model 3. Because the reproduction is simplified, this comparison is indicative only.

## Limitations

- Five splits with 47 test patients each: standard deviations are large, and small differences between configurations are not reliable.
- Only the number of epochs (via early stopping) and the Rocchio settings were tuned. Other Model 2 hyperparameters were left at their initial values. The selected Rocchio setting sits at the edge of the search grid.
- Relevance is defined by tumor class only, and feedback is simulated from ground-truth labels, so real user errors and clinical similarity (location, size) are not covered.
- One dataset of 2D T1-CE slices, with no external validation and no clinical validation.
- This is a research and learning project, not a medical device.

## Getting started

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Prepare the demo assets** (embeddings, thumbnails, and metadata in `assets/`)

Download the dataset from figshare and place it in `Dataset/`, then run:

```bash
python prepare_demo_assets.py
```

**3. Run the demo**

```bash
streamlit run app.py
```

The demo lets you pick a query image, choose the embedding model, view the top-K results with Precision@K, and run Rocchio relevance feedback rounds with automatic (from class labels) or manual judgments. The demo collection consists of the test-patient images of split 0, which the model did not see during training.

## Repository structure

```
.
├── .streamlit/
│   └── config.toml              # Streamlit theme
├── assets/                      # Demo assets (embeddings, thumbnails, metadata, results table)
├── app.py                       # Streamlit demo
├── retrieval.py                 # Ranking, Precision@K, and Rocchio
├── prepare_demo_assets.py       # Builds the files in assets/
├── Final Project - IR.ipynb     # Experiments (training and evaluation)
├── tests/
├── docs/
│   └── figures/                 # Figures used in this README
├── requirements.txt
└── README.md
```

## Technologies

Python, PyTorch, torchvision, Hugging Face Transformers (DINOv2), OpenCLIP (BiomedCLIP), scikit-learn, OpenCV, NumPy, pandas, Matplotlib, Streamlit.

## Author

Nafhilal Akbiratul Firmansyah, Informatics, Universitas Muhammadiyah Malang.
Supervisor: Dr. Ir. Agus Eko Minarno.

## References

- Cheng, J. *Brain tumor dataset.* figshare. doi:10.6084/m9.figshare.1512427.v5
- Deepak and Ameer (2020): add the full reference here (title, journal, DOI) from your thesis bibliography.
