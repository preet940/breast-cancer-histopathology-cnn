# Breast Cancer Histopathology Classification (CNN)

A convolutional neural network that classifies histopathology image patches as containing metastatic breast cancer tissue or not, trained on a subset of the [PatchCamelyon (PCam)](https://patchcamelyon.grand-challenge.org/) benchmark — 96x96px patches extracted from lymph node scans, derived from the CAMELYON16 challenge.

> ⚠️ **This is a learning/portfolio project**, trained on a small subset (5,000 images) of the full 327,680-image dataset due to compute constraints. It is **not** validated for or intended for actual clinical/diagnostic use.

## Project overview

- **Data:** streamed a 5,000-image training subset and 1,000-image test subset from the PatchCamelyon dataset (Hugging Face) to work within free-tier compute limits.
- **Model:** a CNN built from scratch in PyTorch — two convolution + max-pooling blocks followed by fully connected layers.
- **Problem found:** initial model showed a clear overfitting gap — 83.3% train accuracy vs. 74.3% test accuracy.
- **Fix applied:** added data augmentation (random flips/rotations — justified since tissue patches have no fixed orientation) and dropout (0.3). This closed the train/test gap and **improved** results across the board.

## Results

| Model | Test Accuracy | Tumor Recall | Missed Tumors (of 517) |
|---|---|---|---|
| v1 — plain CNN | 74.3% | 0.72 | 143 |
| **v2 — + augmentation + dropout** | **78.5%** | **0.85** | **79** |

Tumor recall (the most clinically relevant metric — missing a real tumor is far costlier than a false alarm) improved from 0.72 to 0.85, nearly halving missed tumor cases, while overall accuracy also improved — a sign the augmentation/dropout fixed genuine overfitting rather than just trading precision for recall.

## Demo

```bash
pip install -r requirements.txt
streamlit run app.py
```
Upload a 96x96 tissue patch image to get a live prediction with confidence scores.

## Project structure

```
├── app.py                       # Streamlit demo app
├── requirements.txt
├── cnn_model.pth                # trained model weights (v2)
└── breast_cancer_cnn.ipynb      # full data pipeline, training, evaluation
```

## What I'd improve with more compute/time

- Train on the full 327,680-image dataset rather than a 5,000-image subset
- More epochs, learning rate scheduling
- A deeper or pretrained architecture (e.g. ResNet, fine-tuned) rather than a CNN built from scratch
- Threshold tuning to push recall even higher, since a missed tumor is far more costly than a false positive in this domain

## Tech stack

Python, PyTorch, torchvision, Hugging Face `datasets`, Streamlit