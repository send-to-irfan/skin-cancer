# Skin Cancer Detection (Benign vs Malignant)

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-skin-cancer/blob/main/notebooks/train_colab.ipynb)

**Modality:** Dermoscopy
**Dataset:** [fanconic/skin-cancer-malignant-vs-benign](https://www.kaggle.com/datasets/fanconic/skin-cancer-malignant-vs-benign)
**Task:** classification

Binary lesion classification on ISIC dermoscopy images.

## What this project tries to beat
Public notebooks mostly fine-tune ResNet/VGG at 224px with basic flips. Beat that with a ConvNeXt backbone, colour-aware augmentation, TTA, EMA and optional k-fold ensembling.

## Method
- Backbone: `convnext_small.fb_in22k_ft_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Leakage-aware splitting with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | resnet50.a1_in1k | auc=0.9791, accuracy=0.9313, macro_f1=0.9310, balanced_accuracy=0.9326, sensitivity=0.9467, specificity=0.9185 |
| **ours** | convnext_small.fb_in22k_ft_in1k | auc=0.9766, accuracy=0.8970, macro_f1=0.8966, balanced_accuracy=0.8993, sensitivity=0.9244, specificity=0.8741 |

![confusion.png](results/01_skin_cancer/confusion.png)
![roc.png](results/01_skin_cancer/roc.png)
![curves.png](results/01_skin_cancer/curves.png)
![gradcam.png](results/01_skin_cancer/gradcam.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: 495 images (the official `test` folder), single fold, same split for both models. **The ResNet50 baseline scored higher than ConvNeXt here (93.1% vs 89.7% accuracy, AUC 0.979 vs 0.977), so this project does not beat its baseline.** The ConvNeXt run stopped early at epoch 23. An earlier run that scanned the dataset folder twice (990 test images, duplicates leaking into training) gave inflated scores and was discarded. Sensitivity is the figure that matters most for cancer screening: 94.7% for the baseline, 92.4% for ConvNeXt. With 495 test images, a gap of a few points is within noise.
<!-- /NOTES -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/folder --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- Sensitivity-first threshold tuning (a missed cancer is costly)
- Colour-constancy preprocessing
- Calibration with temperature scaling
- External validation on ISIC 2019/2020

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
