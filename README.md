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

<!-- METHOD -->
## Methodology and experimental setup
- **Data splitting.** All images are pooled, then a fixed **15% test set** is held out with seed 42 and never used to choose a model. The split is **stratified by label** and made at image level (these datasets have no patient ids, so slices or images from one patient can fall on both sides). Training uses one split of the remaining 85%: about 70% of all images for training and 15% for validation (used for early stopping and model selection). In the published run this gave 2802 training/validation images and 495 test images.

- **Methodology.** `convnext_small.fb_in22k_ft_in1k` (timm, pretrained), input 384 px. Fine-tuned end to end with AdamW, linear warm-up then cosine decay, mixed precision, gradient clipping, EMA weights and flip test-time augmentation. Augmentation: hflip, vflip, color_jitter, brightness_contrast, rotation up to 30 degrees.

- **Experimental setup** (seed 42, one run per configuration):

| setting | ours | baseline |
|---|---|---|
| backbone | convnext_small.fb_in22k_ft_in1k | resnet50.a1_in1k |
| image size | 384 | 384 |
| max epochs (early-stop patience) | 25 (8) | 10 (8) |
| batch size | 20 | 20 |
| learning rate / weight decay | 0.0002 / 0.05 | 0.0003 / 0.01 |
| optimizer | AdamW | AdamW |
| loss | cross-entropy, label smoothing 0.1, class-weighted | cross-entropy |
| folds | 1 | 1 |
| mixup / EMA / TTA | 0 / 0.999 / on | 0 / 0 / off |

- **Evaluation metrics.** Accuracy, balanced accuracy, macro-F1, Cohen's kappa, ROC AUC, plus sensitivity and specificity for binary tasks. The confusion matrix is saved in `metrics.json` and plotted. Per-class precision and recall are not reported separately; macro-F1 and the confusion matrix cover them.

- **Baseline comparison.** Same split, plain ResNet recipe: accuracy 93.1%; this recipe: 89.7%, which is **lower** (495 test images). The two recipes also differ in epochs, folds and augmentation, so this is a comparison of recipes, not of backbones alone.

- **Explainability.** Grad-CAM heat maps on test images (`results/01_skin_cancer/gradcam.png`) show which regions drive each prediction; they are a sanity check, not proof of correct reasoning.

- **Limitations.** One seed and one held-out split, so small differences are within noise. No external test set. See the notes under the results table for caveats specific to this run.

- **Future work.** Sensitivity-first threshold tuning (a missed cancer is costly); Colour-constancy preprocessing; Calibration with temperature scaling; External validation on ISIC 2019/2020.
<!-- /METHOD -->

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
Test set: 495 images (a fixed stratified 15% hold-out of all 3,297 pooled images, seed 42), single fold, same split for both models. **The ResNet50 baseline scored higher than ConvNeXt here (93.1% vs 89.7% accuracy, AUC 0.979 vs 0.977), so this project does not beat its baseline.** The ConvNeXt run stopped early at epoch 23. An earlier run that scanned the dataset folder twice (990 test images, duplicates leaking into training) gave inflated scores and was discarded. Sensitivity is the figure that matters most for cancer screening: 94.7% for the baseline, 92.4% for ConvNeXt. With 495 test images, a gap of a few points is within noise.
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
