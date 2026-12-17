# Facial Expression Recognition Robustness

**How do lighting changes and image-quality degradations affect facial expression recognition, and which algorithm stays the most reliable?**

A comparative study of **11 machine-learning and deep-learning models** on the [RAF-DB](http://www.whdeng.cn/RAF/model1.html) dataset (7 basic expressions): classical models on HOG features (SVM, Random Forest, KNN, Gradient Boosting, MLP, ...), CNNs trained from scratch, and a fine-tuned ResNet18. The models are compared on the clean test set and under five image degradations, and the best model runs in a real-time webcam application.

> **Main result:** the fine-tuned **ResNet18** is the best model (**81.8 % accuracy, macro-F1 0.74**) and the most robust to Gaussian noise (only 4.2 points lost), while most HOG-based models lose 12 to 29 points under the same noise.

<p align="center">
  <img src="results/graphs/test_model_comparison.png" width="85%" alt="Test accuracy and macro-F1 of the 11 models">
</p>

## Contents

- [Highlights](#highlights)
- [Dataset](#dataset)
- [Method](#method)
- [Results](#results)
- [Real-time demo](#real-time-demo)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)
- [References](#references)
- [Authors](#authors)

## Highlights

- **Data audit before modelling:** corrupt files, duplicates, train/test leakage, blank images and suspicious labels. 14 training images were found to also be in the test set.
- **11 algorithms** compared with the same data, metrics and 95 % bootstrap confidence intervals.
- **Robustness study:** brightness (low and high), blur, low resolution and **Gaussian noise**, which is *not* part of the training augmentation and so tests real generalisation.
- **Honest evaluation:** every choice (cleaning, CLAHE, SVM tuning, deployed model) is made on a validation set; the official test set is used once.
- **Real-time application** with a better face detector (YuNet), a margin around the face, and temporal smoothing of the predictions.

## Dataset

[RAF-DB](http://www.whdeng.cn/RAF/model1.html) (Real-world Affective Faces Database), basic-emotion subset: **15,339 aligned 100×100 face images**, 7 expressions (Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral), official split of 12,271 training and 3,068 test images. The classes are strongly imbalanced (Happiness is about 39 % of the images, Fear about 2 %), so **macro-F1** is reported next to accuracy.

<p align="center">
  <img src="docs/images/dataset_samples.png" width="85%" alt="One example per expression">
</p>

> **The dataset is not included in this repository** (it has its own license: non-commercial research use). Request it from the authors and see [Getting started](#getting-started) for the expected folder layout.

## Method

```
Understand data -> Audit / clean -> Split -> Pre-process -> 11 models -> Evaluate (test + 5 degradations)
```

| Step | What was done |
|---|---|
| Audit | File hashes and perceptual hashes (duplicates and near-duplicates), train/test leakage check, blank-image check, suspicious labels from a cross-validated linear model. Cleaning is **tested on the validation set**; here it did not help, so the full training set is kept. The test set is never cleaned. |
| Split | Official training set split 80 / 20 (9,816 train / 2,455 validation, stratified); 3,068 official test images used only for the final evaluation. |
| Features | **HOG** (2,916 features per face) for the classical models; raw pixels for the neural networks. **CLAHE** contrast equalisation and SVM hyper-parameter search were tested and did not beat the plain SVM (C = 10) on validation. |
| Classical models | SVM (RBF), Linear SVM, PCA + SVM, Random Forest, Gradient Boosting, Logistic Regression, KNN, MLP. |
| Deep models | CNN from scratch, CNN + data augmentation, **ResNet18 pretrained on ImageNet and fine-tuned** (with augmentation). Class-weighted loss for all networks. |
| Metrics | Accuracy, macro precision / recall / F1, confusion matrices, 95 % bootstrap confidence intervals, paired-bootstrap confidence intervals for the degradations. |

### Robustness conditions

The trained models are **not retrained**: only the test images are degraded.

| Condition | Transformation | Seen in augmentation? |
|---|---|---|
| Original | none | – |
| Low brightness | pixel values × 0.5 | yes |
| High brightness | pixel values × 1.5 (clipped) | yes |
| Blur | Gaussian blur, 5×5 | yes |
| Low resolution | downscale × 0.5, then upscale | yes |
| Gaussian noise | σ = 15 | **no** |

## Results

Official test set (3,068 images), final run:

| Model | Accuracy | Macro-F1 | 95 % CI (accuracy) | Accuracy lost under noise (pp) | Average loss over the 5 degradations (pp) |
|---|---|---|---|---|---|
| ResNet18 (fine-tuned) | 81.8 % | 0.74 | 80.4 – 83.1 | 4.2 | 1.5 |
| SVM | 76.7 % | 0.66 | 75.3 – 78.2 | 15.5 | 3.9 |
| PCA + SVM | 74.8 % | 0.63 | 73.2 – 76.3 | 14.8 | 4.2 |
| MLP | 74.3 % | 0.63 | 72.6 – 75.8 | 13.6 | 4.1 |
| Gradient Boosting | 73.6 % | 0.59 | 72.1 – 75.2 | 18.7 | 5.0 |
| Linear SVM | 72.5 % | 0.61 | 70.9 – 74.1 | 11.6 | 3.2 |
| Logistic Regression | 70.3 % | 0.59 | 68.7 – 72.0 | 13.4 | 3.7 |
| KNN | 63.5 % | 0.49 | 61.8 – 65.3 | 29.2 | 5.5 |
| Random Forest | 59.6 % | 0.36 | 57.9 – 61.4 | 7.5 | 3.8 |
| CNN | 57.4 % | 0.44 | 55.9 – 59.3 | 4.9 | 4.0 |
| CNN + Augmentation | 46.2 % | 0.39 | 44.4 – 47.9 | 8.2 | 2.0 |

Key findings:

1. **ResNet18 is the best model**, 5 points above the best classical model (SVM + HOG); the confidence intervals do not overlap. It recovers the rare classes much better (recall on Fear 0.61 and Disgust 0.66, against 0.39 and 0.34 for the SVM).
2. **HOG-based models are robust to brightness, blur and resolution** (typically 0 to 4 points lost) **but not to noise**: seven of the eight lose 12 to 29 points, because noise creates false edges. ResNet18 loses only 4 to 6 points across runs, on noise it never saw in training.
3. **Low degradation is not the same as good:** CNN + Augmentation loses little but starts at only 46 % (it is under-trained), so the average loss must be read together with the absolute accuracy.
4. The data audit found **27 duplicates, 14 leaked training images and 3 blank images** (43 unique images flagged).

<p align="center">
  <img src="results/graphs/accuracy_degradation.png" width="85%" alt="Accuracy lost under each degradation with confidence intervals">
</p>

<p align="center">
  <img src="results/graphs/confusion_matrix_resnet18_fine-tuned.png" width="85%" alt="Confusion matrix of ResNet18 on the test set">
</p>

More figures (accuracy per condition, confusion matrices of all models, learning curves, audit examples, ...) are written to `results/graphs/` and all tables to `results/metrics/` when the notebook is run.

## Real-time demo

`realtime_app_v2.py` reads the webcam, detects faces (YuNet, with a Haar cascade as fallback), crops each face with a small margin, runs the deployed model and smooths the prediction over the last 7 detections. The deployed model is chosen on the validation set (ResNet18 in our run).

<table align="center">
  <tr>
    <td align="center"><img src="resultat%20real/demo_neutral.png" width="260"><br>Neutral</td>
    <td align="center"><img src="resultat%20real/demo_happiness.png" width="260"><br>Happiness</td>
    <td align="center"><img src="resultat%20real/demo_sadness.png" width="260"><br>Sadness</td>
    <td align="center"><img src="resultat%20real/demo_fear.png" width="260"><br>Fear</td>
  </tr>
  <tr>
    <td align="center"><img src="resultat%20real/demo_surprise.png" width="260"><br>Surprise</td>
    <td align="center"><img src="resultat%20real/demo_anger.png" width="260"><br>Anger</td>
    <td align="center"><img src="resultat%20real/demo_disgust.png" width="260"><br>Disgust</td>
  </tr>
</table>

These are **posed expressions**, which are easier than spontaneous ones, and the live accuracy was **not measured quantitatively**. A webcam differs from RAF-DB (camera, light, distance, face box), so a domain shift is expected.

## Repository structure

```
.
├── notebooks/
│   └── Facial_Expression_Robustness.ipynb   # full study: audit, training, evaluation, robustness
├── realtime_app_v2.py                       # webcam application (also written by the notebook, Section 9)
├── dataset/original/                        # RAF-DB goes here (NOT included)
│   ├── DATASET/{train,test}/{1..7}/*.jpg
│   ├── train_labels.csv
│   └── test_labels.csv
├── models/                                  # generated by the notebook (not versioned)
├── results/
│   ├── metrics/                             # CSV tables (test results, robustness, audit, ...)
│   └── graphs/                              # PNG figures
├── docs/images/                             # images used in this README
├── requirements.txt
└── README.md
```

## Getting started

### 1. Environment

Python 3.10 or newer is recommended. A GPU is optional but makes the training of the networks much faster.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

With conda:

```bash
conda create -n facial_ml python=3.11 -y
conda activate facial_ml
pip install -r requirements.txt
```

### 2. Dataset

Download RAF-DB (basic emotions, aligned images) and arrange it as shown in [Repository structure](#repository-structure). `train_labels.csv` and `test_labels.csv` have two columns, `image` and `label` (1 to 7: Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral).

### 3. Run the notebook

Start Jupyter **from the `notebooks/` folder** (paths are built from the parent of the working directory) and choose *Kernel > Restart & Run All*.

```bash
cd notebooks
jupyter lab
```

A full run takes roughly **60 to 90 minutes with a GPU**. Switches at the top of the notebook skip the slow parts: `RUN_SVM_TUNING`, `RUN_EXTRA_ALGORITHMS`, `TRAIN_CNN_AUG`, `TRAIN_RESNET`, `CLEAN_TRAINING_DATA`. ResNet18 downloads its ImageNet weights on the first run (internet needed; set `PRETRAINED = False` to avoid it).

The notebook writes the tables to `results/metrics/`, the figures to `results/graphs/`, and the models and `app_config.json` to `models/`.

### 4. Run the real-time application

After the notebook has been run (it creates the model files in `models/`), from the project root:

```bash
python realtime_app_v2.py                  # press Q to quit
python realtime_app_v2.py --detector haar  # no internet: skip the YuNet download
python realtime_app_v2.py --camera 1       # choose another webcam
```

The YuNet face detector (about 230 KB) is downloaded once into `models/`; if the download fails, the Haar cascade is used. In the notebook, set `DEPLOY_MODEL = "SVM"` (Section 9) to deploy the lightweight HOG + SVM model instead of the best model.

## Reproducibility

- All random seeds are fixed (`SEED = 42`).
- The classical models are deterministic and give identical results in every run.
- The neural networks vary slightly between runs (GPU non-determinism): ResNet18 gave about 81 to 82 % accuracy over several runs, and the loss of the plain CNN under noise ranged from 5 to 13 points. Differences between networks should be read with this in mind.

## Limitations

- One train / validation split and one training run per model; the confidence intervals only reflect test-set sampling noise, not training variance.
- ResNet18 is pretrained on ImageNet (extra data), so the comparison with the HOG models is not strictly like-for-like; the CNN trained from scratch with augmentation is under-trained.
- Four of the five degradations are also used in the augmentation; Gaussian noise is the fair test of generalisation.
- The degradations are synthetic and use a single strength each.
- The live demo was not evaluated quantitatively.

## References

- S. Li, W. Deng, J. Du. *Reliable Crowdsourcing and Deep Locality-Preserving Learning for Expression Recognition in the Wild.* CVPR 2017 (RAF-DB).
- N. Dalal, B. Triggs. *Histograms of Oriented Gradients for Human Detection.* CVPR 2005.
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- YuNet face detector, [OpenCV Zoo](https://github.com/opencv/opencv_zoo).

## Authors

**Chayma Bouassida** and **Chams Din Younes**
