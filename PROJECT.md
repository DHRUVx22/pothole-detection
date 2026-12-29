# Project report

Everything about this project: where it came from, what was wrong, what was rebuilt, how well it works and how to reproduce it. For a quick start, see [README.md](README.md).

## Contents

1. [Background](#background)
2. [Data](#data)
3. [What was wrong with the 2024 result](#what-was-wrong-with-the-2024-result)
4. [Method](#method)
5. [Results](#results)
6. [Where it fails](#where-it-fails)
7. [Original objectives](#original-objectives)
8. [Reproducing everything](#reproducing-everything)
9. [Repository layout](#repository-layout)
10. [Credits, licences and references](#credits-licences-and-references)

## Background

This began as a sixth-semester minor project for the B.Tech in Information Technology at Manipal University Jaipur (January to April 2024).

The 2024 notebook used an ImageNet Xception network with its weights frozen and trained one output unit on top. It reported 93.71% test accuracy and a macro F1 of 0.935. The notebook survives, without its dataset images, in [`legacy/PotholeDetection_2024.ipynb`](legacy/PotholeDetection_2024.ipynb).

In 2026 the data and documents were recovered from a backup and the project was rebuilt from scratch.

## Data

[MIIA Pothole Image Classification Challenge](https://zindi.africa/competitions/miia-pothole-image-classification-challenge), Zindi. Photos of 800 × 600 pixels taken through the windscreen of a car in South Africa, each labelled as containing a pothole or not.

| | Images |
|---|---|
| Labelled | 4,026 |
| Labelled, after removing exact copies | 3,702 |
| Without labels (not used) | 1,650 |

The dataset may not be redistributed. This repository holds no dataset images and no label file, only image IDs with their split, scene and drive.

## What was wrong with the 2024 result

`python -m potholes.audit` measures all of this; the numbers are in [`results/audit.json`](results/audit.json).

**1. Test images were in the training set.** The labelled data contains 324 pairs of byte-identical files, every one of them a pothole image. The random 2024 split scattered them, so 73 of 604 test images (12%) had an exact copy in training.

**2. The same places were on both sides.** Consecutive video frames show nearly the same view. A random split puts neighbours in both training and test.

**3. The label can be guessed without seeing the road.** Images come from a small number of drives, and drives differ greatly in how many potholes they contain: in one inferred drive every image is positive, in another 90% are. Recognising the drive is therefore almost enough. A simple linear classifier shows it:

![AUC of a linear probe on road, dashboard and sky, under three kinds of split](results/shortcut.png)

| ROC AUC, linear probe | Random split | New scenes | New drives |
|---|---|---|---|
| Road | 0.975 | 0.957 | 0.908 |
| Dashboard only | 0.929 | 0.895 | 0.709 |
| Sky and trees only | 0.925 | 0.869 | 0.606 |

**4. The network was fed the wrong input range.** Xception's pretrained weights expect pixels scaled to [-1, 1]; the notebook gave it [0, 1].

Re-running the 2024 recipe on its own split gives 92.9% accuracy, close to the reported 93.7%, so the reproduction is faithful. On a clean split it gives 86.8%, and on unseen drives 76.0%.

## Method

### Evaluation

Two protocols, both free of exact copies:

- **New scenes.** Images whose sky and background look alike (ResNet-50 embedding, cosine similarity of at least 0.95, chained) form a scene, and a scene is never split. There are 1,775 scenes: 2,644 training, 529 validation and 529 test images.
- **New drives.** Five folds, each testing on whole drives absent from training. This is the closest available estimate of performance on someone else's footage.

The dataset does not say which drive an image came from. The ten "drives" were inferred by clustering the appearance of the dashboard, so they are approximate.

*Within-drive AUC* compares positive and negative images only when both come from the same drive, so recognising the drive earns nothing.

### Model

- **Input:** rows 264 to 392 of the frame at native resolution (128 × 800). Sky and dashboard are never seen.
- **Network:** ConvNeXt-Tiny pretrained on ImageNet, with all layers fine-tuned, then a 1 × 1 convolution giving one score for each of 4 × 25 patches.
- **Pooling:** log-mean-exp, a smooth maximum. A small pothole is not averaged away by the clean road around it.
- **Training:** 8 epochs, AdamW (learning rate 1e-4 for the backbone, 1e-3 for the new layers), one warm-up epoch, cosine decay, batch size 32.
- **Augmentation:** flips, shifts, scaling, and strong brightness, contrast, saturation and colour changes, because lighting helps to identify the drive.
- **Decision threshold (0.654) and calibration temperature (0.995):** fitted on validation images only.

### Choosing the model

The choice used validation scores and the new-drive folds. The new-scene test set was scored only after the choice was made. Because the folds were used to choose between three candidates, the winner's new-drive score is slightly optimistic.

| New drives, mean of 5 folds | ROC AUC | Accuracy | F1 | Parameters |
|---|---|---|---|---|
| **ConvNeXt-Tiny, road band, smooth maximum** | **0.942** | **86.4%** | **0.823** | 27.8 M |
| MobileNetV3-Large, whole frame, smooth maximum | 0.921 | 80.5% | 0.783 | 3.0 M |
| MobileNetV3-Large, road band, mean pooling | 0.907 | 81.0% | 0.759 | 3.0 M |

ConvNeXt had the higher AUC in 4 of 5 folds against each alternative.

## Results

Full numbers: [`results/metrics.json`](results/metrics.json) and [`results/baseline_2024.json`](results/baseline_2024.json).

### New drives

| Mean of 5 folds (standard deviation) | 2024 recipe | This project |
|---|---|---|
| ROC AUC | 0.792 (0.109) | **0.942** (0.019) |
| Within-drive AUC | 0.813 (0.056) | **0.905** (0.103) |
| Accuracy | 76.0% (4.7) | **86.4%** (5.4) |
| Precision | 0.644 (0.089) | **0.786** (0.110) |
| Recall | 0.751 (0.155) | **0.879** (0.094) |
| F1 | 0.687 (0.104) | **0.823** (0.071) |

### New scenes, familiar drives

529 test images. Intervals come from resampling whole scenes.

| | 2024 recipe | This project | 95% interval |
|---|---|---|---|
| ROC AUC | 0.912 | **0.960** | 0.909 to 0.993 |
| Within-drive AUC | 0.878 | **0.959** | 0.895 to 0.994 |
| Accuracy | 86.8% | **92.2%** | 86.1% to 95.5% |
| Precision | 0.901 | **0.908** | 0.812 to 0.974 |
| Recall | 0.712 | **0.874** | 0.770 to 0.954 |
| F1 | 0.795 | **0.891** | 0.820 to 0.946 |

The model misses 24 of 191 potholes and raises 17 false alarms on 338 clear frames. The 2024 recipe misses 55 and raises 15. Three training runs with different random seeds gave 91.7% ± 0.4 accuracy and 0.958 ± 0.002 AUC.

### Other configurations on the same test set

| | Validation AUC | Test AUC | Test within-drive AUC | Test F1 |
|---|---|---|---|---|
| **ConvNeXt-Tiny, road (shipped)** | 0.998 | 0.960 | 0.959 | 0.891 |
| EfficientNetV2-S, road | 0.995 | 0.961 | 0.959 | 0.889 |
| MobileNetV3, road, smooth maximum | 0.991 | 0.956 | 0.966 | 0.856 |
| MobileNetV3, road, mean pooling | 0.994 | 0.948 | 0.953 | 0.814 |
| MobileNetV3, whole frame | 0.998 | 0.978 | 0.946 | 0.857 |
| MobileNetV3, **sky and trees only** | 0.969 | 0.955 | 0.912 | 0.758 |

What this table does and does not show:

- **Familiar-drive scores stay inflated, even without copies.** The last row cannot see any road and still reaches 0.955 AUC. That is why the new-drive results lead the README.
- **Cropping to the road was not shown to help by itself.** With MobileNet, the whole-frame model did slightly better than the road-only one on new drives (0.921 against 0.907), within the variation between folds, and the two also differ in pooling. The whole-frame model also has the best test AUC here. The crop is kept because it gives a wide strip at native resolution and guarantees that sky and dashboard cannot influence the answer.
- **Smooth maximum or mean pooling is undecided.** Mean pooling was better on validation, smooth maximum on test.

### Speed and size

| | |
|---|---|
| File | one 55.7 MB ONNX file, weights stored as 16-bit |
| Python, Apple silicon CPU | about 45 ms per frame (median) |
| Browser on the same machine | about 2 frames per second |
| Largest difference from the training code | 0.001 in probability, over 64 test images |

## Where it fails

**Unfamiliar drives.** Accuracy ranges from 77% to 94% across the five folds. Probabilities are also less reliable there: the average calibration error is 0.12, against 0.06 on familiar drives. Treat the score as a ranking, not a literal chance.

**One junction explains much of the test errors.** Test AUC (0.960) is well below validation (0.998). Of 41 errors, 10 come from a single 11-image scene, a stop at a junction labelled as potholed where the damage is tiny and distant or not visible at all. Without that scene the test AUC would be 0.985. It is included in every score above. Several other confident errors also have debatable labels.

**A badly placed band.** The default band fits the training camera. On the clean Karoo sample it takes in the grass verge and scores 100%, while a band over the road ahead (0.6 to 0.85) scores 1%. New cameras need the band set once.

**Dirt roads.** One openly licensed photo of an unpaved road scored 100%. Two clean tar roads from outside the dataset scored between 1% and 26%, and three potholed streets between 98% and 100%, at several band positions placed over the road. Six photos are a spot check, not a benchmark.

**Location.** The dataset has no pothole outlines, so the model never learned where potholes are. The heatmap shows which patches decided, but it is coarse and can peak beside the pothole.

**Not tested:** night, rain, other countries' road surfaces in any number, phones or embedded hardware.

## Original objectives

| Objective in the 2024 synopsis | Status |
|---|---|
| Accurate detection | Improved, and measured without leakage |
| Real-time video | Partly. The model alone runs at about 20 frames per second in Python on a laptop and about 2 in the browser. Video files work in both; the browser can also use a camera, which was built but not tested with a real one |
| Several platforms, limited hardware | One ONNX file runs in Python and in the browser. No test on low-power devices; MobileNetV3 is available through `--backbone` at a cost in accuracy |
| Varied environments | Not shown. The dataset is daytime only |

## Reproducing everything

Follow [Getting the data](README.md#getting-the-data) first. Training uses an NVIDIA or Apple GPU when there is one. On an Apple silicon laptop a ConvNeXt run takes roughly 10 to 20 minutes and a MobileNet run about 2.

```bash
pip install -r requirements-train.txt

python -m potholes.audit            # rebuilds splits/manifest.csv and results/audit.json

# Shipped model and two repeat seeds
python -m potholes.train --name cnx
python -m potholes.train --name cnx_s1 --seed 1
python -m potholes.train --name cnx_s2 --seed 2

# Alternatives
python -m potholes.train --name effv2 --backbone efficientnet_v2_s
python -m potholes.train --name mnv3 --backbone mobilenet_v3_large
python -m potholes.train --name mnv3_mean --backbone mobilenet_v3_large --pool mean
python -m potholes.train --name mnv3_full --backbone mobilenet_v3_large --view full
python -m potholes.train --name mnv3_scene --backbone mobilenet_v3_large --view scene

# New drives
for k in 0 1 2 3 4; do
  python -m potholes.train --name cnx_fold$k --drive-fold $k
  python -m potholes.train --name mnv3_mean_fold$k --backbone mobilenet_v3_large --pool mean --drive-fold $k
  python -m potholes.train --name mnv3_full_fold$k --backbone mobilenet_v3_large --view full --drive-fold $k
done

python -m potholes.evaluate --final cnx --seeds cnx cnx_s1 cnx_s2 \
    --compare effv2 mnv3 mnv3_mean mnv3_full mnv3_scene --folds cnx mnv3_mean mnv3_full
python -m potholes.export --run cnx

pip install tensorflow
python -m potholes.baseline_2024    # the 2024 recipe
python -m potholes.figures
```

GPU training is not bit-for-bit repeatable, so expect small differences.

`python -m pytest` runs 24 tests: no scene crosses a split, crops are exact, metrics behave as described, the exported model ignores pixels outside the band, the command line works, and the browser's image resizing matches Python's. None of them need the dataset. GitHub Actions runs them on every push.

## Repository layout

| Path | Contents |
|---|---|
| `potholes/audit.py` | Finds copies, scenes and drives; builds the split; runs the shortcut test |
| `potholes/data.py` | Paths, crops, caching, labels |
| `potholes/model.py` | The network |
| `potholes/train.py` | Training and augmentation |
| `potholes/metrics.py` | Metrics, calibration, scene bootstrap |
| `potholes/evaluate.py` | Writes `results/metrics.json` |
| `potholes/baseline_2024.py` | The 2024 recipe on old and new splits |
| `potholes/export.py` | ONNX export with a check against the training code |
| `potholes/predict.py` | Command line for photos, folders and video |
| `potholes/figures.py` | Draws the charts |
| `models/` | Exported model and its settings |
| `web/` | Browser app, no build step |
| `splits/` | Image IDs with split, scene and drive; no labels |
| `results/` | Measured numbers and charts |
| `legacy/` | The 2024 notebook without dataset images |
| `tests/` | Automated tests |

`data/` and `runs/` are created locally and ignored by git.

## Credits, licences and references

- **Project:** Dhruv Punj, Manipal University Jaipur.
- **Code:** MIT, see [LICENSE](LICENSE).
- **Data:** Zindi and the competition host. The model weights were trained on that data; check the competition rules before using them beyond study or research.

### Photo credits

All from Wikimedia Commons, resized. The app screenshot shows the Hennessey Street photo.

| File | Title | Author | Licence |
|---|---|---|---|
| `gentilly.jpg` | [Demontluzin Street, Gentilly](https://commons.wikimedia.org/wiki/File:Gentlly_New_Orleans_Demontluzin_Street_March_2019_27.jpg) | Infrogmation of New Orleans | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| `karoo.jpg` | [The straight and not so narrow, Northern Cape](https://commons.wikimedia.org/wiki/File:The_straight_and_not_so_narrow,_Northern_Cape_(6253238188).jpg) | South African Tourism | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |
| `lakeview.jpg` | [Lakeview street with a barrier](https://commons.wikimedia.org/wiki/File:Lakeview6Sept2008PatrioticPotholeView.jpg) | Infrogmation of New Orleans | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| `hennessey.jpg` | [Hennessey Street potholes](https://commons.wikimedia.org/wiki/File:Hennessey_Street_Potholes_New_Orleans.jpg) | Bart Everson | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) |

### References

The first two were cited in the 2024 synopsis.

- A. Al-Shaghouri, R. Alkhatib, S. Berjaoui. *Real-Time Pothole Detection Using Deep Learning.* 2021.
- S.-K. Ryu, T. Kim, Y.-R. Kim. *Image-Based Pothole Detection System for ITS Service and Road Management System.* Mathematical Problems in Engineering, 2015.
- Z. Liu et al. *A ConvNet for the 2020s.* CVPR 2022.
- F. Chollet. *Xception: Deep Learning with Depthwise Separable Convolutions.* CVPR 2017.
