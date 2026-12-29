# Pothole detection from dashcam images

Flags potholes in dashcam photos and video, from the command line or entirely in a web browser.

This is a 2026 rebuild of a 2024 university minor project. The original reported 93.7% test accuracy. Rebuilding it showed that number was inflated: the test set contained copies of training images, and the model could guess the answer from the sky or the dashboard. The rebuild fixes the evaluation first, then the model.

![2024 recipe against this project, on familiar and unseen drives](results/comparison.png)

| | 2024 recipe | This project |
|---|---|---|
| **Drives never seen in training** (mean of 5 folds): ROC AUC | 0.792 | **0.942** |
| Drives never seen in training: accuracy | 76.0% | **86.4%** |
| New scenes from familiar drives: ROC AUC | 0.912 | **0.960** |
| New scenes from familiar drives: accuracy | 86.8% | **92.2%** |

**The first two rows are the ones to trust.** On familiar drives, even a model shown only sky and trees scores 0.955 AUC.

## Try it

```bash
git clone https://github.com/DHRUVx22/pothole-detection.git
cd pothole-detection
python3 -m http.server
```

Open <http://localhost:8000/web/>. Use a photo, a video, your camera or the built-in samples. The page downloads its runtime from the jsDelivr CDN; your footage stays in the browser.

![The web app flagging a potholed street](docs/app.png)

Or use the command line (Python 3.11+):

```bash
pip install -r requirements.txt
python -m potholes.predict photo.jpg folder/ --out report.csv --overlay marked/
python -m potholes.predict drive.mp4 --fps 5 --out drive.csv
```

The model only looks at a horizontal band of road. For a camera mounted differently from the training one, set it with `--band TOP BOTTOM` (fractions of the image height), or drag the yellow lines in the web app.

**Set the band before trusting a result.** On the clean-road sample, a band that takes in the grass beside the road scores 100%; one that covers only road ahead scores 1%.

## How it works

1. Crop the road band, 128 × 800 pixels at the dataset's native resolution. The 2024 version squashed the whole frame to 256 × 256, which blurs small potholes.
2. A ConvNeXt-Tiny network, fine-tuned end to end, scores 100 patches of road.
3. A smooth maximum combines them, so one convincing patch is enough to flag the frame. The patch scores double as the heatmap.

The exported model is a single 56 MB ONNX file and takes about 45 ms per frame on an Apple silicon laptop CPU. In the browser it managed about 2 frames per second on the same machine.

## Limits

- About 1 frame in 7 is misclassified on an unfamiliar drive, and results vary by drive (77% to 94% accuracy across folds).
- It says whether a frame contains a pothole. It does not count, measure or precisely locate them; the heatmap is coarse.
- Training data is daytime South African tar road from a few drives. Night and rain are untested. A dirt road is wrongly flagged.
- Not a safety device.

## Getting the data

Only needed for training. The images belong to Zindi and the competition host and are not included here.

1. Join the [MIIA Pothole Image Classification Challenge](https://zindi.africa/competitions/miia-pothole-image-classification-challenge) on Zindi and download the images and the training labels.
2. Put the images in `data/raw/images/` (`<id>.JPG`) and the labels in `data/labels.csv` (`Image_ID,Label`).

```bash
pip install -r requirements-train.txt
python -m potholes.train --name cnx --backbone convnext_tiny
python -m pytest
```

Everything else, including all results, the full command list and what went wrong in 2024, is in **[PROJECT.md](PROJECT.md)**.

## Credits

Dhruv Punj, Manipal University Jaipur. Code is under the [MIT licence](LICENSE). Sample photos keep their own Creative Commons licences, listed in [PROJECT.md](PROJECT.md#photo-credits).
