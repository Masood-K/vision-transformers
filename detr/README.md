# DETR: object detection with pretrained weights

[Open the inference notebook](detr-inference.ipynb). This adapts the [Facebook Research DETR demo](https://github.com/facebookresearch/detr/blob/colab/notebooks/detr_demo.ipynb), not DETR training from scratch. The adapted demo architecture is under the [Apache 2.0 license](LICENSE).

The default `SMOKE = True` checks the CPU inference pipeline using a generated image and random weights, with no network access. The plot is a wiring check, not a detection result.

## Run with pretrained weights

In a fresh Python 3.12 environment, install:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pillow matplotlib notebook
```

Open the notebook in that environment, set `SMOKE = False`, supply a local image through `IMAGE_PATH`, and run all cells. The notebook downloads the official demo checkpoint, checks its full SHA-256, and uses restricted, weights-only loading. The upstream checkpoint uses a legacy non-ZIP format. Newer PyTorch builds that reject this format in weights-only mode can still run the offline smoke check; use the pinned pair above for the pretrained demo rather than disabling restricted loading. Input photos are linked below; checkpoints and datasets are not bundled.

## Real-image inference examples

These are actual predictions from the published notebook’s DETR model, preprocessing, and **official pretrained demo checkpoint**, run on CPU with PyTorch 2.8 and torchvision 0.23. The visualization retains every box above the notebook’s 0.70 confidence threshold. These two examples illustrate behavior on individual photos; they are not a benchmark.

| Input | What the detector returned |
| --- | --- |
| [NASA astronaut photograph](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png) | One prominent person detection (0.998). It also returned a spurious mouse prediction (0.709). [See the annotated image](examples/astronaut-detections.jpg). |
| [Cameraman photograph](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/camera.png) | The main person was detected (0.988), along with another person prediction (0.747) and a handbag prediction (0.870). These extra boxes are left visible rather than treated as verified detections. [See the annotated image](examples/camera-detections.jpg). |

[![DETR output for an astronaut photograph showing a person box and an extra mouse prediction](examples/astronaut-detections.jpg)](examples/astronaut-detections.jpg)

Source images: [scikit-image sample-data credits](https://scikit-image.org/docs/stable/api/skimage.data.html). Astronaut photo: NASA (public domain). Cameraman photo: Lav Varshney (CC0). The bounding boxes and labels are model outputs.
