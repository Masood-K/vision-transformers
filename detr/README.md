# DETR: object detection with pretrained weights

[Open the inference notebook](detr-inference.ipynb). This adapts the [Facebook Research DETR demo](https://github.com/facebookresearch/detr/blob/colab/notebooks/detr_demo.ipynb), not DETR training from scratch. The adapted demo architecture is under the [Apache 2.0 license](LICENSE).

The default `SMOKE = True` checks the CPU inference pipeline using a generated image and random weights, with no network access. The plot is a wiring check, not a detection result.

## Run with pretrained weights

In a fresh Python 3.12 environment, install:

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install pillow matplotlib notebook
```

Open the notebook in that environment, set `SMOKE = False`, supply a local image through `IMAGE_PATH`, and run all cells. The notebook downloads the official demo checkpoint, checks its full SHA-256, and uses restricted, weights-only loading. The upstream checkpoint uses a legacy non-ZIP format. Newer PyTorch builds that reject this format in weights-only mode can still run the offline smoke check; use the pinned pair above for the pretrained demo rather than disabling restricted loading. No photo, checkpoint, or dataset is bundled.
