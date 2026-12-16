# TimeSformer-style video classification

This PyTorch notebook implements a simplified divided-attention video classifier. It first lets each spatial patch attend to the same patch position over time, then lets patches attend within each frame. It combines the per-frame class-token updates into one video prediction.

[Open the TimeSformer notebook](timesformer_scratch.ipynb)

## Run the offline check

Install the dependencies into a Python environment, then launch Jupyter:

```bash
python -m pip install torch numpy pillow jupyterlab
jupyter lab
```

Open the notebook and run its cells in order. With no dataset environment variable, it creates and cleans up a temporary dataset of four short synthetic clips, takes two optimizer steps on CPU, and runs an inference check. No real video data, GPU, pretrained weights or network connection is needed for the notebook after dependencies are installed.

## Run on your own video frames

Extract frames into folders named by class and clip:

```text
frames/
  class-a/clip-01/0001.jpg
  class-a/clip-01/0002.jpg
  class-b/clip-01/0001.jpg
```

Use at least two classes with one or more nonempty clips each. Frame names must sort in temporal order. Set `TIMESFORMER_DATA_DIR` to the root frame folder before starting Jupyter, or set it in the notebook's configuration cell. The full model uses eight frames per clip and may be slow on CPU. It reports training loss; it does not calculate held-out accuracy.

By default no pretrained weights are used. To optionally initialize the spatial layers from ImageNet ViT, install `timm` and set `TIMESFORMER_PRETRAINED=1`. That mode downloads the compatible `vit_base_patch16_224` weights; temporal attention and the classifier remain freshly initialized.

## Verification

The default notebook cells were run in order on CPU. The check covered the frame-folder loader (including clips shorter than the requested length), training, finite loss (0.9116 on the synthetic fixture), updated weights, and finite per-video logits. The optional spatial-copy function was also checked with a small, locally initialized timm ViT: spatial weights matched and temporal-attention and classifier weights were unchanged. The original upload did not include the real video dataset. Full training, CUDA, and online download of the optional pretrained weights were not verified.
