# Vision Transformers

Five PyTorch notebooks exploring attention for **image classification**, **object detection**, and **video classification**. Each model has its own folder, notebook, and run notes.

| Model | What it does | What was verified |
| --- | --- | --- |
| [ViT](vision-transformer/README.md) | Classifies MNIST digits using image patches and global attention. | One CPU optimizer step and inference on synthetic images. |
| [DeiT](deit/README.md) | Trains a small image Transformer with a teacher model. | Offline CPU teacher training, student distillation, and evaluation. |
| [Swin Transformer](swin/README.md) | Classifies MNIST using shifted attention windows and patch merging. | Offline CPU window and shape checks plus two optimizer steps. |
| [DETR](detr/README.md) | Predicts boxes and labels with a ResNet backbone and Transformer queries. | CPU inference with synthetic input and the official pretrained checkpoint, plus box and score checks. No COCO accuracy benchmark. |
| [TimeSformer](timesformer/README.md) | Classifies frame sequences with separate temporal and spatial attention. | CPU training and inference on a tiny synthetic frame-folder dataset; local ViT weight transfer. |

## Run the notebooks

Start with the model's README. Where a notebook provides a smoke mode, use it for a quick offline check. The normal image-classification runs use MNIST, the pretrained DETR example needs its official checkpoint and a local image, and real video training needs your own frame folders.

The short checks above confirm that the tested code paths run. They are not benchmarks, full training runs, or GPU validation. The original ViT run is kept in its notebook and labeled in its README. No datasets or checkpoints are bundled.

[Computer Vision: CNNs to Transformers](https://github.com/Masood-K/computer-vision-projects) · [GitHub profile](https://github.com/Masood-K)
