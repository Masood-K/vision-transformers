# Vision Transformers

Five PyTorch notebooks exploring attention for **image classification**, **object detection**, and **video classification**. Each model has its own folder, notebook, and run notes.

## Models, initialization, and evidence

| Model | Initialization | Result or verification |
| --- | --- | --- |
| [ViT](vision-transformer/README.md) | Trained from fresh weights on MNIST. | **98.16% after epoch 10** in the [saved notebook log](vision-transformer/Coding_ViT_architecture_using_pytorch_MNIST.ipynb). The run evaluated the official test split each epoch, so this is not an independent final benchmark. Also passed a new CPU one-step check. |
| [DeiT](deit/README.md) | Fresh transformer student distilled from a CNN teacher trained in the notebook. | Corrected notebook passed the offline CPU teacher/student check. No full MNIST result for the corrected notebook. |
| [Swin Transformer](swin/README.md) | Trains from fresh weights. | Corrected notebook passed CPU checks for windows, masks, and training. A previous version reported 95.6% on MNIST with a different evaluation setup; it is not a result for the corrected notebook. |
| [DETR](detr/README.md) | Uses the official pretrained checkpoint for object detection. The offline wiring check uses random weights. | [Two real-image inference examples](detr/README.md#real-image-inference-examples) retain extra predictions at the default threshold. Checkpoint loading and synthetic inference were also verified; no COCO benchmark is claimed. |
| [TimeSformer](timesformer/README.md) | Fresh weights by default, with optional ViT initialization for spatial layers only. | Verified CPU training and inference on four synthetic clips. No real-video dataset or held-out accuracy is available. |

## Run the notebooks

Start with the model's README. Where a notebook provides a smoke mode, use it for a quick offline check. The normal image-classification runs use MNIST, the pretrained DETR example needs its official checkpoint and a local image, and real video training needs your own frame folders.

The short checks confirm that the tested code paths run; they are not benchmarks, full training runs, or GPU validation. Historical numbers are listed separately from evidence for the current notebook versions. No datasets or checkpoints are bundled.

[Computer Vision: CNNs to Transformers](https://github.com/Masood-K/computer-vision-projects) · [GitHub profile](https://github.com/Masood-K)
