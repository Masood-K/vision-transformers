# DeiT-style distillation on MNIST

[Open the notebook](DeiT_MNIST.ipynb). The CNN teacher trains on MNIST before distillation and is frozen in evaluation mode. The transformer student learns from both digit labels and teacher predictions; its separate class and distillation heads are averaged for inference.

Install PyTorch, torchvision, and JupyterLab, then run all cells. For a small offline CPU test, set `DEIT_SMOKE=1` in the environment or set `SMOKE = True` in the first cell. The smoke path uses synthetic tensors. No historical accuracy is claimed for the corrected model.

Verified by executing every corrected notebook code cell in order using PyTorch 2.16.0 CPU: one short teacher and student epoch, finite logits and losses, an updated student, a frozen teacher, eight synthetic evaluation examples, and a zero KL term for matching distributions. Full MNIST training and CUDA were not part of this check.
