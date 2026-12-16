# Vision Transformer on MNIST

[Open the ViT notebook](Coding_ViT_architecture_using_pytorch_MNIST.ipynb). The model turns a digit image into patches and uses a Transformer encoder and classification head to predict one of ten digits.

Run the notebook with Python, PyTorch, torchvision, and Matplotlib. The notebook downloads MNIST through torchvision and supports CPU or CUDA.

- **New code check:** The unchanged model completed a CPU forward pass, backpropagation, one optimizer step, and an evaluation pass on a synthetic batch. Logits and gradients were finite.
- **Original result:** The saved notebook log reports 98.16% on MNIST's test split after 10 epochs. The notebook checks that split each epoch, so this is not an independent final benchmark. Full training was not repeated for this release.
