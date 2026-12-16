# Two-stage Swin Transformer on MNIST

[Open the notebook](swin-mnist.ipynb). This educational implementation uses shifted-window attention on a 14 × 14 patch grid, then merges patches and uses unshifted attention on a single 7 × 7 window. A single window does not need a cyclic shift.

## Run

Install PyTorch, torchvision, and JupyterLab in a Python environment:

```bash
python -m pip install torch torchvision jupyterlab
jupyter lab
```

Open the notebook and run its cells in order. The normal path downloads MNIST, trains on 55,000 examples, validates on the other 5,000 training examples, and evaluates the official test split once at the end. CUDA is optional.

For the offline CPU check, set `SWIN_SMOKE=1` before starting JupyterLab, or add `%env SWIN_SMOKE=1` as a first notebook cell. It uses synthetic data and checks window round-tripping, shifted attention masks, patch-merging shape, finite gradients, and training/evaluation. There is no dataset download in this mode.

## Verification

The corrected notebook passed an ordered execution of all code cells with PyTorch 2.16.0+cpu in smoke mode. The test completed two optimizer steps and reported a finite mean loss of 2.3663. Synthetic accuracy is not a benchmark. The original revision reported 95.6% on MNIST; that run used a different evaluation setup and was not repeated for this revision. Full MNIST training and CUDA were not tested.
