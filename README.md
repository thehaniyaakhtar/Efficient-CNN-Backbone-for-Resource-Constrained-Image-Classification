# Efficient CNN building blocks

How much can a small network do? This project builds the ideas behind modern efficient CNNs
twice: first in plain NumPy, including the backward passes, then in PyTorch to compare them
on CIFAR-10.

**Built with:** Python, NumPy, PyTorch, torchvision

## The four networks

All have the same two-stage layout, so the difference is the block. Input is 32×32.

| Network | Idea | Parameters |
| --- | --- | ---: |
| MobileNet-style | Split a convolution into a per-channel step and a mixing step | **9,066** |
| Base | Convolution, batch normalisation, ReLU | 20,234 |
| Squeeze-and-Excitation | Learn how much each channel matters | 21,622 |
| Residual | Add the input back to the output, so gradients flow easily | 112,970 |

The MobileNet-style network has fewer than half the parameters of the base network and a
twelfth of the residual one.

## Run the comparison

```bash
pip install torch torchvision numpy
python source_code.py
```

This downloads CIFAR-10, trains each network for 5 epochs and prints its test accuracy. A
GPU is used if there is one.

## From scratch in NumPy

| File | What it covers |
| --- | --- |
| `phase1_draft.py` | Convolution forwards and backwards, ReLU, flattening |
| `phase2_draft.py` | Max and average pooling with gradients, a full CNN block |
| `phase3_draft.py` | Residual, depthwise separable, MobileNet and SE blocks |
| `phase4.py` | Global average pooling and spatial pyramid pooling |
| `phase5.py` | Patch embedding and positional encoding, the first steps of a Vision Transformer |
| `the_network.py` | The core NumPy layers together |

## Limits

These are small networks trained briefly, meant for comparing ideas rather than reaching top
accuracy.
