# Affine-Image Propagation for Tight and Scalable ℓ2 Neural Network Verification

This is the official for the paper: Affine-Image Propagation for Tight and Scalable ℓ2 Neural Network Verification at NeurIPS 2027 by Hong-Ming Chiu\*, Haoyu Li\*, Huan Zhang, Richard Zhang (\*Equal Contribution).

SDP-CROWN verifies neural networks against ℓ2 perturbations by adding a semidefinite relaxation to bound propagation, in which the preactivations of each layer are tightened to a ball, whose radius is propagated through the network with the spectral norms of the weights. On Lipschitz-regularized networks this ball is tight. On networks without Lipschitz regularization it grows far beyond the set the preactivations can actually reach, so the bounds become overly conservative. This work extends SDP-CROWN with optimized slopes, and uses the affine image of each layer's input set to tighten the set over which the relaxation must hold. This overcomes the conservativeness of prior work on networks without Lipschitz regularization, and the bound combines with branch and bound naturally in the same way as β-CROWN.

On the five networks without Lipschitz regularization (1,000 test images in total):

- Without branch and bound, Affine-Image SDP-CROWN already beats the state-of-the-art branch-and-bound verifiers β-CROWN and BICCOS: it verifies 576 images, 3.6 times the 162 of β-CROWN and 3.3 times the 172 of BICCOS.
- With branch and bound it verifies 671 images: 2.5 times the 266 of the original SDP-CROWN, 4.1 times β-CROWN, 3.9 times BICCOS, and 86% of the 777 images that PGD cannot attack.
- Per network it verifies 1.8 to 5.4 times as many images as the original SDP-CROWN, 2.6 to 38.6 times as many as β-CROWN, and 2.5 to 27.6 times as many as BICCOS. The largest gap is on MNIST CNN-small ADV: 96.5%, against 33% for the original SDP-CROWN, 2.5% for β-CROWN and 3.5% for BICCOS.

On the nine Lipschitz-regularized networks it verifies 1,090 of 1,800 images, against 974 for the original SDP-CROWN, 337 for β-CROWN and 343 for BICCOS.

## Code

Affine-Image SDP-CROWN is implemented in the [α,β-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN) verifier. Install α,β-CROWN by following its [README](https://github.com/Verified-Intelligence/alpha-beta-CROWN). Our experiments were run with Python 3.11 and PyTorch 2.8.0. Affine-Image SDP-CROWN can then be run with any of the configs in `configs/`, one per network of Table 1:

```bash
cd alpha-beta-CROWN/complete_verifier
python abcrown.py --config $REPO/configs/mnist_cnn_small_nor.yaml
```

A config turns SDP-CROWN on by setting `solver.bound_prop_method: sdp-crown`, and sets its options under `solver.sdp-crown`. Its `mode` chooses the relaxation of the ReLU layers:

- `mode: affine-image` uses the affine-image relaxation on the ReLU layers listed in `affine_image_layers` (1 is the first ReLU layer from the input), and the ellipsoid relaxation on the others. The configs of the five networks without Lipschitz regularization use it on the first ReLU layer.
- `mode: ellipsoid` uses the ellipsoid relaxation on every ReLU layer, as the configs of the nine Lipschitz-regularized networks do.

`complete_verifier/arguments.py` of α,β-CROWN describes every option. Most of the implementation is in `auto_LiRPA/sdp/`.

## Reproducing results

All benchmarks were run on a single NVIDIA GeForce RTX 5090 GPU (32 GB). Please subsitute `$REPO` below with the actual path of this current repository. Affine-Image SDP-CROWN, β-CROWN and BICCOS run from `alpha-beta-CROWN/complete_verifier`, with one config per network of Table 1.

### Affine-Image SDP-CROWN

```bash
python abcrown.py --config $REPO/configs/mnist_mlp.yaml
python abcrown.py --config $REPO/configs/mnist_convsmall.yaml
python abcrown.py --config $REPO/configs/mnist_convlarge.yaml
python abcrown.py --config $REPO/configs/cifar10_cnn_a.yaml
python abcrown.py --config $REPO/configs/cifar10_cnn_b.yaml
python abcrown.py --config $REPO/configs/cifar10_cnn_c.yaml
python abcrown.py --config $REPO/configs/cifar10_convsmall.yaml
python abcrown.py --config $REPO/configs/cifar10_convdeep.yaml
python abcrown.py --config $REPO/configs/cifar10_convlarge.yaml
python abcrown.py --config $REPO/configs/mnist_cnn_small_nor.yaml
python abcrown.py --config $REPO/configs/mnist_cnn_small_adv.yaml
python abcrown.py --config $REPO/configs/cifar_cnn_small_nor.yaml
python abcrown.py --config $REPO/configs/cifar_cnn_a_adv.yaml
python abcrown.py --config $REPO/configs/cifar_cnn_a_adv4.yaml
```

### β-CROWN

```bash
python abcrown.py --config $REPO/baseline/beta_crown/mnist_mlp.yaml
python abcrown.py --config $REPO/baseline/beta_crown/mnist_convsmall.yaml
python abcrown.py --config $REPO/baseline/beta_crown/mnist_convlarge.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar10_cnn_a.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar10_cnn_b.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar10_cnn_c.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar10_convsmall.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar10_convdeep.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar10_convlarge.yaml
python abcrown.py --config $REPO/baseline/beta_crown/mnist_cnn_small_nor.yaml
python abcrown.py --config $REPO/baseline/beta_crown/mnist_cnn_small_adv.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar_cnn_small_nor.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar_cnn_a_adv.yaml
python abcrown.py --config $REPO/baseline/beta_crown/cifar_cnn_a_adv4.yaml
```

### BICCOS

```bash
python abcrown.py --config $REPO/baseline/biccos/mnist_mlp.yaml
python abcrown.py --config $REPO/baseline/biccos/mnist_convsmall.yaml
python abcrown.py --config $REPO/baseline/biccos/mnist_convlarge.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar10_cnn_a.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar10_cnn_b.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar10_cnn_c.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar10_convsmall.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar10_convdeep.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar10_convlarge.yaml
python abcrown.py --config $REPO/baseline/biccos/mnist_cnn_small_nor.yaml
python abcrown.py --config $REPO/baseline/biccos/mnist_cnn_small_adv.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar_cnn_small_nor.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar_cnn_a_adv.yaml
python abcrown.py --config $REPO/baseline/biccos/cifar_cnn_a_adv4.yaml
```

### Original SDP-CROWN

Download the code of the original SDP-CROWN, and apply our patch. For the networks with a large Lipschitz constant, it adds the extension of their Theorem C.1, which performs the relaxation over the intersection of the ℓ2 ball with the ℓ∞ CROWN preactivation box.

```bash
git clone https://github.com/Hong-Ming/SDP-CROWN.git
cd SDP-CROWN
git apply $REPO/baseline/sdp_crown/c1_box.patch
```

Then run each network from the `SDP-CROWN` directory: the nine Lipschitz-regularized networks with their `sdp_crown.py`, the five networks without Lipschitz regularization with `run_big_lipschitz.py`:

```bash
python sdp_crown.py --model mnist_mlp --radius 1.0
python sdp_crown.py --model mnist_convsmall --radius 0.3
python sdp_crown.py --model mnist_convlarge --radius 0.3
python sdp_crown.py --model cifar10_cnn_a --radius 24/255
python sdp_crown.py --model cifar10_cnn_b --radius 24/255
python sdp_crown.py --model cifar10_cnn_c --radius 24/255
python sdp_crown.py --model cifar10_convsmall --radius 24/255
python sdp_crown.py --model cifar10_convdeep --radius 24/255
python sdp_crown.py --model cifar10_convlarge --radius 8/255
python $REPO/baseline/sdp_crown/run_big_lipschitz.py --sdp-crown . --model mnist_cnn_small_nor
python $REPO/baseline/sdp_crown/run_big_lipschitz.py --sdp-crown . --model mnist_cnn_small_adv
python $REPO/baseline/sdp_crown/run_big_lipschitz.py --sdp-crown . --model cifar_cnn_small_nor
python $REPO/baseline/sdp_crown/run_big_lipschitz.py --sdp-crown . --model cifar_cnn_a_adv
python $REPO/baseline/sdp_crown/run_big_lipschitz.py --sdp-crown . --model cifar_cnn_a_adv4
```
