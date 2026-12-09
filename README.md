# Affine-Image Propagation for Tight and Scalable Neural Network Verification

This is the official code for the paper: [Affine-Image Propagation for Tight and Scalable Neural Network Verification](https://arxiv.org/pdf/2611.26978) at NeurIPS 2026 by Hong-Ming Chiu\*, Haoyu Li\*, Huan Zhang, Richard Zhang (\*Equal Contribution).

Bound propagation methods are highly effective for certifying neural networks against ℓ∞ adversaries, but tight and scalable verification against ℓ2 adversaries remains a significant open challenge. Existing methods incur geometric loss by enclosing preactivation sets in elementwise intervals or axis-aligned ellipsoids, and functional loss by restricting the linear bounds constructed over those domains. As a result, tight ℓ2 verification is currently restricted to Lipschitz-regularized networks, where these approximations are accurate. Affine-Image SDP-CROWN is a bound propagation method that better approximates the preactivation domains using affine-image constraints, and jointly optimizes the linear bounds to adapt to the resulting domains. The method preserves the bound propagation recursion, and can be combined with branch and bound.

On the five MNIST and CIFAR-10 networks without Lipschitz regularization, Affine-Image SDP-CROWN improves verified accuracy over the state-of-the-art methods by 17 to 57.5 percentage points. With branch and bound, the improvements grow to between 27 and 63.5 percentage points.

## Code

Affine-Image SDP-CROWN is implemented in the [α,β-CROWN](https://github.com/Verified-Intelligence/alpha-beta-CROWN) verifier. Install α,β-CROWN by following its [README](https://github.com/Verified-Intelligence/alpha-beta-CROWN), which sets up Python 3.11 and PyTorch 2.11. Affine-Image SDP-CROWN can then be run with any of the configs in `configs/`, one per network of Table 1:

```bash
cd alpha-beta-CROWN/complete_verifier
python abcrown.py --config $REPO/configs/mnist_cnn_small_nor.yaml
```

A config turns SDP-CROWN on by setting `solver.bound_prop_method: sdp-crown`, and sets its options under `solver.sdp-crown`. Its `mode` chooses the relaxation of the ReLU layers:

- `mode: affine-image` uses the affine-image relaxation on the ReLU layers listed in `affine_image_layers` (1 is the first ReLU layer from the input), and the ellipsoid relaxation on the others. The configs of the five networks without Lipschitz regularization use it on the first ReLU layer.
- `mode: ellipsoid` uses the ellipsoid relaxation on every ReLU layer, as the configs of the nine Lipschitz-regularized networks do.

`complete_verifier/arguments.py` of α,β-CROWN describes every option. Most of the implementation is in `auto_LiRPA/sdp/`.

## Reproducing results

All benchmarks were run on a single NVIDIA GeForce RTX 5090 GPU (32 GB). Please substitute `$REPO` below with the actual path of this current repository. Affine-Image SDP-CROWN, β-CROWN and BICCOS run from `alpha-beta-CROWN/complete_verifier`, with one config per network of Table 1.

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

Then run each network from the `SDP-CROWN` directory, in the α,β-CROWN environment installed above: the nine Lipschitz-regularized networks with their `sdp_crown.py`, the five networks without Lipschitz regularization with `run_big_lipschitz.py`:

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
