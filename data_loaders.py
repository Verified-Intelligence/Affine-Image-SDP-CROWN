import os

import numpy as np
import torch
import torchvision

import arguments

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _finalize_cifar_subset(X, labels, eps):
    """Normalize NHWC images in [0, 1]; returns X, labels, data_max, data_min, eps as NCHW."""
    mean = np.asarray(arguments.Config["data"]["mean"], dtype=np.float32).reshape(1, 1, 1, -1)
    std = np.asarray(arguments.Config["data"]["std"], dtype=np.float32).reshape(1, 1, 1, -1)

    X = (X - mean) / std
    X = torch.from_numpy(np.transpose(X, (0, 3, 1, 2)).astype(np.float32))
    labels = torch.from_numpy(labels.astype(np.int64))

    std_t = torch.tensor(arguments.Config["data"]["std"], dtype=torch.get_default_dtype())
    eps_t = torch.tensor(eps, dtype=torch.get_default_dtype())
    ret_eps = torch.reshape(eps_t / std_t, (1, -1, 1, 1))

    data_max = torch.tensor(
        (1.0 - mean.reshape(-1)) / std.reshape(-1),
        dtype=torch.get_default_dtype(),
    ).reshape(1, -1, 1, 1)
    data_min = torch.tensor(
        (0.0 - mean.reshape(-1)) / std.reshape(-1),
        dtype=torch.get_default_dtype(),
    ).reshape(1, -1, 1, 1)

    return X, labels, data_max, data_min, ret_eps


def cifar_sdp_l2_benchmark(spec):
    """The 200-image SDP CIFAR-10 subset; mean and std come from the config."""
    eps = spec["epsilon"]
    if eps is None:
        raise ValueError("You must specify an epsilon")
    path = os.path.join(DATA_ROOT, "cifar")
    X = np.load(os.path.join(path, "X_sdp.npy"))
    labels = np.load(os.path.join(path, "y_sdp.npy"))
    if X.ndim == 4 and X.shape[1] == 3:
        X = np.transpose(X, (0, 2, 3, 1))
    return _finalize_cifar_subset(X, labels, eps)


def cifar_torchvision_first200(spec):
    """The first 200 CIFAR-10 test images from torchvision (downloaded into data/torchvision on first
    use); mean and std come from the config."""
    eps = spec["epsilon"]
    if eps is None:
        raise ValueError("You must specify an epsilon")
    test = torchvision.datasets.CIFAR10(os.path.join(DATA_ROOT, "torchvision"), train=False, download=True)
    X = test.data[:200].astype(np.float32) / 255.0
    labels = np.asarray(test.targets[:200])
    return _finalize_cifar_subset(X, labels, eps)


def mnist_sdp_l2_benchmark(spec):
    """The 200-image SDP MNIST subset, unnormalized, so the radius passes through unchanged."""
    eps = spec["epsilon"]
    if eps is None:
        raise ValueError("You must specify an epsilon")
    path = os.path.join(DATA_ROOT, "mnist")
    X = np.load(os.path.join(path, "X_sdp.npy"))
    labels = np.load(os.path.join(path, "y_sdp.npy"))

    X = torch.from_numpy(np.transpose(X, (0, 3, 1, 2)).astype(np.float32))
    labels = torch.from_numpy(labels.astype(np.int64))

    eps_t = torch.tensor(eps, dtype=torch.get_default_dtype()).reshape(1, 1, 1, 1)
    data_max = torch.tensor(1.0).reshape(1, 1, 1, 1)
    data_min = torch.tensor(0.0).reshape(1, 1, 1, 1)
    return X, labels, data_max, data_min, eps_t
