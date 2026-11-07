import argparse
import os
import sys
import time
import types
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]

NETWORKS = (
    'mnist_cnn_small_nor',
    'mnist_cnn_small_adv',
    'cifar_cnn_small_nor',
    'cifar_cnn_a_adv',
    'cifar_cnn_a_adv4',
)

# The options with the extension of Theorem C.1 switched on.
SDP_CROWN_OPTIONS = {
    'iteration': 300,
    'lr_alpha': 0.5,
    'early_stop_patience': 20,
    'fix_interm_bounds': False,
    'enable_opt_interm_bounds': True,
    'enable_SDP_crown': True,
    'lr_lambda': 0.05,
    'enable_SDP_box': True,
    'lr_tau': 0.05,
    'SDP_lam_in_rho_units': True,
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sdp-crown', required=True, help='checkout of SDP-CROWN with c1_box.patch applied')
    parser.add_argument('--model', required=True, choices=NETWORKS)
    parser.add_argument('--start', type=int, default=0, help='first image')
    parser.add_argument('--end', type=int, default=200, help='one past the last image')
    return parser.parse_args()


def quoted(text):
    """The name inside Customized("file", "name", ...)."""
    return text.split('"')[3]


def specification(label, classes, device):
    """One row per other class: the logit of the label minus the logit of that class."""
    C = torch.zeros(1, classes - 1, classes, device=device)
    for row, k in enumerate(k for k in range(classes) if k != label):
        C[0, row, label], C[0, row, k] = 1, -1
    return C


args = parse_args()
checkout = os.path.abspath(args.sdp_crown)
sys.path.insert(0, checkout)

import auto_LiRPA
from auto_LiRPA import BoundedModule, BoundedTensor
from auto_LiRPA.optimized_bounds import default_optimize_bound_args
from auto_LiRPA.perturbations import PerturbationLpNorm

if not auto_LiRPA.__file__.startswith(checkout):
    sys.exit(f'auto_LiRPA was imported from {auto_LiRPA.__file__}, not from {checkout}.')
if 'enable_SDP_box' not in default_optimize_bound_args:
    sys.exit(f'{checkout} does not have c1_box.patch applied.')

config = yaml.safe_load(open(REPO / 'baseline' / 'beta_crown' / f'{args.model}.yaml'))
sys.modules['arguments'] = types.SimpleNamespace(
    Config=dict(data=config['data'], specification=config['specification']))
sys.path.insert(0, str(REPO))

import data_loaders
import networks

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = getattr(networks, quoted(config['model']['name']))()
model_path = config['model']['path'].replace('${CONFIG_PATH}', str(REPO / 'baseline' / 'beta_crown'))
state = torch.load(model_path, map_location='cpu', weights_only=False)
model.load_state_dict(state.get('state_dict', state) if isinstance(state, dict) else state)
model = model.to(device).eval()

load_data = getattr(data_loaders, quoted(config['data']['dataset']))
X, labels, _, _, eps = load_data(config['specification'])
radius = torch.as_tensor(eps).flatten()[0].item()
print(f'net {args.model} device {device} radius {radius}', flush=True)

for idx in range(args.start, args.end):
    print(f'idx: {idx}, vnnlib ID: {idx}', flush=True)
    image, label = X[idx:idx + 1].to(device), labels[idx:idx + 1].to(device)

    with torch.no_grad():
        output = model(image)
    if output.argmax(1).item() != label.item():
        # Skips misclassified images and counts them as failures.
        print('Result: unsafe-pgd in 0.0000 seconds', flush=True)
        continue

    C = specification(label.item(), output.shape[-1], device)

    # The input box [0, 1] on MNIST, as in their sdp_crown.py.
    if 'mnist' in args.model:
        x_L, x_U = torch.zeros_like(image), torch.ones_like(image)
    else:
        x_L, x_U = None, None
    bounded = BoundedTensor(image, PerturbationLpNorm(norm=2.0, eps=radius, x_L=x_L, x_U=x_U))
    lirpa = BoundedModule(model, bounded, device=image.device, verbose=0)
    lirpa.set_bound_opts({'optimize_bound_args': dict(SDP_CROWN_OPTIONS)})

    start = time.time()
    try:
        lb, _ = lirpa.compute_bounds(x=(bounded,), method='CROWN-Optimized', C=C,
                                     bound_lower=True, bound_upper=False)
    except RuntimeError as error:
        # TorchScript reports running out of memory as a plain RuntimeError.
        if 'out of memory' not in str(error):
            raise
        print(f'Result: out-of-memory in {time.time() - start:.4f} seconds', flush=True)
        del lirpa, bounded
        torch.cuda.empty_cache()
        continue
    elapsed = time.time() - start

    values = lb.flatten().tolist()
    status = 'safe-incomplete' if min(values) >= 0 else 'unknown'
    print('initial sdp-crown bounds (first 10 items):', values, flush=True)
    print(f'Result: {status} in {elapsed:.4f} seconds', flush=True)

    del lirpa, bounded, lb
    torch.cuda.empty_cache()
