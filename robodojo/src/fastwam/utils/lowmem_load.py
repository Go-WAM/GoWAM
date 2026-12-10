"""Load modules on the target device and memory-map checkpoint tensors."""
from contextlib import contextmanager

import torch

import fastwam.models.wan22.helpers.io as _wan_io


def _load_bin_mmap(file_path, torch_dtype=None, device="cpu"):
    state_dict = torch.load(file_path, map_location=device, weights_only=True, mmap=True)
    for wrapper in ("state_dict", "module", "model_state"):
        if len(state_dict) == 1 and wrapper in state_dict:
            state_dict = state_dict[wrapper]
    if torch_dtype is not None:
        state_dict = {k: (v.to(torch_dtype) if isinstance(v, torch.Tensor) else v) for k, v in state_dict.items()}
    return state_dict


@contextmanager
def lowmem_loading(device):
    original = _wan_io.load_state_dict_from_bin
    _wan_io.load_state_dict_from_bin = _load_bin_mmap  # resolved at call time by load_state_dict
    try:
        with torch.device(device):
            yield
    finally:
        _wan_io.load_state_dict_from_bin = original
