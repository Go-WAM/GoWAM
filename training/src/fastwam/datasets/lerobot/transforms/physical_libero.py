"""Runtime adapter for the OpenVLA/OpenPI LeRobot LIBERO package.

The source dataset is read-only.  This transform converts only the action
gripper convention into FastWAM's canonical convention.  Its state is already
stored as EEF XYZ + axis-angle + two Panda gripper qpos values, so state order
is deliberately preserved.
"""

from __future__ import annotations

from typing import Any, Dict

import torch


class PhysicalLiberoTransform:
    """Convert physical-intelligence-libero values to FastWAM values in memory."""

    def __init__(self, action_key: str = "default", state_key: str = "default"):
        self.action_key = action_key
        self.state_key = state_key

    def forward(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        if "state" in batch:
            state = batch["state"][self.state_key]
            if state.shape[-1] != 8:
                raise ValueError(f"physical LIBERO state must have 8 dimensions, got {state.shape}")
            if not torch.isfinite(state).all():
                raise ValueError("physical LIBERO state contains non-finite values")

        if "action" in batch:
            action = batch["action"][self.action_key]
            if action.shape[-1] != 7:
                raise ValueError(f"physical LIBERO action must have 7 dimensions, got {action.shape}")
            if not torch.isfinite(action).all():
                raise ValueError("physical LIBERO action contains non-finite values")
            converted = action.clone()
            # OpenVLA LIBERO stores -1=open, +1=close.  FastWAM's canonical
            # release data stores 1=open, 0=close.  Match the official OpenVLA
            # clip-and-invert operation for possible boundary noise.
            converted[..., -1] = 1.0 - action[..., -1].clamp(0.0, 1.0)
            batch["action"][self.action_key] = converted
        return batch

    def backward(self, batch: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, Dict[str, torch.Tensor]]:
        if "action" in batch and self.action_key in batch["action"]:
            action = batch["action"][self.action_key]
            converted = action.clone()
            converted[..., -1] = 1.0 - 2.0 * action[..., -1].clamp(0.0, 1.0)
            batch["action"][self.action_key] = converted
        return batch

