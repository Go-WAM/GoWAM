"""GoWAM RoboDojo policy with T-shape RGB observations and EE16 actions."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate

FASTWAM_ROOT = Path(os.environ["GOWAM_ROBODOJO_ROOT"]).resolve()
for _p in (FASTWAM_ROOT, FASTWAM_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_STATE_KEYS = (("left_ee_pose", 7), ("left_ee_joint_state", 1),
               ("right_ee_pose", 7), ("right_ee_joint_state", 1))


def _as_bool(v: Any) -> bool:
    return v if isinstance(v, bool) else str(v).strip().lower() in {"1", "true", "yes", "y"}


def _none_like(v: Any) -> bool:
    return v is None or (isinstance(v, str) and v.strip().lower() in {"", "none", "null"})


def _instruction(obs: dict, fallback: str) -> str:
    value = obs.get("instruction", obs.get("task_instruction"))
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if hasattr(value, "item"):
        value = value.item()
    text = "" if value is None else str(value).strip()
    return text or fallback


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        import torch
        from omegaconf import OmegaConf

        self.cfg_in = dict(model_cfg)
        if self.cfg_in.get("action_type", "ee") != "ee":
            raise ValueError("This policy is trained on absolute EE16; action_type must be 'ee'.")
        self.replan_steps = int(self.cfg_in.get("replan_steps") or 24)
        self.num_inference_steps = int(self.cfg_in.get("num_inference_steps") or 10)
        self.sigma_shift = None if _none_like(self.cfg_in.get("sigma_shift")) else float(self.cfg_in["sigma_shift"])
        self.seed = int(self.cfg_in.get("seed") or 0)
        self.default_instruction = str(self.cfg_in.get("default_instruction") or "")
        self.allow_dummy = _as_bool(self.cfg_in.get("allow_dummy_policy", False))
        self._obs = {}
        self._calls = 0
        if self.allow_dummy:
            print("[GoWAM] allow_dummy_policy=true: holding the current pose (wiring test only).")
            return

        run_dir = Path(str(self.cfg_in["run_dir"])).resolve()
        weights = self.cfg_in.get("checkpoint_path") or run_dir / "model.pt"
        if _none_like(weights):
            cands = sorted((run_dir / "checkpoints/weights").glob("step_*.pt"))
            if not cands:
                raise FileNotFoundError(f"no weights under {run_dir}/checkpoints/weights")
            weights = cands[-1]
        stats_path = self.cfg_in.get("dataset_stats_path")
        stats_path = run_dir / "dataset_stats.json" if _none_like(stats_path) else Path(stats_path)
        cfg = OmegaConf.load(FASTWAM_ROOT / "configs/train.yaml")
        cfg.model.skip_dit_load_from_pretrain = True
        cfg.model.action_dit_pretrained_path = None
        cfg.model.load_text_encoder = True
        cfg.model.redirect_common_files = False

        from hydra.utils import instantiate
        from fastwam.datasets.lerobot.robodojo_tshape import TSHAPE_HW, compose_tshape
        from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
        from fastwam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        from fastwam.utils.lowmem_load import lowmem_loading

        if list(cfg.data.train.video_size) != list(TSHAPE_HW) or cfg.data.train.concat_multi_camera != "robodojo_tshape":
            raise ValueError("run config is not the RoboDojo T-shape recipe")
        self.torch = torch
        self.compose_tshape = compose_tshape
        self.prompt_template = DEFAULT_PROMPT
        self.device = str(self.cfg_in.get("device") or "cuda:0")
        with lowmem_loading(self.device):
            self.model = instantiate(cfg.model, model_dtype=torch.bfloat16, device=self.device)
        self.model.load_checkpoint(str(weights))
        self.model = self.model.to(self.device).eval()
        self.processor = instantiate(cfg.data.train.processor).eval()
        self.processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(stats_path)))
        self.action_horizon = int(cfg.data.train.num_frames) - 1
        self.cache_dir = Path(str(cfg.data.train.text_embedding_cache_dir))
        self.context_len = int(cfg.data.train.context_len)
        self._contexts = {}
        print(f"[GoWAM] weights={weights} stats={stats_path} horizon={self.action_horizon} "
              f"replan={self.replan_steps} steps={self.num_inference_steps} sigma_shift={self.sigma_shift}")

    # ------------------------------------------------------------ inputs
    def _context(self, instruction: str):
        prompt = self.prompt_template.format(task=instruction)
        if prompt in self._contexts:
            return self._contexts[prompt]
        torch = self.torch
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{digest}.t5_len{self.context_len}.wan22ti2v5b.pt"
        if path.exists():
            payload = torch.load(path, map_location="cpu")
            context, mask = payload["context"].clone(), payload["mask"].bool()
            context[~mask] = 0.0  # identical to the training loader
            mask = torch.ones_like(mask)
            source = "cache"
        else:
            with torch.no_grad():
                context, mask = self.model.encode_prompt(prompt)
            context, mask = context[0].cpu(), mask[0].cpu()
            source = "t5"
        self._contexts[prompt] = (context, mask)
        print(f"[GoWAM] prompt context from {source}: {prompt!r}")
        return context, mask

    def _image(self, obs: dict):
        torch = self.torch
        cams = []
        for name in _CAMERAS:
            rgb = np.asarray(obs["vision"][name]["color"])
            if rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"{name}: expected HxWx3 RGB, got {rgb.shape}")
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            cams.append(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0)
        return self.compose_tshape(*cams) * 2.0 - 1.0  # [3, 256, 416]

    def _proprio(self, obs: dict):
        torch = self.torch
        parts = []
        for key, dim in _STATE_KEYS:
            v = np.asarray(obs["state"][key], dtype=np.float32).reshape(-1)
            if v.shape != (dim,) or not np.isfinite(v).all():
                raise ValueError(f"state/{key}: expected finite ({dim},), got {v.shape}")
            parts.append(v)
        state = torch.from_numpy(np.concatenate(parts))[None]  # [1, 16]
        batch = {"state": {"default": state}}
        batch = self.processor.action_state_transform(batch)
        batch = self.processor.normalizer.forward(batch)
        batch = self.processor.action_state_merger.forward(batch)  # same chain as the training loader
        return batch["state"][0]  # [16], as smoke/training pass sample["proprio"][0]

    # ----------------------------------------------------------- outputs
    def _hold(self, obs: dict):
        pose = {k: np.asarray(obs["state"][k], dtype=np.float32) for k, _ in _STATE_KEYS}
        return [dict(pose) for _ in range(self.replan_steps)]

    def _to_env(self, chunk: np.ndarray):
        chunk = np.asarray(chunk, dtype=np.float64)[: self.replan_steps].copy()
        for s in (3, 11):
            n = np.linalg.norm(chunk[:, s:s + 4], axis=1, keepdims=True)
            if np.any(n < 1e-6):
                raise ValueError("predicted quaternion has ~zero norm")
            chunk[:, s:s + 4] /= n
        chunk[:, [7, 15]] = np.clip(chunk[:, [7, 15]], 0.0, 1.0)
        chunk = chunk.astype(np.float32)
        return [dict(left_ee_pose=r[0:7], left_ee_joint_state=r[7:8],
                     right_ee_pose=r[8:15], right_ee_joint_state=r[15:16]) for r in chunk]

    def _infer(self, obs: dict):
        if self.allow_dummy:
            return self._hold(obs)
        torch = self.torch
        context, mask = self._context(_instruction(obs, self.default_instruction))
        with torch.no_grad():
            out = self.model.infer_action(
                prompt=None, input_image=self._image(obs), action_horizon=self.action_horizon,
                proprio=self._proprio(obs), context=context, context_mask=mask,
                num_inference_steps=self.num_inference_steps, sigma_shift=self.sigma_shift,
                seed=self.seed + self._calls)
        self._calls += 1
        norm = self.processor.normalizer.normalizers["action"]["default"]
        action = norm.backward(out["action"].to(torch.float32)[None])[0].numpy()  # [32, 16]
        if action.shape != (self.action_horizon, 16) or not np.isfinite(action).all():
            raise ValueError(f"bad action chunk {action.shape}")
        return self._to_env(action)

    # ------------------------------------------------- XPolicyLab interface
    def update_obs(self, obs):
        self._obs[0] = obs

    def update_obs_batch(self, obs_list):
        if not obs_list:
            raise ValueError("update_obs_batch received an empty list")
        for obs in obs_list:
            self._obs[int(obs["env_idx"])] = obs

    def get_action(self):
        if 0 not in self._obs:
            raise ValueError("call update_obs() before get_action()")
        return self._infer(self._obs[0])

    def get_action_batch(self, env_idx_list=None):
        idx = list(self._obs) if env_idx_list is None else [int(i) for i in env_idx_list]
        return [self._infer(self._obs[i]) for i in idx]

    def reset(self):
        self._obs = {}
        self._calls = 0
