import hashlib
import os
from typing import Optional
import time
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .subtask_instruction import condition_prompt, SubtaskConditionDropout
from .robodojo_tshape import compose_tshape, TSHAPE_HW
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from fastwam.utils.logging_config import get_logger
from fastwam.utils import misc, pytorch_utils
from accelerate import PartialState
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", "robodojo_tshape", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        subtask_video_sampling: Optional[dict] = None,
        subtask_instruction: Optional[dict] = None,
        history_context: Optional[dict] = None,
        history_text: Optional[dict] = None,
        self_distill_null_context: bool = False,
    ):
        # Stage-2 subtask history context (training only). Inference never
        # receives it, which is exactly the dropped-history state.
        self.history_enabled = history_context is not None
        exclude_episodes = None
        if self.history_enabled:
            history_context = dict(history_context)
            if subtask_video_sampling is None:
                raise ValueError("history_context requires subtask_video_sampling")
            self.history_slots = int(history_context["slots"])
            exclude_episodes = [int(e) for e in history_context.get("exclude_episodes", [])]
            subtask_video_sampling = dict(subtask_video_sampling, history_slots=self.history_slots)
            # Separate private RNG stream: never shifts the subtask
            # instruction dropout draws.
            self.history_dropout = SubtaskConditionDropout(
                probability=float(history_context["probability"]), seed=int(history_context["seed"]))
        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=OmegaConf.to_container(shape_meta, resolve=True),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
            subtask_video_sampling=subtask_video_sampling,
            exclude_episodes=exclude_episodes,
        )
        if self.history_enabled:
            samplers = [d.subtask_video_sampler for d in self.lerobot_dataset.multi_dataset._datasets]
            if len(samplers) != 1 or samplers[0] is None:
                raise ValueError("history_context expects exactly one annotated dataset")
            # RoboDojo: no episode is excluded; episodes with more completed
            # subtasks than slots keep the newest ones (SubtaskVideoSampler).
            if exclude_episodes:
                raise ValueError(f"RoboDojo history keeps every episode, got exclude_episodes={exclude_episodes}")
            over_limit = sorted(ep for ep in samplers[0].ends
                                if samplers[0].max_history_subgoals(ep) > self.history_slots)
            logger.info("Stage-2 history: slots=%d episodes_windowed_to_newest=%d train_frames=%d",
                        self.history_slots, len(over_limit), len(self.lerobot_dataset))
    
        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        
        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.subtask_instruction_enabled = subtask_instruction is not None
        self.is_training_set = is_training_set
        if self.subtask_instruction_enabled:
            if subtask_video_sampling is None or override_instruction is not None:
                raise ValueError('Subtask language requires segment sampling and no debug instruction override')
            self.subtask_condition_dropout = SubtaskConditionDropout(**dict(subtask_instruction))
        # Stage-2 text history ("Completed subtasks: ..."), training only. Its
        # own private RNG stream, independent of the subtask-instruction and
        # image-history dropouts (whose draws are therefore unchanged).
        self.history_text_enabled = history_text is not None
        if self.history_text_enabled:
            if not self.subtask_instruction_enabled:
                raise ValueError('history_text requires subtask_instruction')
            self.history_text_dropout = SubtaskConditionDropout(**dict(history_text))
        # Self-distillation: also return the text context of the "null memory"
        # pass = the same prompt without the "Completed subtasks" clause (the
        # subtask instruction draw is shared), i.e. no image memory and no text
        # history, as at inference.
        self.self_distill_null_context = bool(self_distill_null_context)
        if self.self_distill_null_context and not self.history_text_enabled:
            raise ValueError('self_distill_null_context requires history_text')

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(processor)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)
        
    def __len__(self):
        return len(self.lerobot_dataset)

    def _get(self, idx, use_subtask=None, use_history=None, use_history_text=None):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))
        
        image_is_pad = sample["image_is_pad"]
        video_source = sample.get("video_source", None)
        video_time = sample.get("video_time", None)

        video = sample["pixel_values"]  # [T, C, H, W] or [num_cameras, T, C, H, W]
        num_cameras = 1
        if video.ndim == 5:
            video = video[:, self.video_sample_indices, :, :, :] # [num_cameras, T_video, C, H, W]
            num_cameras, T_video, C, H, W = video.shape
        else:
            assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
            video = video[self.video_sample_indices, :, :, :] # [T_video, C, H, W]
            T_video, C, H, W = video.shape
        image_is_pad = image_is_pad[self.video_sample_indices]
        if video_source is not None:
            video_source = video_source[self.video_sample_indices].to(torch.bool)
        if video_time is not None:
            video_time = video_time[self.video_sample_indices].to(torch.float32)

        video = video.view(num_cameras, T_video, C, H, W)  # [num_cameras, T_video, C, H, W]
        video = self._cameras_to_model_frames(video)  # [C, T_video, H, W], range [-1, 1]

        history_video = None
        history_keep = False
        if self.history_enabled:
            history_valid = sample["history_valid"].to(torch.bool)
            history_video = self._cameras_to_model_frames(sample["history_pixel_values"])
            if history_video.shape[1] != 1 + self.history_slots or history_valid.shape != (1 + self.history_slots,):
                raise ValueError(f"history shape mismatch: {tuple(history_video.shape)} / {tuple(history_valid.shape)}")
            # Blank slots are literal zero in the normalized [-1, 1] VAE input.
            history_video[:, ~history_valid] = 0.0
            # Evaluation (task-only) samples never carry history.
            history_keep = self.is_training_set and (self.history_dropout.keep()
                if use_history is None else bool(use_history))
            if not history_keep:
                history_video = torch.zeros_like(history_video)

        # Proxy (from lerobot): 
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        if video.shape[1] <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got shape {tuple(video.shape)}")
        if action.shape[0] % (video.shape[1] - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {video.shape[1] - 1}"
            )

        task = sample["instruction"]
        
        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)
        subtask_used = False
        if self.subtask_instruction_enabled:
            description = sample['current_subtask_description']
            # Evaluation explicitly requests False, even when val_ds == train_ds.
            subtask_used = self.is_training_set and (self.subtask_condition_dropout.keep()
                if use_subtask is None else bool(use_subtask))
            history_text_used = False
            completed = None
            if self.history_text_enabled:
                # Drawn after the subtask draw, from its own stream.
                history_text_used = self.is_training_set and (self.history_text_dropout.keep()
                    if use_history_text is None else bool(use_history_text))
                if history_text_used:
                    completed = sample['completed_subtask_descriptions']
            instruction = condition_prompt(task, description if subtask_used else None, completed)
            instruction_null = condition_prompt(task, description if subtask_used else None, None)

        context, context_mask = self._get_cached_text_context(instruction)
        # NOTE: to keep consistent with wan2.2's behavior
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)
        context_null = None
        if self.self_distill_null_context and self.is_training_set:
            context_null, mask_null = self._get_cached_text_context(instruction_null)
            context_null[~mask_null] = 0.0
        
        data = {
            "video": video,
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if self.subtask_instruction_enabled:
            data['subtask_condition_used'] = subtask_used
        if self.history_text_enabled:
            data['history_text_used'] = history_text_used
        if context_null is not None:
            data["context_null"] = context_null
        if video_source is not None:
            data["video_source"] = video_source
        if video_time is not None:
            data["video_time"] = video_time
        if self.history_enabled:
            data["history_video"] = history_video
            data["history_used"] = history_keep
            data["history_order"] = sample["history_order"].to(torch.long)
        return data

    def _cameras_to_model_frames(self, video):
        """[num_cameras, T, C, H, W] in [0, 1] -> [C, T, H', W'] in [-1, 1]."""
        num_cameras = video.shape[0]
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 256, 320]
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )  # [T_video, C, 128, 160]
            bottom = torch.cat([cam_left, cam_right], dim=-1)  # [T_video, C, 128, 320]
            video = torch.cat([cam_top, bottom], dim=-2)  # [T_video, C, 384, 320]
        elif self.concat_multi_camera == "robodojo_tshape":
            if num_cameras != 3:
                raise ValueError(f"`robodojo_tshape` requires exactly 3 cameras, got {num_cameras}")
            if list(self.video_size) != list(TSHAPE_HW):
                raise ValueError(f"`robodojo_tshape` requires video_size {list(TSHAPE_HW)}, got {self.video_size}")
            video = compose_tshape(video[0], video[1], video[2])  # [T_video, C, 256, 416]
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)  # [T_video, C, H, num_cameras*W]
            elif self.concat_multi_camera == "vertical":
                video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)  # [T_video, C, num_cameras*H, W]
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)  # [T_video, C, H, W]

        # final resize and normalization
        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)  # [T_video, C, H, W]

        return video.permute(1, 0, 2, 3) # [C, T_video, H, W], range [-1, 1]

    def get_task_only_sample(self, idx):
        return self._get(idx, use_subtask=False, use_history=False, use_history_text=False)

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        return context, context_mask

    def __getitem__(self, idx):
        if self.subtask_instruction_enabled:
            # A missing annotation/cache must abort; never substitute another sample.
            return self._get(idx)
        try:
            data = self._get(idx)
        except Exception as e:
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            # trace back
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return data
