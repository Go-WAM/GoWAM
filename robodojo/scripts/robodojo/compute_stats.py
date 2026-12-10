"""Compute normalization statistics from the configured RoboDojo training view."""
import argparse
import hashlib
import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from fastwam.datasets.lerobot.base_lerobot_dataset import BaseLerobotDataset
from fastwam.datasets.lerobot.utils.normalizer import save_dataset_stats_to_json

def training_config():
    config_dir = str(Path(__file__).resolve().parents[2] / "configs")
    with initialize_config_dir(config_dir=config_dir, version_base="1.3"):
        return compose(config_name="train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = training_config()
    d = cfg.data.train
    ds = BaseLerobotDataset(
        dataset_dirs=list(d.dataset_dirs),
        shape_meta=OmegaConf.to_container(d.shape_meta, resolve=True),
        obs_size=d.num_frames, action_size=d.num_frames - 1,
        val_set_proportion=d.val_set_proportion, is_training_set=True,
        global_sample_stride=d.global_sample_stride,
    )
    processor = instantiate(d.processor)
    stats = ds.get_dataset_stats(processor)
    out = Path(args.out)
    save_dataset_stats_to_json(stats, str(out))
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    s = json.loads(out.read_text())
    print(json.dumps(dict(path=str(out), sha256=digest, num_episodes=s["num_episodes"],
                          num_transition=s["num_transition"],
                          action_mean=s["action"]["default"]["global_mean"],
                          action_std=s["action"]["default"]["global_std"],
                          state_std=s["state"]["default"]["global_std"]), indent=1))


if __name__ == "__main__":
    main()
