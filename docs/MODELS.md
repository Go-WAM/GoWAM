# Model files


## GoWAM checkpoints

| Benchmark | Hugging Face repository | Local checkpoint |
|---|---|---|
| LIBERO-Plus | [GoWAM/libero_plus](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/libero_plus) | `checkpoints/libero_plus_best/model.pt` |
| RoboDojo | [GoWAM/robodojo](https://huggingface.co/WhitemainJoey/GoWAM/tree/main/robodojo) | `checkpoints/robodojo/model.pt` |

Both checkpoints share the [WhitemainJoey/GoWAM](https://huggingface.co/WhitemainJoey/GoWAM) repository, in the `libero_plus/` and `robodojo/` subdirectories. Use `scripts/download_models.py` to download each checkpoint with its matching statistics. The tool places `model.pt` and `dataset_stats.json` directly in the requested output directory. Model checksums are listed in `manifests/model_downloads.json`.


| File | Purpose |
|---|---|
| `checkpoints/libero_plus_best/model.pt` | Model weights, 13.55 GB |
| `model_assets/libero_plus_best/dataset_stats.json` | Action and state normalization |
| `manifests/libero_plus_best.json` | File sizes, checksums and benchmark settings |

The checkpoint stores video/action weights in `mot` and the state projection in `proprio_encoder`. The `history_branch`, `history_encoder`, and video type embedding are used during training. Evaluation loads the task-only inference model.

## Wan assets

Obtain the VAE and text encoder from [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) and the tokenizer from [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). Arrange the files as follows:

```text
wan_models/
  Wan-AI/Wan2.2-TI2V-5B/Wan2.2_VAE.pth
  Wan-AI/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth
  Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/
    tokenizer_config.json
    spiece.model
    special_tokens_map.json
    tokenizer.json
```

Pass `wan_models` as `--wan-root`. The evaluator checks these files against `manifests/wan_assets.json`. It loads the final GoWAM checkpoint directly; evaluation uses the VAE, text encoder and tokenizer listed above.
