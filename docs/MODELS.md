# Model files

## English

### GoWAM checkpoints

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

### Wan assets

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

## 中文

### GoWAM 权重

LIBERO-Plus 与 RoboDojo 的权重和配套归一化文件统一保存在 WhitemainJoey/GoWAM，分别位于 `libero_plus/` 和 `robodojo/` 子目录，链接见上方。下载程序将 `model.pt` 和 `dataset_stats.json` 直接放在指定输出目录。使用 `scripts/download_models.py` 分别下载，校验值位于 `manifests/model_downloads.json`；RoboDojo 的本地目录为 `checkpoints/robodojo/`，归一化文件也附在 `model_assets/robodojo/`。


| 文件 | 用途 |
|---|---|
| `checkpoints/libero_plus_best/model.pt` | 模型权重，13.55 GB |
| `model_assets/libero_plus_best/dataset_stats.json` | 动作与状态归一化 |
| `manifests/libero_plus_best.json` | 文件大小、校验值及评测参数 |

权重中的 `mot` 保存视频与动作模型，`proprio_encoder` 保存状态投影层。`history_branch`、`history_encoder` 和视频类型嵌入用于训练，评测使用 task-only 推理模型。

### Wan 资源

从上方 Wan2.2、Wan2.1 链接获取对应的 VAE、文本编码器和 tokenizer，按示例目录放置，并将 `wan_models` 传给 `--wan-root`。评测程序按 `manifests/wan_assets.json` 检查这些文件，再加载 GoWAM 权重。
