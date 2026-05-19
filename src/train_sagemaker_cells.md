# SageMaker Training — SmolVLA on shubhamt0802/pick_green

Dataset: `shubhamt0802/pick_green`
Model: **SmolVLA** (450M params, `lerobot/smolvla_base`)
Instance: `ml.g6.xlarge` (L4, 24 GB VRAM)

Paste each cell into SageMaker JupyterLab in order.

---

## Cell 1 — Install

```python
!pip install "lerobot[smolvla] @ git+https://github.com/huggingface/lerobot.git" --quiet
!pip install wandb --quiet
```

## Cell 2 — Login

```python
from huggingface_hub import login
login(token="YOUR_HF_TOKEN")
```

## Cell 3 — Check GPU

```python
import torch
print(torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
```

## Cell 4 — Peek at dataset

```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("shubhamt0802/pick_green")
print(f"Episodes: {dataset.num_episodes}, Frames: {len(dataset)}")
print(f"Keys: {list(dataset[0].keys())}")
```

## Cell 5 — Train SmolVLA

```python
!lerobot-train \
    --policy.path=lerobot/smolvla_base \
    --dataset.repo_id=shubhamt0802/pick_green \
    --batch_size=16 \
    --steps=20000 \
    --output_dir=/home/sagemaker-user/outputs/smolvla_pick_green \
    --job_name=harvester_smolvla \
    --policy.device=cuda \
    --wandb.enable=true \
    --wandb.project=harvester
```

If OOM, drop `--batch_size=8`.

## Cell 6 — Push to HuggingFace

```python
from huggingface_hub import upload_folder

upload_folder(
    folder_path="/home/sagemaker-user/outputs/smolvla_pick_green/checkpoints/last/pretrained_model",
    repo_id="shubhamt0802/smolvla_pick_green",
    repo_type="model",
    commit_message="SmolVLA trained on pick_green",
)
```

---

## Later (if SmolVLA works and compute is left)

Swap Cell 5 with a π₀.₅ run:

```python
!lerobot-train \
    --policy.type=pi05 \
    --policy.pretrained_path=lerobot/pi05_base \
    --policy.gradient_checkpointing=true \
    --policy.dtype=bfloat16 \
    --dataset.repo_id=shubhamt0802/pick_green \
    --batch_size=2 \
    --steps=15000 \
    --output_dir=/home/sagemaker-user/outputs/pi05_pick_green \
    --job_name=harvester_pi05 \
    --policy.device=cuda \
    --wandb.enable=true \
    --wandb.project=harvester
```
