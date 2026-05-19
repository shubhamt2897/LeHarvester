#!/usr/bin/env python
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "lerobot[smolvla] @ git+https://github.com/huggingface/lerobot.git",
#     "huggingface_hub>=0.26",
#     "wandb",
#     "hf_transfer",
# ]
# ///
"""Train SmolVLA on the merged fruit-harvest dataset on Hugging Face Jobs.

Submits as:
    hf jobs uv run \
        --flavor a100-large \
        --timeout 12h \
        --secrets HF_TOKEN \
        --secrets WANDB_API_KEY \
        src/train_on_hfjob.py

This script:
1. Runs `lerobot-train` as a subprocess with the args below.
2. In a background thread, polls the checkpoint dir every 60 s and uploads
   every new checkpoint to a `step-NNNNN` branch on MODEL_REPO so that if the
   job is killed, budget runs out, or anything crashes, no checkpoint is lost.
3. At the end, pushes the final checkpoint to the `main` branch of MODEL_REPO.

If you tweak batch size, steps, or the merged dataset name, edit the CONFIG
block below and resubmit. Everything else (env, deps, CUDA) is handled by
the Jobs runtime + UV.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# ───────────────────────── CONFIG ─────────────────────────
# The merged dataset you built with `lerobot-edit-dataset --operation.type=merge`.
DATASET_REPO = "shubhamt0802/fruit_harvest_all"

# HF model repo where checkpoints get streamed. Created if missing.
MODEL_REPO = "shubhamt0802/smolvla_fruit_harvest"

# Training hyperparameters.
STEPS = 20_000
BATCH_SIZE = 64        # fits comfortably on A100-80GB; drop to 32 if OOM
SAVE_FREQ = 2_000      # 10 intermediate checkpoints + final
JOB_NAME = "smolvla_fruit_harvest"

# Where the job container writes checkpoints before they're pushed.
OUTPUT_DIR = Path("/tmp/outputs/train/smolvla_fruit_harvest")

# Seconds between checkpoint-dir scans.
POLL_INTERVAL = 60
# ──────────────────────────────────────────────────────────

os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")


def push_loop(
    output_dir: Path,
    repo_id: str,
    stop: threading.Event,
    pushed: set[str],
) -> None:
    """Upload each new step checkpoint to a `step-NNNNN` branch of repo_id."""
    from huggingface_hub import HfApi, create_branch, upload_folder

    api = HfApi()
    api.create_repo(repo_id, exist_ok=True, repo_type="model")
    print(f"[pusher] watching {output_dir}/checkpoints  ->  {repo_id}", flush=True)

    while True:
        ckpt_root = output_dir / "checkpoints"
        if ckpt_root.exists():
            for ckpt_dir in sorted(ckpt_root.iterdir()):
                step = ckpt_dir.name
                if step == "last" or step in pushed:
                    continue
                model_file = ckpt_dir / "pretrained_model" / "model.safetensors"
                if not model_file.exists():
                    continue
                try:
                    branch = f"step-{step}"
                    print(f"[pusher] pushing {step} -> branch {branch}", flush=True)
                    create_branch(repo_id, branch=branch, exist_ok=True, repo_type="model")
                    upload_folder(
                        folder_path=str(ckpt_dir / "pretrained_model"),
                        repo_id=repo_id,
                        revision=branch,
                        repo_type="model",
                        commit_message=f"Checkpoint at step {step}",
                    )
                    pushed.add(step)
                    print(f"[pusher] OK step {step}", flush=True)
                except Exception as e:
                    print(f"[pusher] error at step {step}: {e}", flush=True)

        if stop.wait(POLL_INTERVAL):
            break


def final_push_to_main(output_dir: Path, repo_id: str, pushed: set[str]) -> None:
    """After training, push the highest-step checkpoint to the `main` branch."""
    from huggingface_hub import upload_folder

    if not pushed:
        print("[main] no checkpoints to push to main", flush=True)
        return
    numeric = [s for s in pushed if s.isdigit()]
    if not numeric:
        return
    last = max(numeric, key=int)
    last_ckpt = output_dir / "checkpoints" / last / "pretrained_model"
    if not last_ckpt.exists():
        print(f"[main] last checkpoint dir {last_ckpt} does not exist", flush=True)
        return
    try:
        print(f"[main] final push to main branch (step {last})", flush=True)
        upload_folder(
            folder_path=str(last_ckpt),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Final model (step {last})",
        )
        print("[main] final push OK", flush=True)
    except Exception as e:
        print(f"[main] final push failed: {e}", flush=True)


def main() -> int:
    print(f"[main] DATASET_REPO = {DATASET_REPO}", flush=True)
    print(f"[main] MODEL_REPO   = {MODEL_REPO}", flush=True)
    print(f"[main] STEPS={STEPS}  BATCH_SIZE={BATCH_SIZE}  SAVE_FREQ={SAVE_FREQ}", flush=True)
    print(f"[main] OUTPUT_DIR   = {OUTPUT_DIR}", flush=True)

    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    stop = threading.Event()
    pushed: set[str] = set()

    pusher = threading.Thread(
        target=push_loop,
        args=(OUTPUT_DIR, MODEL_REPO, stop, pushed),
        daemon=True,
    )
    pusher.start()

    cmd = [
        "lerobot-train",
        "--policy.path=lerobot/smolvla_base",
        f"--dataset.repo_id={DATASET_REPO}",
        f"--batch_size={BATCH_SIZE}",
        f"--steps={STEPS}",
        f"--save_freq={SAVE_FREQ}",
        f"--output_dir={OUTPUT_DIR}",
        f"--job_name={JOB_NAME}",
        "--policy.device=cuda",
        "--wandb.enable=true",
        "--wandb.project=harvester",
    ]
    print(f"[main] launching: {' '.join(cmd)}", flush=True)

    try:
        result = subprocess.run(cmd)
        exit_code = result.returncode
    except KeyboardInterrupt:
        print("[main] KeyboardInterrupt received", flush=True)
        exit_code = 130

    # One last poll so the final-step checkpoint gets uploaded before we stop.
    print("[main] training done, waiting one more poll cycle...", flush=True)
    time.sleep(POLL_INTERVAL + 30)

    stop.set()
    pusher.join(timeout=300)

    final_push_to_main(OUTPUT_DIR, MODEL_REPO, pushed)

    print(f"[main] exiting with code {exit_code}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
