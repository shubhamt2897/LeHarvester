#!/usr/bin/env python3
"""Run lerobot-train and continuously push checkpoints to HF Hub.

This wrapper solves the problem that HF Jobs containers are ephemeral -
if the job is cancelled or runs out of budget mid-training, all checkpoints
are lost unless they've been pushed somewhere durable.

Strategy:
- Run lerobot-train as a subprocess (foreground)
- In a background thread, poll <output_dir>/checkpoints/ every POLL_INTERVAL seconds
- Each new checkpoint gets pushed to HF under a branch named "step-NNNNN"
- At the end of training (or on interrupt), do a final push to main

Usage (pass everything you'd pass to lerobot-train, plus two extra flags):
    python train_with_autopush.py \
        --autopush_repo_id=<hf_user>/<repo> \
        --autopush_output_dir=outputs/train/<run_name> \
        [all normal lerobot-train args]

After the run you can pull any checkpoint:
    hf download <hf_user>/<repo> --revision step-25000 --local-dir ./ckpt25k
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

from huggingface_hub import HfApi, create_branch, upload_folder

POLL_INTERVAL = 60  # seconds between checkpoint scans


def push_loop(output_dir: Path, repo_id: str, stop: threading.Event, pushed: set[str]) -> None:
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
    if not pushed:
        print("[main] no checkpoints to push to main", flush=True)
        return
    # Find the highest numeric step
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
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--autopush_repo_id", required=True)
    parser.add_argument("--autopush_output_dir", required=True)
    args, rest = parser.parse_known_args()

    output_dir = Path(args.autopush_output_dir)
    repo_id = args.autopush_repo_id

    print(f"[main] autopush_repo_id   = {repo_id}", flush=True)
    print(f"[main] autopush_output_dir = {output_dir}", flush=True)

    stop = threading.Event()
    pushed: set[str] = set()

    pusher = threading.Thread(target=push_loop, args=(output_dir, repo_id, stop, pushed))
    pusher.start()

    cmd = ["lerobot-train"] + rest
    print(f"[main] launching: {' '.join(cmd)}", flush=True)

    try:
        result = subprocess.run(cmd)
        exit_code = result.returncode
    except KeyboardInterrupt:
        print("[main] KeyboardInterrupt received", flush=True)
        exit_code = 130

    # Give the pusher one more cycle to catch the final checkpoint written at end of training
    print("[main] training done, waiting one more poll cycle for final checkpoint...", flush=True)
    time.sleep(POLL_INTERVAL + 30)

    stop.set()
    pusher.join(timeout=300)

    # Push the latest pushed checkpoint to main branch so `hf download <repo>` gives the final model
    final_push_to_main(output_dir, repo_id, pushed)

    print(f"[main] exiting with code {exit_code}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
