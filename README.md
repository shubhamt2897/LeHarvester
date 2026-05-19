<div align="center">

# 🍓 LeHarvester

**An imitation-learning fruit-harvesting robot built on the LeRobot SO-101 arm.**

Built at **RoboHack 2026 (EPFL)** — Le Harvester combines a SO-101 follower arm, a custom  cutting gripper, ESP32 telemetry, a browser dashboard, and a Telegram alert bridge into a small end-to-end greenhouse-harvesting prototype trained with [LeRobot](https://github.com/huggingface/lerobot) (ACT and SmolVLA policies).

<img src="data/Robot.jpeg" alt="LeHarvester SO-101 robot with custom gripper" width="640" />

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![LeRobot](https://img.shields.io/badge/lerobot-0.5.x-orange)](https://github.com/huggingface/lerobot)
[![SO-101](https://img.shields.io/badge/robot-SO--101-purple)](https://github.com/huggingface/lerobot/tree/main/lerobot/robots/so101)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-all_tasks_merged-yellow)](https://huggingface.co/datasets/shubhamt0802/all_tasks_merged)
[![HF Model](https://img.shields.io/badge/🤗%20Model-smolvla_merged_policy-yellow)](https://huggingface.co/shubhamt0802/smolvla_merged_policy)

</div>

---

## 📺 Demo

<div align="center">

<video src="data/Data_collection.mp4" controls width="720"></video>

▶️ **[Watch the data-collection demo (data/Data_collection.mp4)](data/Data_collection.mp4)**

<table>
<tr>
<td><img src="data/PXL_20260510_115834805.webp" alt="Greenhouse / setup view" width="380"/></td>
<td><img src="data/PXL_20260510_115846400.webp" alt="Hardware close-up" width="380"/></td>
</tr>
</table>

</div>

For a deeper write-up, see the project slide deck: [`data/LeHarvester_RoboHack2026_IL.pdf`](data/LeHarvester_RoboHack2026_IL.pdf).

> 💡 GitHub doesn't preview MP4s through the `<video>` tag when the repo is public-static — for the best embed, drag `Data_collection.mp4` into a GitHub issue/PR draft once and replace the link above with the resulting `https://github.com/user-attachments/assets/...` URL that GitHub generates.

---

## ✨ What it does

LeHarvester teleoperates a SO-101 follower arm, records demonstrations with two OpenCV cameras (front + wrist), trains an **ACT** or **SmolVLA** policy on Hugging Face, and rolls the policy out on the live robot to pluck colored fruit (red, yellow, green) into the correct cup.

It combines:

- 🦾 **LeRobot SO-101 follower + leader** for teleoperation and policy execution.
- ✂️ **Custom tactile cutting gripper** with a Tkinter pressure-monitoring panel.
- 📡 **ESP32 hall-sensor telemetry** that counts plucked fruit and broadcasts JSON over WebSocket.
- 🖥️ **Browser dashboard** for live camera + counter view.
- 🤖 **Telegram alert bridge** for remote status, alerts, and weather warnings.
- ☁️ **Hugging Face Jobs / SageMaker** training paths with continuous checkpoint auto-push.

---

## 📂 Repository Layout

```text
LeHarvester/
├── src/                          # Python entry points (run as `python -m src.<name>`)
│   ├── demo_launcher.py          # Interactive ACT / SmolVLA rollout launcher
│   ├── policy_inference.py       # Single-frame policy inference smoke test
│   ├── gripper_gui.py            # Tkinter tactile gripper control panel
│   ├── telegram_alert_bridge.py  # ESP32 → Telegram bridge with weather alerts
│   ├── train_with_autopush.py    # lerobot-train wrapper that streams checkpoints to HF
│   ├── train_on_hfjob.py         # SmolVLA training on HF Jobs (A100)
│   └── train_sagemaker_cells.md  # ACT training recipe for AWS SageMaker
├── firmware/
│   ├── esp32_hall_sensor/        # PlatformIO: hall-sensor harvest counter (WebSocket /ws)
│   ├── esp32_indicator/          # PlatformIO: ESP32-S3 NeoPixel/system check
│   └── gripper_uno/              # PlatformIO: Arduino Uno STS gripper exercise
├── dashboard/
│   ├── lerobot_dashboard.html    # Static dashboard (camera + ESP32 counter)
│   └── legacy/                   # Imported reference dashboards
├── hardware/
│   ├── cad/                      # SLDPRT / STL / STEP parts (gripper, blade, mounts, SO-101 asm)
│   ├── calibration/              # leader.json + follower.json (LeRobot calibration)
│   └── urdf/                     # SO-101 URDF (drop here for IK; see hardware/README.md)
├── data/                         # Demo video, hardware photos, project PDF
├── Documentation.txt             # Reference cookbook of every lerobot-* command actually used
├── requirements.txt              # pip recipe (Python 3.12)
├── environment.yml               # conda recipe
└── .gitignore
```

---

## 🛠 Setup

> LeRobot ≥ 0.5 declares `requires-python >= 3.12`, so use **Python 3.12**.

### Option A — pip + venv

```powershell
# Windows (cmd / PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Option B — conda

```bash
conda env create -f environment.yml
conda activate leharvester
```

### Authenticate with Hugging Face

```bash
hf auth login
# or non-interactively:
hf auth login --token hf_xxx
```

> **Tip:** if OpenCV GUI windows fail to open after installing LeRobot (the headless wheel sometimes wins), reinstall the GUI build:
> ```bash
> pip install --force-reinstall opencv-python
> ```

---

## 🤖 Hardware Setup (SO-101)

> The COM ports below (`<FOLLOWER_PORT>`, `<LEADER_PORT>`) will be different on every machine. Run `lerobot-find-port` first and substitute your own values (e.g. `COM4` on Windows, `/dev/ttyACM0` on Linux).

### 1. Find serial ports

```bash
lerobot-find-port
```

Example output:
```
Leader  : <LEADER_PORT>
Follower: <FOLLOWER_PORT>
```

### 2. Calibrate the follower and leader

```bash
lerobot-calibrate --robot.type=so101_follower --robot.port=<FOLLOWER_PORT> --robot.id=follower
lerobot-calibrate --teleop.type=so101_leader  --teleop.port=<LEADER_PORT>  --teleop.id=leader
```

Calibration JSONs land in `~/.cache/huggingface/lerobot/calibration/...` and copies live in [`hardware/calibration/`](hardware/calibration/).

### 3. Sanity-check teleoperation

```bash
lerobot-teleoperate \
    --robot.type=so101_follower --robot.port=<FOLLOWER_PORT> --robot.id=follower \
    --teleop.type=so101_leader  --teleop.port=<LEADER_PORT>  --teleop.id=leader
```

---

## 🎥 Data Collection

Two OpenCV cameras are used (`front` on index 1, `wrist` on index 2). Each task gets its own dataset.

### Pick the YELLOW fruit → WHITE cup

```bash
lerobot-record \
    --robot.type=so101_follower --robot.port=<FOLLOWER_PORT> --robot.id=follower \
    --teleop.type=so101_leader  --teleop.port=<LEADER_PORT>  --teleop.id=leader \
    --robot.cameras="{ front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30} }" \
    --dataset.repo_id=shubhamt0802/pick_YELLOW_ONLY \
    --dataset.single_task="pick the YELLOW FRUIT and place it In the WHITE CUP" \
    --dataset.num_episodes=30 --dataset.episode_time_s=30 --dataset.reset_time_s=10 \
    --dataset.push_to_hub=false
```

Other tasks recorded for this project (full commands in [`Documentation.txt`](Documentation.txt)):

| Task | Dataset |
| --- | --- |
| Pick **red** → grey cup | `shubhamt0802/pick_red_ONLY` |
| Pick **green** = forbidden | `shubhamt0802/DONT_PICK_GREEN` |
| **Red + Yellow** simultaneously | `shubhamt0802/pick_red_AND_YELLOW` |
| Red on Green / Yellow on Green | `shubhamt0802/pick_red_NOT_green`, `shubhamt0802/pick_red_on_green` |
| Merged super-dataset | [`shubhamt0802/all_tasks_merged`](https://huggingface.co/datasets/shubhamt0802/all_tasks_merged) |

### Push a recorded local dataset

```bash
hf upload shubhamt0802/<dataset_name> "C:\Users\<you>\.cache\huggingface\lerobot\local\<dataset_name>" --repo-type dataset
```

---

## 🧠 Policy Training

Two policies were trained in parallel for this project, on compute generously provided by the **RoboHack 2026 partners**:

| Policy | Provider | Hardware | Script |
| --- | --- | --- | --- |
| **SmolVLA** (vision-language-action) | 🤗 [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) | A100-large (80 GB), 12 h | [`src/train_on_hfjob.py`](src/train_on_hfjob.py) |
| **ACT** (Action Chunking Transformer) | ☁️ [AWS SageMaker](https://aws.amazon.com/sagemaker/) | `ml.g5.2xlarge` / `ml.g6e.2xlarge` | [`src/train_sagemaker_cells.md`](src/train_sagemaker_cells.md) |

Both training paths use a checkpoint **auto-push** strategy so a job that crashes, gets cancelled, or times out never loses progress.

### A. SmolVLA on Hugging Face Jobs

```bash
hf jobs uv run \
    --flavor a100-large \
    --timeout 12h \
    --secrets HF_TOKEN \
    --secrets WANDB_API_KEY \
    src/train_on_hfjob.py
```

Edit the `CONFIG` block at the top of [`src/train_on_hfjob.py`](src/train_on_hfjob.py) to change `DATASET_REPO`, `MODEL_REPO`, `STEPS`, `BATCH_SIZE`, etc. The script runs `lerobot-train` and, in a background thread, pushes every new checkpoint to a `step-NNNNN` branch on `MODEL_REPO`, then promotes the last checkpoint to `main`.

### B. ACT on AWS SageMaker

Open a SageMaker Notebook instance (`ml.g5.2xlarge` is enough for ACT) and follow the cell-by-cell recipe in [`src/train_sagemaker_cells.md`](src/train_sagemaker_cells.md). Inside the notebook terminal you can also use the same auto-push wrapper:

```bash
python -m src.train_with_autopush \
    --autopush_repo_id=shubhamt0802/pick_yellow_act \
    --autopush_output_dir=outputs/train/pick_yellow_act \
    --policy.type=act \
    --dataset.repo_id=shubhamt0802/pick_YELLOW_ONLY \
    --output_dir=outputs/train/pick_yellow_act \
    --job_name=pick_yellow_act \
    --policy.device=cuda \
    --wandb.enable=true
```

Recover any intermediate checkpoint:

```bash
hf download shubhamt0802/pick_yellow_act --revision step-25000 --local-dir ./ckpt25k
```

---

## 🚀 Inference & Rollout

### Single-frame smoke test

```bash
python -m src.policy_inference
```

### Interactive demo launcher

Picks ACT or SmolVLA, asks for duration + (for SmolVLA) a task prompt, and shells out to `lerobot-rollout` with both cameras:

```bash
python -m src.demo_launcher
```

### Manual rollout

```bash
lerobot-rollout \
    --policy.path=path/to/checkpoint \
    --robot.type=so101_follower --robot.port=<FOLLOWER_PORT> --robot.id=follower \
    --robot.cameras="{ front: {type: opencv, index_or_path: 1, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30} }"
```


## 📡 ESP32 Telemetry & Dashboard

`firmware/esp32_hall_sensor/` is a PlatformIO project that reads a hall sensor, debounces magnet detections, and broadcasts JSON over WebSocket at `/ws`:

```json
{
  "device": "LeRobot Harvester ESP32",
  "ip": "<ESP32_IP>",
  "count": 7,
  "plucked": false,
  "cooldown": 1200,
  "cooldownMs": 5000,
  "uptimeMs": 95000,
  "wifiRssi": -55,
  "heapFree": 224000,
  "wsClients": 1
}
```

### Flash it

Edit `firmware/esp32_hall_sensor/platformio.ini`:

```ini
build_flags =
    -D WIFI_SSID=\"YOUR_WIFI_SSID\"
    -D WIFI_PASSWORD=\"YOUR_WIFI_PASSWORD\"
    -D HALL_SENSOR_ACTIVE_HIGH=0
    -D HALL_SENSOR_COOLDOWN_MS=5000
```

Then, from `firmware/esp32_hall_sensor/`:

```bash
pio run --target upload
pio device monitor
```

The serial monitor prints the ESP32 IP. Open the dashboard in a browser:

```text
dashboard/lerobot_dashboard.html
dashboard/lerobot_dashboard.html?ws=ws://ESP32_IP/ws
```

`firmware/esp32_indicator/` and `firmware/gripper_uno/` are flashed the same way (`pio run --target upload` from inside each project). On the Uno gripper sketch, **disconnect the servo adapter from D0/D1 while uploading**, then reconnect for runtime serial control.

---

## 📨 Telegram Bridge

`src/telegram_alert_bridge.py` connects to the same `/ws` endpoint and pushes status reports, command replies, and alert conditions to Telegram. Bot token never touches the dashboard or the firmware.

| Env var | Purpose |
| --- | --- |
| `ESP32_WS_URL` | WebSocket URL for the ESP32 (e.g. `ws://<ESP32_IP>/ws`) |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | Required unless `TELEGRAM_DRY_RUN=1` |
| `TELEGRAM_DRY_RUN` | `1` prints messages locally instead of sending |
| `FARM_LAT` / `FARM_LON` | Optional — enables Open-Meteo rain warnings |
| `STATUS_INTERVAL_SECONDS`, `GRIPPER_STUCK_SECONDS`, `NO_ACTIVITY_SECONDS` | Tuning knobs |

```bash
# Dry run (no network calls to Telegram)
TELEGRAM_DRY_RUN=1 python -m src.telegram_alert_bridge

# Real bot
TELEGRAM_BOT_TOKEN=123:abc \
TELEGRAM_CHAT_ID=987654321 \
ESP32_WS_URL=ws://<ESP32_IP>/ws \
python -m src.telegram_alert_bridge
```

Bot commands: `/status`, `/alerts`, `/help`.

---

## 🖥 Hardware Assets

- **CAD** — [`hardware/cad/`](hardware/cad/) — SLDPRT / STEP / STL for the basket extension, blade + blade holder, camera mount, servo holder, the SO-101 assembly, and the STS3215 servo reference model.
- **Calibration** — [`hardware/calibration/`](hardware/calibration/) — `leader.json` + `follower.json`.
- **URDF** — [`hardware/urdf/`](hardware/urdf/) — drop the SO-101 URDF here (`SO101/so101_new_calib.urdf`) for the IK pipeline.

---

## 🤗 Datasets & Models

| | |
| --- | --- |
| 📦 Merged dataset | <https://huggingface.co/datasets/shubhamt0802/all_tasks_merged> |
| 🧠 SmolVLA merged policy | <https://huggingface.co/shubhamt0802/smolvla_merged_policy> |

Per-task datasets are listed in the data-collection table above and as commands in [`Documentation.txt`](Documentation.txt).

---

## ⚠️ Known Prototype Limitations

- Robot ports, camera indices, drop pose, and checkpoint paths are configured in `src/config.py` (and read by every entry point). Update them before running on hardware.
- Hardware commands move real motors. Start from low-risk poses and step through individual scripts before end-to-end rollouts.
- The dashboard uses browser webcam APIs for the live camera panel; the ESP32 WebSocket only carries sensor / counter telemetry.
- `outputs/`, `runs/`, `wandb/`, `models/`, and any `third_party/lerobot/` checkout are intentionally git-ignored.

---

## 🤝 Hackathon Partners & Compute

LeHarvester was built at **EPFL RoboHack 2026**. Training compute was generously provided by:

- 🤗 **Hugging Face** — A100 GPU hours on [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) for the SmolVLA policy.
- ☁️ **AWS** — SageMaker GPU notebooks for the ACT policy.

Huge thanks to both teams for the GPUs and the on-site support.

---

## 📚 References

- LeRobot — <https://github.com/huggingface/lerobot>
- LeRobot docs — <https://huggingface.co/docs/lerobot>
- SO-101 — <https://github.com/huggingface/lerobot/tree/main/lerobot/robots/so101>
- SmolVLA base — <https://huggingface.co/lerobot/smolvla_base>
- Hugging Face Jobs — <https://huggingface.co/docs/huggingface_hub/guides/jobs>
- AWS SageMaker — <https://aws.amazon.com/sagemaker/>
- Open-Meteo (used by the Telegram bridge) — <https://open-meteo.com/>

---

<div align="center">

Made with 🍓, soldering iron, and too much coffee at **EPFL RoboHack 2026**.

</div>
