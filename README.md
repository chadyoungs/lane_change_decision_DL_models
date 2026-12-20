# Lane Change Decision DL/RL Models for highD

Lane-change decision models evaluated on the [highD dataset](https://arxiv.org/abs/1810.05642):
a DOP CNN, an LSTM RNN and four RL agents (DQN / Double DQN / Dueling DQN / PPO),
all reading one shared feature library, plus an independent ALKS/ConScenD → esmini
simulation pipeline.

Everything runs through a single task runner, `run.py` — one command per task,
no per-script path edits.

---

## Quick start (rented GPU box)

### 1. Upload the project

Copy the repo to the GPU box **without** `.venv/` (it is machine-specific):

```bash
rsync -av --exclude .venv --exclude output ./ lane_change_decision_DL_models/ user@gpu:/workspace/
# or: tar czf repo.tgz --exclude .venv --exclude output . && scp repo.tgz user@gpu:/workspace/
```

Two ways to get the scene library on the GPU box:

- **Recommended (fast)**: also upload the already-built scene library
  `output/scenes/` (`scenes.db` + `features/recording_id=*/part-0.parquet`, ~30 MB).
  Then you do **not** need the 4.5 GB highD dataset at all — training/testing only
  read this library, and `--skip-build` runs straight from it.
- **From scratch**: upload highD into `<root>/data/` (60 recordings:
  `01_recordingMeta.csv`, `01_tracks.csv`, `01_tracksMeta.csv`, … `60_*`) and run
  `build-scenes` (~13 s per recording on a laptop CPU, ~13 min total for 60 recordings).

### 2. Create a venv and install the project

```bash
cd lane_change_decision_DL_models
bash scripts/setup.sh            # venv + pip install -e . (+ CUDA check)
source .venv/bin/activate
```

Dependencies are declared in `pyproject.toml`; `setup.sh` installs the package in
editable mode, which also registers the `lc` command (`lc train-rnn` ==
`python run.py train-rnn`). For a driver-specific CUDA runtime:

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 bash scripts/setup.sh
```

### 3. Point at the data (only needed for `build-scenes`)

```bash
export LC_DATASET__ROOT=/data/highd-dataset-v1.0       # directory that contains data/
# or pass --data-root /data/highd-dataset-v1.0 on the command line
```

Precedence: `--data-root` flag > `LC_DATASET__ROOT` env var >
`dataset.root` in `configs/base.yaml`. No file editing required. Train/test do
not read raw highD, so this variable can stay unset when `output/scenes/` exists.

### 4. Self-check and run

```bash
python run.py doctor                          # python / torch / CUDA / data / artifacts
python run.py pipeline --algo dqn             # build scenes -> train + test CNN, RNN, RL
python run.py pipeline --algo dqn --skip-build   # same, reusing output/scenes/
```

Or one task at a time:

```bash
python run.py build-scenes               # raw highD -> SceneDB (all models share this)
python run.py train-cnn                  # DOP CNN      -> output/best_accuracy_net.pth
python run.py test-cnn                   # metrics + output/plots/cnn_confusion.png
python run.py train-rnn                  # LSTM         -> output/rnn_best.pth
python run.py test-rnn
python run.py train-rl --algo dqn        # RL agent     -> output/dqn_best.pth
python run.py test-rl  --algo dqn
```

`--dry-run` prints the exact underlying commands without executing them.
Small smoke runs first: `python run.py pipeline --skip-build --max-scenes 200 --epochs 2`
(caps each split; RL uses `--max-scenes` as max episodes).
Checkpoints and plots land in `output/`; override a checkpoint with `--checkpoint <path>`.

Typical defaults: CNN 100 epochs / batch 16, RNN 30 epochs / batch 64, RL DQN 3000
episodes (PPO 300 iterations). These are small models (CNN on 7×8 grids, LSTM
hidden 256, MLP 128) — GPU is used when available but the loops are Python-bound,
so a rented GPU mainly helps with wall-clock time, not GPU utilization.

---

## Task reference

| Task | What it does | Reads | Writes |
|---|---|---|---|
| `doctor` | environment / data / artifact self-check | — | — |
| `build-scenes` | build dual-track scene library + auto-label | highD raw | `output/scenes/scenes.db`, `output/scenes/features/recording_id=*/part-0.parquet` |
| `train-cnn` | train DOP CNN | scene library | `output/best_accuracy_net.pth`, `output/plots/cnn_training.png` |
| `test-cnn` | evaluate DOP CNN | scene library + checkpoint | stdout metrics, `output/plots/cnn_confusion.png` |
| `train-rnn` | train LSTM | scene library | `output/rnn_best.pth`, `output/plots/rnn_training.png` |
| `test-rnn` | evaluate LSTM | scene library + checkpoint | stdout metrics, `output/plots/rnn_confusion.png` |
| `train-rl` | train an RL agent (`--algo`) | scene library | `output/{algo}_best.pth`, `output/plots/{algo}_training.png` |
| `test-rl` | evaluate an RL agent | scene library + checkpoint | stdout metrics, `output/plots/{algo}_confusion.png` |
| `pipeline` | scenes -> train + test CNN + RNN + RL (`--skip-build` reuses scenes) | highD raw (or scene library) | all of the above |

Flags: `--data-root`, `--device auto|cuda|cuda:0|cpu`, `--epochs`, `--batch-size`,
`--algo dqn|double_dqn|dueling_dqn|ppo`, `--recordings 1 2 3`, `--limit`,
`--max-scenes`, `--skip-build`, `--checkpoint`, `--dry-run`. Unknown flags are forwarded to the model script.

### One data source for every model

`build-scenes` writes **both** feature tracks for every event into one SceneDB:

| Model | Feature | Shape |
|---|---|---|
| CNN (DOP) | `ego_dop`, `sur_dop`, `ego_vector` | `(1,7,8)`, `(7,7,8)`, `(10,)` |
| RNN (LSTM) | `feature_a` | `(50,16)` |
| RL agents | `feature_a` episodes | `(50,16)` + label |

```
highD raw ──► build-scenes ──► output/scenes/scenes.db + features/recording_id=*/part-0.parquet
                                   ├──► train-cnn / test-cnn
                                   ├──► train-rnn / test-rnn
                                   └──► train-rl / test-rl
```

Train/test splits are **grouped by recording id** (`features/splits.py`): no
recording contributes to both sides, so accuracy numbers are not inflated by
scene-level leakage. Every `train.py` and `test.py` uses the same split arguments
(`--test-ratio`, `--seed`).

---

## Project layout

```
configs/            base.yaml + pydantic Settings (load_settings)
features/           shared feature layer
  raw_data_reading.py  highD csv readers
  utils/lane.py        lane geometry (LaneInfo)
  utils/feature.py     per-frame Feature-A / DOP construction, time_series_process
  parquet_store.py     recording-partitioned Parquet read/write (pyarrow)
  scene.py             TimeSeriesScene + SceneDB (SQLite metadata + Parquet pointer)
  dataset.py           load_scene_records / hydrate + SceneFeatureDataset base
  splits.py            recording-grouped train/test split
  build_scenes.py      CLI: raw highD -> SceneDB
metadata/           Stage-C fine-grained scene tags (labeler + apply_labels)
training/           shared model infrastructure
  engine.py            logger, seeding, device resolution, checkpoint IO
  metrics.py           accuracy / miss / false-alarm / confusion matrix
  evaluation.py        generic evaluate_classifier loop
  plotting.py          confusion-matrix heatmap + training curves (Agg backend)
models/
  dop_cnn_model/    model / dataset / train / test
  rnn_model/        model / dataset / train / test
  rl_models/        config / networks / env / replay_buffer / dataset / agents / train / test
conscend/           independent ALKS/ConScenD export + esmini replay / closed loop
run.py              one-command task runner
scripts/setup.sh    venv bootstrap
scripts/migrate_npz_to_parquet.py  one-off .npz -> Parquet partition migration
pyproject.toml      dependencies + package metadata + `lc` entry point
```

### How the pieces fit

- **Feature layer (`features/`)** — shared by all models; no model-specific
  feature code. Arrays live in recording-partitioned Parquet
  (`output/scenes/features/recording_id=<id>/part-0.parquet`, one row per scene:
  `scene_id`, `kind`, `label`, `seq_len`, flattened `feature_a` / `ego_dop` /
  `sur_dop` / `ego_vector` float32 lists, zstd-compressed). Scalar metadata
  (start/end frame, kind, direction, label, tags) stays in SQLite
  (`output/scenes/scenes.db`), which stores only the relative partition path in
  `feature_file`. `hydrate()` groups scenes by recording so each partition is
  read once and only the requested columns are decoded.
- **Model layer (`models/*`)** — each family keeps its own `model.py`,
  `dataset.py`, `train.py`, `test.py`; it only adapts the shared
  `SceneFeatureDataset` and calls `training/` utilities.
- **Training layer (`training/`)** — one place for logging, seeding, device
  checks, metrics and plots; identical behaviour across CNN / RNN / RL.
- **`conscend/`** — intentionally independent: ALKS/ConScenD extraction and
  esmini export/replay do not import the model packages.

---

## Model families

### CNN (DOP) — *A Learning-Based Discretionary Lane-Change Decision-Making Model with Driving Style Awareness*

- Paper: [arXiv:2010.09533](https://arxiv.org/abs/2010.09533)
- Layout: `models/dop_cnn_model/{model,dataset,train,test}.py`
- Input: ego DOP + surrounding DOP + ego vector; output: 3-way decision
  (lane keep / left change / right change).
- Architecture is kept identical to the original so existing checkpoints load;
  it uses no activation between conv/linear layers (worth adding if retraining).

### RNN (LSTM) — *Lane-Change-Prediction-LSTM*

- Reference: [nqyy/lane-change-prediction-lstm](https://github.com/nqyy/lane-change-prediction-lstm)
- Layout: `models/rnn_model/{model,dataset,train,test}.py`
- 50-frame Feature-A sequences (2 s at 25 Hz), configurable via
  `features.frame_taken`.
- `train` / `test` must use the same `--hidden-dim --num-layers --dropout`,
  otherwise `load_state_dict` fails.

### RL — DQN / Double DQN / Dueling DQN / PPO

- Layout: `models/rl_models/{config,networks,env,replay_buffer,dataset,agents,train,test}.py`
- `--algo` selects both the network and the update rule.
- `LaneChangeEnv` is a data-driven offline environment: `next_state` always
  follows the recorded trajectory regardless of the action, and the terminal
  reward equals the ground-truth match. These agents are effectively supervised
  sequence classifiers in an RL wrapper — interpret results accordingly.

| Model | Key idea |
|---|---|
| DQN | Q-learning with experience replay and a target network |
| Double DQN | Decouples action selection (online net) from evaluation (target net) |
| Dueling DQN | Splits Q into value V(s) and advantage A(s,a) |
| PPO | On-policy policy gradient with clipped surrogate + GAE |

---

## Configuration

`configs/base.yaml` is validated by `configs/settings.py` (pydantic-settings).
Any field can be overridden with an `LC_*` environment variable (nested fields
joined with `__`):

```bash
export LC_DATASET__ROOT=/data/highd-dataset-v1.0
export LC_DATASET__FRAME_RATE=25
export LC_FEATURES__FRAME_TAKEN=50
```

Override the config file itself with `LC_CONFIG=/path/to/config.yaml`.

---

## esmini simulation (replay + closed loop)

Two levels of esmini integration (OpenSCENARIO / OpenDRIVE):

**1. Offline replay (open loop)** — `conscend/esmini/replay_scene.py` builds one
`.xosc` per scene from the scene library, reuses the recording's `.xodr`, and
runs it headlessly (real esmini binary or a synthetic dry-run). Per-frame actor
states are written to `output/esmini_replay/esmini/records/{scene_id}/`.

```bash
python conscend/esmini/replay_scene.py --recording 1 --limit 3            # dry-run
ESMINI_BIN=/path/to/esmini python conscend/esmini/replay_scene.py \
    --recording 1 --scene-id 01_11_112 --real                            # real esmini
```

**2. Dynamic closed loop** — `conscend/esmini/closed_loop.py`: environment cars
move on their own (a bicycle crosses via `FollowTrajectoryAction`), while ego
carries esmini's `ExternalController` (no scripted ego actions). The loop drives
ego every frame through the esminiLib API (`SE_ReportObjectPosXYH` /
`SE_ReportObjectSpeed`) and scores the run on collision / minimum gap.

```bash
python conscend/esmini/closed_loop.py --recording 1 --policy safe         # collision avoided
python conscend/esmini/closed_loop.py --recording 1 --policy aggressive   # collision
python conscend/esmini/closed_loop.py --recording 1 --use-esmini          # real esminiLib (Linux)
```

Generated OSC (`output/closed_loop/rec01/bike_cross.xosc`):
- `EgoVehicle` carries `ExternalController` -> the scenario never moves it;
- Init: `TeleportAction` + `SpeedAction` + `ActivateControllerAction`
  (position first, then activate — otherwise the teleport is ignored);
- `Bicycle` follows a trajectory, triggered by `SimulationTimeCondition`;
- `StopTrigger` ends the run.

---

## ConScenD (ALKS) reproduction notes

The extraction pipeline follows the paper **"The ConScenD Dataset: Concrete
Scenarios from the highD Dataset According to ALKS Regulation UNECE R157 in
OpenX"**. It is self-contained under `conscend/` and does not depend on the
model/training packages.

Implemented scenario logic:
- ALKS speed-domain filtering at the `60 km/h` equivalent
- lane-change detection from `laneId` transitions
- cut-in classification using adjacent following / alongside vehicles
- non-lane-change classification for free driving and car following
- OpenSCENARIO + OpenDRIVE export per scenario

```bash
python conscend/extract_conscend.py --recordings 1 2 3
python conscend/extract_conscend.py --dataset-root /path/to/highd-dataset-v1.0
```

Since this filters around 60 km/h, highway recordings produce very few scenes;
`conscend/esmini/replay_scene.py` (SceneDB-driven) is the more practical path
for replaying real highD scenes.

---

## Requirements

- Python 3.10+ (3.12 recommended)
- `bash scripts/setup.sh` (venv + `pip install -e .`)
- torch 2.7.1 (CUDA build on a GPU box; CPU works but is slow)
- matplotlib is used for the shared plots (`training/plotting.py`)

---

## Troubleshooting

- **`cuda available: False` on a GPU box** — install a CUDA build of torch
  matching the driver via `TORCH_INDEX_URL=... bash scripts/setup.sh`, then
  `python run.py doctor`.
- **CUDA out of memory** — lower `--batch-size` (CNN default 16, RNN/RL 64).
- **`[missing] ...`** — `run.py` prints the exact prerequisite command.
- **CNN on multiple GPUs** — `train-cnn` uses `nn.DataParallel` when >1 GPU is
  visible and saves a stripped `state_dict`, so `test-cnn` loads on 1 or N GPUs.
- **Long jobs** — `build-scenes` takes a while; run it under `tmux`/`nohup`.
- **Run from any directory** — `run.py` forces the repo root as cwd.