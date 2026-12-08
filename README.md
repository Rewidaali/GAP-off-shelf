# GeoWrap on Off-the-Shelf Checkpoints

Testing the **"any trained policy / post-hoc"** claim of GeoWrap on publicly available checkpoints we did not train.
GeoWrap is a post-hoc geometric wrapper that lets an existing robot policy succeed at out-of-distribution (OOD) task
configurations — translated or rotated scenes — without any retraining or fine-tuning.

---

## What is GeoWrap?

GeoWrap wraps a frozen policy with a coordinate change. Given a canonical training configuration `g0 = (R0, c0)` and a
new target configuration `g = (R, c)`, it maps every observation into the canonical frame before passing it to the
policy, then maps the policy's action back into the world frame:

```
Phi(obs) → canonical obs → policy → canonical action → Phi^-1(action) → world action
```

The wrapper is **policy-agnostic**: it only needs to know which part of the observation encodes position/rotation and
which part of the action is Cartesian/angular. No access to policy weights or gradients is required.

---

## Checkpoints tested

| Checkpoint | Source | Env | Obs type | GeoWrap fit |
|---|---|---|---|---|
| `ckpt/dp/pusht` | Chi et al. DP release, low_dim | `equidiff` | 9×2 keypoints + agent xy | Clean SE(2) |
| `ckpt/dp/square_ph` | DP release, low_dim | `equidiff` | nut pose, eef pos/quat, gripper | SE(3) translation + yaw |
| `ckpt/dp/can_ph` | DP release, low_dim | `equidiff` | can pose, eef, gripper | SE(3) translation |
| `ckpt/lerobot/diffusion_pusht` | LeRobot hub | `lerobot` | 96×96 image + agent xy | Vision-dominant / hybrid |
| `ckpt/lerobot/act_aloha_sim_insertion_human` | LeRobot hub | `lerobot` | top image + 14 joint qpos | Weak: joint-space + image-only |
| `ckpt/lerobot/act_aloha_sim_transfer_cube_human` | LeRobot hub | `lerobot` | top image + 14 joint qpos | Same |
| `alexandersoare/act_pusht_keypoints` | Community hub | `lerobot` | 8 T keypoints + agent xy | Clean SE(2) |

---

## Results summary

### Result 1 — Diffusion Policy PushT (low-dim)

Script: `exp_pusht_geowrap.py` → `results/pusht/`

| Family | # conds | Naive success % | GeoWrap success % |
|---|---|---|---|
| In-distribution | 1 | 65 | 70 |
| Translation (±60/±100 px) | 10 | 0 | 61 |
| Rotation (45°–315°) | 7 | 0 | 64 |
| Rotation + translation | 4 | 0 | 56 |
| **All OOD pooled** | 21 | **0 / 420** | **257 / 420 = 61%** |

#### Demo videos — DP PushT

| In-distribution | Naive OOD | GeoWrap OOD |
|:---:|:---:|:---:|
| [▶ in-dist](demo_gui/assets/dp_pusht/id.mp4) | [▶ cfg0 naive](demo_gui/assets/dp_pusht/cfg0_naive.mp4) | [▶ cfg0 ours](demo_gui/assets/dp_pusht/cfg0_ours.mp4) |
| | [▶ cfg1 naive](demo_gui/assets/dp_pusht/cfg1_naive.mp4) | [▶ cfg1 ours](demo_gui/assets/dp_pusht/cfg1_ours.mp4) |
| | [▶ cfg2 naive](demo_gui/assets/dp_pusht/cfg2_naive.mp4) | [▶ cfg2 ours](demo_gui/assets/dp_pusht/cfg2_ours.mp4) |

---

### Result 2 — Diffusion Policy Square (low-dim)

Script: `exp_square_geowrap.py` → `results/square/`

Peg fixture moved; robot base fixed. robosuite 1.4.1 (checkpoint trained on 1.2 fork).

| Family | # conds | Naive % | GeoWrap (no init) % | GeoWrap (Alg. 1) % |
|---|---|---|---|---|
| In-distribution | 1 | 100 | 90 | 90 |
| Translation (±5/±10 cm) | 8 | 1 | 62 | 62 |
| Rotation (±15–±90°) | 8 | 12 | 24 | 54 |
| Rotation + translation | 4 | 0 | 16 | 42 |
| **All OOD pooled** | 20 | **21 / 400 = 5%** | **151 / 400 = 38%** | **219 / 400 = 55%** |

**Key observations:**
- Toward robot / sideways (`tx-`, `ty±`): 81% with GeoWrap; away from robot (`tx+10, +10 cm`): 13% — arm reaches workspace limit.
- Positive yaw +15–+45°: 90% with Alg. 1 vs 42% without — the initial-configuration transfer step matters.
- Negative yaw: success falls as joints approach limits (0.22–0.91 fraction within 3° of a joint limit at −15° to −90°).

#### Demo videos — DP Square

| In-distribution | Naive OOD | GeoWrap OOD |
|:---:|:---:|:---:|
| [▶ in-dist](demo_gui/assets/dp_square/id.mp4) | [▶ cfg0 naive](demo_gui/assets/dp_square/cfg0_naive.mp4) | [▶ cfg0 ours](demo_gui/assets/dp_square/cfg0_ours.mp4) |
| | [▶ cfg1 naive](demo_gui/assets/dp_square/cfg1_naive.mp4) | [▶ cfg1 ours](demo_gui/assets/dp_square/cfg1_ours.mp4) |
| | [▶ cfg2 naive](demo_gui/assets/dp_square/cfg2_naive.mp4) | [▶ cfg2 ours](demo_gui/assets/dp_square/cfg2_ours.mp4) |

---

### Result 3 — LeRobot Image Diffusion Policy on PushT

Script: `exp_pusht_image_geowrap.py` → `results/pusht_image/`

Vision-dominant: the block and goal appear only in a 96×96 image. Three arms compared:
state-only wrapper (paper's standard), state + SE(2) image warp (affine warp of the frame into the canonical view).

| Family | # conds | Naive % | GeoWrap state-only % | GeoWrap + image warp % |
|---|---|---|---|---|
| In-distribution | 1 | 80 | 70 | 50 |
| Translation 60 px | 4 | 0 | 32 | 56 |
| Translation 100 px | 4 | 0 | 0 | 60 |
| Rotation 45°–315° | 7 | 0 | 0 | 44 |
| Rotation + translation | 3 | 0 | 0 | 50 |
| **All OOD pooled** | 18 | **0 / 360** | **26 / 360 = 7%** | **185 / 360 = 51%** |

**Key finding:** Inconsistent state + image (state-only wrapper) is *worse* than naive under rotation — correcting only the state without
fixing the image confuses the policy. Making the image consistent (possible here because the camera is fixed and top-down) recovers
~in-distribution success.

#### Demo videos — LeRobot Diffusion PushT (image)

| In-distribution | Naive | State-only | State + image warp |
|:---:|:---:|:---:|:---:|
| [▶ in-dist](demo_gui/assets/dp_pusht_image/id.mp4) | [▶ cfg0 naive](demo_gui/assets/dp_pusht_image/cfg0_naive.mp4) | [▶ cfg0 state](demo_gui/assets/dp_pusht_image/cfg0_state.mp4) | [▶ cfg0 ours](demo_gui/assets/dp_pusht_image/cfg0_ours.mp4) |
| | [▶ cfg1 naive](demo_gui/assets/dp_pusht_image/cfg1_naive.mp4) | [▶ cfg1 state](demo_gui/assets/dp_pusht_image/cfg1_state.mp4) | [▶ cfg1 ours](demo_gui/assets/dp_pusht_image/cfg1_ours.mp4) |
| | [▶ cfg2 naive](demo_gui/assets/dp_pusht_image/cfg2_naive.mp4) | [▶ cfg2 state](demo_gui/assets/dp_pusht_image/cfg2_state.mp4) | [▶ cfg2 ours](demo_gui/assets/dp_pusht_image/cfg2_ours.mp4) |

---

### Result 4 — LeRobot ACT on ALOHA Sim (transfer cube)

Script: `exp_aloha_act_geowrap.py` → `results/aloha_transfer_cube/`

ACT is joint-space (14 joint targets) and vision-dominant. The wrapper applies FK → Phi → IK on state and FK → Phi⁻¹ → IK
on actions. An "oracle" arm replaces the image with a render of the canonical scene from a shadow simulator.

**Transfer-cube (successes / 50):**

| shift | naive | GeoWrap state-only | GeoWrap + oracle image |
|---|---|---|---|
| in-dist | 42 | 41 | 41 |
| ty −20 / −10 / +10 / +20 cm | 3 / 27 / 18 / 3 | 0 / 6 / 15 / 5 | 31 / 29 / 27 / 23 |
| tx −20 / −10 / +10 / +20 cm | 2 / 19 / 31 / 8 | 1 / 17 / 3 / 0 | 12 / 29 / 15 / 0 |

**Key finding:** State-only GeoWrap is *worse than naive* for ACT because joint state says "canonical" while the image says "moved."
x/diagonal shifts move the task into an unreachable workspace region (IK error 4–20 cm) — the wrapper cannot be applied faithfully there.

#### Demo videos — ACT ALOHA

| In-distribution | Naive | GeoWrap state-only | GeoWrap + oracle view |
|:---:|:---:|:---:|:---:|
| [▶ in-dist](demo_gui/assets/act_aloha/id.mp4) | [▶ cfg0 naive](demo_gui/assets/act_aloha/cfg0_naive.mp4) | [▶ cfg0 state](demo_gui/assets/act_aloha/cfg0_state.mp4) | [▶ cfg0 ours](demo_gui/assets/act_aloha/cfg0_ours.mp4) |
| | [▶ cfg1 naive](demo_gui/assets/act_aloha/cfg1_naive.mp4) | [▶ cfg1 state](demo_gui/assets/act_aloha/cfg1_state.mp4) | [▶ cfg1 ours](demo_gui/assets/act_aloha/cfg1_ours.mp4) |
| | [▶ cfg2 naive](demo_gui/assets/act_aloha/cfg2_naive.mp4) | [▶ cfg2 state](demo_gui/assets/act_aloha/cfg2_state.mp4) | [▶ cfg2 ours](demo_gui/assets/act_aloha/cfg2_ours.mp4) |

---

### Result 5 — Community ACT on State-Based PushT Keypoints

Script: `exp_pusht_act_keypoints_geowrap.py` → `results/pusht_act_keypoints/`

Same task and input type as Result 1 but with an ACT architecture — isolates architecture effects.

| Family | # conds | Naive ACT | ACT + GeoWrap |
|---|---|---|---|
| In-distribution | 1 | 35 / 50 (70%) | 35 / 50 (identical) |
| Translation 60 / 100 px | 8 | 0 / 400 | 286 / 400 = **72%** |
| Rotation 45°–315° | 7 | 0 / 350 | 254 / 350 = **73%** |
| Rotation + translation | 3 | 0 / 150 | 106 / 150 = **71%** |
| **All OOD pooled** | 18 | **0 / 900** | **646 / 900 = 72%** |

**Conclusion:** With state input, ACT recovers in-distribution performance under GeoWrap at every OOD pose.
The ALOHA failures were caused by image-only object information and joint-space actions — not the ACT architecture.

#### Demo videos — ACT PushT keypoints

| In-distribution | Naive OOD | GeoWrap OOD |
|:---:|:---:|:---:|
| [▶ in-dist](demo_gui/assets/act_pusht/id.mp4) | [▶ cfg0 naive](demo_gui/assets/act_pusht/cfg0_naive.mp4) | [▶ cfg0 ours](demo_gui/assets/act_pusht/cfg0_ours.mp4) |
| | [▶ cfg1 naive](demo_gui/assets/act_pusht/cfg1_naive.mp4) | [▶ cfg1 ours](demo_gui/assets/act_pusht/cfg1_ours.mp4) |
| | [▶ cfg2 naive](demo_gui/assets/act_pusht/cfg2_naive.mp4) | [▶ cfg2 ours](demo_gui/assets/act_pusht/cfg2_ours.mp4) |

---

### Peg-in-Hole Canonicalization

Short videos showing the canonicalization process and resulting policy execution at various peg radii and approach angles:

| Canonicalization process | Policy execution |
|:---:|:---:|
| [▶ r100 a135](pih_canon/videos/canonicalization_process_r100_a135.mp4) | [▶ r100 a135](pih_canon/videos/pih_r100_a135.mp4) |
| [▶ r100 a270](pih_canon/videos/canonicalization_process_r100_a270.mp4) | [▶ r100 a270](pih_canon/videos/pih_r100_a270.mp4) |
| | [▶ r160 a180](pih_canon/videos/pih_r160_a180.mp4) |
| | [▶ r160 a270](pih_canon/videos/pih_r160_a270.mp4) |
| | [▶ r220 a135](pih_canon/videos/pih_r220_a135.mp4) |

---

## Setup

### DP checkpoints (equidiff + diffusion_policy)

```bash
# install equidiff and its diffusion_policy fork as described in Chi et al.
pip install -e diffusion_policy/
```

### LeRobot checkpoints

```bash
git clone https://github.com/huggingface/lerobot ~/lerobot
# for RTX 5090 (needs torch >= 2.7):
python -m venv .venv-lerobot-cu128
.venv-lerobot-cu128/bin/pip install torch>=2.7 --index-url https://download.pytorch.org/whl/cu128
.venv-lerobot-cu128/bin/pip install -e ~/lerobot
```

---

## Running the experiments

```bash
# DP PushT low-dim
python exp_pusht_geowrap.py

# DP Square low-dim
python exp_square_geowrap.py

# LeRobot image Diffusion Policy on PushT (needs cu128 venv)
PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python exp_pusht_image_geowrap.py --n 20

# LeRobot ACT on ALOHA sim
PYTHONPATH=~/lerobot python exp_aloha_act_geowrap.py

# Community ACT PushT keypoints
PYTHONPATH=~/lerobot python exp_pusht_act_keypoints_geowrap.py

# Generate videos
python video_pusht_geowrap.py
python video_square_geowrap.py
python video_pusht_image_geowrap.py
python video_aloha_act_geowrap.py
```

---

## Repository structure

```
geowrap.py                        # core GeoWrap class (policy-agnostic)
exp_pusht_geowrap.py              # Result 1: DP PushT low-dim
exp_square_geowrap.py             # Result 2: DP Square low-dim
exp_pusht_image_geowrap.py        # Result 3: LeRobot image DP PushT
exp_aloha_act_geowrap.py          # Result 4: LeRobot ACT ALOHA
exp_pusht_act_keypoints_geowrap.py# Result 5: community ACT PushT keypoints
video_*.py                        # video-generation scripts for each task
ckpt/                             # downloaded checkpoints (not tracked)
results/                          # output CSVs, tables, figures, videos
demo_gui/                         # interactive HTML demo + asset videos
pih_canon/videos/                 # peg-in-hole canonicalization videos
diffusion_policy/                 # Chi et al. policy code (submodule / local copy)
```

---

## Protocol

For each checkpoint:
1. **In-distribution baseline** — confirm the checkpoint behaves as reported.
2. **Naive OOD** — run the unmodified policy at shifted/rotated task configurations.
3. **GeoWrap OOD** — wrap the same checkpoint and re-run at the same OOD configurations.

Canonical frame = the object/fixture that never moved during training (PushT goal pose, Square peg, can target bin).
