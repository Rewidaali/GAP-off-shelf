# Image canonicalization on the far-start peg-in-hole policy (T3)

Policy: `bc_farstart_cam_20260427_072700` (CamMLPPolicy; inputs: 21-D state + camera_8 front + camera_12 **wrist**, 84x84).
Protocol: the author's `run_eval` from `eval_bc_farstart.py`, unchanged (start_align, mode=static, no DMP, bounds on),
25 starts (training start + rings of 10/16/22 cm x 8 angles), 5 episodes each. `canon_eval.py` only swaps the
images the policy receives and, for the corrected rows, the start_align geometry (via a subclass; the author's file is untouched).

## Result (moved starts: 120 episodes per method)

| Method | Training start | 10 cm | 16 cm | 22 cm | **All moved** (95% CI) |
|---|---|---|---|---|---|
| Naive | 4/5 | 62% | 55% | 40% | **52%** [44, 61] |
| State-only, original code | 0/5 | 0% | 0% | 0% | **0%** [0, 3] |
| State-only, corrected | 5/5 | 18% | 20% | 18% | **18%** [12, 26] |
| + training-frame retrieval | 4/5 | 85% | 82% | 60% | **76%** [67, 83] |
| + oracle canonical render | 5/5 | 82% | 92% | 62% | **79%** [71, 85] |

Per direction (all rings): corrected state-only succeeds only at 45-90 deg, i.e. next to the training direction
(45 deg); with canonical images success is 12-14/15 in most directions (weakest at 225 deg: 7/15).

## What was wrong with the original state-only wrapper (start_align)
1. `v_train` was the **commanded** far-start offset (0.15, 0.10, 0.12), `v_real` the **actual** TCP. The arm stops
   ~10 cm short of the commanded start (bounds) in training and test alike, so even at the training start the
   wrapper applied a 45 deg rotation and 0.65 scale. Fix: `v_train` = training TCP start - hole, measured from the
   demos: (0.4548, 0.0531, 0.1387) - (0.4032, 0.0009, 0.019).
2. Pivot mismatch: positions were rotated about the port sensor (z = 0.019) but re-centred on
   `TRAINING_PORT_POS` (z = 0), shifting every position 19 mm down. Fix: same hole reference on both sides.
3. Observations used the full 3D Rodrigues rotation, actions a vertical-axis rotation. When the start vectors differ
   in elevation the 3D axis tilts and maps lateral offsets into vertical ones: the policy believed it was 6 mm from
   the hole while it was 25 mm beside it. Fix: the same vertical-axis rotation about the hole for state and action,
   no scaling (Phi^-1 is then exactly the inverse of Phi).

Also: camera_12 is the wrist camera (`handcam_rgb`, attached to `tool0_link`); `--img_transform` rotated only the
front image about the image centre, and its wrist view stays wrong (see `snap_r160_a180.png`).

## Image methods
- **oracle**: a second MjData on the same model; arm posed by damped-least-squares IK so the pinch site reaches
  the canonical TCP (orientation kept), mocap at the canonical controller pose; renders cameras 8 and 12 with the
  env's own renderer settings. Check: identical to the real images at the training start (0.5-0.7 grey levels).
- **retrieval**: nearest training frame by canonical TCP position (17,446 frames from the 200 demos), feeding that
  frame's stored camera_8 / camera_12 images. Needs no simulator: applicable on a real robot.

## Files and commands
    MUJOCO_GL=egl ~/miniconda3/envs/equi/bin/python canon_eval.py --img {raw,oracle,retrieval} [--mode none] [--fix 0|1|2] --n_eps 5 --out results/<name>
    python3 analyze.py
    MUJOCO_GL=egl ~/miniconda3/envs/equi/bin/python snapshots.py --tag r160_a180
`results/` (final), `results_tilted/` (partial runs with fix 1, superseded), `logs/`, `snap_r160_a180.png`.
