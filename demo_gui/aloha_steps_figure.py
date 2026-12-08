"""Step-by-step figure of the ALOHA oracle canonicalization.

Columns: 1 real scene (cube moved) | 2 cube moved back, arms unchanged | 3 arms re-posed by FK -> Phi -> IK
(= canonical scene fed to the policy). Rows: top camera (the policy's view) and an angled view, at two moments.
Orange ring: where the right gripper really is. Blue ring: where it should be in the canonical scene.

    cd ~/geowrap_pretrained
    MUJOCO_GL=egl PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python demo_gui/aloha_steps_figure.py
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, torch, cv2, mujoco
import exp_aloha_act_geowrap as AL

DY, SEED, MOMENTS = -20, 0, (0, 140)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
policy, cfg = AL.load_policy('transfer_cube', dev)
sc, rend = AL.AlohaScene('transfer_cube'), AL.Renderer('transfer_cube')
m, d = rend.ph.model.ptr, rend.ph.data.ptr
cam_ids = {c: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) for c in ('top', 'angle')}
right_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'vx300s_right/gripper_link')


def render(qpos, cam):
    rend.ph.data.qpos[:] = qpos
    mujoco.mj_forward(m, d)
    return rend.ph.render(height=480, width=640, camera_id=cam).copy()


def project(X, cam):
    """World point -> pixel for a MuJoCo camera (looks along -z, y up)."""
    cid = cam_ids[cam]
    p, R = rend.ph.data.cam_xpos[cid].copy(), rend.ph.data.cam_xmat[cid].reshape(3, 3).copy()
    f = 0.5 * 480 / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
    Xc = R.T @ (np.asarray(X) - p)
    return int(320 + f * Xc[0] / -Xc[2]), int(240 - f * Xc[1] / -Xc[2])


def gripper_pos(qpos):
    rend.ph.data.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    return rend.ph.data.xpos[right_body].copy()


# ---- run the oracle episode and keep the states at the chosen moments
q = sc.reset(SEED, 0, DY); q, _ = sc.preposition(); policy.reset()
snaps, batch = {}, None
for t in range(max(MOMENTS) + 1):
    if t % cfg.n_action_steps == 0:
        st = sc.phi_state(q); qp = AL.canonical_qpos(sc, st)
        batch = {'observation.images.top': torch.from_numpy(rend.render(qp)[None].copy()).to(dev).permute(0, 3, 1, 2).float() / 255,
                 'observation.state': torch.from_numpy(st[None].astype(np.float32)).to(dev)}
    if t in MOMENTS:
        real = sc.ph.data.qpos.copy()
        cube_back = real.copy(); cube_back[16:19] -= sc.t                 # step 1: only the cube moved back
        canon = AL.canonical_qpos(sc, sc.phi_state(q))                    # step 2+3: arms re-posed by FK -> Phi -> IK
        snaps[t] = (real, cube_back, canon)
    with torch.no_grad():
        a = policy.select_action(batch).cpu().numpy()[0]
    q, r = sc.step(sc.phi_inv_action(a, q))

# ---- compose
W, H = 384, 288
ORANGE, BLUE = (255, 140, 0), (40, 110, 230)
titles = ['1  Real scene (cube moved 20 cm)', '2  Cube moved back, arms unchanged', '3  Arms re-posed (FK, PHI, IK)']
rows = []
for t in MOMENTS:
    real, cube_back, canon = snaps[t]
    g_real, g_canon = gripper_pos(real), gripper_pos(canon)
    for cam in ('top', 'angle'):
        panels = []
        for k, qp in enumerate((real, cube_back, canon)):
            img = render(qp, cam)
            cv2.circle(img, project(g_real, cam), 16, ORANGE, 3, cv2.LINE_AA)
            if k > 0:
                cv2.circle(img, project(g_canon, cam), 16, BLUE, 3, cv2.LINE_AA)
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            head = np.full((30, W, 3), 255, np.uint8)
            label = titles[k] if not rows else ''
            cv2.putText(head, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
            panels.append(np.concatenate([head, img], 0))
        side = np.full((H + 30, 150, 3), 255, np.uint8)
        for j, s in enumerate([f'step {t}', f'{cam} camera', '(policy view)' if cam == 'top' else '(side view)']):
            cv2.putText(side, s, (8, 120 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
        gap = np.full((H + 30, 6, 3), 255, np.uint8)
        rows.append(np.concatenate([side, panels[0], gap, panels[1], gap, panels[2]], 1))
legend = np.full((40, rows[0].shape[1], 3), 255, np.uint8)
cv2.circle(legend, (170, 20), 9, ORANGE, 3, cv2.LINE_AA)
cv2.putText(legend, 'where the right gripper really is', (186, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
cv2.circle(legend, (520, 20), 9, BLUE, 3, cv2.LINE_AA)
cv2.putText(legend, 'where it should be in the canonical scene', (536, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
sheet = np.concatenate(rows + [legend], 0)
out = os.path.join(ROOT, 'demo_gui/aloha_oracle_steps.png')
cv2.imwrite(out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR)); print('saved', out)
