"""Images for the image-canonicalization explainer page.

Push-T  : training scene, moved scene (what the camera sees), the SE(2)-warped image, and |warped - training|.
ALOHA   : moved scene from the policy's top camera, a plane-homography warp computed from the camera calibration
          (the real-world recipe), the oracle canonical render used in our experiments, and the difference maps.

    cd ~/geowrap_pretrained
    MUJOCO_GL=egl PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python demo_gui/render_canon_explainer.py
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'demo_gui'))
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, cv2, mujoco
from common import save_jpg
from geowrap import GeoWrap, rot2

OUT = os.path.join(ROOT, 'demo_gui/canon_assets'); os.makedirs(OUT, exist_ok=True)
stats = {}


def diffmap(a, b, gain=3):
    d = np.abs(a.astype(float) - b.astype(float)).mean(-1)
    v = np.clip(d * gain, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(255 - v, cv2.COLORMAP_BONE)[..., ::-1], float(d.mean())


def up(img, s=4):
    return cv2.resize(img, (img.shape[1] * s, img.shape[0] * s), interpolation=cv2.INTER_NEAREST)


# ------------------------------------------------------------------ Push-T: exact SE(2) warp ----------------------
import exp_pusht_image_geowrap as IM
GOAL0 = IM.GOAL0
dx, dy, dth = 60, -60, 90
goal = GOAL0 + np.array([dx, dy, np.deg2rad(dth)])
w = GeoWrap(rot2(GOAL0[2]), GOAL0[:2]); w.update(rot2(goal[2]), goal[:2])
seed = IM.make_episodes(goal, w, 1)[0][0][0]
st0 = IM.canonical_state(seed)
_, o0 = IM.new_env(GOAL0, seed, st0)                       # training frame
_, o1 = IM.new_env(goal, seed, IM.carry(st0, w))          # what the camera sees after the goal moved
M = IM.image_warp_matrix(w)
warped = IM.warp_image(o1['pixels'], M)
for name, img in (('pusht_train', o0['pixels']), ('pusht_moved', o1['pixels']), ('pusht_warped', warped)):
    save_jpg(up(img), f'{OUT}/{name}.jpg', 92)
dm, raw_err = diffmap(o1['pixels'], o0['pixels'])
save_jpg(up(dm), f'{OUT}/pusht_diff_raw.jpg', 92)
dm, warp_err = diffmap(warped, o0['pixels'])
save_jpg(up(dm), f'{OUT}/pusht_diff_warped.jpg', 92)
stats['pusht'] = dict(dx=dx, dy=dy, dth=dth, raw_err=round(raw_err, 2), warp_err=round(warp_err, 2),
                      M=np.round(M, 4).tolist(), px=96 / 512)
print('pusht', stats['pusht'])

# ------------------------------------------------------------------ ALOHA: homography vs oracle --------------------
import exp_aloha_act_geowrap as AL
shift_cm = -20
sc = AL.AlohaScene('transfer_cube'); sc.reset(0, 0, shift_cm)
for _ in range(10):                                        # let the cube settle on the table
    sc.step(sc.state())
ph = sc.ph
rend = AL.Renderer('transfer_cube')
H_img, W_img = 480, 640
moved = rend.render(ph.data.qpos.copy())
q_canon = sc.phi_state(sc.state())
oracle = rend.render(AL.canonical_qpos(sc, q_canon))      # what we fed the policy (simulator-only)

# camera model of the 'top' camera: intrinsics from fovy, extrinsics from the model (this is "calibration")
m, d = ph.model.ptr, ph.data.ptr
cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, 'top')
mujoco.mj_forward(m, d)
cam_p = ph.data.cam_xpos[cid].copy(); cam_R = ph.data.cam_xmat[cid].reshape(3, 3).copy()
f = 0.5 * H_img / np.tan(np.deg2rad(m.cam_fovy[cid]) / 2)
K = np.array([[f, 0, W_img / 2], [0, f, H_img / 2], [0, 0, 1]])


def project(X):
    Xc = cam_R.T @ (np.asarray(X) - cam_p)                  # MuJoCo camera: x right, y up, looks along -z
    return np.array([K[0, 2] + f * Xc[0] / -Xc[2], K[1, 2] - f * Xc[1] / -Xc[2]])


cube = ph.data.qpos[16:19].copy()
z_table = cube[2] - 0.02                                   # cube half-size 2 cm
t = np.array([0, shift_cm / 100, 0])
plane = [np.array([x, y, z_table]) for x in (-0.25, 0.25) for y in (0.25, 0.75)]
src = np.float32([project(X) for X in plane])              # pixels of plane points in the moved image
dst = np.float32([project(X - t) for X in plane])          # the same points after undoing the shift
Hm = cv2.getPerspectiveTransform(src, dst)
homog = cv2.warpPerspective(moved, Hm, (W_img, H_img), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))

# true canonical view of everything the camera sees, for reference: robot as in the moved scene (it does not move),
# cube shifted back. This is what a homography could at best reproduce for the table and the cube.
qp_ref = ph.data.qpos.copy(); qp_ref[16:19] -= t
cube_back = rend.render(qp_ref)

for name, img in (('aloha_moved', moved), ('aloha_homography', homog), ('aloha_oracle', oracle), ('aloha_cubeback', cube_back)):
    save_jpg(img, f'{OUT}/{name}.jpg', 90)
dm, e_h = diffmap(homog, oracle, gain=2); save_jpg(dm, f'{OUT}/aloha_diff_homography.jpg', 90)
dm, e_m = diffmap(moved, oracle, gain=2); save_jpg(dm, f'{OUT}/aloha_diff_raw.jpg', 90)
c_px_moved, c_px_canon = project(cube), project(cube - t)
c_px_warped = cv2.perspectiveTransform(np.float32([[c_px_moved]]), Hm)[0, 0]
stats['aloha'] = dict(shift_cm=shift_cm, fovy=float(m.cam_fovy[cid]), f_px=round(f, 1), cam_pos=np.round(cam_p, 3).tolist(),
                      raw_err=round(e_m, 2), homog_err=round(e_h, 2),
                      cube_px_after_warp=np.round(c_px_warped, 1).tolist(), cube_px_canonical=np.round(c_px_canon, 1).tolist(),
                      H=np.round(Hm, 4).tolist())
print('aloha', stats['aloha'])
json.dump(stats, open(f'{OUT}/stats.json', 'w'), indent=1)
