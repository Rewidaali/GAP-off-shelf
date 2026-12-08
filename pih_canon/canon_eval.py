"""Image canonicalization for the far-start peg-in-hole policy (bc_farstart_cam_20260427_072700).

Runs the author's own `run_eval` from eval_bc_farstart.py unchanged and only replaces the two images the policy
receives (camera_8 front, camera_12 wrist), so every method shares the same control loop and flags as the
original spatial sweep (start_align=True, mode="static", no DMP unless --dmp).

Image methods (--img):
  raw        images as rendered (the paper's state-only wrapper; with --mode none: the naive policy)
  oracle     a shadow copy of the scene renders both cameras with the arm posed at the canonical TCP position
             (IK on the pinch site) and the mocap target at the canonical controller position. Simulator only.
  retrieval  the two images of the training frame whose recorded TCP position is closest to the canonical TCP
             position (nearest neighbour over the 200 demonstrations). Needs no simulator: usable on a real robot.

    cd ~/geowrap_pretrained/pih_canon
    MUJOCO_GL=egl ~/miniconda3/envs/equi/bin/python canon_eval.py --img oracle --positions train,r100_a090 --n_eps 2
"""
import argparse, csv, json, os, sys, time
from pathlib import Path

PKG = Path('/home/rewida/equidiff/peg_and_hole_data/mujoco_sim')
TRAIN = PKG / 'mujoco_sim/training'
RUN = TRAIN / 'runs/bc_farstart_cam_20260427_072700'
DEMOS = PKG / 'mujoco_sim/demonstration_data/farstart/demo_200_farstart_episodes.pt'
sys.path.insert(0, str(PKG))
os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np, torch, mujoco as mj
import gymnasium as gym
from PIL import Image
from scipy.spatial import cKDTree
import mujoco_sim.training.eval_bc_farstart as E

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'demo_frames.npz'
CAP = {'env': None, 'tf': None, 'method': 'raw', 'log': [], 'pix': []}


# ------------------------------------------------------------------ capture env and transformer ---------------------
_orig_make = gym.make
def _make(*a, **k):
    env = _orig_make(*a, **k)
    CAP['env'] = env
    CAP['shadow'] = None
    return env
E.gym.make = _make


# Training geometry measured from the 200 demonstrations (training_geometry.npz): the TCP's actual start (the arm
# stops short of the commanded far start in training too) and the hole (port sensor; insertions end there).
_G = np.load(HERE / 'training_geometry.npz')
HOLE_TRAIN = np.array([float(_G['hole_xy'][0]), float(_G['hole_xy'][1]), 0.019])
V_TRAIN_TCP = _G['tcp0'] - HOLE_TRAIN


class _RecTransformer(E.ActionTransformer):
    """Records the instance. With CAP['fix'], start_align compares like with like: the actual TCP start of the
    training demos (not the commanded offset) against the actual TCP now, around the same hole reference, so the
    transform is exactly the identity at the training start."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        CAP['tf'] = self

    def update_from_start(self, v_train_3d, v_real_3d, hole_real):
        if CAP.get('fix'):
            v_train_3d = V_TRAIN_TCP
        super().update_from_start(v_train_3d, v_real_3d, hole_real)
        if CAP.get('fix'):
            self.training_pivot = HOLE_TRAIN.copy()
        if CAP.get('fix', 0) >= 2:
            # Rigid and consistent: the same rotation about the vertical axis through the hole for state and
            # action, no scaling. The 3D Rodrigues rotation tilts its axis when the start vectors differ in
            # elevation, which maps lateral offsets near the hole into vertical ones (the policy then believes
            # it is above the hole while it is 25 mm beside it).
            self.R3d = self._R_action.copy()
            self.scale = 1.0
E.ActionTransformer = _RecTransformer


# ------------------------------------------------------------------ canonical image sources -------------------------
class Shadow:
    """Second MjData on the same model: pose the arm by IK and render the policy's cameras."""

    def __init__(self, uw):
        self.m = uw._model
        self.d = mj.MjData(self.m)
        self.site = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_SITE, 'pinch')
        self.dof = np.asarray(uw._ur5e_dof_ids)
        self.cams = list(uw._camera_obs_ids)                      # [8, 12]
        self.r = mj.Renderer(self.m, height=480, width=640)
        self.q = None

    def ik(self, d_real, p_target, iters=50):
        R_target = d_real.site_xmat[self.site].reshape(3, 3).copy()  # keep the real gripper orientation
        q = (self.q if self.q is not None else d_real.qpos[self.dof]).copy()
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        lo, hi = self.m.jnt_range[self.dof, 0], self.m.jnt_range[self.dof, 1]
        for _ in range(iters):
            self.d.qpos[self.dof] = q
            mj.mj_kinematics(self.m, self.d); mj.mj_comPos(self.m, self.d)
            p = self.d.site_xpos[self.site]; R = self.d.site_xmat[self.site].reshape(3, 3)
            ev = np.zeros(3); mj.mju_mat2Quat(qe := np.zeros(4), (R_target @ R.T).ravel()); mj.mju_quat2Vel(ev, qe, 1.0)
            e = np.concatenate([p_target - p, ev])
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-3:
                break
            mj.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, self.dof], jr[:, self.dof]])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), lo, hi)
        self.q = q
        return q, float(np.linalg.norm(e[:3]))

    def render(self, d_real, tcp_canon, ctrl_canon):
        self.d.qpos[:] = d_real.qpos
        self.d.mocap_pos[:] = d_real.mocap_pos; self.d.mocap_quat[:] = d_real.mocap_quat
        q, err = self.ik(d_real, tcp_canon)
        self.d.qpos[self.dof] = q
        self.d.mocap_pos[0] = ctrl_canon
        mj.mj_forward(self.m, self.d)
        out = []
        for c in self.cams:
            self.r.update_scene(self.d, camera=c)
            out.append(self.r.render().copy())
        return out, err


def load_demo_frames():
    if CACHE.exists():
        z = np.load(CACHE)
        return z['tcp'], z['c8'], z['c12']
    raw = torch.load(DEMOS, weights_only=False)
    tcp, c8, c12 = [], [], []
    for ep in raw.values():
        for st in ep.values():
            tcp.append(st['state'][6:9].numpy()); c8.append(st['camera_8'].numpy()); c12.append(st['camera_12'].numpy())
    tcp, c8, c12 = np.stack(tcp), np.stack(c8), np.stack(c12)
    np.savez_compressed(CACHE, tcp=tcp, c8=c8, c12=c12)
    return tcp, c8, c12


_orig_extract = E.extract_images
def _to_tensor(imgs84):
    return torch.cat([torch.from_numpy(np.ascontiguousarray(i)).float().permute(2, 0, 1) / 255.0 for i in imgs84], 0)


def _resize84(img):
    return np.array(Image.fromarray(img).resize((E.IMG_SIZE[1], E.IMG_SIZE[0]), Image.BILINEAR))


def canon_extract(obs_dict, rotation_z_deg=0.0, keys=None, rotate_keys=None):
    t, raws, rot = _orig_extract(obs_dict, rotation_z_deg=rotation_z_deg, keys=keys, rotate_keys=rotate_keys)
    tf, method = CAP['tf'], CAP['method']
    if method == 'raw' or tf is None:
        return t, raws, rot
    s_canon = tf.transform_obs(E.extract_state(obs_dict))
    tcp_c, ctrl_c = s_canon[6:9].astype(np.float64), s_canon[0:3].astype(np.float64)
    uw = CAP['env'].unwrapped
    if method == 'oracle':
        if CAP.get('shadow') is None:
            CAP['shadow'] = Shadow(uw)
        full, err = CAP['shadow'].render(uw._data, tcp_c, ctrl_c)
        imgs = [_resize84(f) for f in full]
        CAP['log'].append(err)
    else:                                                          # retrieval
        i = int(CAP['tree'].query(tcp_c)[1])
        imgs = [CAP['c8'][i], CAP['c12'][i]]
        CAP['log'].append(float(np.linalg.norm(CAP['tcp'][i] - tcp_c)))
    CAP['pix'].append(float(np.mean([np.abs(a.astype(float) - b.astype(float)).mean() for a, b in zip(imgs, raws)])))
    return _to_tensor(imgs), imgs, imgs
E.extract_images = canon_extract


# ------------------------------------------------------------------ sweep -----------------------------------------
def positions():
    out = {'train': (0.150, 0.100)}
    for r in (100, 160, 220):
        for a in range(0, 360, 45):
            out[f'r{r}_a{a:03d}'] = (r / 1000 * np.cos(np.deg2rad(a)), r / 1000 * np.sin(np.deg2rad(a)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img', default='raw', choices=['raw', 'oracle', 'retrieval'])
    ap.add_argument('--mode', default='static', choices=['static', 'none'])
    ap.add_argument('--positions', default='all')
    ap.add_argument('--n_eps', type=int, default=5)
    ap.add_argument('--dmp', default=None)
    ap.add_argument('--fix', type=int, default=2,
                    help='0: original start_align; 1: training TCP start + hole pivot; 2: 1 + vertical-axis rotation, no scale')
    ap.add_argument('--out', default=str(HERE / 'results'))
    args = ap.parse_args()
    CAP['method'] = args.img
    CAP['fix'] = args.fix if args.mode != 'none' else 0
    if args.img == 'retrieval':
        CAP['tcp'], CAP['c8'], CAP['c12'] = load_demo_frames()
        CAP['tree'] = cKDTree(CAP['tcp'])
        print(f'retrieval bank: {len(CAP["tcp"])} training frames', flush=True)
    pos = positions()
    tags = list(pos) if args.positions == 'all' else args.positions.split(',')
    label = 'naive' if args.mode == 'none' else f"state{['(orig)', '(fix1)', ''][args.fix]}+{args.img}"
    os.makedirs(args.out, exist_ok=True)
    rows = Path(args.out) / 'episodes.csv'; new = not rows.exists()
    f = open(rows, 'a', newline=''); wr = csv.writer(f)
    if new:
        wr.writerow(['method', 'tag', 'dx_mm', 'dy_mm', 'episode', 'success', 'steps', 'final_xy_mm', 'canon_err_mm_p95'])
    for tag in tags:
        dx, dy = pos[tag]
        CAP['log'] = []; CAP['pix'] = []; CAP['shadow'] = None
        ep_out = []
        t0 = time.time()
        E.run_eval(run_dir=RUN, translation=[0, 0, 0], rotation_z=0.0, mode=args.mode, n_episodes=args.n_eps,
                   render=False, verbose=False, start_align=(args.mode != 'none'), no_bounds=False,
                   dmp_path=args.dmp, far_start_override=[dx, dy, 0.12], ep_data_out=ep_out)
        err = float(np.percentile(CAP['log'], 95)) * 1000 if CAP['log'] else float('nan')
        for k, e in enumerate(ep_out):
            wr.writerow([label, tag, round(dx * 1000, 1), round(dy * 1000, 1), k, int(bool(e.get('success'))),
                         e.get('steps'), round(float(e.get('final_xy_dist_mm', float('nan'))), 2), round(err, 2)])
        f.flush()
        n_ok = sum(bool(e.get('success')) for e in ep_out)
        print(json.dumps({'method': label, 'tag': tag, 'ok': f'{n_ok}/{len(ep_out)}', 'canon_err_mm_p95': round(err, 2),
                          'img_vs_real_first': round(CAP['pix'][0], 2) if CAP['pix'] else None}),
              f'| {time.time() - t0:.0f}s', flush=True)
    f.close()


if __name__ == '__main__':
    main()
