"""GeoWrap on the public Diffusion Policy low-dim Square checkpoint (Chi et al. release, not trained by us).

Robomimic Square (NutAssemblySquare): pick the square nut and place it on the square peg. In every training
demo the peg fixture (both pegs) sits at the same place. We move the fixture by a planar rigid transform
(translation + rotation about vertical), carry the nut's sampled start pose with it (relative layout stays
in-distribution), and compare on identical seeds:

    naive           frozen policy, standard robot start
    geowrap         Alg. 1: robot pre-positioned to Phi^-1(start EEF pose), then Phi / Phi^-1 every step
    geowrap_noinit  Phi / Phi^-1 every step, standard robot start (ablation of the initial-config transfer)

Run from the diffusion_policy repo root in the `equidiff` env:
    python ../exp_square_geowrap.py --n 20 --out ../results/square
"""
import argparse, collections, copy, csv, glob, json, os, sys, time
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from scipy.spatial.transform import Rotation as Rot
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from smoke_test_dp_pusht import load_policy
from geowrap import GeoWrap

HERE = os.path.dirname(os.path.abspath(__file__))
OBS_KEYS = ['object', 'robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos']
# object = [nut_pos(3), nut_quat(4, xyzw), nut_to_eef_pos(3), nut_to_eef_quat(4)]; the *_to_eef part is the
# nut pose in the gripper frame, invariant when the whole scene moves rigidly, so it passes through unchanged.

ENV_META = {
    'env_name': 'NutAssemblySquare', 'type': 1,
    'env_kwargs': {
        'has_renderer': False, 'has_offscreen_renderer': False, 'ignore_done': True,
        'use_object_obs': True, 'use_camera_obs': False, 'control_freq': 20,
        'controller_configs': {
            'type': 'OSC_POSE', 'input_max': 1, 'input_min': -1,
            'output_max': [0.05, 0.05, 0.05, 0.5, 0.5, 0.5], 'output_min': [-0.05, -0.05, -0.05, -0.5, -0.5, -0.5],
            'kp': 150, 'damping': 1, 'impedance_mode': 'fixed', 'kp_limits': [0, 300], 'damping_limits': [0, 10],
            'position_limits': None, 'orientation_limits': None, 'uncouple_pos_ori': True,
            'control_delta': False,            # checkpoint was trained with abs_action=True
            'interpolation': None, 'ramp_ratio': 0.2},
        'robots': ['Panda'], 'camera_depths': False, 'camera_heights': 84, 'camera_widths': 84,
        'reward_shaping': False}}

CONDITIONS = (
    [('in_dist', 0, 0, 0)]
    + [(f'tx{d:+d}cm', d, 0, 0) for d in (-10, -5, 5, 10)]
    + [(f'ty{d:+d}cm', 0, d, 0) for d in (-10, -5, 5, 10)]
    + [(f'rz{a:+d}', 0, 0, a) for a in (-90, -45, -30, -15, 15, 30, 45, 90)]
    + [('rz+30_tx+5', 5, 0, 30), ('rz-45_tx-10', -10, 0, -45), ('rz+45_ty+10', 0, 10, 45), ('rz-30_ty-5', 0, -5, -30)]
)
MODES = ('naive', 'geowrap', 'geowrap_noinit')


def make_env(render=False):
    ObsUtils.initialize_obs_modality_mapping_from_dict({'low_dim': OBS_KEYS})
    meta = copy.deepcopy(ENV_META)
    if render:
        meta['env_kwargs']['has_offscreen_renderer'] = True
    return EnvUtils.create_env_from_metadata(env_meta=meta, render=False, render_offscreen=render, use_image_obs=False)


def quat_xyzw_to_R(q):
    return Rot.from_quat(q).as_matrix()


def R_to_quat_xyzw(R):
    return Rot.from_matrix(R).as_quat()


class SquareScene:
    """One robomimic env + the scene move + the wrapper for one episode."""

    def __init__(self, env, rot_tf):
        self.env, self.rs, self.rot_tf = env, env.env, rot_tf
        sim = self.rs.sim
        self.peg_ids = [sim.model.body_name2id('peg1'), sim.model.body_name2id('peg2')]

    def obs(self):
        o = self.env.get_observation()
        return np.concatenate([o[k] for k in OBS_KEYS]).astype(np.float64)

    def reset(self, seed, dx_cm, dy_cm, dth_deg):
        np.random.seed(seed)                      # robosuite samplers use the global numpy RNG (as in DP)
        self.env.reset()
        sim = self.rs.sim
        peg1 = sim.data.body_xpos[self.peg_ids[0]].copy()
        R0 = np.eye(3)
        c = peg1 + np.array([dx_cm / 100, dy_cm / 100, 0.0])
        R = Rot.from_euler('z', dth_deg, degrees=True).as_matrix()
        self.wrap = GeoWrap(R0, peg1)
        self.wrap.update(R, c)
        # move the peg fixture rigidly about peg1 (static bodies: edit the model, then forward)
        qz = Rot.from_matrix(R).as_quat()                                      # xyzw
        for bid in self.peg_ids:
            p = sim.model.body_pos[bid].copy()
            sim.model.body_pos[bid] = self.wrap.act_abs(p)
            q_old = sim.model.body_quat[bid][[1, 2, 3, 0]]                     # wxyz -> xyzw
            q_new = (Rot.from_quat(qz) * Rot.from_quat(q_old)).as_quat()
            sim.model.body_quat[bid] = q_new[[3, 0, 1, 2]]
        # carry the sampled nut pose with the fixture
        nut = self.rs.nuts[self.rs.nut_id]
        jq = sim.data.get_joint_qpos(nut.joints[0]).copy()                     # pos(3) + quat wxyz
        o_can = self.obs()                                                     # unmoved scene
        self.qref = {'nut': o_can[3:7].copy(), 'eef': o_can[17:21].copy()}    # sign references
        pos = self.wrap.act_abs(jq[:3])
        q = (Rot.from_matrix(R) * Rot.from_quat(jq[[4, 5, 6, 3]])).as_quat()
        sim.data.set_joint_qpos(nut.joints[0], np.concatenate([pos, q[[3, 0, 1, 2]]]))
        sim.data.set_joint_qvel(nut.joints[0], np.zeros(6))
        sim.forward()
        o = self.obs()
        self.eef0 = self._ctrl_pose()
        return o

    def _ctrl_pose(self):
        # the OSC controller tracks the grip site, whose frame is the obs `eef_quat` frame rotated 90 deg about
        # the tool axis, so the absolute orientation goal must be expressed in the controller frame
        c = self.rs.robots[0].controller
        c.update(force=True)
        return c.ee_pos.copy(), c.ee_ori_mat.copy()

    def preposition(self, max_steps=80, tol_pos=0.004, tol_deg=2.0):
        """Alg. 1 step 2: move the EEF to Phi^-1(start pose) with the same OSC controller, gripper open."""
        p0, R0 = self.eef0
        tgt_p, tgt_R = self.wrap.act_abs(p0), self.wrap.act_rot(R0)
        aa = Rot.from_matrix(tgt_R).as_rotvec()
        for k in range(max_steps):
            self.env.step(np.concatenate([tgt_p, aa, [-1.0]]))
            p, Rc = self._ctrl_pose()
            ep = np.linalg.norm(p - tgt_p)
            ea = np.degrees(Rot.from_matrix(Rc.T @ tgt_R).magnitude())
            if ep < tol_pos and ea < tol_deg:
                break
        return self.obs(), float(ep), float(ea)

    def near_joint_limit(self, margin_deg=3.0):
        rob = self.rs.robots[0]
        sim = self.rs.sim
        q = sim.data.qpos[rob._ref_joint_pos_indexes]
        lo, hi = sim.model.jnt_range[rob._ref_joint_indexes].T
        m = np.radians(margin_deg)
        return bool(np.any((q < lo + m) | (q > hi - m)))

    # ---- wrapper ------------------------------------------------------------------------------------
    def phi_obs(self, o):
        """Phi on the state. Quaternions are sign-ambiguous and the network only knows the signs it saw in
        training, so each wrapped quaternion is kept sign-continuous, starting from the unmoved scene's value
        (for the identity transform this reproduces the raw observation exactly)."""
        o = o.copy()
        w = self.wrap
        o[0:3] = w.obs_pos(o[0:3])
        o[14:17] = w.obs_pos(o[14:17])
        for key, sl in (('nut', slice(3, 7)), ('eef', slice(17, 21))):
            q = R_to_quat_xyzw(w.obs_rot(quat_xyzw_to_R(o[sl])))
            if np.dot(q, self.qref[key]) < 0:
                q = -q
            self.qref[key] = q
            o[sl] = q
        return o

    def to_env_action(self, a10, wrapped):
        pos, rot6, g = a10[:3], a10[3:9], a10[9:]
        aa = self.rot_tf.inverse(rot6)                                          # rotation_6d -> axis_angle
        if wrapped:
            pos = self.wrap.act_abs(pos)
            aa = Rot.from_matrix(self.wrap.act_rot(Rot.from_rotvec(aa).as_matrix())).as_rotvec()
        return np.concatenate([pos, aa, g])


def run_condition(policy, cfg, envs, rot_tf, seeds, dx, dy, dth, device, max_steps=400):
    To, Ta = cfg.n_obs_steps, cfg.n_action_steps
    jobs = [(m, s) for m in MODES for s in seeds]
    assert len(envs) >= len(jobs)
    scenes, hist, info = [], [], []
    for (mode, seed), env in zip(jobs, envs):
        sc = SquareScene(env, rot_tf)
        o = sc.reset(seed, dx, dy, dth)
        ep = ea = 0.0
        if mode == 'geowrap':
            o, ep, ea = sc.preposition()
        if mode != 'naive':
            o = sc.phi_obs(o)                                   # policy history holds canonical-frame obs
        scenes.append(sc); info.append((ep, ea))
        hist.append(collections.deque([o] * To, maxlen=To))
    B = len(jobs)
    done = np.zeros(B, bool); t_succ = np.full(B, -1)
    track = [[] for _ in range(B)]          # per-step joint-limit flag, reach diagnostic
    steps = 0
    while steps < max_steps and not done.all():
        obs = torch.from_numpy(np.stack([np.stack(h) for h in hist]).astype(np.float32)).to(device)
        with torch.no_grad():
            act = policy.predict_action({'obs': obs})['action'].cpu().numpy()   # B, Ta, 10
        for b, (mode, _) in enumerate(jobs):
            if done[b]:
                continue
            for k in range(Ta):
                a = scenes[b].to_env_action(act[b, k], wrapped=(mode != 'naive'))
                _, r, _, _ = scenes[b].env.step(a)
                ob = scenes[b].obs()
                track[b].append(scenes[b].near_joint_limit())
                hist[b].append(scenes[b].phi_obs(ob) if mode != 'naive' else ob)
                if scenes[b].env.is_success()['task']:
                    done[b] = True; t_succ[b] = steps + k + 1
                    break
        steps += Ta
    # fraction of steps with an arm joint within 3 deg of its limit: direct reachability diagnostic
    track = np.array([np.mean(t) if t else np.nan for t in track])
    return jobs, done, t_succ, info, track


def main():
    global MODES
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', default=os.path.join(HERE, 'results/square'))
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--only', default=None)
    ap.add_argument('--modes', default=','.join(MODES))
    ap.add_argument('--seed0', type=int, default=100000)                        # DP's robomimic test seeds
    args = ap.parse_args()
    MODES = tuple(args.modes.split(','))
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    ckpt = glob.glob(os.path.join(HERE, 'ckpt/dp/square_ph/*.ckpt'))[0]
    policy, cfg = load_policy(ckpt, args.device)
    assert cfg.task.abs_action
    rot_tf = RotationTransformer('axis_angle', 'rotation_6d')
    seeds = list(range(args.seed0, args.seed0 + args.n))
    envs = [make_env() for _ in range(len(MODES) * args.n)]
    print(f'ckpt {os.path.basename(ckpt)} | device {args.device} | {len(envs)} envs', flush=True)

    rows_path = os.path.join(args.out, 'episodes.csv')
    new = not os.path.exists(rows_path)
    fout = open(rows_path, 'a', newline=''); wr = csv.writer(fout)
    if new:
        wr.writerow(['tag', 'dx_cm', 'dy_cm', 'dtheta_deg', 'mode', 'seed', 'success', 'steps_to_success',
                     'preposition_err_mm', 'preposition_err_deg', 'frac_steps_near_joint_limit'])
    conds = CONDITIONS if not args.only else [c for c in CONDITIONS if c[0] in args.only.split(',')]
    for tag, dx, dy, dth in conds:
        t0 = time.time()
        jobs, done, t_succ, info, track = run_condition(policy, cfg, envs, rot_tf, seeds, dx, dy, dth, args.device)
        for b, (mode, seed) in enumerate(jobs):
            wr.writerow([tag, dx, dy, dth, mode, seed, int(done[b]), int(t_succ[b]),
                         round(1000 * info[b][0], 2), round(info[b][1], 2), round(float(track[b]), 3)])
        fout.flush()
        res = {'tag': tag}
        for m in MODES:
            sel = [b for b, j in enumerate(jobs) if j[0] == m]
            res[m] = f'{int(done[sel].sum())}/{len(sel)} jl{np.mean(track[sel]):.2f}'
        pre = [info[b] for b, j in enumerate(jobs) if j[0] == 'geowrap']
        if pre:
            res['prepos_max_err'] = f'{1000 * max(p[0] for p in pre):.1f}mm/{max(p[1] for p in pre):.1f}deg'
        print(json.dumps(res), f'| {time.time() - t0:.0f}s', flush=True)
    fout.close()


if __name__ == '__main__':
    main()
