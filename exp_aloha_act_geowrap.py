"""GeoWrap on LeRobot's public ACT checkpoints for ALOHA sim (transfer-cube / insertion), not trained by us.

ACT here is joint-space and vision-dominant: state = 14 joint values (2 x [6 arm joints, normalised gripper]),
action = 14 absolute joint targets, and the objects are visible only through the top camera (perspective, angled,
so no image warp can produce the canonical view). The object start pose is sampled inside a training box; we
shift the object(s) by a fixed offset (the task frame moves by t), so the unshifted sample is the canonical scene.

Arms (identical seeds):
    naive           frozen policy
    geowrap_state   the paper's wrapper in joint space: state q -> FK -> Phi -> IK -> q_canon; action
                    a_canon -> FK -> Phi^-1 -> IK -> a_world; arms first pre-positioned to Phi^-1(start pose)
                    (Alg. 1 step 2). Image untouched.
    geowrap_oracle  geowrap_state + the image replaced by a render of the canonical scene (objects at canonical pose,
                    arms at q_canon) from a shadow copy of the simulator. An upper bound for perfect view synthesis,
                    not a deployable method.

    cd ~/geowrap_pretrained
    MUJOCO_GL=egl PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python exp_aloha_act_geowrap.py --task transfer_cube --n 20
"""
import argparse, collections, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, torch, mujoco
from scipy.spatial.transform import Rotation as Rot
import gym_aloha.tasks.sim as aloha_sim
from gym_aloha.env import AlohaEnv
from gym_aloha.constants import START_ARM_POSE

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = {'transfer_cube': 'ckpt/lerobot/act_aloha_sim_transfer_cube_human',
        'insertion': 'ckpt/lerobot/act_aloha_sim_insertion_human'}
CONDITIONS = (
    [('in_dist', 0, 0)]
    + [(f'tx{d:+d}cm', d, 0) for d in (-20, -10, 10, 20)]
    + [(f'ty{d:+d}cm', 0, d) for d in (-20, -10, 10, 20)]
    + [('tdiag+10', 10, 10), ('tdiag-10', -10, -10)]
)
MODES = ('naive', 'geowrap_state', 'geowrap_oracle')
ARMS = {'left': dict(q=slice(0, 6), body='vx300s_left/gripper_link'),
        'right': dict(q=slice(8, 14), body='vx300s_right/gripper_link')}
Q14_ARM = {'left': slice(0, 6), 'right': slice(7, 13)}      # arm joints inside the 14-D state / action


# the task renders three 480x640 cameras on every step; we only need the top camera at chunk boundaries
def _obs_no_images(self, physics):
    return collections.OrderedDict(qpos=self.get_qpos(physics), qvel=self.get_qvel(physics),
                                   env_state=self.get_env_state(physics),
                                   images={'top': np.zeros((1, 1, 3), np.uint8)})   # placeholder, never used
aloha_sim.BimanualViperXTask.get_observation = _obs_no_images


class Kinematics:
    """FK / damped-least-squares IK for both ViperX arms on a private MjData (never touches the sim state)."""

    def __init__(self, model):
        self.m, self.d = model, mujoco.MjData(model)
        self.bid = {a: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, v['body']) for a, v in ARMS.items()}
        self.lo, self.hi = model.jnt_range[:, 0].copy(), model.jnt_range[:, 1].copy()

    def fk(self, arm, q6):
        s = ARMS[arm]['q']
        self.d.qpos[s] = q6
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.bid[arm]].copy(), self.d.xmat[self.bid[arm]].reshape(3, 3).copy()

    def ik(self, arm, p_t, R_t, q_seed, iters=60, lam=1e-3):
        s = ARMS[arm]['q']
        q = np.array(q_seed, float)
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            self.d.qpos[s] = q
            mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
            p = self.d.xpos[self.bid[arm]]; R = self.d.xmat[self.bid[arm]].reshape(3, 3)
            e = np.concatenate([p_t - p, Rot.from_matrix(R_t @ R.T).as_rotvec()])
            if np.linalg.norm(e[:3]) < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            mujoco.mj_jacBody(self.m, self.d, jp, jr, self.bid[arm])
            J = np.vstack([jp[:, s], jr[:, s]])
            q = q + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q = np.clip(q, self.lo[s], self.hi[s])
        return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))


class AlohaScene:
    def __init__(self, task):
        self.env = AlohaEnv(task=task, obs_type='pixels_agent_pos')
        self.ph = self.env._env.physics
        self.kin = Kinematics(self.ph.model.ptr)
        self.task = self.env._env.task

    # ---- scene ----------------------------------------------------------------------------------------
    def reset(self, seed, dx_cm, dy_cm):
        self.env.reset(seed=seed)
        self.t = np.array([dx_cm / 100, dy_cm / 100, 0.0])
        qpos, ctrl = self.ph.data.qpos.copy(), self.ph.data.ctrl.copy()
        for k in range(16, self.ph.model.nq, 7):                       # every free object: shift its position
            qpos[k:k + 3] += self.t
        with self.ph.reset_context():                                  # (reset_context zeroes the state first)
            self.ph.data.qpos[:] = qpos
            self.ph.data.ctrl[:] = ctrl
        self.ik_err = []
        return self.state()

    def state(self):
        return self.task.get_qpos(self.ph)

    def step(self, a14):
        ts = self.env._env.step(a14)
        return self.state(), ts.reward

    # ---- wrapper (Phi is a pure translation by t here) -------------------------------------------------
    def phi_state(self, q14):
        out = q14.copy()
        for arm, s14 in Q14_ARM.items():
            p, R = self.kin.fk(arm, q14[s14])
            # seed from the real joints: for a translation the canonical arm is on the same IK branch
            qc, ep, er = self.kin.ik(arm, p - self.t, R, q14[s14])
            out[s14] = qc; self.ik_err.append(ep)
        return out

    def phi_inv_action(self, a14, q14_now):
        out = a14.copy()
        for arm, s14 in Q14_ARM.items():
            p, R = self.kin.fk(arm, a14[s14])
            qa, ep, er = self.kin.ik(arm, p + self.t, R, q14_now[s14])
            out[s14] = qa; self.ik_err.append(ep)
        return out

    def preposition(self, steps=60, hold=20):
        """Alg. 1 step 2: move both arms to Phi^-1(start pose) with the env's own joint position control."""
        q0 = self.state()
        tgt = q0.copy()
        for arm, s14 in Q14_ARM.items():
            p, R = self.kin.fk(arm, q0[s14])
            tgt[s14], ep, _ = self.kin.ik(arm, p + self.t, R, q0[s14])
        for k in range(steps + hold):
            a = q0 + (tgt - q0) * min(1.0, (k + 1) / steps)
            q, _ = self.step(a)
        return q, float(np.abs(q - tgt).max())


class Renderer:
    """One shadow physics used to render any (real or canonical) configuration from the top camera."""

    def __init__(self, task):
        self.env = AlohaEnv(task=task, obs_type='pixels_agent_pos')
        self.env.reset(seed=0)
        self.ph = self.env._env.physics

    def render(self, qpos_full):
        self.ph.data.qpos[:] = qpos_full
        mujoco.mj_forward(self.ph.model.ptr, self.ph.data.ptr)
        return self.ph.render(height=480, width=640, camera_id='top')


def canonical_qpos(scene, q14_canon):
    qp = scene.ph.data.qpos.copy()
    for arm, v in ARMS.items():
        qp[v['q']] = q14_canon[Q14_ARM[arm]]
    for k in range(16, len(qp), 7):
        qp[k:k + 3] -= scene.t
    return qp


def load_policy(task, device):
    from lerobot.common.policies.act.modeling_act import ACTPolicy
    from lerobot.configs.policies import PreTrainedConfig
    path = os.path.join(HERE, CKPT[task])
    cfg = PreTrainedConfig.from_pretrained(path); cfg.device = device
    return ACTPolicy.from_pretrained(path, config=cfg).eval(), cfg


def run_condition(policy, cfg, scenes, renderer, seeds, dx, dy, device, max_steps=400):
    jobs = [(m, s) for m in MODES for s in seeds]
    B = len(jobs)
    q = [None] * B; pre_err = np.zeros(B)
    for b, (mode, seed) in enumerate(jobs):
        q[b] = scenes[b].reset(seed, dx, dy)
        if mode != 'naive':
            q[b], pre_err[b] = scenes[b].preposition()
    done = np.zeros(B, bool); t_succ = np.full(B, -1); best = np.zeros(B)
    policy.reset()
    chunk = cfg.n_action_steps
    batch = None
    for t in range(max_steps):
        if t % chunk == 0:                                            # ACT only reads observations here
            imgs, states = [], []
            for b, (mode, _) in enumerate(jobs):
                if mode == 'naive':
                    st = q[b]; img = renderer.render(scenes[b].ph.data.qpos.copy())
                else:
                    st = scenes[b].phi_state(q[b])
                    qp = canonical_qpos(scenes[b], st) if mode == 'geowrap_oracle' else scenes[b].ph.data.qpos.copy()
                    img = renderer.render(qp)
                imgs.append(img); states.append(st)
            batch = {'observation.images.top': torch.from_numpy(np.stack(imgs)).to(device).permute(0, 3, 1, 2).float() / 255,
                     'observation.state': torch.from_numpy(np.stack(states).astype(np.float32)).to(device)}
        with torch.no_grad():
            act = policy.select_action(batch).cpu().numpy()
        for b, (mode, _) in enumerate(jobs):
            if done[b]:
                continue
            a = act[b] if mode == 'naive' else scenes[b].phi_inv_action(act[b], q[b])
            q[b], r = scenes[b].step(a)
            best[b] = max(best[b], r)
            if r == 4:
                done[b] = True; t_succ[b] = t + 1
        if done.all():
            break
    ik = np.array([np.percentile(s.ik_err, 99) if s.ik_err else 0.0 for s in scenes[:B]])
    return jobs, done, t_succ, best, pre_err, ik


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='transfer_cube', choices=list(CKPT))
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--only', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(HERE, f'results/aloha_{args.task}')
    os.makedirs(out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(0); np.random.seed(0)
    policy, cfg = load_policy(args.task, device)
    seeds = list(range(args.n))
    scenes = [AlohaScene(args.task) for _ in range(len(MODES) * args.n)]
    renderer = Renderer(args.task)
    print(f'{args.task} | chunk {cfg.n_action_steps} | {len(scenes)} envs | {device}', flush=True)
    rows = os.path.join(out, 'episodes.csv'); new = not os.path.exists(rows)
    f = open(rows, 'a', newline=''); wr = csv.writer(f)
    if new:
        wr.writerow(['tag', 'dx_cm', 'dy_cm', 'mode', 'seed', 'success', 'max_reward', 'steps_to_success',
                     'preposition_err_rad', 'ik_err_p99_mm'])
    conds = CONDITIONS if not args.only else [c for c in CONDITIONS if c[0] in args.only.split(',')]
    for tag, dx, dy in conds:
        t0 = time.time()
        jobs, done, t_succ, best, pre, ik = run_condition(policy, cfg, scenes, renderer, seeds, dx, dy, device)
        for b, (mode, seed) in enumerate(jobs):
            wr.writerow([tag, dx, dy, mode, seed, int(done[b]), int(best[b]), int(t_succ[b]),
                         round(pre[b], 4), round(1000 * ik[b], 2)])
        f.flush()
        res = {'tag': tag}
        for m in MODES:
            sel = [b for b, j in enumerate(jobs) if j[0] == m]
            res[m] = f'{int(done[sel].sum())}/{len(sel)} (r{best[sel].mean():.1f})'
        sel = [b for b, j in enumerate(jobs) if j[0] != 'naive']
        res['ik_p99_mm'] = round(1000 * float(ik[sel].max()), 1)
        res['prepos_err_rad'] = round(float(pre[sel].max()), 3)
        print(json.dumps(res), f'| {time.time() - t0:.0f}s', flush=True)
    f.close()


if __name__ == '__main__':
    main()
