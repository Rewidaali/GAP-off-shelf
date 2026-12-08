"""GeoWrap on the public Diffusion Policy low-dim PushT checkpoint (Chi et al. release, not trained by us).

In every PushT training demo the goal zone sits at (256, 256, pi/4). We move the goal to a new SE(2) pose
and compare the naive policy against the same frozen checkpoint wrapped by GeoWrap.

Initial state: drawn exactly like the benchmark (same RandomState recipe, test seeds 4300000+) in the
canonical frame, then carried rigidly with the goal, so the *relative* configuration is in-distribution
and only the absolute pose is shifted. The benchmark's legacy reset is
resolved once in canonical_state, then every scene is set exactly (legacy=False). Seeds whose transformed state leaves the arena are skipped and
the acceptance rate is logged (the walls do not move; they are the part of the world the wrapper cannot
transform, the PushT analogue of gravity).

Run from the diffusion_policy repo root in the `equidiff` env:
    python ../exp_pusht_geowrap.py --n 20 --out ../results/pusht
"""
import argparse, collections, csv, json, os, sys, time
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.env.pusht.pusht_env import pymunk_to_shapely
from smoke_test_dp_pusht import load_policy
from geowrap import GeoWrap, rot2

GOAL0 = np.array([256.0, 256.0, np.pi / 4])
ARENA = (8.0, 504.0)          # inside the walls at 5 / 506 (radius 2)

CONDITIONS = (
    [('in_dist', 0, 0, 0)]
    + [(f'tx{d:+d}', d, 0, 0) for d in (-100, -60, 60, 100)]
    + [(f'ty{d:+d}', 0, d, 0) for d in (-100, -60, 60, 100)]
    + [('tdiag+70', 70, 70, 0), ('tdiag-70', -70, -70, 0)]
    + [(f'rz{a:+d}', 0, 0, a) for a in range(45, 360, 45)]
    + [('rz90_tx+60', 60, 0, 90), ('rz180_ty-60', 0, -60, 180),
       ('rz270_diag', -60, 60, 270), ('rz135_diag', 60, 60, 135)]
)


class MovedGoalPushT(PushTKeypointsEnv):
    def __init__(self, goal_pose, **kw):
        self._goal = np.asarray(goal_pose, float)
        super().__init__(**kw)

    def _setup(self):
        super()._setup()
        self.goal_pose = self._goal.copy()      # _setup hard-codes (256,256,pi/4); override after it


def canonical_state(seed):
    """Benchmark initial state for `seed`, read back from the sim.

    The benchmark resets with legacy=True, which sets the block position and *then* its angle, and
    setting the angle rotates about the CoM, so the pose written to the state vector is not the pose in
    the sim. We read the realised pose back so it can be carried rigidly and set exactly (legacy=False)."""
    rs = np.random.RandomState(seed=seed)       # identical to PushTEnv.reset
    st = np.array([rs.randint(50, 450), rs.randint(50, 450),
                   rs.randint(100, 400), rs.randint(100, 400),
                   rs.randn() * 2 * np.pi - np.pi], dtype=float)
    env = PushTKeypointsEnv(legacy=True, reset_to_state=st)
    env.reset()
    return np.array(list(env.agent.position) + list(env.block.position) + [env.block.angle])


def carry(state, wrap):
    """Move a canonical state rigidly with the goal: Phi^-1 applied to agent/block positions and angle."""
    s = state.copy()
    s[0:2] = wrap.act_abs(state[0:2])
    s[2:4] = wrap.act_abs(state[2:4])
    s[4] = state[4] + np.arctan2(wrap.R_rel[1, 0], wrap.R_rel[0, 0])
    return s


def inside_arena(env):
    lo, hi = ARENA
    minx, miny, maxx, maxy = pymunk_to_shapely(env.block, env.block.shapes).bounds
    ax, ay = env.agent.position
    return lo <= minx and maxx <= hi and lo <= miny and maxy <= hi and lo + 15 <= ax <= hi - 15 and lo + 15 <= ay <= hi - 15


def make_episodes(goal, wrap, n, seed0=4300000, max_scan=4000):
    eps, scanned = [], 0
    for seed in range(seed0, seed0 + max_scan):
        scanned += 1
        st = carry(canonical_state(seed), wrap)
        env = MovedGoalPushT(goal, legacy=False, keypoint_visible_rate=1.0, agent_keypoints=False,
                             reset_to_state=st)
        env.seed(seed)
        env.reset()
        if inside_arena(env):
            eps.append((seed, st))
            if len(eps) == n:
                break
    return eps, scanned


def check_wrapper_exact(goal, wrap, seed):
    """Sanity: wrapped obs of the moved scene must equal the obs of the canonical scene."""
    st0 = canonical_state(seed)
    e0 = MovedGoalPushT(GOAL0, legacy=False, reset_to_state=st0); e0.seed(seed); o0 = e0.reset()
    e1 = MovedGoalPushT(goal, legacy=False, reset_to_state=carry(st0, wrap)); e1.seed(seed); o1 = e1.reset()
    Do = len(o1) // 2
    w = wrap.obs_pos(o1[:Do].reshape(-1, 2)).reshape(-1)
    return float(np.abs(w - o0[:Do]).max())


def run_batch(policy, cfg, goal, wrap, episodes, device, max_steps=300):
    """Roll out every episode twice (naive, wrapped) in one batched loop."""
    To, Do, Ta = cfg.n_obs_steps, cfg.task.obs_dim, cfg.n_action_steps
    jobs = [(mode, seed, st) for mode in ('naive', 'geowrap') for seed, st in episodes]
    envs, hist = [], []
    for mode, seed, st in jobs:
        e = MovedGoalPushT(goal, legacy=False, keypoint_visible_rate=1.0, agent_keypoints=False,
                           reset_to_state=st)
        e.seed(seed)
        o = e.reset()
        envs.append(e); hist.append(collections.deque([o] * To, maxlen=To))
    B = len(jobs)
    best = np.zeros(B); done = np.zeros(B, bool); t_succ = np.full(B, -1); steps = 0
    while steps < max_steps and not done.all():
        obs = np.stack([np.stack(h) for h in hist])                  # B, To, 2*Do
        o, m = obs[..., :Do].copy(), obs[..., Do:] > 0.5
        for b, (mode, _, _) in enumerate(jobs):
            if mode == 'geowrap':                                      # Phi on every point in the state
                o[b] = wrap.obs_pos(o[b].reshape(To, -1, 2)).reshape(To, Do)
        with torch.no_grad():
            act = policy.predict_action({'obs': torch.from_numpy(o.astype(np.float32)).to(device),
                                         'obs_mask': torch.from_numpy(m).to(device)})['action'].cpu().numpy()
        for k in range(Ta):
            for b, (mode, _, _) in enumerate(jobs):
                if done[b]:
                    continue
                a = act[b, k]
                if mode == 'geowrap':
                    a = wrap.act_abs(a)                                # Phi^-1, absolute position action
                ob, r, d, _ = envs[b].step(a)
                hist[b].append(ob); best[b] = max(best[b], r)
                if d:
                    done[b] = True; t_succ[b] = steps + k + 1
            steps_k = steps + k + 1
            if steps_k >= max_steps:
                break
        steps += Ta
    return jobs, best, done, t_succ, envs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', default='../results/pusht')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--only', default=None, help='comma-separated condition tags')
    args = ap.parse_args()
    import glob
    ckpt = args.ckpt or glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ckpt/dp/pusht/*.ckpt'))[0]
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0); np.random.seed(0)
    policy, cfg = load_policy(ckpt, args.device)
    print(f'ckpt {os.path.basename(ckpt)} | device {args.device}', flush=True)

    rows_path = os.path.join(args.out, 'episodes.csv')
    new = not os.path.exists(rows_path)
    fout = open(rows_path, 'a', newline='')
    wr = csv.writer(fout)
    if new:
        wr.writerow(['tag', 'dx', 'dy', 'dtheta_deg', 'mode', 'seed', 'success', 'max_coverage_score', 'steps_to_success'])

    conds = CONDITIONS if not args.only else [c for c in CONDITIONS if c[0] in args.only.split(',')]
    summary = []
    for tag, dx, dy, dth in conds:
        t0 = time.time()
        goal = GOAL0 + np.array([dx, dy, np.deg2rad(dth)])
        wrap = GeoWrap(rot2(GOAL0[2]), GOAL0[:2])
        wrap.update(rot2(goal[2]), goal[:2])
        eps, scanned = make_episodes(goal, wrap, args.n)
        err = check_wrapper_exact(goal, wrap, eps[0][0])
        jobs, best, done, t_succ, _ = run_batch(policy, cfg, goal, wrap, eps, args.device)
        for b, (mode, seed, _) in enumerate(jobs):
            wr.writerow([tag, dx, dy, dth, mode, seed, int(done[b]), round(best[b], 4), int(t_succ[b])])
        fout.flush()
        res = {'tag': tag, 'dx': dx, 'dy': dy, 'dtheta_deg': dth, 'n': len(eps),
               'accept_rate': round(len(eps) / scanned, 3), 'wrapper_obs_err': err}
        for mode in ('naive', 'geowrap'):
            sel = [b for b, j in enumerate(jobs) if j[0] == mode]
            res[f'{mode}_success'] = round(float(done[sel].mean()), 3)
            res[f'{mode}_score'] = round(float(best[sel].mean()), 3)
        summary.append(res)
        print(json.dumps(res), f'| {time.time() - t0:.0f}s', flush=True)
    fout.close()
    with open(os.path.join(args.out, f'summary_{int(time.time())}.json'), 'w') as f:
        json.dump(summary, f, indent=1)


if __name__ == '__main__':
    main()
