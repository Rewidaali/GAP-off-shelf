"""GeoWrap on LeRobot's public image-based Diffusion Policy for PushT (lerobot/diffusion_pusht, not trained by us).

This is the vision-dominant case: the policy sees a 96x96 top-down image plus the agent's xy only; the block
and the goal zone exist for it only in the image. The goal zone is at (256, 256, pi/4) in all training data.
We move it in SE(2), carry the benchmark start state rigidly with it, and compare on identical start states:

    naive            frozen policy
    geowrap_state    paper's state-only wrapper: Phi on agent_pos, Phi^-1 on the action, image untouched
    geowrap_image    state-only wrapper + the image warped into the canonical frame (an SE(2) affine warp of the
                     96x96 frame; exact for the block/agent/goal because the camera is fixed and top-down, only
                     the fixed walls at the border end up displaced)

Run with the cu128 venv (RTX 5090 needs torch >= 2.7):
    cd ~/geowrap_pretrained
    PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python exp_pusht_image_geowrap.py --n 20
"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, cv2, shapely.geometry as sg
from gym_pusht.envs.pusht import PushTEnv
from geowrap import GeoWrap, rot2

HERE = os.path.dirname(os.path.abspath(__file__))
GOAL0 = np.array([256.0, 256.0, np.pi / 4])
ARENA = (8.0, 504.0)
PX = 96 / 512                                    # world -> observation pixel scale (no y flip in gym-pusht)
CONDITIONS = (
    [('in_dist', 0, 0, 0)]
    + [(f'tx{d:+d}', d, 0, 0) for d in (-100, -60, 60, 100)]
    + [(f'ty{d:+d}', 0, d, 0) for d in (-100, -60, 60, 100)]
    + [(f'rz{a:+d}', 0, 0, a) for a in (45, 90, 135, 180, 225, 270, 315)]
    + [('rz90_tx+60', 60, 0, 90), ('rz180_ty-60', 0, -60, 180), ('rz270_diag', -60, 60, 270)]
)
MODES = ('naive', 'geowrap_state', 'geowrap_image')


class MovedGoalPushT(PushTEnv):
    def __init__(self, goal_pose, **kw):
        self._goal = np.asarray(goal_pose, float)
        super().__init__(obs_type='pixels_agent_pos', render_mode='rgb_array', **kw)

    def _setup(self):
        super()._setup()
        self.goal_pose = self._goal.copy()

    def set_exact(self, agent_xy, block_xy, block_angle):
        self.block.angle = float(block_angle)          # angle first, then position: pose is set exactly
        self.block.position = [float(v) for v in block_xy]
        self.agent.position = [float(v) for v in agent_xy]
        self.space.step(self.dt)
        return self.get_obs()


def canonical_state(seed):
    """Benchmark start state for `seed` (env RNG, legacy set order), read back as realised in the sim."""
    env = MovedGoalPushT(GOAL0)
    env.reset(seed=seed)
    return np.array(list(env.agent.position) + list(env.block.position) + [env.block.angle])


def carry(st, wrap):
    ang = np.arctan2(wrap.R_rel[1, 0], wrap.R_rel[0, 0])
    return np.concatenate([wrap.act_abs(st[0:2]), wrap.act_abs(st[2:4]), [st[4] + ang]])


def inside_arena(env):
    lo, hi = ARENA
    polys = [sg.Polygon([env.block.local_to_world(v) for v in s.get_vertices()]) for s in env.block.shapes]
    minx, miny, maxx, maxy = sg.MultiPolygon(polys).bounds
    ax, ay = env.agent.position
    return lo <= minx and maxx <= hi and lo <= miny and maxy <= hi and lo + 15 <= ax <= hi - 15 and lo + 15 <= ay <= hi - 15


def new_env(goal, seed, st):
    env = MovedGoalPushT(goal)
    env.reset(seed=seed)
    obs = env.set_exact(st[0:2], st[2:4], st[4])
    return env, obs


def make_episodes(goal, wrap, n, seed0=0, max_scan=4000):
    eps, scanned = [], 0
    for seed in range(seed0, seed0 + max_scan):
        scanned += 1
        st = carry(canonical_state(seed), wrap)
        env, _ = new_env(goal, seed, st)
        if inside_arena(env):
            eps.append((seed, st))
            if len(eps) == n:
                break
    return eps, scanned


def image_warp_matrix(wrap):
    """2x3 affine taking moved-scene pixel coords to canonical-frame pixel coords (cv2 pixel-centre convention:
    u = PX * p - 0.5).  u0 = PX c0 - 0.5 + R^T (u + 0.5 - PX c)."""
    A = wrap.R_rel.T
    b = PX * wrap.c0 - 0.5 + A @ (0.5 - PX * wrap.c)
    return np.hstack([A, b[:, None]])


def warp_image(img, M):
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def check_image_warp(goal, wrap, seed):
    """Mean |warped moved image - canonical image| over the interior (walls excluded), in grey levels."""
    st0 = canonical_state(seed)
    _, o0 = new_env(GOAL0, seed, st0)
    _, o1 = new_env(goal, seed, carry(st0, wrap))
    w = warp_image(o1['pixels'], image_warp_matrix(wrap)).astype(float)
    m = slice(4, 92)
    return float(np.abs(w[m, m] - o0['pixels'][m, m].astype(float)).mean()), \
           float(np.abs(o1['pixels'][m, m].astype(float) - o0['pixels'][m, m].astype(float)).mean())


def to_batch(obs_list, device):
    img = torch.from_numpy(np.stack([o['pixels'] for o in obs_list])).to(device).permute(0, 3, 1, 2).float() / 255
    st = torch.from_numpy(np.stack([o['agent_pos'] for o in obs_list]).astype(np.float32)).to(device)
    return {'observation.image': img, 'observation.state': st}


def policy_view(obs, mode, wrap, M):
    if mode == 'naive':
        return obs
    o = {'agent_pos': wrap.obs_pos(obs['agent_pos']), 'pixels': obs['pixels']}
    if mode == 'geowrap_image':
        o['pixels'] = warp_image(obs['pixels'], M)
    return o


def run_condition(policy, goal, wrap, episodes, device, max_steps=300):
    M = image_warp_matrix(wrap)
    jobs = [(m, s, st) for m in MODES for s, st in episodes]
    envs, last = [], []
    for mode, seed, st in jobs:
        e, o = new_env(goal, seed, st)
        envs.append(e); last.append(o)
    B = len(jobs)
    done = np.zeros(B, bool); t_succ = np.full(B, -1); best = np.zeros(B)
    policy.reset()
    for t in range(max_steps):
        views = [policy_view(last[b], jobs[b][0], wrap, M) for b in range(B)]
        with torch.no_grad():
            act = policy.select_action(to_batch(views, device)).cpu().numpy()
        for b, (mode, _, _) in enumerate(jobs):
            if done[b]:
                continue
            a = act[b] if mode == 'naive' else wrap.act_abs(act[b])
            o, r, term, trunc, info = envs[b].step(a)
            last[b] = o; best[b] = max(best[b], r)
            if term or info.get('is_success', False):
                done[b] = True; t_succ[b] = t + 1
        if done.all():
            break
    return jobs, done, t_succ, best


def load_policy(device):
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.configs.policies import PreTrainedConfig
    path = os.path.join(HERE, 'ckpt/lerobot/diffusion_pusht')
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    p = DiffusionPolicy.from_pretrained(path, config=cfg)
    return p.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--out', default=os.path.join(HERE, 'results/pusht_image'))
    ap.add_argument('--only', default=None)
    ap.add_argument('--check_only', action='store_true')
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)
    conds = CONDITIONS if not args.only else [c for c in CONDITIONS if c[0] in args.only.split(',')]
    if args.check_only:
        for tag, dx, dy, dth in conds:
            goal = GOAL0 + np.array([dx, dy, np.deg2rad(dth)])
            wrap = GeoWrap(rot2(GOAL0[2]), GOAL0[:2]); wrap.update(rot2(goal[2]), goal[:2])
            err, raw = check_image_warp(goal, wrap, make_episodes(goal, wrap, 1)[0][0][0])
            print(f'{tag:12s} warped-vs-canonical {err:5.2f}   raw-vs-canonical {raw:5.2f}  (mean |diff|, 0-255)')
        return
    torch.manual_seed(0); np.random.seed(0)
    policy = load_policy(device)
    rows = os.path.join(args.out, 'episodes.csv')
    new = not os.path.exists(rows)
    f = open(rows, 'a', newline=''); wr = csv.writer(f)
    if new:
        wr.writerow(['tag', 'dx', 'dy', 'dtheta_deg', 'mode', 'seed', 'success', 'max_coverage_score', 'steps_to_success'])
    for tag, dx, dy, dth in conds:
        t0 = time.time()
        goal = GOAL0 + np.array([dx, dy, np.deg2rad(dth)])
        wrap = GeoWrap(rot2(GOAL0[2]), GOAL0[:2]); wrap.update(rot2(goal[2]), goal[:2])
        eps, scanned = make_episodes(goal, wrap, args.n)
        jobs, done, t_succ, best = run_condition(policy, goal, wrap, eps, device)
        for b, (mode, seed, _) in enumerate(jobs):
            wr.writerow([tag, dx, dy, dth, mode, seed, int(done[b]), round(best[b], 4), int(t_succ[b])])
        f.flush()
        res = {'tag': tag, 'accept': round(len(eps) / scanned, 2)}
        for m in MODES:
            sel = [b for b, j in enumerate(jobs) if j[0] == m]
            res[m] = f'{int(done[sel].sum())}/{len(sel)} ({best[sel].mean():.2f})'
        print(json.dumps(res), f'| {time.time() - t0:.0f}s', flush=True)
    f.close()


if __name__ == '__main__':
    main()
