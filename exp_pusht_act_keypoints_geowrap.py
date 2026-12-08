"""GeoWrap on a community ACT checkpoint for state-based Push-T (alexandersoare/act_pusht_keypoints, LeRobot core
developer; 64% success over 500 episodes reported; not trained by us).

Same task, same state-based input and same protocol as the Diffusion Policy low-dim Push-T test, so the comparison
isolates the policy architecture: input = 8 T keypoints (16) + agent xy, action = absolute agent target (2),
ACT chunk 16, deterministic. Goal moved in SE(2), benchmark start state carried rigidly with it.

    cd ~/geowrap_pretrained
    PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python exp_pusht_act_keypoints_geowrap.py --n 50
"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from safetensors.torch import load_file
from gym_pusht.envs.pusht import PushTEnv
from exp_pusht_image_geowrap import GOAL0, CONDITIONS, make_episodes
from geowrap import GeoWrap, rot2

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, 'ckpt/community/act_pusht_keypoints')
MODES = ('naive', 'geowrap')


class MovedGoalPushTKp(PushTEnv):
    def __init__(self, goal_pose):
        self._goal = np.asarray(goal_pose, float)
        super().__init__(obs_type='environment_state_agent_pos', render_mode='rgb_array')

    def _setup(self):
        super()._setup()
        self.goal_pose = self._goal.copy()

    def set_exact(self, st):
        self.block.angle = float(st[4])
        self.block.position = [float(v) for v in st[2:4]]
        self.agent.position = [float(v) for v in st[0:2]]
        self.space.step(self.dt)
        return self.get_obs()


def new_env(goal, seed, st):
    e = MovedGoalPushTKp(goal)
    e.reset(seed=seed)
    return e, e.set_exact(st)


def load_policy(device):
    """The checkpoint predates LeRobot's current config format: rebuild the same ACTConfig, load weights strictly."""
    from lerobot.common.policies.act.configuration_act import ACTConfig
    from lerobot.common.policies.act.modeling_act import ACTPolicy
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    old = json.load(open(os.path.join(CKPT, 'config.json')))
    cfg = ACTConfig(
        n_obs_steps=old['n_obs_steps'], chunk_size=old['chunk_size'], n_action_steps=old['n_action_steps'],
        vision_backbone=old['vision_backbone'], pretrained_backbone_weights=None,
        replace_final_stride_with_dilation=old['replace_final_stride_with_dilation'],
        pre_norm=old['pre_norm'], dim_model=old['dim_model'], n_heads=old['n_heads'],
        dim_feedforward=old['dim_feedforward'], feedforward_activation=old['feedforward_activation'],
        n_encoder_layers=old['n_encoder_layers'], n_decoder_layers=old['n_decoder_layers'],
        use_vae=old['use_vae'], latent_dim=old['latent_dim'], n_vae_encoder_layers=old['n_vae_encoder_layers'],
        temporal_ensemble_coeff=None, dropout=old['dropout'], kl_weight=old['kl_weight'],
        input_features={'observation.environment_state': PolicyFeature(FeatureType.ENV, (16,)),
                        'observation.state': PolicyFeature(FeatureType.STATE, (2,))},
        output_features={'action': PolicyFeature(FeatureType.ACTION, (2,))},
        normalization_mapping={'STATE': NormalizationMode.MIN_MAX, 'ENV': NormalizationMode.MIN_MAX,
                               'ACTION': NormalizationMode.MIN_MAX},
        device=device)
    policy = ACTPolicy(cfg)
    missing, unexpected = policy.load_state_dict(load_file(os.path.join(CKPT, 'model.safetensors')), strict=False)
    # the image backbone is unused (no image input) and not in the checkpoint; everything else must match exactly
    missing = [k for k in missing if 'backbone' not in k]
    assert not missing and not unexpected, (missing, unexpected)
    return policy.to(device).eval(), cfg


def to_batch(obs_list, device):
    env = np.stack([o['environment_state'] for o in obs_list]).astype(np.float32)
    st = np.stack([o['agent_pos'] for o in obs_list]).astype(np.float32)
    return {'observation.environment_state': torch.from_numpy(env).to(device),
            'observation.state': torch.from_numpy(st).to(device)}


def view(o, mode, wrap):
    if mode == 'naive':
        return o
    return {'environment_state': wrap.obs_pos(o['environment_state'].reshape(8, 2)).reshape(16),
            'agent_pos': wrap.obs_pos(o['agent_pos'])}


def run_condition(policy, goal, wrap, episodes, device, max_steps=300):
    jobs = [(m, s, st) for m in MODES for s, st in episodes]
    envs, last = zip(*[new_env(goal, s, st) for _, s, st in jobs])
    envs, last = list(envs), list(last)
    B = len(jobs); done = np.zeros(B, bool); t_succ = np.full(B, -1); best = np.zeros(B)
    policy.reset()
    for t in range(max_steps):
        with torch.no_grad():
            act = policy.select_action(to_batch([view(last[b], jobs[b][0], wrap) for b in range(B)], device)).cpu().numpy()
        for b, (mode, _, _) in enumerate(jobs):
            if done[b]:
                continue
            o, r, term, _, info = envs[b].step(act[b] if mode == 'naive' else wrap.act_abs(act[b]))
            last[b] = o; best[b] = max(best[b], r)
            if term or info.get('is_success', False):
                done[b] = True; t_succ[b] = t + 1
        if done.all():
            break
    return jobs, done, t_succ, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=50)
    ap.add_argument('--only', default=None)
    ap.add_argument('--out', default=os.path.join(HERE, 'results/pusht_act_keypoints'))
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    policy, cfg = load_policy(device)
    print(f'ACT keypoints | chunk {cfg.chunk_size} / exec {cfg.n_action_steps} | {device}', flush=True)
    rows = os.path.join(args.out, 'episodes.csv'); new = not os.path.exists(rows)
    f = open(rows, 'a', newline=''); wr = csv.writer(f)
    if new:
        wr.writerow(['tag', 'dx', 'dy', 'dtheta_deg', 'mode', 'seed', 'success', 'max_coverage_score', 'steps_to_success'])
    conds = CONDITIONS if not args.only else [c for c in CONDITIONS if c[0] in args.only.split(',')]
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
