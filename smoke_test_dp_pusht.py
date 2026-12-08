"""Smoke test: load the public Diffusion Policy low-dim PushT checkpoint (Chi et al. release)
and roll it out in-distribution. Run from the diffusion_policy repo root, in the `equidiff` env:

    cd ~/geowrap_pretrained/diffusion_policy
    python ../smoke_test_dp_pusht.py --ckpt ../ckpt/dp/pusht/<file>.ckpt --n 5 --device cpu
"""
import argparse, collections, os, sys
sys.path.insert(0, os.getcwd())  # repo root must shadow the sibling repo folder of the same name
import numpy as np, torch, dill, hydra
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv


def load_policy(ckpt, device):
    payload = torch.load(open(ckpt, 'rb'), pickle_module=dill, map_location='cpu')
    cfg = payload['cfg']
    ws = hydra.utils.get_class(cfg._target_)(cfg, output_dir='/tmp/dp_smoke')
    ws.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = ws.ema_model if cfg.training.use_ema else ws.model
    return policy.to(device).eval(), cfg


def rollout(policy, cfg, seed, device, goal_pose=None, max_steps=300):
    kp = cfg.task.env_runner
    env = PushTKeypointsEnv(legacy=kp.get('legacy_test', False),
                            keypoint_visible_rate=kp.get('keypoint_visible_rate', 1.0),
                            agent_keypoints=kp.get('agent_keypoints', False))
    env.seed(seed)
    if goal_pose is not None:              # OOD hook for the GeoWrap experiment
        env.goal_pose = np.asarray(goal_pose, dtype=float)
    obs = env.reset()
    To, Do = cfg.n_obs_steps, cfg.task.obs_dim
    hist = collections.deque([obs] * To, maxlen=To)
    best, steps = 0.0, 0
    while steps < max_steps:
        o = np.stack(hist)[None]
        with torch.no_grad():
            act = policy.predict_action({
                'obs': torch.from_numpy(o[..., :Do].astype(np.float32)).to(device),
                'obs_mask': torch.from_numpy(o[..., Do:] > 0.5).to(device)})['action'][0].cpu().numpy()
        for a in act:
            obs, r, done, _ = env.step(a)
            hist.append(obs); best = max(best, r); steps += 1
            if done or steps >= max_steps:
                break
        if done:
            break
    return best


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    policy, cfg = load_policy(args.ckpt, args.device)
    print('loaded', cfg._target_, '| n_obs_steps', cfg.n_obs_steps, '| obs_dim', cfg.task.obs_dim)
    scores = [rollout(policy, cfg, 100000 + i, args.device) for i in range(args.n)]
    print('in-distribution coverage per episode:', np.round(scores, 3), '| mean', np.mean(scores).round(3))
