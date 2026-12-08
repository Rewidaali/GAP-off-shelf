"""Side-by-side videos: frozen DP PushT checkpoint, naive (left) vs GeoWrap (right), same start state.

Fresh rollouts (diffusion sampling is stochastic), not replays of the sweep episodes.
Run from the diffusion_policy repo root in the `equidiff` env:
    python ../video_pusht_geowrap.py --tags in_dist,tx+100,rz+180,rz135_diag --per_tag 2
"""
import argparse, collections, glob, os, sys
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, cv2, imageio
from exp_pusht_geowrap import CONDITIONS, GOAL0, MovedGoalPushT, make_episodes
from smoke_test_dp_pusht import load_policy
from geowrap import GeoWrap, rot2

HERE = os.path.dirname(os.path.abspath(__file__))
RES = 384


def label(img, lines, color):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (RES, 22 * len(lines) + 6), (255, 255, 255), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (6, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img


def rollout_pair(policy, cfg, goal, wrap, seed, st, device, max_steps=300):
    To, Do, Ta = cfg.n_obs_steps, cfg.task.obs_dim, cfg.n_action_steps
    modes = ('naive', 'geowrap')
    envs, hist = [], []
    for _ in modes:
        e = MovedGoalPushT(goal, legacy=False, render_size=RES, render_action=False, reset_to_state=st)
        e.seed(seed); o = e.reset()
        envs.append(e); hist.append(collections.deque([o] * To, maxlen=To))
    done, best, t_done = [False, False], [0.0, 0.0], [None, None]
    frames, steps = [], 0
    while steps < max_steps and not all(done):
        obs = np.stack([np.stack(h) for h in hist])
        o, m = obs[..., :Do].copy(), obs[..., Do:] > 0.5
        o[1] = wrap.obs_pos(o[1].reshape(To, -1, 2)).reshape(To, Do)
        with torch.no_grad():
            act = policy.predict_action({'obs': torch.from_numpy(o.astype(np.float32)).to(device),
                                         'obs_mask': torch.from_numpy(m).to(device)})['action'].cpu().numpy()
        for k in range(Ta):
            for b in range(2):
                if done[b]:
                    continue
                a = act[b, k] if b == 0 else wrap.act_abs(act[b, k])
                ob, r, d, _ = envs[b].step(a)
                hist[b].append(ob); best[b] = max(best[b], r)
                if d:
                    done[b], t_done[b] = True, steps + k + 1
            panels = []
            for b, name in enumerate(('Naive (frozen DP)', 'GeoWrap (same ckpt)')):
                img = envs[b].render('rgb_array').copy()
                if envs[b].latest_action is not None:   # DP's own marker assumes a 96 px frame; draw ours
                    xy = tuple(int(v) for v in np.asarray(envs[b].latest_action) / 512 * RES)
                    cv2.drawMarker(img, xy, (255, 0, 0), cv2.MARKER_CROSS, int(8 / 96 * RES), int(1 / 96 * RES))
                status = f'SUCCESS @ step {t_done[b]}' if done[b] else f'coverage {best[b] * 0.95:.0%}'
                col = (0, 120, 0) if done[b] else (40, 40, 40)
                panels.append(label(img, [name, status], col))
            frames.append(np.concatenate([panels[0], np.full((RES, 6, 3), 255, np.uint8), panels[1]], axis=1))
            if steps + k + 1 >= max_steps:
                break
        steps += Ta
    for _ in range(10):                      # hold the last frame ~1 s
        frames.append(frames[-1])
    return frames, done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='in_dist,tx+100,rz+180,rz135_diag')
    ap.add_argument('--per_tag', type=int, default=2)
    ap.add_argument('--out', default=os.path.join(HERE, 'results/pusht/videos'))
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1)
    policy, cfg = load_policy(glob.glob(os.path.join(HERE, 'ckpt/dp/pusht/*.ckpt'))[0], args.device)
    cond = {c[0]: c for c in CONDITIONS}
    for tag in args.tags.split(','):
        _, dx, dy, dth = cond[tag]
        goal = GOAL0 + np.array([dx, dy, np.deg2rad(dth)])
        wrap = GeoWrap(rot2(GOAL0[2]), GOAL0[:2]); wrap.update(rot2(goal[2]), goal[:2])
        eps, _ = make_episodes(goal, wrap, args.per_tag)
        for seed, st in eps:
            frames, done = rollout_pair(policy, cfg, goal, wrap, seed, st, args.device)
            title = f'goal moved: dx={dx:+d}px dy={dy:+d}px rot={dth:+d}deg   (seed {seed})'
            bar = np.full((28, frames[0].shape[1], 3), 255, np.uint8)
            cv2.putText(bar, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            frames = [np.concatenate([bar, f], axis=0) for f in frames]
            path = os.path.join(args.out, f'{tag}_seed{seed}.mp4')
            imageio.mimsave(path, frames, fps=10, macro_block_size=1)
            print(f'{path}  naive={"ok" if done[0] else "fail"}  geowrap={"ok" if done[1] else "fail"}', flush=True)


if __name__ == '__main__':
    main()
