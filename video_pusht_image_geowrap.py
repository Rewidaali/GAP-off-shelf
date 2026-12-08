"""Videos for the image-based LeRobot Push-T policy: naive | GeoWrap state-only | GeoWrap + image warp, same start,
plus a 4th panel: the image-warp arm's scene warped into the canonical frame (the view that policy acts on), drawn
at full resolution with the same SE(2) warp. Each panel's header shows the 96x96 image the policy actually receives.
Fresh rollouts (diffusion sampling is stochastic), not replays of the sweep episodes.

    cd ~/geowrap_pretrained
    PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python video_pusht_image_geowrap.py --tags tx-60,tx+100,rz+90,rz+180
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, cv2, imageio
from exp_pusht_image_geowrap import (CONDITIONS, GOAL0, MODES, new_env, make_episodes, image_warp_matrix,
                                     policy_view, to_batch, load_policy)
from geowrap import GeoWrap, rot2

HERE = os.path.dirname(os.path.abspath(__file__))
RES, INSET = 360, 120
NAMES = {'naive': 'Naive (frozen)', 'geowrap_state': 'GeoWrap state-only', 'geowrap_image': 'GeoWrap + image warp'}


def warp_matrix(wrap, px):
    """Same SE(2) warp as image_warp_matrix, for an image of scale px (pixels per world unit)."""
    A = wrap.R_rel.T
    b = px * wrap.c0 - 0.5 + A @ (0.5 - px * wrap.c)
    return np.hstack([A, b[:, None]])


def canonical_view(env, wrap):
    img = env.render()                                     # 680x680 visualisation, includes the action marker
    M = warp_matrix(wrap, img.shape[0] / 512)
    img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return cv2.resize(img, (RES, RES), interpolation=cv2.INTER_AREA)


def panel(env, view_img, name, status, ok, scene=None):
    # scene below, header above with the policy's 96x96 input as an inset (never covers the scene)
    img = cv2.resize(env.render(), (RES, RES), interpolation=cv2.INTER_AREA) if scene is None else scene
    ins = cv2.resize(view_img, (INSET, INSET), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(ins, (0, 0), (INSET - 1, INSET - 1), (60, 60, 60), 1)
    top = np.full((INSET + 8, RES, 3), 255, np.uint8)
    top[4:4 + INSET, RES - INSET - 4:RES - 4] = ins
    cv2.putText(top, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(top, status, (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 120, 0) if ok else (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(top, 'policy input ->', (RES - INSET - 120, INSET - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    return np.concatenate([top, img], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='tx-60,tx+100,rz+90,rz+180')
    ap.add_argument('--per_tag', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(HERE, 'results/pusht_image/videos'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(1)
    policy = load_policy(device)
    cond = {c[0]: c for c in CONDITIONS}
    for tag in args.tags.split(','):
        _, dx, dy, dth = cond[tag]
        goal = GOAL0 + np.array([dx, dy, np.deg2rad(dth)])
        wrap = GeoWrap(rot2(GOAL0[2]), GOAL0[:2]); wrap.update(rot2(goal[2]), goal[:2])
        M = image_warp_matrix(wrap)
        for seed, st in make_episodes(goal, wrap, args.per_tag)[0]:
            envs, last = [], []
            for _ in MODES:
                e, o = new_env(goal, seed, st)
                envs.append(e); last.append(o)
            done, t_done, best, frames = [False] * 3, [None] * 3, [0.0] * 3, []
            policy.reset()
            for t in range(300):
                views = [policy_view(last[b], m, wrap, M) for b, m in enumerate(MODES)]
                with torch.no_grad():
                    act = policy.select_action(to_batch(views, device)).cpu().numpy()
                for b, m in enumerate(MODES):
                    if done[b]:
                        continue
                    o, r, term, _, info = envs[b].step(act[b] if m == 'naive' else wrap.act_abs(act[b]))
                    last[b] = o; best[b] = max(best[b], r)
                    if term or info.get('is_success', False):
                        done[b], t_done[b] = True, t + 1
                if t % 2 == 0 or all(done):
                    views = [policy_view(last[b], m, wrap, M) for b, m in enumerate(MODES)]
                    ps = [panel(envs[b], views[b]['pixels'], NAMES[m],
                                f'SUCCESS @ step {t_done[b]}' if done[b] else f'coverage {best[b] * 0.95:.0%}', done[b])
                          for b, m in enumerate(MODES)]
                    bi = MODES.index('geowrap_image')
                    ps.append(panel(envs[bi], views[bi]['pixels'], 'Warped view (canonical frame)',
                                    'what the image-warp policy acts on', False, scene=canonical_view(envs[bi], wrap)))
                    gap = np.full((ps[0].shape[0], 6, 3), 255, np.uint8)
                    sep = np.full((ps[0].shape[0], 6, 3), 170, np.uint8)
                    frames.append(np.concatenate([ps[0], gap, ps[1], gap, ps[2], sep, ps[3]], 1))
                if all(done):
                    break
            frames += [frames[-1]] * 10
            bar = np.full((28, frames[0].shape[1], 3), 255, np.uint8)
            cv2.putText(bar, f'goal moved: dx={dx:+d}px dy={dy:+d}px rot={dth:+d}deg   (seed {seed})   '
                             f'LeRobot diffusion_pusht, image + agent xy', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            path = os.path.join(args.out, f'{tag}_seed{seed}.mp4')
            imageio.mimsave(path, [np.concatenate([bar, f], 0) for f in frames], fps=10, macro_block_size=1)
            print(path, ' '.join(f'{m}={"ok" if d else "fail"}' for m, d in zip(MODES, done)), flush=True)


if __name__ == '__main__':
    main()
