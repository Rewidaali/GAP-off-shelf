"""Videos for the ACT / ALOHA test: naive | GeoWrap state-only | GeoWrap + oracle image (real scene) | the canonical
scene shown to the oracle policy. Top camera (the policy's camera). Same seed in every panel.

    cd ~/geowrap_pretrained
    MUJOCO_GL=egl PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python video_aloha_act_geowrap.py \
        --task transfer_cube --tags in_dist,ty-20cm,ty-10cm --seeds 0,1
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, torch, cv2, imageio
from exp_aloha_act_geowrap import CONDITIONS, MODES, AlohaScene, Renderer, canonical_qpos, load_policy

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 400, 300
NAMES = ['Naive (frozen ACT)', 'GeoWrap state-only', 'GeoWrap + oracle image', 'Canonical scene (oracle input)']


def panel(img, title, status, ok):
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    top = np.full((50, W, 3), 255, np.uint8)
    cv2.putText(top, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(top, status, (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 0) if ok else (40, 40, 40), 1, cv2.LINE_AA)
    return np.concatenate([top, img], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', default='transfer_cube')
    ap.add_argument('--tags', default='in_dist,ty-20cm,ty-10cm,ty+20cm')
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(HERE, f'results/aloha_{args.task}/videos')
    os.makedirs(out, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    policy, cfg = load_policy(args.task, device)
    scenes = [AlohaScene(args.task) for _ in MODES]
    renderer = Renderer(args.task)
    cond = {c[0]: c for c in CONDITIONS}
    for tag in args.tags.split(','):
        _, dx, dy = cond[tag]
        for seed in map(int, args.seeds.split(',')):
            q = []
            for b, m in enumerate(MODES):
                qb = scenes[b].reset(seed, dx, dy)
                if m != 'naive':
                    qb, _ = scenes[b].preposition()
                q.append(qb)
            done, t_done, best, frames = [False] * 3, [None] * 3, [0] * 3, []
            policy.reset()
            batch = None
            for t in range(400):
                if t % cfg.n_action_steps == 0:
                    imgs, states = [], []
                    for b, m in enumerate(MODES):
                        st = q[b] if m == 'naive' else scenes[b].phi_state(q[b])
                        qp = canonical_qpos(scenes[b], st) if m == 'geowrap_oracle' else scenes[b].ph.data.qpos.copy()
                        imgs.append(renderer.render(qp)); states.append(st)
                    batch = {'observation.images.top': torch.from_numpy(np.stack(imgs)).to(device).permute(0, 3, 1, 2).float() / 255,
                             'observation.state': torch.from_numpy(np.stack(states).astype(np.float32)).to(device)}
                with torch.no_grad():
                    act = policy.select_action(batch).cpu().numpy()
                for b, m in enumerate(MODES):
                    if done[b]:
                        continue
                    a = act[b] if m == 'naive' else scenes[b].phi_inv_action(act[b], q[b])
                    q[b], r = scenes[b].step(a)
                    best[b] = max(best[b], int(r))
                    if r == 4:
                        done[b], t_done[b] = True, t + 1
                if t % 2 == 0 or all(done):
                    ps = []
                    for b in range(3):
                        st = f'SUCCESS @ step {t_done[b]}' if done[b] else f'step {t + 1}   reward {best[b]}/4'
                        ps.append(panel(renderer.render(scenes[b].ph.data.qpos.copy()), NAMES[b], st, done[b]))
                    ob = MODES.index('geowrap_oracle')
                    canon = canonical_qpos(scenes[ob], scenes[ob].phi_state(q[ob]))
                    ps.append(panel(renderer.render(canon), NAMES[3], 'what the oracle policy is shown', False))
                    g = np.full((ps[0].shape[0], 6, 3), 255, np.uint8)
                    sep = np.full((ps[0].shape[0], 6, 3), 170, np.uint8)
                    row1 = np.concatenate([ps[0], g, ps[1]], 1)
                    row2 = np.concatenate([ps[2], sep, ps[3]], 1)
                    frames.append(np.concatenate([row1, np.full((6, row1.shape[1], 3), 255, np.uint8), row2], 0))
                if all(done):
                    break
            frames += [frames[-1]] * 12
            bar = np.full((28, frames[0].shape[1], 3), 255, np.uint8)
            cv2.putText(bar, f'{args.task}: objects shifted dx={dx:+d}cm dy={dy:+d}cm   (seed {seed})   LeRobot ACT',
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            path = os.path.join(out, f'{tag}_seed{seed}.mp4')
            imageio.mimsave(path, [np.concatenate([bar, f], 0) for f in frames], fps=25, macro_block_size=1)
            print(path, ' '.join(f'{m}={"ok" if d else "fail"}' for m, d in zip(MODES, done)), flush=True)


if __name__ == '__main__':
    main()
