"""Side-by-side videos for DP Square: naive (left) vs GeoWrap with initial-config transfer (right), same seed.
Fresh rollouts (diffusion sampling is stochastic), not replays of the sweep episodes.

    cd ~/geowrap_pretrained/diffusion_policy
    python ../video_square_geowrap.py --tags tx+10cm,rz+45 --seeds 100000
"""
import argparse, collections, glob, os, sys
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, cv2, imageio
from diffusion_policy.model.common.rotation_transformer import RotationTransformer
from exp_square_geowrap import CONDITIONS, SquareScene, make_env
from smoke_test_dp_pusht import load_policy

HERE = os.path.dirname(os.path.abspath(__file__))
RES = 384


def label(img, lines, color):
    img = np.ascontiguousarray(img)
    cv2.rectangle(img, (0, 0), (RES, 22 * len(lines) + 6), (255, 255, 255), -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (6, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return img


def render(sc, cam):
    return sc.env.render(mode='rgb_array', height=RES, width=RES, camera_name=cam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='in_dist,tx-10cm,tx+10cm,rz+45')
    ap.add_argument('--seeds', default='100000')
    ap.add_argument('--camera', default='frontview')
    ap.add_argument('--out', default=os.path.join(HERE, 'results/square/videos'))
    ap.add_argument('--max_steps', type=int, default=400)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(1)
    policy, cfg = load_policy(glob.glob(os.path.join(HERE, 'ckpt/dp/square_ph/*.ckpt'))[0], device)
    rot_tf = RotationTransformer('axis_angle', 'rotation_6d')
    To, Ta = cfg.n_obs_steps, cfg.n_action_steps
    cond = {c[0]: c for c in CONDITIONS}
    envs = [make_env(render=True), make_env(render=True)]
    for tag in args.tags.split(','):
        _, dx, dy, dth = cond[tag]
        for seed in map(int, args.seeds.split(',')):
            scenes, hist = [], []
            for b, env in enumerate(envs):
                sc = SquareScene(env, rot_tf)
                o = sc.reset(seed, dx, dy, dth)
                if b == 1:
                    o, _, _ = sc.preposition()
                    o = sc.phi_obs(o)
                scenes.append(sc); hist.append(collections.deque([o] * To, maxlen=To))
            done, t_done, frames, steps = [False, False], [None, None], [], 0
            while steps < args.max_steps and not all(done):
                obs = torch.from_numpy(np.stack([np.stack(h) for h in hist]).astype(np.float32)).to(device)
                with torch.no_grad():
                    act = policy.predict_action({'obs': obs})['action'].cpu().numpy()
                for k in range(Ta):
                    for b in range(2):
                        if done[b]:
                            continue
                        scenes[b].env.step(scenes[b].to_env_action(act[b, k], wrapped=(b == 1)))
                        ob = scenes[b].obs()
                        hist[b].append(scenes[b].phi_obs(ob) if b == 1 else ob)
                        if scenes[b].env.is_success()['task']:
                            done[b], t_done[b] = True, steps + k + 1
                    if k % 2 == 0:                               # 10 fps video of a 20 Hz controller
                        panels = []
                        for b, name in enumerate(('Naive (frozen DP)', 'GeoWrap (same ckpt)')):
                            st = f'SUCCESS @ step {t_done[b]}' if done[b] else f'step {steps + k + 1}'
                            col = (0, 120, 0) if done[b] else (40, 40, 40)
                            panels.append(label(render(scenes[b], args.camera), [name, st], col))
                        frames.append(np.concatenate([panels[0], np.full((RES, 6, 3), 255, np.uint8), panels[1]], 1))
                steps += Ta
            frames += [frames[-1]] * 10
            title = f'peg moved: dx={dx:+d}cm dy={dy:+d}cm rot={dth:+d}deg   (seed {seed})'
            bar = np.full((28, frames[0].shape[1], 3), 255, np.uint8)
            cv2.putText(bar, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            path = os.path.join(args.out, f'{tag}_seed{seed}.mp4')
            imageio.mimsave(path, [np.concatenate([bar, f], 0) for f in frames], fps=10, macro_block_size=1)
            print(f'{path}  naive={"ok" if done[0] else "fail"}  geowrap={"ok" if done[1] else "fail"}', flush=True)


if __name__ == '__main__':
    main()
