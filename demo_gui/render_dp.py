"""Render demo assets for the original Diffusion Policy checkpoints (Chi et al.): low-dim Push-T and Square.

For each policy: one in-distribution video, and for each new configuration a photo, a naive video and a GeoWrap
video. Example episodes are chosen where GeoWrap succeeds (the page shows the measured success rates next to them).

    cd ~/geowrap_pretrained/diffusion_policy
    MUJOCO_GL=egl ~/miniconda3/envs/equidiff/bin/python ../demo_gui/render_dp.py
"""
import collections, glob, json, os, sys
sys.path.insert(0, os.getcwd())
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'demo_gui'))
import numpy as np, torch, cv2
from common import save_mp4, save_jpg, dashed_poly
from geowrap import GeoWrap, rot2
from smoke_test_dp_pusht import load_policy

OUT = os.path.join(ROOT, 'demo_gui/assets')
DEV = 'cuda:0' if torch.cuda.is_available() else 'cpu'
RES = 384


# ------------------------------------------------------------------ Push-T (state) -------------------------------
def pusht():
    from exp_pusht_geowrap import MovedGoalPushT, GOAL0, CONDITIONS, make_episodes
    policy, cfg = load_policy(glob.glob(os.path.join(ROOT, 'ckpt/dp/pusht/*.ckpt'))[0], DEV)
    To, Do, Ta = cfg.n_obs_steps, cfg.task.obs_dim, cfg.n_action_steps
    cond = {c[0]: c for c in CONDITIONS}

    def frame(env, wrap, show_ghost):
        img = env.render('rgb_array').copy()
        if show_ghost:
            for shape in env.block.shapes:
                vs = [np.array(v) for v in shape.get_vertices()]
                pts = [GOAL0[:2] + rot2(GOAL0[2]) @ v for v in vs]
                dashed_poly(img, [p * RES / 512 for p in pts], (110, 110, 110), 2)
        if env.latest_action is not None:
            xy = tuple(int(v) for v in np.asarray(env.latest_action) / 512 * RES)
            cv2.drawMarker(img, xy, (230, 40, 40), cv2.MARKER_CROSS, 22, 3)
        return img

    def rollout(goal, wrap, seed, st, wrapped, show_ghost, max_steps=300):
        env = MovedGoalPushT(goal, legacy=False, render_size=RES, render_action=False, reset_to_state=st)
        env.seed(seed); o = env.reset()
        view = (lambda x: np.concatenate([wrap.obs_pos(x[:Do].reshape(-1, 2)).reshape(-1), x[Do:]])) if wrapped else (lambda x: x)
        hist = collections.deque([view(o)] * To, maxlen=To)
        frames, done, t = [frame(env, wrap, show_ghost)], False, 0
        while t < max_steps and not done:
            ob = np.stack(hist)[None]
            with torch.no_grad():
                act = policy.predict_action({'obs': torch.from_numpy(ob[..., :Do].astype(np.float32)).to(DEV),
                                             'obs_mask': torch.from_numpy(ob[..., Do:] > 0.5).to(DEV)})['action'][0].cpu().numpy()
            for a in act:
                o, r, done, _ = env.step(wrap.act_abs(a) if wrapped else a)
                hist.append(view(o)); t += 1
                if t % 2 == 0 or done:
                    frames.append(frame(env, wrap, show_ghost))
                if done or t >= max_steps:
                    break
        return frames, done, t

    meta = {'configs': []}
    d = os.path.join(OUT, 'dp_pusht'); os.makedirs(d, exist_ok=True)
    w0 = GeoWrap(rot2(GOAL0[2]), GOAL0[:2])
    for seed, st in make_episodes(GOAL0, w0, 10)[0]:
        fr, ok, t = rollout(GOAL0, w0, seed, st, False, False)
        if ok:
            save_mp4(fr, f'{d}/id.mp4'); save_jpg(fr[0], f'{d}/id.jpg'); meta['id'] = {'success': True, 'steps': t}
            break
    for k, tag in enumerate(['rz+180', 'tx+100', 'rz90_tx+60']):
        _, dx, dy, dth = cond[tag]
        goal = GOAL0 + np.array([dx, dy, np.deg2rad(dth)])
        w = GeoWrap(rot2(GOAL0[2]), GOAL0[:2]); w.update(rot2(goal[2]), goal[:2])
        for seed, st in make_episodes(goal, w, 8)[0]:
            fo, ok_o, t_o = rollout(goal, w, seed, st, True, True)
            if not ok_o:
                continue
            fn, ok_n, t_n = rollout(goal, w, seed, st, False, True)
            save_jpg(fn[0], f'{d}/cfg{k}.jpg'); save_mp4(fn, f'{d}/cfg{k}_naive.mp4'); save_mp4(fo, f'{d}/cfg{k}_ours.mp4')
            meta['configs'].append({'tag': tag, 'dx': dx, 'dy': dy, 'dth': dth, 'seed': seed,
                                    'naive': {'success': bool(ok_n), 'steps': t_n}, 'ours': {'success': True, 'steps': t_o}})
            print('pusht', tag, 'naive', ok_n, 'ours', ok_o, flush=True)
            break
    json.dump(meta, open(f'{d}/meta.json', 'w'), indent=1)


# ------------------------------------------------------------------ Square -------------------------------------
def square():
    from diffusion_policy.model.common.rotation_transformer import RotationTransformer
    from exp_square_geowrap import make_env, SquareScene
    policy, cfg = load_policy(glob.glob(os.path.join(ROOT, 'ckpt/dp/square_ph/*.ckpt'))[0], DEV)
    To, Ta = cfg.n_obs_steps, cfg.n_action_steps
    rot_tf = RotationTransformer('axis_angle', 'rotation_6d')
    env = make_env(render=True)

    def rollout(seed, dx, dy, dth, wrapped, max_steps=400):
        sc = SquareScene(env, rot_tf); o = sc.reset(seed, dx, dy, dth)
        if wrapped:
            o, _, _ = sc.preposition(); o = sc.phi_obs(o)
        cam = lambda: env.render(mode='rgb_array', height=RES, width=RES, camera_name='frontview')
        hist = collections.deque([o] * To, maxlen=To)
        frames, done, t = [cam()], False, 0
        while t < max_steps and not done:
            with torch.no_grad():
                act = policy.predict_action({'obs': torch.from_numpy(np.stack(hist)[None].astype(np.float32)).to(DEV)})['action'][0].cpu().numpy()
            for a in act:
                env.step(sc.to_env_action(a, wrapped)); ob = sc.obs()
                hist.append(sc.phi_obs(ob) if wrapped else ob); t += 1
                done = env.is_success()['task']
                if t % 3 == 0 or done:
                    frames.append(cam())
                if done:
                    break
        return frames, bool(done), t

    meta = {'configs': []}
    d = os.path.join(OUT, 'dp_square'); os.makedirs(d, exist_ok=True)
    for seed in range(100000, 100010):
        fr, ok, t = rollout(seed, 0, 0, 0, False)
        if ok:
            save_mp4(fr, f'{d}/id.mp4', fps=12); save_jpg(fr[0], f'{d}/id.jpg'); meta['id'] = {'success': True, 'steps': t}
            break
    for k, (tag, dx, dy, dth) in enumerate([('ty-10cm', 0, -10, 0), ('rz+45', 0, 0, 45), ('tx-10cm', -10, 0, 0)]):
        for seed in range(100000, 100010):
            fo, ok_o, t_o = rollout(seed, dx, dy, dth, True)
            if not ok_o:
                continue
            fn, ok_n, t_n = rollout(seed, dx, dy, dth, False)
            save_jpg(fn[0], f'{d}/cfg{k}.jpg'); save_mp4(fn, f'{d}/cfg{k}_naive.mp4', fps=12); save_mp4(fo, f'{d}/cfg{k}_ours.mp4', fps=12)
            meta['configs'].append({'tag': tag, 'dx': dx, 'dy': dy, 'dth': dth, 'seed': seed,
                                    'naive': {'success': ok_n, 'steps': t_n}, 'ours': {'success': True, 'steps': t_o}})
            print('square', tag, 'naive', ok_n, 'ours', ok_o, flush=True)
            break
    json.dump(meta, open(f'{d}/meta.json', 'w'), indent=1)


if __name__ == '__main__':
    which = sys.argv[1:] or ['pusht', 'square']
    torch.manual_seed(0)
    if 'pusht' in which:
        pusht()
    if 'square' in which:
        square()
