"""Render demo assets for the LeRobot-format checkpoints: image-based DP Push-T, ACT keypoint Push-T, ACT ALOHA cube.

Per policy: an in-distribution video and, for each new configuration, a photo plus videos of the naive policy,
GeoWrap (state-only) and, for image-based policies, GeoWrap + canonical image together with the canonical view
that policy receives. Example episodes are chosen where the full method succeeds.

    cd ~/geowrap_pretrained
    MUJOCO_GL=egl PYTHONPATH=~/lerobot .venv-lerobot-cu128/bin/python demo_gui/render_lerobot.py [pusht_image act_pusht act_aloha]
"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'demo_gui'))
os.environ.setdefault('MUJOCO_GL', 'egl')
import numpy as np, torch, cv2
from common import save_mp4, save_jpg, dashed_poly
from geowrap import GeoWrap, rot2

OUT = os.path.join(ROOT, 'demo_gui/assets')
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
RES = 384


def pusht_ghost(img, env, goal0):
    s = img.shape[0] / 512
    for shape in env.block.shapes:
        pts = [goal0[:2] + rot2(goal0[2]) @ np.array(v) for v in shape.get_vertices()]
        dashed_poly(img, [p * s for p in pts], (110, 110, 110), 2)
    return img


def warp(img, wrap, px):
    A = wrap.R_rel.T
    b = px * wrap.c0 - 0.5 + A @ (0.5 - px * wrap.c)
    M = np.hstack([A, b[:, None]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


# ------------------------------------------------------------- Push-T family (image DP, keypoint ACT) ------------
def pusht_family(pid, tags):
    import exp_pusht_image_geowrap as IM
    GOAL0 = IM.GOAL0
    if pid == 'dp_pusht_image':
        policy = IM.load_policy(DEV)
        new_env, to_batch = IM.new_env, IM.to_batch
        view = lambda o, mode, w: IM.policy_view(o, mode, w, IM.image_warp_matrix(w))
        modes = {'naive': 'naive', 'state': 'geowrap_state', 'ours': 'geowrap_image'}
    else:
        import exp_pusht_act_keypoints_geowrap as KP
        policy, _ = KP.load_policy(DEV)
        new_env = lambda g, s, st: KP.new_env(g, s, st)
        to_batch = KP.to_batch
        view = lambda o, mode, w: KP.view(o, 'naive' if mode == 'naive' else 'geowrap', w)
        modes = {'naive': 'naive', 'ours': 'geowrap'}

    def rollout(goal, w, seed, st, mode, ghost, max_steps=300):
        env, o = new_env(goal, seed, st)
        policy.reset()
        def fr():
            img = cv2.resize(env.render(), (RES, RES), interpolation=cv2.INTER_AREA)
            return pusht_ghost(img, env, GOAL0) if ghost else img
        frames, canon, done, t = [fr()], [], False, 0
        if mode == 'geowrap_image':
            canon.append(cv2.resize(warp(env.render(), w, 680 / 512), (RES, RES), interpolation=cv2.INTER_AREA))
        while t < max_steps and not done:
            with torch.no_grad():
                a = policy.select_action(to_batch([view(o, mode, w)], DEV)).cpu().numpy()[0]
            o, r, term, _, info = env.step(a if mode == 'naive' else w.act_abs(a))
            t += 1; done = bool(term or info.get('is_success', False))
            if t % 2 == 0 or done:
                frames.append(fr())
                if mode == 'geowrap_image':
                    canon.append(cv2.resize(warp(env.render(), w, 680 / 512), (RES, RES), interpolation=cv2.INTER_AREA))
        return frames, canon, done, t

    d = os.path.join(OUT, pid); os.makedirs(d, exist_ok=True)
    meta = {'configs': []}
    w0 = GeoWrap(rot2(GOAL0[2]), GOAL0[:2])
    for seed, st in IM.make_episodes(GOAL0, w0, 10)[0]:
        f, _, ok, t = rollout(GOAL0, w0, seed, st, 'naive', False)
        if ok:
            save_mp4(f, f'{d}/id.mp4'); save_jpg(f[0], f'{d}/id.jpg'); meta['id'] = {'success': True, 'steps': t}
            break
    cond = {c[0]: c for c in IM.CONDITIONS}
    for k, tag in enumerate(tags):
        _, dx, dy, dth = cond[tag]
        goal = GOAL0 + np.array([dx, dy, np.deg2rad(dth)])
        w = GeoWrap(rot2(GOAL0[2]), GOAL0[:2]); w.update(rot2(goal[2]), goal[:2])
        for seed, st in IM.make_episodes(goal, w, 12)[0]:
            fo, co, ok_o, t_o = rollout(goal, w, seed, st, modes['ours'], True)
            if not ok_o:
                continue
            entry = {'tag': tag, 'dx': dx, 'dy': dy, 'dth': dth, 'seed': seed, 'ours': {'success': True, 'steps': t_o}}
            fn, _, ok_n, t_n = rollout(goal, w, seed, st, 'naive', True)
            save_jpg(fn[0], f'{d}/cfg{k}.jpg'); save_mp4(fn, f'{d}/cfg{k}_naive.mp4'); save_mp4(fo, f'{d}/cfg{k}_ours.mp4')
            entry['naive'] = {'success': ok_n, 'steps': t_n}
            if co:
                save_mp4(co, f'{d}/cfg{k}_ours_view.mp4')
            if 'state' in modes:
                fs, _, ok_s, t_s = rollout(goal, w, seed, st, modes['state'], True)
                save_mp4(fs, f'{d}/cfg{k}_state.mp4'); entry['state'] = {'success': ok_s, 'steps': t_s}
            meta['configs'].append(entry)
            print(pid, tag, {m: entry[m]['success'] for m in ('naive', 'state', 'ours') if m in entry}, flush=True)
            break
    json.dump(meta, open(f'{d}/meta.json', 'w'), indent=1)


# ------------------------------------------------------------- ACT ALOHA ------------------------------------------
def act_aloha(tags=('ty-20cm', 'ty-10cm', 'ty+20cm')):
    import exp_aloha_act_geowrap as AL
    policy, cfg = AL.load_policy('transfer_cube', DEV)
    scene, rend = AL.AlohaScene('transfer_cube'), AL.Renderer('transfer_cube')
    W, H = 480, 360

    def cam(qpos, camera):
        rend.ph.data.qpos[:] = qpos
        import mujoco
        mujoco.mj_forward(rend.ph.model.ptr, rend.ph.data.ptr)
        return cv2.resize(rend.ph.render(height=480, width=640, camera_id=camera), (W, H), interpolation=cv2.INTER_AREA)

    def rollout(seed, dx, dy, mode, max_steps=400):
        q = scene.reset(seed, dx, dy)
        if mode != 'naive':
            q, _ = scene.preposition()
        policy.reset()
        frames, canon, done, batch = [], [], False, None
        for t in range(max_steps):
            if t % cfg.n_action_steps == 0:
                st = q if mode == 'naive' else scene.phi_state(q)
                qp = AL.canonical_qpos(scene, st) if mode == 'geowrap_oracle' else scene.ph.data.qpos.copy()
                img = rend.render(qp)
                batch = {'observation.images.top': torch.from_numpy(img[None].copy()).to(DEV).permute(0, 3, 1, 2).float() / 255,
                         'observation.state': torch.from_numpy(st[None].astype(np.float32)).to(DEV)}
            with torch.no_grad():
                a = policy.select_action(batch).cpu().numpy()[0]
            q, r = scene.step(a if mode == 'naive' else scene.phi_inv_action(a, q))
            done = r == 4
            if t % 3 == 0 or done:
                frames.append(cam(scene.ph.data.qpos.copy(), 'angle'))
                if mode == 'geowrap_oracle':
                    canon.append(cam(AL.canonical_qpos(scene, scene.phi_state(q)), 'angle'))
            if done:
                return frames, canon, True, t + 1
        return frames, canon, False, max_steps

    d = os.path.join(OUT, 'act_aloha'); os.makedirs(d, exist_ok=True)
    meta = {'configs': []}
    for seed in range(10):
        f, _, ok, t = rollout(seed, 0, 0, 'naive')
        if ok:
            save_mp4(f, f'{d}/id.mp4', fps=12); save_jpg(f[0], f'{d}/id.jpg'); meta['id'] = {'success': True, 'steps': t}
            break
    cond = {c[0]: c for c in AL.CONDITIONS}
    for k, tag in enumerate(tags):
        _, dx, dy = cond[tag]
        for seed in range(20):
            fo, co, ok_o, t_o = rollout(seed, dx, dy, 'geowrap_oracle')
            if not ok_o:
                continue
            fn, _, ok_n, t_n = rollout(seed, dx, dy, 'naive')
            if ok_n:                    # ACT copes with small shifts about half the time; show a failure case
                continue
            fs, _, ok_s, t_s = rollout(seed, dx, dy, 'geowrap_state')
            save_jpg(fn[0], f'{d}/cfg{k}.jpg')
            for name, fr in (('naive', fn), ('state', fs), ('ours', fo), ('ours_view', co)):
                save_mp4(fr, f'{d}/cfg{k}_{name}.mp4', fps=12)
            meta['configs'].append({'tag': tag, 'dx': dx, 'dy': dy, 'dth': 0, 'seed': seed,
                                    'naive': {'success': ok_n, 'steps': t_n}, 'state': {'success': ok_s, 'steps': t_s},
                                    'ours': {'success': True, 'steps': t_o}})
            print('act_aloha', tag, 'naive', ok_n, 'state', ok_s, 'oracle', ok_o, flush=True)
            break
    json.dump(meta, open(f'{d}/meta.json', 'w'), indent=1)


if __name__ == '__main__':
    which = sys.argv[1:] or ['pusht_image', 'act_pusht', 'act_aloha']
    torch.manual_seed(0)
    if 'pusht_image' in which:
        pusht_family('dp_pusht_image', ['rz+90', 'tx+100', 'rz+180'])
    if 'act_pusht' in which:
        pusht_family('act_pusht', ['rz+180', 'ty+100', 'rz270_diag'])
    if 'act_aloha' in which:
        act_aloha()
