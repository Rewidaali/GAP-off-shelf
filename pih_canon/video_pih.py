"""Side-by-side videos for the far-start peg-in-hole policy from one moved start:
naive | state-only (corrected) | + training-frame retrieval | + oracle canonical render.

Each panel: the front camera at full resolution, and below it the two 84x84 images the policy receives
(front, wrist). Methods are run one after another from the same commanded start; frames are aligned by step.

    MUJOCO_GL=egl ~/miniconda3/envs/equi/bin/python video_pih.py --tags r160_a180,r100_a270,r220_a135
"""
import argparse, sys
import subprocess
import numpy as np, cv2
from scipy.spatial import cKDTree

sys.argv, _args = sys.argv[:1], sys.argv[1:]
import canon_eval as C

ap = argparse.ArgumentParser()
ap.add_argument('--tags', default='r160_a180')
ap.add_argument('--max_steps', type=int, default=450)
args = ap.parse_args(_args)
E = C.E
OUT = C.HERE / 'videos'; OUT.mkdir(exist_ok=True)
FFMPEG = '/home/rewida/miniconda3/envs/equidiff/bin/ffmpeg'   # this env's imageio has no ffmpeg backend


def write_mp4(path, frames, fps=25):
    h, w = frames[0].shape[:2]
    h, w = h - h % 2, w - w % 2
    p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                          '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', str(path)],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f[:h, :w, :3]).tobytes())
    p.stdin.close(); p.wait()
METHODS = [('naive', 'Naive (frozen policy)'), ('raw', 'State-only (corrected)'),
           ('retrieval', '+ training-video lookup'), ('oracle', '+ oracle canonical images')]
PW, PH, INS = 400, 300, 128
C.CAP['tcp'], C.CAP['c8'], C.CAP['c12'] = C.load_demo_frames()
C.CAP['tree'] = cKDTree(C.CAP['tcp'])
orig = C.canon_extract


def run(method, dx, dy):
    frames = []
    def hook(obs_dict, **k):
        t, imgs, _ = orig(obs_dict, **k)
        frames.append((cv2.resize(obs_dict['state']['camera_8'], (PW, PH), interpolation=cv2.INTER_AREA),
                       [np.asarray(i) for i in imgs]))
        return t, imgs, imgs
    E.extract_images = hook
    C.CAP.update(method='raw' if method == 'naive' else method, fix=0 if method == 'naive' else 2, tf=None)
    ep = []
    E.run_eval(run_dir=C.RUN, translation=[0, 0, 0], rotation_z=0.0, mode='none' if method == 'naive' else 'static',
               n_episodes=1, render=False, verbose=False, start_align=(method != 'naive'), no_bounds=False,
               far_start_override=[dx, dy, 0.12], ep_data_out=ep)
    return frames, ep[0]


def panel(frame, title, status, ok):
    scene, (f8, f12) = frame
    top = np.full((48, PW, 3), 255, np.uint8)
    cv2.putText(top, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(top, status, (8, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 130, 0) if ok else (40, 40, 40), 1, cv2.LINE_AA)
    strip = np.full((INS + 26, PW, 3), 255, np.uint8)
    cv2.putText(strip, 'policy input: front | wrist', (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1, cv2.LINE_AA)
    for k, im in enumerate((f8, f12)):
        x = 8 + k * (INS + 8)
        strip[24:24 + INS, x:x + INS] = cv2.resize(im, (INS, INS), interpolation=cv2.INTER_NEAREST)
    return np.concatenate([top, scene, strip], 0)


for tag in args.tags.split(','):
    dx, dy = C.positions()[tag]
    runs = [(name, *run(m, dx, dy)) for m, name in METHODS]
    T = min(max(len(f) for _, f, _ in runs), args.max_steps)
    video = []
    for t in range(0, T, 2):
        ps = []
        for name, fr, ep in runs:
            i = min(t, len(fr) - 1)
            done = i >= len(fr) - 1
            if done and ep['success']:
                st, ok = f"SUCCESS @ step {ep['steps']}", True
            elif done:
                st, ok = f"failed (ends {ep['final_xy_dist_mm']:.0f} mm from hole)", False
            else:
                st, ok = f'step {i}', False
            ps.append(panel(fr[i], name, st, ok))
        gap = np.full((ps[0].shape[0], 6, 3), 255, np.uint8)
        video.append(np.concatenate([ps[0], gap, ps[1], gap, ps[2], gap, ps[3]], 1))
    video += [video[-1]] * 25
    bar = np.full((30, video[0].shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f'Far-start peg-in-hole, start {tag} (commanded {dx*100:+.1f} cm, {dy*100:+.1f} cm from hole). Same frozen policy in every panel.',
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    path = OUT / f'pih_{tag}.mp4'
    write_mp4(path, [np.concatenate([bar, v], 0) for v in video])
    print(path, {name: ep['success'] for name, _, ep in runs}, flush=True)
