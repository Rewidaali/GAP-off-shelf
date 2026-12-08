"""Save what the policy receives under each image method, from one moved far start.

Rows: real camera image | oracle canonical render | retrieved training frame; front (camera_8) and wrist
(camera_12) side by side; at steps 0, 25 and 50 of one episode driven by the oracle method.

    MUJOCO_GL=egl ~/miniconda3/envs/equi/bin/python snapshots.py --tag r160_a180
"""
import argparse, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

sys.argv, _args = sys.argv[:1], sys.argv[1:]
import canon_eval as C

ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='r160_a180'); args = ap.parse_args(_args)
E = C.E
C.CAP.update(method='oracle', fix=True)
tcp, c8, c12 = C.load_demo_frames(); tree = cKDTree(tcp)
STEPS, shots, n = (0, 25, 50), {}, {'i': 0}
orig = C.canon_extract


def hook(obs_dict, **k):
    t, imgs, _ = orig(obs_dict, **k)
    if n['i'] in STEPS and C.CAP['tf'] is not None:
        real = [C._resize84(obs_dict['state'][key]) for key in ('camera_8', 'camera_12')]
        sc = C.CAP['tf'].transform_obs(E.extract_state(obs_dict))
        j = int(tree.query(sc[6:9].astype(np.float64))[1])
        shots[n['i']] = (real, imgs, [c8[j], c12[j]])
    n['i'] += 1
    return t, imgs, imgs


E.extract_images = hook
dx, dy = C.positions()[args.tag]
E.run_eval(run_dir=C.RUN, translation=[0, 0, 0], rotation_z=0.0, mode='static', n_episodes=1, render=False,
           verbose=False, start_align=True, no_bounds=False, far_start_override=[dx, dy, 0.12], ep_data_out=[])

S = 168                                                               # 84 px upscaled x2
labels = ['Real camera', 'Oracle canonical', 'Retrieved training frame']
W = 120 + len(STEPS) * (2 * S + 24)
sheet = Image.new('RGB', (W, 40 + 3 * (S + 10)), 'white')
d = ImageDraw.Draw(sheet)
for c, step in enumerate(STEPS):
    x0 = 120 + c * (2 * S + 24)
    d.text((x0, 8), f'step {step}: front | wrist', fill=(0, 0, 0))
    for r in range(3):
        for k in range(2):
            img = Image.fromarray(np.asarray(shots[step][r][k])).resize((S, S), Image.NEAREST)
            sheet.paste(img, (x0 + k * (S + 4), 30 + r * (S + 10)))
for r, lab in enumerate(labels):
    d.text((6, 30 + r * (S + 10) + S // 2), lab, fill=(0, 0, 0))
out = C.HERE / f'snap_{args.tag}.png'
sheet.save(out); print('saved', out)
