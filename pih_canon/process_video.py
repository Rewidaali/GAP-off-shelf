"""Video of how the policy's images are canonicalized, step by step, for one far-start episode.

Columns per frame:
  1  what the cameras see (front full view + the 84x84 front/wrist images)
  2  Phi on a top-down map: hole, real gripper path, canonical gripper path, training positions, nearest training frame
  3  output A, oracle: front/wrist re-rendered with the arm at the canonical position (fed to the policy here)
  4  output B, lookup: front/wrist of the nearest training frame, and its distance (computed alongside)

    MUJOCO_GL=egl ~/miniconda3/envs/equi/bin/python process_video.py --tag r100_a270
"""
import argparse, subprocess, sys
import numpy as np, cv2
from scipy.spatial import cKDTree

sys.argv, _args = sys.argv[:1], sys.argv[1:]
import canon_eval as C

ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='r100_a270'); ap.add_argument('--max_steps', type=int, default=300)
args = ap.parse_args(_args)
E = C.E
FFMPEG = '/home/rewida/miniconda3/envs/equidiff/bin/ffmpeg'
OUT = C.HERE / 'videos'; OUT.mkdir(exist_ok=True)

tcp_bank, c8, c12 = C.load_demo_frames(); tree = cKDTree(tcp_bank)
C.CAP.update(method='oracle', fix=2, tf=None)
rec = []
orig = C.canon_extract


def hook(obs_dict, **k):
    t, imgs, _ = orig(obs_dict, **k)
    tf = C.CAP['tf']
    if tf is not None:
        s = E.extract_state(obs_dict); sc = tf.transform_obs(s)
        dist, j = tree.query(sc[6:9].astype(np.float64))
        rec.append(dict(front=obs_dict['state']['camera_8'].copy(),
                        real84=[C._resize84(obs_dict['state'][k]) for k in ('camera_8', 'camera_12')],
                        oracle84=[np.asarray(i) for i in imgs], lookup84=[c8[j], c12[j]],
                        real=s[6:9].copy(), canon=sc[6:9].copy(), near=tcp_bank[j].copy(), dist=float(dist),
                        rz=float(tf.rotation_z_deg), hole=tf.real_port_pos.copy()))
    return t, imgs, imgs


E.extract_images = hook
dx, dy = C.positions()[args.tag]
ep = []
E.run_eval(run_dir=C.RUN, translation=[0, 0, 0], rotation_z=0.0, mode='static', n_episodes=1, render=False,
           verbose=False, start_align=True, no_bounds=False, far_start_override=[dx, dy, 0.12], ep_data_out=ep)
print('episode', ep[0])

# ---------------------------------------------------------------- drawing
FONT = cv2.FONT_HERSHEY_SIMPLEX
INK, MUTED, BLUE, RED, GREEN = (20, 24, 30), (110, 115, 125), (40, 90, 210), (200, 50, 40), (30, 140, 60)
S = 150                                          # size of one 84x84 image on screen
MAP = 330
hole = rec[0]['hole']
span = 0.085                                     # metres shown either side of the hole
bank_xy = tcp_bank[::7, :2]


def to_px(p):
    return (int(MAP / 2 + (p[0] - hole[0]) / span * MAP / 2), int(MAP / 2 - (p[1] - hole[1]) / span * MAP / 2))


def text(img, s, xy, scale=0.5, col=INK, th=1):
    cv2.putText(img, s, xy, FONT, scale, col, th, cv2.LINE_AA)


def pair(imgs, label, sub, col=INK):
    box = np.full((S + 52, 2 * S + 8, 3), 255, np.uint8)
    text(box, label, (2, 16), 0.5, col, 1); text(box, sub, (2, 34), 0.42, MUTED)
    for k, im in enumerate(imgs):
        box[44:44 + S, k * (S + 8):k * (S + 8) + S] = cv2.resize(im, (S, S), interpolation=cv2.INTER_NEAREST)
    return box


def map_panel(i):
    m = np.full((MAP, MAP, 3), 250, np.uint8)
    for p in bank_xy:
        cv2.circle(m, to_px(p), 1, (205, 208, 212), -1)
    cv2.circle(m, to_px(hole), 7, INK, -1)
    for key, col in (('real', RED), ('canon', BLUE)):
        pts = [to_px(r[key]) for r in rec[:i + 1]]
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(m, a, b, col, 2, cv2.LINE_AA)
    r = rec[i]
    cv2.arrowedLine(m, to_px(r['real']), to_px(r['canon']), (150, 150, 150), 1, cv2.LINE_AA, tipLength=0.08)
    cv2.circle(m, to_px(r['real']), 6, RED, -1); cv2.circle(m, to_px(r['canon']), 6, BLUE, -1)
    cv2.circle(m, to_px(r['near']), 7, GREEN, 2)
    cv2.rectangle(m, (0, 0), (MAP - 1, MAP - 1), (215, 215, 215), 1)
    return m


def legend():
    lg = np.full((96, MAP, 3), 255, np.uint8)
    rows = [(RED, 'real gripper position'), (BLUE, 'canonical position (after PHI)'),
            (GREEN, 'nearest training frame (lookup)'), ((205, 208, 212), 'training positions (200 demos)')]
    for k, (col, s) in enumerate(rows):
        cv2.circle(lg, (10, 12 + k * 22), 6, col, -1 if k != 2 else 2); text(lg, s, (24, 17 + k * 22), 0.45)
    return lg


frames = []
T = min(len(rec), args.max_steps)
for i in list(range(0, T, 2)) + [T - 1] * 20:
    r = rec[i]
    W, H = 1500, 560
    f = np.full((H, W, 3), 255, np.uint8)
    text(f, f'How the policy\'s images are canonicalized  -  far-start peg-in-hole, start {args.tag}, step {i}', (14, 28), 0.65, INK, 1)
    status = (f"SUCCESS @ step {ep[0]['steps']}" if ep[0]['success'] else 'failed') if i >= len(rec) - 1 else ''
    text(f, status, (W - 260, 28), 0.6, GREEN if ep[0]['success'] else RED, 2)
    # column 1: what the cameras see
    x1 = 14
    text(f, '1  What the cameras see', (x1, 62), 0.55, INK, 1)
    front = cv2.resize(r['front'], (330, 248), interpolation=cv2.INTER_AREA)
    f[72:72 + 248, x1:x1 + 330] = front
    p = pair(r['real84'], 'Raw policy input', 'front | wrist (84 x 84)', RED)
    f[330:330 + p.shape[0], x1:x1 + p.shape[1]] = p
    # column 2: Phi
    x2 = 370
    text(f, '2  PHI: rotate about the hole', (x2, 62), 0.55, INK, 1)
    f[72:72 + MAP, x2:x2 + MAP] = map_panel(i)
    text(f, f"rotation {r['rz']:+.0f} deg about the hole (top view)", (x2, 72 + MAP + 20), 0.45, MUTED)
    lg = legend(); f[72 + MAP + 30:72 + MAP + 30 + lg.shape[0], x2:x2 + MAP] = lg
    # arrows between columns
    for xa in (350, 712):
        cv2.arrowedLine(f, (xa, 210), (xa + 14, 210), MUTED, 2, cv2.LINE_AA, tipLength=0.5)
    # column 3/4: outputs
    x3 = 735
    text(f, '3  Canonical images for the policy', (x3, 62), 0.55, INK, 1)
    pa = pair(r['oracle84'], 'A  Oracle: re-rendered', 'arm at canonical pose (fed to policy)', BLUE)
    f[80:80 + pa.shape[0], x3:x3 + pa.shape[1]] = pa
    pb = pair(r['lookup84'], 'B  Lookup: nearest training frame', f"recorded demo frame, {r['dist'] * 1000:.1f} mm away", GREEN)
    f[300:300 + pb.shape[0], x3:x3 + pb.shape[1]] = pb
    x4 = x3 + pa.shape[1] + 30
    note = ['Both outputs show the scene as if the', 'robot were where it was in training.',
            '', 'A needs a perfect scene model', '(simulation only, upper bound).', '',
            'B needs only the recorded demos', '(works on a real robot), but is only', 'as good as their coverage.', '',
            'The state goes through the same PHI;', 'the action comes back through PHI^-1.']
    for k, s in enumerate(note):
        text(f, s, (x4, 110 + k * 22), 0.45, MUTED if s else INK)
    frames.append(f)

path = OUT / f'canonicalization_process_{args.tag}.mp4'
h, w = frames[0].shape[:2]
p = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', '12',
                      '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', str(path)], stdin=subprocess.PIPE)
for fr in frames:
    p.stdin.write(np.ascontiguousarray(fr).tobytes())
p.stdin.close(); p.wait()
print('saved', path)
