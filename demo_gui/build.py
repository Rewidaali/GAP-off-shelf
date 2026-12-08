"""Build the GeoWrap demo page from the rendered assets.

Writes  demo_gui/index.html          (artifact body: no <html>/<head>/<body>, used for publishing)
        demo_gui/GeoWrap_demo.html   (stand-alone page for opening locally in a browser)

    python3 demo_gui/build.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))

POLICIES = [
    dict(id='dp_pusht', arch='Diffusion Policy', task='Push-T', input='state',
         source='Chi et al. 2023, original release', inputs='T keypoints + agent position',
         target='goal', rates=[('In distribution', 68), ('Base policy, moved goal', 0), ('GeoWrap, moved goal', 61)],
         n='420 episodes over 21 moved goals'),
    dict(id='act_pusht', arch='ACT', task='Push-T', input='state',
         source='Community checkpoint (alexandersoare/act_pusht_keypoints)', inputs='T keypoints + agent position',
         target='goal', rates=[('In distribution', 70), ('Base policy, moved goal', 0), ('GeoWrap, moved goal', 72)],
         n='900 episodes over 18 moved goals'),
    dict(id='dp_square', arch='Diffusion Policy', task='Square', input='state',
         source='Chi et al. 2023, original release', inputs='nut pose + gripper pose',
         target='peg fixture', rates=[('In distribution', 93), ('Base policy, moved fixture', 5), ('GeoWrap, moved fixture', 55)],
         n='400 episodes over 20 moved fixtures; 81–90% where the arm can reach'),
    dict(id='dp_pusht_image', arch='Diffusion Policy', task='Push-T', input='image',
         source='LeRobot (lerobot/diffusion_pusht)', inputs='96×96 camera image + agent position',
         target='goal', rates=[('In distribution', 67), ('Base policy, moved goal', 0),
                               ('GeoWrap, state only', 7), ('GeoWrap + canonical image', 51)],
         n='360 episodes over 18 moved goals', canon='exact image warp (fixed top-down camera)'),
    dict(id='act_aloha', arch='ACT', task='ALOHA cube transfer', input='image',
         source='LeRobot (lerobot/act_aloha_sim_transfer_cube_human)', inputs='top camera image + 14 joint angles',
         target='cube', rates=[('In distribution', 83), ('Base policy, moved cube', 26),
                               ('GeoWrap, state only', 13), ('GeoWrap + canonical image', 55)],
         n='200 episodes over 4 cube shifts', canon='oracle render of the canonical scene (upper bound)'),
]


def describe(pid, c):
    dx, dy, dth = c['dx'], c['dy'], c['dth']
    if pid in ('dp_pusht', 'act_pusht', 'dp_pusht_image'):
        parts = []
        if dth:
            parts.append(f'rotated {dth}°')
        if dx or dy:
            mag = (dx ** 2 + dy ** 2) ** 0.5
            parts.append(f'moved {mag:.0f} px')
        return 'Goal ' + ' and '.join(parts)
    if pid == 'dp_square':
        if dth:
            return f'Peg fixture rotated {dth}°'
        return 'Peg fixture moved 10 cm toward the robot' if dx < 0 else f'Peg fixture moved {abs(dy)} cm sideways'
    return f'Cube moved {abs(dy)} cm along the table, outside its training region'


def manifest():
    out = []
    for p in POLICIES:
        meta = json.load(open(os.path.join(HERE, 'assets', p['id'], 'meta.json')))
        cfgs = []
        for k, c in enumerate(meta['configs']):
            base = f"assets/{p['id']}/cfg{k}"
            e = dict(desc=describe(p['id'], c), photo=base + '.jpg', naive=base + '_naive.mp4', ours=base + '_ours.mp4',
                     naive_ok=c['naive']['success'], naive_steps=c['naive']['steps'],
                     ours_ok=c['ours']['success'], ours_steps=c['ours']['steps'])
            if 'state' in c:
                e.update(state=base + '_state.mp4', state_ok=c['state']['success'], state_steps=c['state']['steps'])
            if os.path.exists(os.path.join(HERE, base + '_ours_view.mp4')):
                e['view'] = base + '_ours_view.mp4'
            cfgs.append(e)
        out.append(dict(p, id_video=f"assets/{p['id']}/id.mp4", id_photo=f"assets/{p['id']}/id.jpg",
                        id_steps=meta['id']['steps'], configs=cfgs))
    return out


def main():
    body = open(os.path.join(HERE, 'page.html')).read().replace('__MANIFEST__', json.dumps(manifest()))
    open(os.path.join(HERE, 'index.html'), 'w').write(body)
    head, rest = body.split('</style>', 1)
    standalone = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                  '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                  + head + '</style>\n</head>\n<body>\n' + rest + '\n</body>\n</html>\n')
    open(os.path.join(HERE, 'GeoWrap_demo.html'), 'w').write(standalone)
    print('built index.html and GeoWrap_demo.html')


if __name__ == '__main__':
    main()
