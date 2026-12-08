"""Compose the evaluation-tasks figure: (a) the authors' own tasks (original image, unchanged) on top,
(b) the public-checkpoint tasks (T4) below, rendered from the same simulators used in the experiments.

    ~/miniconda3/envs/equidiff/bin/python make_fig_tasks.py
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results/figure_tasks')
PAPER = os.path.expanduser('~/PhD/Journals/ieee_RAL_updated/figures')
FONT = fm.findfont(fm.FontProperties(family='DejaVu Sans'))
FONT_B = fm.findfont(fm.FontProperties(family='DejaVu Sans', weight='bold'))


def crop(im, box):
    return im.crop(box)


def main():
    top = Image.open(os.path.join(PAPER, 'fig_exp_setup.jpg')).convert('RGB')
    W = top.width
    P, GAP = 560, (W - 3 * 560) // 4                       # three square panels, equal gaps
    panels = [
        (crop(Image.open(os.path.join(SRC, 'pusht.png')).convert('RGB'), (10, 10, 670, 670)),
         'Push-T', 'DP, ACT'),
        (crop(Image.open(os.path.join(SRC, 'square_front_hi.png')).convert('RGB'), (212, 150, 812, 750)),
         'Square', 'DP'),
        (crop(Image.open(os.path.join(SRC, 'aloha_angle_hi.png')).convert('RGB'), (200, 60, 1080, 940)),
         'ALOHA transfer', 'ACT'),
    ]
    f_title, f_sub, f_hdr = ImageFont.truetype(FONT, 66), ImageFont.truetype(FONT, 56), ImageFont.truetype(FONT_B, 58)
    hdr_h, lab_h = 100, 175
    row = Image.new('RGB', (W, hdr_h + P + lab_h), 'white')
    d = ImageDraw.Draw(row)
    d.line([(GAP, 20), (W - GAP, 20)], fill=(150, 150, 150), width=3)
    d.text((W // 2, 55), 'Public checkpoints we did not train (T4)', font=f_hdr, fill=(0, 0, 0), anchor='mm')
    for i, (im, title, sub) in enumerate(panels):
        x = GAP + i * (P + GAP)
        row.paste(im.resize((P, P), Image.LANCZOS), (x, hdr_h))
        d.rectangle([x, hdr_h, x + P - 1, hdr_h + P - 1], outline=(160, 160, 160), width=2)
        d.text((x + P // 2, hdr_h + P + 50), title, font=f_title, fill=(0, 0, 0), anchor='mm')
        d.text((x + P // 2, hdr_h + P + 130), sub, font=f_sub, fill=(70, 70, 70), anchor='mm')
    fig = Image.new('RGB', (W, top.height + row.height), 'white')
    fig.paste(top, (0, 0)); fig.paste(row, (0, top.height))
    out = os.path.join(PAPER, 'fig_exp_setup_all.jpg')
    fig.save(out, quality=92)
    print(out, fig.size)


if __name__ == '__main__':
    main()
