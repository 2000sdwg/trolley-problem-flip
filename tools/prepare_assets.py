#!/usr/bin/env python3
"""Готовит спрайты для игры: чистит фон в прозрачность, усиливает линии,
обрезает по контуру, масштабирует и вшивает base64 в trolley_problem_flip.html.

Использование:
    python3 tools/prepare_assets.py <trolley.jpg> <person.jpg> <lever.jpg>
Без аргументов берёт исходники из assets/src/.
"""
import base64
import io
import re
import sys
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
HTML = ROOT / 'trolley_problem_flip.html'
OUT = ROOT / 'assets'

# key -> (целевой размер по большей стороне, сила резкости, порог фона)
SPEC = {
    'trolley': dict(max_dim=300, sharpen=1.2, bg=205, file='trolley.png'),
    'person':  dict(max_dim=190, sharpen=3.0, bg=200, file='person.png'),
    'lever':   dict(max_dim=170, sharpen=1.0, bg=200, file='lever_man.png'),
}


def flood_background(lum, thresh):
    h, w = lum.shape
    bg = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        q.append((0, x)); q.append((h - 1, x))
    for y in range(h):
        q.append((y, 0)); q.append((y, w - 1))
    while q:
        y, x = q.popleft()
        if bg[y, x] or lum[y, x] < thresh:
            continue
        bg[y, x] = True
        if y > 0: q.append((y - 1, x))
        if y < h - 1: q.append((y + 1, x))
        if x > 0: q.append((y, x - 1))
        if x < w - 1: q.append((y, x + 1))
    return bg


def process(src_path, spec):
    img = Image.open(src_path).convert('L')
    # Пред-апскейл мелких исходников, чтобы резкость и альфа были мягче
    if max(img.size) < 400:
        k = 400 / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    img = img.filter(ImageFilter.UnsharpMask(radius=3, percent=int(spec['sharpen'] * 120), threshold=2))
    lum = np.asarray(img).astype(np.float32).copy()
    # JPEG-артефакты по краю (серые полосы) -> бумага
    b = max(2, round(max(lum.shape) * 0.012))
    lum[:b, :] = lum[-b:, :] = 255
    lum[:, :b] = lum[:, -b:] = 255

    # Уровни: бумага -> белый, линии -> насыщенный «карандаш»
    ink = np.clip((lum - 40) / (215 - 40), 0, 1)
    ink = ink ** 1.6  # затемняем полутона линий
    gray = (14 + ink * (255 - 14)).astype(np.uint8)
    gray[lum > 215] = 255

    bg = flood_background(lum, spec['bg'])
    # Мягкий край: альфа фона размыта на 1px
    alpha_img = Image.fromarray(np.where(bg, 0, 255).astype(np.uint8))
    alpha_img = alpha_img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))
    alpha_img = Image.fromarray(np.maximum(np.asarray(alpha_img), np.where(bg, 0, 255).astype(np.uint8)))

    la = Image.merge('LA', (Image.fromarray(gray), alpha_img))
    bbox = alpha_img.point(lambda v: 255 if v > 20 else 0).getbbox()
    la = la.crop(bbox)

    k = spec['max_dim'] / max(la.size)
    la = la.resize((max(2, round(la.width * k)), max(2, round(la.height * k))), Image.LANCZOS)

    pad = 4
    canvas = Image.new('LA', (la.width + pad * 2, la.height + pad * 2), (255, 0))
    canvas.paste(la, (pad, pad))
    return canvas


def to_data_url(img):
    buf = io.BytesIO()
    img.save(buf, format='PNG', optimize=True)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')


def main():
    srcs = sys.argv[1:4] if len(sys.argv) >= 4 else [
        ROOT / 'assets/src/trolley.jpg', ROOT / 'assets/src/person.jpg', ROOT / 'assets/src/lever_man.jpg']
    OUT.mkdir(exist_ok=True)
    urls = {}
    for key, src in zip(['trolley', 'person', 'lever'], srcs):
        spec = SPEC[key]
        img = process(src, spec)
        img.save(OUT / spec['file'], optimize=True)
        urls[key] = to_data_url(img)
        print(f'{key}: {img.size}, {len(urls[key]) // 1024} KB base64')

    html = HTML.read_text(encoding='utf-8')
    block = ("const EMBEDDED_ASSETS = {\n"
             f"  trolley: '{urls['trolley']}',\n"
             f"  person: '{urls['person']}',\n"
             f"  lever: '{urls['lever']}'\n"
             "};")
    html, n = re.subn(r"const EMBEDDED_ASSETS = \{.*?\n\};", lambda _: block, html, count=1, flags=re.S)
    assert n == 1, 'EMBEDDED_ASSETS block not found'
    HTML.write_text(html, encoding='utf-8')
    print('Embedded into', HTML.name)


if __name__ == '__main__':
    main()
