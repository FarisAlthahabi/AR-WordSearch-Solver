"""Render the Arabic body templates once (offline) -> ar_wordsearch/data/arabic_templates.npz

Uses Pillow ONLY to draw the 28 isolated letters from system fonts (OpenCV cannot draw Arabic).
The result is a small .npz that ships with the package, so the running application needs
only OpenCV + NumPy.  Fonts used for the templates are listed in TEMPLATE_FONTS; the other fonts
in scripts/make_arabic_sheet.py (HELD_OUT) are never seen by the templates, to measure honestly.

    python scripts/build_arabic_templates.py
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ar_wordsearch.arabic import AR_LETTERS                                   # noqa: E402
from ar_wordsearch.reader import binarize_grid, normalize_glyph               # noqa: E402
from ar_wordsearch.reader_ar import (GROUP_OF, GROUPS, NOMINAL_DOTS,          # noqa: E402
                                     TEMPLATE_FILE, dot_features, split_cell)

FONTS_DIR = r"C:\Windows\Fonts"
TEMPLATE_FONTS = ["arial.ttf", "arialbd.ttf", "tahoma.ttf", "times.ttf", "timesbd.ttf",
                  "segoeui.ttf", "micross.ttf", "cour.ttf"]
CELL = 96


def font_for(path, hmax=0.58, wmax=0.80):
    """Same sizing rule as scripts/make_arabic_sheet.py: tall letters 58% of a cell, wide ones <= 80%."""
    f = ImageFont.truetype(path, 100)
    hl = f.getbbox("ل")[3] - f.getbbox("ل")[1]
    wide = max(f.getbbox(c)[2] - f.getbbox(c)[0] for c in AR_LETTERS)
    return ImageFont.truetype(path, max(8, int(100 * min(hmax * CELL / hl, wmax * CELL / wide))))


def render_cell(ch, font, size=CELL):
    """White-on-black cell image with the letter centred on its ink box."""
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    l, t, r, b = d.textbbox((0, 0), ch, font=font)
    d.text(((size - (r - l)) // 2 - l, (size - (b - t)) // 2 - t), ch, font=font, fill=255)
    return np.asarray(img)


def main():
    vecs, group, aspect = [], [], []
    m_vecs, m_letter, m_aspect = [], [], []          # "merged": the whole letter, dots touching the body
    ypos = {c: [] for c in AR_LETTERS}
    used = []
    for fname in TEMPLATE_FONTS:
        path = os.path.join(FONTS_DIR, fname)
        if not os.path.exists(path):
            print("skip (missing):", fname)
            continue
        used.append(fname)
        font = font_for(path)
        for ch in AR_LETTERS:
            cell = render_cell(ch, font)
            mask = cv2.threshold(cell, 127, 255, cv2.THRESH_BINARY)[1]
            s = split_cell(mask)
            if s is None:
                print("no body:", fname, ch)
                continue
            body, box, dots = s
            if len(dots) != NOMINAL_DOTS[ch] and not (NOMINAL_DOTS[ch] == 3 and 1 <= len(dots) <= 3) \
                    and not (NOMINAL_DOTS[ch] == 2 and 1 <= len(dots) <= 2):
                print("dot components %d (nominal %d): %s %s" % (len(dots), NOMINAL_DOTS[ch], fname, ch))
            if dots or ch == "ك":
                x, y, bw, bh = cv2.boundingRect(mask)                     # ink box of body + dots
                v2, a2, _, _ = normalize_glyph(mask[y:y + bh, x:x + bw])
                m_vecs.append(v2); m_letter.append(AR_LETTERS.index(ch)); m_aspect.append(a2)
            v, a, _, _ = normalize_glyph(body)
            vecs.append(v); group.append(GROUP_OF[ch]); aspect.append(a)
            if dots:
                unit = float(np.median([d[2] for d in dots])) if len(dots) > 1 else dots[0][2]
                total = sum(d[2] for d in dots)
                ypos[ch].append((sum(d[1] * d[2] for d in dots) / total - box[1]) / box[3])
    dot_pos = np.array([np.median(ypos[c]) if ypos[c] else 0.5 for c in AR_LETTERS], np.float32)
    os.makedirs(os.path.dirname(TEMPLATE_FILE), exist_ok=True)
    np.savez_compressed(TEMPLATE_FILE, vecs=np.stack(vecs).astype(np.float32), group=np.array(group),
                        aspect=np.array(aspect, np.float32), dot_pos=dot_pos,
                        m_vecs=np.stack(m_vecs).astype(np.float32), m_letter=np.array(m_letter),
                        m_aspect=np.array(m_aspect, np.float32),
                        fonts=np.array(used), letters=np.array(list(AR_LETTERS)))
    print("templates:", len(vecs), "fonts:", used)
    print("dot position (0 top .. 1 bottom):", {c: round(float(p), 2) for c, p in zip(AR_LETTERS, dot_pos) if NOMINAL_DOTS[c]})


if __name__ == "__main__":
    main()
