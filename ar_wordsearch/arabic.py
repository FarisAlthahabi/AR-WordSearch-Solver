"""B1 - Arabic text helpers: word normalisation, joining (shaping) and label drawing.

OpenCV cannot draw Arabic, so the labels in the status bar use Pillow *only to draw text*
(no letter recognition here).  Pillow is optional: without it the bar shows "#1, #2 ..."
instead of the Arabic words.  The letters themselves are read from the camera with
OpenCV + NumPy only (reader_ar.py).
"""
import os
import unicodedata

import numpy as np

# the 28 separate letters of the sheet, in alphabetical order
AR_LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"

_FOLD = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي"}
_DROP = set("ًٌٍَُِّْٰـ ء\t\r\n")            # diacritics, tatweel, hamza, spaces


def is_arabic(text):
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def normalize_word(word):
    """Fold the letter variants onto the 28 grid letters: أ إ آ -> ا, ة -> ه, ى -> ي ..."""
    out = []
    for ch in word.strip():
        ch = _FOLD.get(ch, ch)
        if ch not in _DROP:
            out.append(ch)
    return "".join(out)


# --------------------------------------------------------------------------- joining
_FORMS, _LIGA = {}, {}
for _cp in range(0xFE70, 0xFEFD):
    _d = unicodedata.decomposition(chr(_cp))
    if _d.startswith("<"):
        _tag, _rest = _d.split(" ", 1)
        _codes = [chr(int(x, 16)) for x in _rest.split()]
        if len(_codes) == 1:
            _FORMS.setdefault(_codes[0], {})[_tag.strip("<>")] = chr(_cp)
        else:
            _LIGA.setdefault(tuple(_codes), {})[_tag.strip("<>")] = chr(_cp)
_DUAL = {c for c, f in _FORMS.items() if "initial" in f}          # join on both sides


def shape(word):
    """Word as a string of presentation forms in *visual* (left-to-right) order,
    ready for a drawing routine that has no Arabic support."""
    out, i, joins = [], 0, False                   # joins: previous letter connects to this one
    while i < len(word):
        ch = word[i]
        nxt = word[i + 1] if i + 1 < len(word) else ""
        if ch == "ل" and nxt in ("ا",) and ("ل", "ا") in _LIGA:        # lam-alef ligature
            f = _LIGA[("ل", "ا")]
            out.append(f["final"] if joins else f["isolated"])
            joins, i = False, i + 2
            continue
        forms = _FORMS.get(ch)
        if forms is None:
            out.append(ch)
            joins, i = False, i + 1
            continue
        connects_next = ch in _DUAL and nxt in _FORMS
        if joins:
            form = "medial" if connects_next else "final"
        else:
            form = "initial" if connects_next else "isolated"
        out.append(forms.get(form, forms.get("isolated", ch)))
        joins, i = connects_next, i + 1
    return "".join(reversed(out))


# --------------------------------------------------------------------------- drawing
_FONT_PATHS = [r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\arial.ttf",
               r"C:\Windows\Fonts\segoeui.ttf", "/Library/Fonts/Arial.ttf",
               "/System/Library/Fonts/Supplemental/Arial.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
               "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"]
_font_cache = {}


def _font(size):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    if size not in _font_cache:
        font = None
        for p in _FONT_PATHS:
            if os.path.exists(p):
                try:
                    font = ImageFont.truetype(p, size)
                    break
                except OSError:
                    pass
        _font_cache[size] = font
    return _font_cache[size]


def available(size=20):
    return _font(size) is not None


def text_size(word, px):
    """(width, height) in pixels of a shaped Arabic word drawn with a `px` high font."""
    font = _font(px)
    if font is None:
        return 0, 0
    l, t, r, b = font.getbbox(shape(word))
    return r - l, b - t


def draw_text(img, word, x, y, px, color):
    """Draw an Arabic word with its top-left corner at (x, y) on a BGR image."""
    font = _font(px)
    if font is None:
        return
    from PIL import Image, ImageDraw
    text = shape(word)
    l, t, r, b = font.getbbox(text)
    w, h = r - l + 4, b - t + 4
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((2 - l, 2 - t), text, font=font, fill=255)
    a = np.asarray(mask, np.float32)[..., None] / 255.0
    y0, x0 = max(y - 2, 0), max(x - 2, 0)
    y1, x1 = min(y - 2 + h, img.shape[0]), min(x - 2 + w, img.shape[1])
    if y1 <= y0 or x1 <= x0:
        return
    a = a[y0 - (y - 2):y1 - (y - 2), x0 - (x - 2):x1 - (x - 2)]
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = np.rint(roi * (1 - a) + np.float32(color) * a).astype(np.uint8)
