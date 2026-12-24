"""The brand (v4, petrol and copper) for this repo's renderers.

    import brand_tokens as T
    cv2.rectangle(img, p1, p2, T.bgr(T.INK), -1)

The colors, the fonts (assets/fonts) and the corner bug are copied here, so the app's own
privacy view (render_view.py, run by fall_app.py on the board) needs nothing outside the
repo. The media renderers also take the brand's grounds and the mark on a ground from the
studio's brand folder ($STUDIO/brand, default ~/Projects/studio): `studio()`, `ground()`,
`paste_mark()`. The values are those of ~/Projects/studio/brand/tokens.py and fine.py.
"""
import os

# brand surface: cards, charts, the ground round the footage
INK = (13, 23, 21)            # #0D1715  label plates on footage, the privacy view, letterbox
PETROL = (23, 40, 37)         # #172825
PETROL_LIT = (29, 51, 46)     # #1D332E
LINE = (49, 74, 69)           # #314A45  hairlines, plate borders, chart grid
HAZE = (111, 144, 138)        # #6F908A  connectors, baseline bars
TEXT = (242, 244, 238)        # #F2F4EE  bone
TEXT_2 = (172, 190, 185)      # #ACBEB9  secondary text
ACCENT = (236, 138, 70)       # #EC8A46  copper: the key word or number, never on footage, never a state
# on footage (fine.py): one class in azure; a skeleton's left and right limbs; zones in aqua
AZURE = (30, 158, 255)        # #1E9EFF
AQUA = (84, 220, 232)         # #54DCE8
SIDE_L = (88, 206, 248)       # #58CEF8
SIDE_R = (255, 148, 212)      # #FF94D4
# the states, the only colors both palettes share, each with one meaning
OK = (78, 214, 140)           # #4ED68C  resolved, all clear
WARN = (250, 202, 52)         # #FACA34  a timer is running
ALERT = (240, 52, 58)         # #F0343A  an alert was raised: its box or limbs, the chip's frame
ALERT_FILL = (178, 24, 32)    # #B21820  the one alert chip per frame, behind bone text

# v1 names, still read by older code paths: the nearest v4 role
BG = INK
PANEL = PETROL
CARD = INK
ARROW = HAZE
ACCENT_LINE = ACCENT

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts")
FONT = {w: os.path.join(FONT_DIR, f"Montserrat-{w}.ttf")
        for w in ("Regular", "Medium", "SemiBold", "Bold", "ExtraBold")}
LOGO_DIR = os.path.join(os.path.dirname(FONT_DIR), "logo")
LOGO = os.path.join(LOGO_DIR, "sam-mark-white-512.png")
SEED = 4            # one per project: slides the grounds' lights along their edges (media/brand.json too)


def paste_logo(img, cx, top, size, alpha=1.0, color="white"):
    """Draw the mark on a Pillow RGB image, centered on x=cx, its top at y=top, size px
    square, faded by alpha (0 to 1)."""
    from PIL import Image
    path = LOGO if color == "white" else os.path.join(LOGO_DIR, "sam-mark-black-512.png")
    mark = Image.open(path).convert("RGBA").resize((size, size), Image.LANCZOS)
    if alpha < 1.0:
        mark.putalpha(mark.getchannel("A").point(lambda a: round(a * max(0.0, alpha))))
    img.paste(mark, (round(cx - size / 2), round(top)), mark)
    return img


def paste_bug(img, frac=0.035, alpha=0.35, margin=0.03, box=None, color="auto"):
    """The corner bug on bare footage: bottom-right of box (x1, y1, x2, y2; default the
    whole image), its height frac of the box's short side, 35 % opacity, white over a dark
    corner and black over a light one (luma above 0.6)."""
    from PIL import ImageStat
    x1, y1, x2, y2 = box or (0, 0) + img.size
    S = min(x2 - x1, y2 - y1)
    mark_h = frac * S
    size = round(mark_h / 0.8935)            # the PNG is square, the mark 89.35 % of its side
    mark_w = mark_h * 104 / 117.779
    cx = x2 - margin * S - mark_w / 2
    top = y2 - margin * S - mark_h - (size - mark_h) / 2
    if color == "auto":
        under = img.convert("L").crop((round(cx - mark_w / 2), round(y2 - margin * S - mark_h),
                                       round(cx + mark_w / 2), round(y2 - margin * S)))
        color = "black" if ImageStat.Stat(under).mean[0] / 255 > 0.6 else "white"
    return paste_logo(img, cx, top, size, alpha, color)


def paste_pattern(img, box=None, scale=None):
    """Retired with v1 (the 3 % mark pattern): does nothing."""
    return img


def paste_card(img, pic, xy):
    """Paste a card (an RGB array) over img."""
    from PIL import Image
    img.paste(Image.fromarray(pic), xy)
    return img


# ---- the studio's brand, for the media renderers only
_studio = None
_grounds = {}


def studio():
    """The studio's brand modules (tokens, grounds, typo, layouts, fine) as a namespace."""
    global _studio
    if _studio is None:
        import sys
        import types
        d = os.environ.get("BRAND_DIR") or os.path.join(
            os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio")), "brand")
        if not os.path.isfile(os.path.join(d, "tokens.py")):
            raise SystemExit(f"brand_tokens: no brand folder at {d} (set STUDIO or BRAND_DIR)")
        sys.path.insert(0, d)
        import fine
        import layouts
        import tokens
        import typo
        _studio = types.SimpleNamespace(T=tokens, F=fine, L=layouts, typo=typo)
    return _studio


def ground(W, H, name="low"):
    """A brand ground (grounds.py: low, lap, tall, foot, panel, bar) as a Pillow RGB image,
    rendered once per size and name. Never over footage."""
    k = (W, H, name)
    if k not in _grounds:
        _grounds[k] = studio().T.ground((W, H), name, seed=SEED).convert("RGB")
    return _grounds[k].copy()


def paste_mark(img, right=None, bottom=None, frac=0.035, frame=None):
    """The mark on a brand ground (bone at 85 %), its bottom-right corner at (right,
    bottom); by default on a 64 px margin per 1600 of width. frame=(W, H) sizes it for a
    whole frame when img is part of one."""
    W, H = frame or img.size
    m = round(64 * img.width / 1600)
    studio().T.paste_mark(img, img.width - m if right is None else right,
                          img.height - m if bottom is None else bottom, "r", h=frac * min(W, H))
    return img


def bgr(rgb):
    """OpenCV wants BGR."""
    return rgb[2], rgb[1], rgb[0]


def hexcode(rgb):
    return "#%02X%02X%02X" % rgb
