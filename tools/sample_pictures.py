"""samples/in -> samples/out by the plain command, and one picture a sample for the README: a crop of the source, the
same crop of the sprite, the whole sprite. Nothing is touched up by hand. python tools/sample_pictures.py <out folder>"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import defauxel  # noqa: E402

CROP = {"dragon": (0.3, 0.05), "lighthouse": (0.3, 0.05), "robot": (0.55, 0.45), "ramen": (0.3, 0.1), "fox": (0.65, 0.15),
        "ship": (0.05, 0.4)}  # where the crop starts, as a share of the sprite's width and height
SIZE, ZOOM, GAP, BACK = 40, 10, 12, (190, 190, 190, 255)  # the crop in cells, a cell in the picture


def picture(source: np.ndarray, sprite: np.ndarray, at: tuple[float, float]) -> Image.Image:
    h, w = sprite.shape[:2]
    x, y = min(int(at[0] * w), max(0, w - SIZE)), min(int(at[1] * h), max(0, h - SIZE))
    solid = defauxel.drop_background(source)[..., 3] > 0
    ys, xs = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
    px, py = (xs[-1] + 1 - xs[0]) / w, (ys[-1] + 1 - ys[0]) / h
    box = [round(v) for v in (xs[0] + x * px, ys[0] + y * py, xs[0] + (x + SIZE) * px, ys[0] + (y + SIZE) * py)]
    side = SIZE * ZOOM
    left = Image.fromarray(source).crop(box).resize((side, side), Image.NEAREST)
    right = Image.fromarray(sprite[y:y + SIZE, x:x + SIZE]).resize((side, side), Image.NEAREST)
    factor = max(1, side // max(h, w))
    whole = Image.fromarray(sprite.repeat(factor, 0).repeat(factor, 1))
    out = Image.new("RGBA", (2 * side + whole.width + 4 * GAP, max(side, whole.height) + 2 * GAP), BACK)
    out.paste(left, (GAP, GAP))
    out.alpha_composite(right, (side + 2 * GAP, GAP))
    out.alpha_composite(whole, (2 * side + 3 * GAP, GAP + (max(side, whole.height) - whole.height) // 2))
    return out.convert("RGB")


out = Path(sys.argv[1])
for path in sorted((ROOT / "samples" / "in").glob("*.png")):
    name = path.stem
    print(f"$ python defauxel.py samples/in/{name}.png -o samples/out/{name}", flush=True)
    defauxel.main([str(path), "-o", str(out / name)])
    sprite = np.array(Image.open(out / name / f"{name}.png").convert("RGBA"))
    picture(defauxel.read(path), sprite, CROP[name]).save(out / f"{name}-before-after.png", optimize=True)
