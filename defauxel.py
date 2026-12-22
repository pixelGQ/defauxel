"""Turn a generated "pixel art" picture into real pixel art: one colour per cell of a true grid, hard alpha.

Image models draw the cells one by one, so their size jitters and the grid bends from place to place: no single
cell size and offset, and no straight cut lines, fit a whole sprite. Here every row and column of cells gets its
own grid lines. They follow the drawn edges, stay about one cell apart and stay close to their neighbours' lines.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

SOLID = 128  # alpha from here up is part of the sprite
CELL_RANGE = 3, 80  # the cell sizes, in pixels, that are looked for
HOLE_CELLS = 5  # an enclosed area of the background's colour is background from this many cells up
VIVID = 0.1  # OKLab chroma from which a background is a key colour, chosen because the drawing does not have it
SAME = 0.015  # a gap's mean colour is this near to the background's in OKLab; a drawn area of a like shade is farther
SPECK_CELLS = 0.25  # a loose part smaller than this much of a cell is dirt
LARGE = 2048 ** 2  # pixels in a picture; beyond this, time and memory are worth a warning


class InputError(ValueError):
    """Something about the input or the options that the user can put right. The message is one line."""


# ---------- colour ----------

def to_oklab(rgb: np.ndarray) -> np.ndarray:
    """(..., 3) sRGB 0..255 -> OKLab (Bjorn Ottosson's published matrices)."""
    c = np.asarray(rgb, np.float64) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(c @ np.array([[0.4122214708, 0.2119034982, 0.0883024619],
                                [0.5363325363, 0.6806995451, 0.2817188376],
                                [0.0514459929, 0.1073969566, 0.6299787005]]))
    return lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371],
                           [0.7936177850, -2.4285922050, 0.7827717662],
                           [-0.0040720468, 0.4505937099, -0.8086757660]])


# ---------- the grid ----------

def edge_maps(rgba: np.ndarray, full: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
    """How much of an edge (0..1) lies on each boundary between two pixels: x-boundaries (H, W+1), y (H+1, W).
    A colour step of `full` in OKLab counts as a whole edge, so soft shading steps pull the grid too."""
    solid = rgba[..., 3] >= SOLID
    lab = to_oklab(rgba[..., :3])

    def diff(la, lb, sa, sb):
        d = np.minimum(np.sqrt(((la - lb) ** 2).sum(-1)) / full, 1)
        return np.where(sa & sb, d, (sa != sb) * 1.0)

    h, w = solid.shape
    ex, ey = np.zeros((h, w + 1)), np.zeros((h + 1, w))
    ex[:, 1:w] = diff(lab[:, 1:], lab[:, :-1], solid[:, 1:], solid[:, :-1])
    ey[1:h] = diff(lab[1:], lab[:-1], solid[1:], solid[:-1])
    return ex, ey


def _spectrum(maps: list[np.ndarray], win: int, periods: np.ndarray) -> np.ndarray:
    """How strongly edges repeat at each period, within windows of `win` pixels, pooled over all the edge maps."""
    total, count = np.zeros(len(periods)), 0
    wave = np.exp(-2j * np.pi * np.arange(win)[None] / periods[:, None])
    for e in maps:
        for y in range(0, max(1, e.shape[0] - win // 2), win // 2):
            for x in range(0, max(1, e.shape[1] - win // 2), win // 2):
                p = e[y:y + win, x:x + win].sum(0)
                if len(p) < win * 0.6 or p.sum() < win:
                    continue
                q = (p - p.mean()) * np.hanning(len(p))
                total += np.abs(wave[:, :len(p)] @ q) / p.sum()
                count += 1
    return total / max(count, 1)


def _strong_periods(maps: list[np.ndarray], lo: float, hi: float) -> list[float]:
    """The periods whose peak is at least 0.8 of the highest, the largest first."""
    periods = np.exp(np.arange(np.log(lo), np.log(hi), 0.004))
    score = _spectrum(maps, 64, periods)
    peak = [i for i in range(1, len(periods) - 1) if score[i - 1] < score[i] >= score[i + 1]]
    top = max((score[i] for i in peak), default=0)
    return [float(periods[i]) for i in reversed(peak) if score[i] >= 0.8 * top]


def _short_runs(maps: list[np.ndarray], cell: float) -> float:
    """Of the distances from one edge to the next, the share that is clearly shorter than a cell: next to none if the
    cells are that large. Distances under a quarter of a cell are one soft edge."""
    short = runs = 0
    for e in maps:
        y, x = np.nonzero(e[::2] > 0.5)
        run = np.diff(x)[np.diff(y) == 0]
        run = run[(run > 0.25 * cell) & (run < 2.5 * cell)]
        short, runs = short + int((run < 0.6 * cell).sum()), runs + len(run)
    return short / runs if runs else 1.0


def find_pitch(pictures: list[np.ndarray]) -> float:
    """The cell size, from the edges' period in many small windows pooled over all the pictures: the grid is even
    within a dozen cells and not beyond. Pictures drawn together share one cell size, so give them together."""
    maps = [m for p in pictures for m in (lambda e: (e[0], e[1].T))(edge_maps(p))]
    lo, hi = CELL_RANGE
    # cells over 20 px: the same search in windows four times as wide, on edges added up four by four. A small cell's
    # multiples show there too, but then many edges are nearer to each other than the cell is wide
    coarse = [e[:e.shape[0] // 4 * 4, :e.shape[1] // 4 * 4] for e in maps]
    coarse = [e.reshape(e.shape[0] // 4, 4, e.shape[1] // 4, 4).sum((1, 3)) / 4 for e in coarse]
    large = [4 * p for p in _strong_periods(coarse, 4, hi / 4 * 1.05) if 4 * p > 20 and _short_runs(maps, 4 * p) < 0.15]
    # a sharp grid also shows at half its cell size: the largest of the strong peaks is the cell
    first = (large or _strong_periods(maps, lo, 20) or [None])[0]
    if first is None:
        raise InputError("no pixel grid found: give the cell size with --cell")
    near = first * np.exp(np.arange(-0.12, 0.12, 0.002))
    win = int(round(14 * first))
    longest = max(e.shape[1] for e in maps)
    return float(near[np.argmax(_spectrum(maps, win if longest >= win * 0.6 else longest, near))])


def strain(width: np.ndarray, pitch: float) -> np.ndarray:
    """How wrong a cell of this width is: the squared log ratio to the pitch, but growing only evenly beyond 15 %.
    So a misdrawn row stays one fat row, where a plain square would spread it over its good neighbours."""
    off = np.abs(np.log(np.maximum(width, 0.1) / pitch))
    return np.where(off < 0.15, off ** 2, 0.15 * (2 * off - 0.15))


def straight_lines(profile: np.ndarray, pitch: float, stiff: float = 12, toll: float = 0.9) -> np.ndarray:
    """Lines across the whole picture, about `pitch` apart, on the most edges (dynamic programming, 1/4 px steps).
    A step half as wide as it should be costs as much as one twice as wide, and every line costs `toll`: so a row
    drawn one and a half cells high stays one row unless an edge inside it speaks for two.
    The idea is that of unfake.js's elastic grid (MIT, crates/unfake-core/src/detect/elastic.rs), written anew."""
    q = 4
    n = len(profile) - 1
    at = np.interp(np.arange(n * q + 1) / q, np.arange(n + 1), profile)
    at = at / max(np.percentile(at, 90), 1e-9)
    steps = np.arange(max(1, int(0.6 * pitch * q)), int(1.7 * pitch * q) + 1)
    cost = stiff * strain(steps / q, pitch) + toll
    best, back = np.zeros(len(at)), np.full(len(at), -1)
    for a in range(len(at)):
        ok = steps <= a
        if a > steps[-1] or (ok.any() and a >= pitch * q):
            v = best[a - steps[ok]] - cost[ok]
            k = int(np.argmax(v))
            best[a], back[a] = v[k], a - steps[ok][k]
        best[a] += at[a]
    a = len(at) - 1 - int(np.argmax(best[::-1][:int(pitch * q)]))
    lines = []
    while a >= 0:
        lines.append(a / q)
        a = back[a]
    return np.array(lines[::-1])


def bend_lines(edges: np.ndarray, lines: np.ndarray, cross: np.ndarray, pitch: float,
               even: float = 5, smooth: float = 2.0, sweeps: int = 8, far: float = 0.7,
               fat: float = 0.25) -> np.ndarray:
    """For every strip between `cross` lines ((lines, strips+1) positions, or straight) its own copy of `lines`,
    moved up to `far` of a cell onto the strip's edges. -> (strips, lines) positions along the edge map's columns.
    `even` keeps a strip's lines a pitch apart, `smooth` keeps a line close to itself in the next strip."""
    h, w1 = edges.shape
    n, strips = len(lines), cross.shape[-1] - 1
    step = 0.25 if pitch < 7 else 0.5
    reach = int(far * pitch / step)
    move = np.arange(-reach, reach + 1) * step
    s = len(move)
    # the edge evidence for each strip, line and move: the mean edge along the strip's side of the cell
    pos = np.clip(lines[:, None] + move[None], 0, w1 - 1)
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    hi = np.minimum(lo + 1, w1 - 1)
    total = np.concatenate([np.zeros((1, w1)), np.cumsum(edges, 0)])
    left = np.clip(np.arange(n) - 1, 0, cross.shape[0] - 1)
    right = np.clip(np.arange(n), 0, cross.shape[0] - 1)
    side = (cross[left] + cross[right]) / 2  # (lines, strips+1): where the strips lie at this line
    a = np.clip(np.round(side[:, :-1] + 0.15 * pitch).astype(int), 0, h - 1)
    b = np.clip(np.round(side[:, 1:] - 0.15 * pitch).astype(int), a + 1, h)
    gain = np.empty((strips, n, s))
    for i in range(n):
        def mean(c):
            return (total[b[i]][:, c] - total[a[i]][:, c]) / (b[i] - a[i])[:, None]
        gain[:, i] = mean(lo[i]) * (1 - frac[i]) + mean(hi[i]) * frac[i]
    gap = np.diff(lines)
    width = gap[:, None, None] + move[None, None, :] - move[None, :, None]  # (line, move before, move after)
    # a row the straight lines found clearly misdrawn keeps its own height, and its neighbours theirs
    due = np.where(np.abs(np.log(gap / pitch)) > fat, gap, pitch)[:, None, None]
    apart = even * strain(width, due) + 50 * (width < 0.45 * pitch)
    d = np.zeros((strips, n), int) + reach
    for sweep in range(sweeps):
        for odd in (0, 1):
            rows = np.arange(odd, strips, 2)
            pull = np.zeros((len(rows), n, s))
            for nb in (rows - 1, rows + 1):
                ok = (nb >= 0) & (nb < strips)
                pull[ok] += smooth * ((move[None, None] - move[d[nb[ok]]][..., None]) / pitch) ** 2
            # the first sweep lets every strip find its own place, held to the straight lines only a little
            weight = min(1.0, 0.25 + 0.25 * sweep)
            unary = gain[rows] - weight * pull - 0.05 * (move / pitch) ** 2
            best = unary[:, 0]
            back = np.zeros((len(rows), n, s), int)
            for i in range(1, n):
                v = best[:, :, None] - apart[i - 1][None]
                back[:, i] = v.argmax(1)
                best = v.max(1) + unary[:, i]
            k = best.argmax(1)
            for i in range(n - 1, -1, -1):
                d[rows, i] = k
                k = back[np.arange(len(rows)), i, k]
    return lines[None] + move[d]


def find_grid(rgba: np.ndarray, pitch: float, bend: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """-> X (rows, cols+1): the x of each row's cell sides; Y (rows+1, cols): the y of each column's."""
    ex, ey = edge_maps(rgba)
    x0, y0 = (straight_lines(p, pitch) for p in (ex.sum(0), ey.sum(1)))
    x, y = np.tile(x0, (len(y0) - 1, 1)), np.tile(y0, (len(x0) - 1, 1))
    if bend:
        for _ in range(2):
            x = bend_lines(ex, x0, y, pitch)
            y = bend_lines(ey.T, y0, x, pitch)
    return x, y.T


def even_lines(size: int, cell: float, at: float) -> np.ndarray:
    """Lines a cell apart through `at`. A cell that the picture's edge cuts counts if at least half of it is there."""
    first = at % cell
    count = int((size - first) / cell + 1e-6)
    before, after = int(first >= cell / 2), int(size - first - count * cell >= cell / 2)
    return first + np.arange(-before, count + 1 + after) * cell


def known_grid(rgba: np.ndarray, cell: float, origin: tuple[float, float] = (0, 0),
               slack: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """The grid of a picture whose cell size and first corner are known (an edit of a picture on a true grid): even
    lines, which may follow the drawn edges by up to `slack` of a cell. No line can be added or lost."""
    h, w = rgba.shape[:2]
    x0, y0 = even_lines(w, cell, origin[0]), even_lines(h, cell, origin[1])
    x, y = np.tile(x0, (len(y0) - 1, 1)), np.tile(y0, (len(x0) - 1, 1))
    if slack:
        ex, ey = edge_maps(rgba)
        for _ in range(2):
            x = bend_lines(ex, x0, y, cell, far=slack)
            y = bend_lines(ey.T, y0, x, cell, far=slack)
    return x, y.T


def odd_lines(x: np.ndarray, y: np.ndarray, cells: np.ndarray) -> list[str]:
    """The rows and columns to look at: much thinner or thicker than those around them, where the sprite is."""
    out = []
    for name, size, on in (("row", np.diff(y, axis=0), cells[..., 3] > 0), ("column", np.diff(x, axis=1).T, cells[..., 3].T > 0)):
        each = np.array([np.median(s[o]) if o.sum() >= 3 else np.nan for s, o in zip(size, on)])
        for i, v in enumerate(each):
            near = each[max(0, i - 6):i + 7]
            if np.isfinite(v) and not 0.7 <= v / np.nanmedian(near) <= 1.35:
                out.append(f"{name} {i} is {v / np.nanmedian(near):.2f} of its neighbours")
    return out


# ---------- the cells ----------

def cell_colours(rgba: np.ndarray, x: np.ndarray, y: np.ndarray, pitch: float, near: float = 0.03) -> np.ndarray:
    """One colour a cell: the one most of the cell's inside has (never an average of two), solid if most of it is."""
    h, w = rgba.shape[:2]
    k = int(np.clip(round(pitch * 0.7), 3, 7))
    t = 0.18 + 0.64 * (np.arange(k) + 0.5) / k
    px = x[:, :-1, None] + (x[:, 1:] - x[:, :-1])[..., None] * t
    py = y[:-1, :, None] + (y[1:] - y[:-1])[..., None] * t
    ix = np.clip(np.floor(px).astype(int), 0, w - 1)[:, :, None, :]
    iy = np.clip(np.floor(py).astype(int), 0, h - 1)[:, :, :, None]
    got = rgba[np.broadcast_to(iy, iy.shape[:3] + (k,)), np.broadcast_to(ix, ix.shape[:2] + (k, k))]
    got = got.reshape(*got.shape[:2], k * k, 4)
    mid = np.exp(-((t - 0.5) ** 2) / (2 * 0.22 ** 2))
    weight = (mid[:, None] * mid[None]).ravel()
    out = np.zeros(got.shape[:2] + (4,), np.uint8)
    for r in range(got.shape[0]):
        solid = got[r, ..., 3] >= SOLID
        lab = to_oklab(got[r, ..., :3])
        dist = ((lab[:, :, None] - lab[:, None, :]) ** 2).sum(-1)
        wt = weight * solid
        votes = (np.exp(-dist / (2 * near ** 2)) * wt[:, None, :]).sum(-1) * solid
        top = votes.argmax(-1)
        same = (dist[np.arange(len(top)), top] < near ** 2) * wt
        rgb = (got[r, :, :, :3] * same[..., None]).sum(1) / np.maximum(same.sum(-1), 1e-9)[:, None]
        on = wt.sum(-1) >= 0.5 * weight.sum()
        out[r, on, :3] = np.round(rgb[on])
        out[r, on, 3] = 255
    return out


def trim(cells: np.ndarray, margin: int = 0) -> np.ndarray:
    ys, xs = np.flatnonzero(cells[..., 3].any(1)), np.flatnonzero(cells[..., 3].any(0))
    if not len(ys):
        return cells[:0, :0]
    return np.pad(cells[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], ((margin,) * 2, (margin,) * 2, (0, 0)))


def small_grid(piece: np.ndarray, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """The grid of a small loose piece that fills its picture edge to edge. It may be drawn in cells of its own size:
    of every count of cells across and down, the one that redraws the piece best for the cells it spends."""
    h, w = piece.shape[:2]
    solid = piece[..., 3] >= SOLID
    lab = to_oklab(piece[..., :3])
    near = np.arange(-1, 1.1, 0.25)

    def counts(n: int) -> range:
        return range(max(1, round(n / (1.45 * pitch))), max(1, round(n / (0.75 * pitch))) + 1)

    def lines(profile: np.ndarray, count: int) -> np.ndarray:
        """Even lines, each moved to the strongest edge within a pixel of its place."""
        n = len(profile) - 1
        even = np.arange(count + 1) * n / count
        pull = np.interp(even[1:-1, None] + near, np.arange(n + 1), profile) - 0.05 * profile.max() * np.abs(near)
        even[1:-1] += near[pull.argmax(1)]
        return even

    ex, ey = (e.sum(k) for k, e in enumerate(edge_maps(piece)))
    xs, ys = {c: lines(ex, c) for c in counts(w)}, {c: lines(ey, c) for c in counts(h)}
    best = None
    for across, x in xs.items():
        for down, y in ys.items():
            if len(xs) > 1 and len(ys) > 1 and abs(np.log((w / across) / (h / down))) > 0.2:
                continue
            grid = np.tile(x, (down, 1)), np.tile(y[:, None], (1, across))
            cells = cell_colours(piece, *grid, pitch)
            back = cells[np.searchsorted(y, np.arange(h) + 0.5) - 1][:, np.searchsorted(x, np.arange(w) + 0.5) - 1]
            far = np.minimum(((to_oklab(back[..., :3]) - lab) ** 2).sum(-1) / 0.1 ** 2, 1)
            miss = np.where(solid & (back[..., 3] > 0), far, solid != (back[..., 3] > 0)).mean()
            score = miss + 0.12 * across * down * pitch ** 2 / (w * h)
            if best is None or score < best[0]:
                best = score, grid
    return best[1] if best else (np.tile(np.array([0.0, w]), (1, 1)), np.array([[0.0], [h]]))


def to_cells(rgba: np.ndarray, pitch: float) -> tuple[np.ndarray, list[str]]:
    """A sprite as cells. Small loose pieces (a sparkle, a crumb) were drawn on their own, off everyone else's grid:
    each gets its own lines and lands on the nearest cells, the free ones of them. -> cells, the lines that look odd"""
    parts, count = ndimage.label(rgba[..., 3] >= SOLID, np.ones((3, 3)))
    boxes = ndimage.find_objects(parts)
    small = [i + 1 for i, b in enumerate(boxes) if max(s.stop - s.start for s in b) <= 12 * pitch]
    rest = rgba.copy()
    rest[(parts == 0) | np.isin(parts, small)] = 0
    x, y = find_grid(rest if len(small) < count else rgba, pitch)
    cells = cell_colours(rest, x, y, pitch)
    odd = odd_lines(x, y, cells)
    for i in small:
        box = boxes[i - 1]
        piece = rgba[box].copy()
        piece[parts[box] != i] = 0
        got = trim(cell_colours(piece, *small_grid(piece, pitch), pitch))
        if not got.size:
            continue
        mid_y, mid_x = ((s.start + s.stop) / 2 for s in box)
        r = np.clip(np.searchsorted(y.mean(1), mid_y) - 1, 0, len(x) - 1)
        col = np.interp(mid_x, x[r], np.arange(x.shape[1]))
        row = np.interp(mid_y, y[:, np.clip(int(col), 0, y.shape[1] - 1)], np.arange(y.shape[0]))
        r0 = int(np.clip(round(row - got.shape[0] / 2), 0, max(0, cells.shape[0] - got.shape[0])))
        c0 = int(np.clip(round(col - got.shape[1] / 2), 0, max(0, cells.shape[1] - got.shape[1])))
        spot = cells[r0:r0 + got.shape[0], c0:c0 + got.shape[1]]
        got = got[:spot.shape[0], :spot.shape[1]]
        free = (got[..., 3] > 0) & (spot[..., 3] == 0)
        spot[free] = got[free]
    return cells, odd


# ---------- the palette ----------

def shared_palette(sprites: list[np.ndarray], most: int = 64, apart: float = 0.03) -> np.ndarray:
    """One palette for all the sprites. Colours are added farthest first, so a small but different one (an eye, a
    glint) gets its place before a tenth pink does, until every cell has one within `apart` in OKLab; then centred."""
    rgb = np.concatenate([s[s[..., 3] > 0][:, :3] for s in sprites])
    bins, back, n = np.unique(rgb >> 2, axis=0, return_inverse=True, return_counts=True)
    mean = np.stack([np.bincount(back.ravel(), rgb[:, c]) / n for c in range(3)], -1)
    lab = to_oklab(mean)
    pick = [int(n.argmax())]
    far = ((lab - lab[pick[0]]) ** 2).sum(-1)
    while len(pick) < most and far.max() > apart ** 2:
        pick.append(int(far.argmax()))
        far = np.minimum(far, ((lab - lab[pick[-1]]) ** 2).sum(-1))
    centre = lab[pick]
    for _ in range(12):
        who = ((lab[:, None] - centre[None]) ** 2).sum(-1).argmin(1)
        for k in np.unique(who):
            centre[k] = np.average(lab[who == k], axis=0, weights=n[who == k])
    who = ((lab[:, None] - centre[None]) ** 2).sum(-1).argmin(1)
    return np.array([np.round(np.average(mean[who == k], axis=0, weights=n[who == k])) for k in np.unique(who)], np.uint8)


def paint(cells: np.ndarray, palette: np.ndarray, calm: float = 0.006) -> np.ndarray:
    """Every cell in its palette colour. Where two are almost equally near, the neighbours' one wins (worth `calm`
    a neighbour): an even area stays even, and a step anyone can see is never touched."""
    solid = cells[..., 3] > 0
    lab, pal = to_oklab(cells[..., :3]), to_oklab(palette)
    dist = np.stack([np.sqrt(((row[:, None] - pal[None]) ** 2).sum(-1)) for row in lab])
    pick = dist.argmin(-1)
    r, c = np.indices(solid.shape)
    for sweep in range(6):
        around = np.zeros_like(dist)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            near = np.pad(np.where(solid, pick, -1), 1, constant_values=-1)[1 + dy:, 1 + dx:][:solid.shape[0], :solid.shape[1]]
            ok = near >= 0
            around[r[ok], c[ok], near[ok]] += 1
        now = (r + c) % 2 == sweep % 2
        pick[now] = (dist - calm * around)[now].argmin(-1)
    out = np.zeros_like(cells)
    out[solid, :3] = palette[pick[solid]]
    out[solid, 3] = 255
    return out


# ---------- frames of one animation ----------

def _shift(cells: np.ndarray, dy: int, dx: int, shape: tuple[int, int]) -> np.ndarray:
    """`cells` moved down and right on an empty canvas; what falls outside is cut off."""
    out = np.zeros((*shape, 4), np.uint8)
    h, w = cells.shape[:2]
    y0, y1, x0, x1 = max(dy, 0), min(dy + h, shape[0]), max(dx, 0), min(dx + w, shape[1])
    if y0 < y1 and x0 < x1:
        out[y0:y1, x0:x1] = cells[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out


def _agree(a: np.ndarray, b: np.ndarray, tol: float) -> np.ndarray:
    """Cells solid in both and of about the same colour."""
    far = ((to_oklab(a[..., :3]) - to_oklab(b[..., :3])) ** 2).sum(-1)
    return (a[..., 3] > 0) & (b[..., 3] > 0) & (far < tol ** 2)


def line_up(frames: list[np.ndarray], tol: float = 0.08) -> list[np.ndarray]:
    """Frames on one canvas, each moved by whole cells to where most of it matches the first."""
    tall, wide = (max(f.shape[k] for f in frames) for k in (0, 1))
    h, w = frames[0].shape[0] + 2 * tall, frames[0].shape[1] + 2 * wide  # room for a frame on any side of the first
    base = _shift(frames[0], tall, wide, (h, w))
    base_on, base_lab = base[..., 3] > 0, to_oklab(base[..., :3])
    out = [base]
    for f in frames[1:]:
        # rough place by the solid shapes and colours (correlation), then the exact one by matching cells
        on, lab = f[..., 3] > 0, to_oklab(f[..., :3])
        down, right = h - f.shape[0], w - f.shape[1]  # as far as the frame can move and stay whole
        a, b = base[..., :3] * base_on[..., None] / 255.0, _shift(f, 0, 0, (h, w))
        b = b[..., :3] * (b[..., 3:] > 0) / 255.0
        fa, fb = np.fft.rfft2(a, axes=(0, 1)), np.fft.rfft2(b, axes=(0, 1))
        near = np.fft.irfft2((fa * np.conj(fb)).sum(-1), s=(h, w))[:down + 1, :right + 1]
        ty, tx = (int(v) for v in np.unravel_index(near.argmax(), near.shape))

        def match(place: tuple[int, int]) -> int:
            part = slice(place[0], place[0] + f.shape[0]), slice(place[1], place[1] + f.shape[1])
            return int((base_on[part] & on & (((base_lab[part] - lab) ** 2).sum(-1) < tol ** 2)).sum())

        tries = [(dy, dx) for dy in range(max(0, ty - 12), min(down, ty + 12) + 1)
                 for dx in range(max(0, tx - 12), min(right, tx + 12) + 1)]
        out.append(_shift(f, *max(tries, key=match), (h, w)))
    solid = np.any([f[..., 3] > 0 for f in out], 0)
    ys, xs = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
    return [f[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] for f in out]


def hold_still(frames: list[np.ndarray], tol: float = 0.1, share: float = 0.6) -> tuple[list[np.ndarray], np.ndarray]:
    """What does not move in an animation, cell for cell the same in every frame: a model draws the still body anew
    each time, a cell off here and there, and it would shiver. The part of the first frame that every other frame
    has too, give or take one cell, is put into all of them. What a frame has and the first has not (a tick on a
    card), or the other way round, stays as that frame drew it. -> frames, the still part."""
    base = frames[0]
    solid = base[..., 3] > 0
    around = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
    still, changed = solid.copy(), []
    for f in frames[1:]:
        same, new, gone = np.zeros(solid.shape), f[..., 3] > 0, solid.copy()
        for dy, dx in around:
            moved = _agree(base, _shift(f, dy, dx, solid.shape), tol)
            same = np.maximum(same, ndimage.uniform_filter(moved * 1.0, 7))
            gone &= ~moved
            new &= ~_agree(f, _shift(base, dy, dx, solid.shape), tol)
        still &= same >= share * ndimage.uniform_filter(solid * 1.0, 7)
        spots, count = ndimage.label(new | gone, np.ones((3, 3)))
        real = np.flatnonzero(np.bincount(spots.ravel(), minlength=count + 1) >= 3)
        changed.append(ndimage.binary_dilation(np.isin(spots, real[real > 0]), np.ones((3, 3))))
    parts, count = ndimage.label(ndimage.binary_opening(still, np.ones((3, 3))))
    if not count or len(frames) == 1:
        return frames, still & False
    body = parts == 1 + np.bincount(parts.ravel())[1:].argmax()
    out = [base]
    for f, own in zip(frames[1:], changed):
        f = f.copy()
        f[body & ~own] = base[body & ~own]
        out.append(f)
    return out, body


# ---------- pictures in, sprites out ----------

def read(path: Path) -> np.ndarray:
    """The picture's pixels as (H, W, 4), nothing taken away."""
    try:
        with Image.open(path) as picture:
            return np.array(picture.convert("RGBA"))
    except FileNotFoundError:
        raise InputError(f"{path}: no such file") from None
    except Image.DecompressionBombError:
        raise InputError(f"{path}: too many pixels") from None
    except (OSError, SyntaxError, ValueError):  # Pillow raises any of them for a broken file
        raise InputError(f"{path}: not a picture that can be read") from None


def drop_background(rgba: np.ndarray, hole: float = 400, vivid_hole: float = 0, like: float = 0.035) -> np.ndarray:
    """A picture on one flat colour, without it: what is like the rim's colour and joined to the rim, and enclosed
    areas of it of at least `hole` pixels, or `vivid_hole` if the colour is vivid. Of a vivid colour the soft
    edge goes too. A picture that already has transparent parts keeps all its solid pixels."""
    out = rgba.copy()
    if (rgba[..., 3] < SOLID).mean() <= 0.02:
        rim = np.concatenate([rgba[0], rgba[-1], rgba[:, 0], rgba[:, -1]])[:, :3]
        back = to_oklab(np.median(rim, 0))
        lab = to_oklab(rgba[..., :3])
        far = np.sqrt(((lab - back) ** 2).sum(-1))
        vivid = np.hypot(back[1], back[2]) >= VIVID
        parts, count = ndimage.label(far < (3.5 * like if vivid else like))
        size = np.bincount(parts[far < like], minlength=count + 1)  # of the colour itself, without its soft edge
        gone = size >= max(1, vivid_hole if vivid else hole)
        if not vivid:  # single pixels are noisy, but over a whole gap that evens out: what is still off is another shade
            mean = np.stack([np.bincount(parts.ravel(), lab[..., c].ravel(), count + 1) for c in range(3)], -1)
            gone &= ((mean / np.maximum(size, 1)[:, None] - back) ** 2).sum(-1) < SAME ** 2
        gone[np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]])] = True
        gone &= size > 0
        gone[0] = False
        away = gone[parts]
        if vivid:  # what it blended with, in the two pixels around, has its hue and a good part of its strength
            ab, key = lab[..., 1:], back[1:] / np.hypot(back[1], back[2])
            along = ab @ key
            tinted = (along > 0.3 * np.hypot(back[1], back[2])) & (along > 0.95 * np.hypot(ab[..., 0], ab[..., 1]))
            away |= tinted & ndimage.binary_dilation(away, iterations=2)
        out[away] = 0
    out[out[..., 3] < SOLID] = 0
    return out


def drop_specks(rgba: np.ndarray, cell: float) -> np.ndarray:
    """Without loose parts of less than SPECK_CELLS of a cell: each would become a whole cell."""
    parts, count = ndimage.label(rgba[..., 3] >= SOLID, np.ones((3, 3)))
    speck = np.bincount(parts.ravel(), minlength=count + 1) < SPECK_CELLS * cell ** 2
    out = rgba.copy()
    out[speck[parts]] = 0
    return out


def cut_sheet(sheet: np.ndarray, across: int, down: int, crumb: int = 9) -> tuple[list[np.ndarray], list[int]]:
    """The sprites of a sheet laid out across x down, left to right: a loose piece belongs to the tile its middle is
    in, so sprites may reach over their tile's edge. Specks under `crumb` pixels are dropped.
    -> sprites, the tiles of which a large piece lies in other tiles to a fifth or more: the layout may be wrong"""
    h, w = sheet.shape[:2]
    parts, count = ndimage.label(sheet[..., 3] >= SOLID, np.ones((3, 3)))
    area = np.bincount(parts.ravel(), minlength=count + 1)
    tile, large = np.full(count + 1, -1), np.zeros(count + 1, bool)
    for i, box in enumerate(ndimage.find_objects(parts), 1):
        if area[i] >= crumb:
            cy, cx = ((s.start + s.stop) / 2 for s in box)
            tile[i] = min(int(cy * down / h), down - 1) * across + min(int(cx * across / w), across - 1)
            large[i] = (box[0].stop - box[0].start) * down > h / 2 or (box[1].stop - box[1].start) * across > w / 2
    where = tile[parts]
    lies_in = (np.arange(h) * down // h)[:, None] * across + (np.arange(w) * across // w)[None]
    at_home = np.bincount(parts.ravel(), (where == lies_in).ravel(), count + 1)
    torn = sorted({int(t) for t in tile[large & (at_home < 0.8 * area)]})
    out = []
    for k in range(across * down):
        only = sheet.copy()
        only[where != k] = 0
        out.append(trim(only, margin=8))
    return out, torn


def save(cells: np.ndarray, path: Path, scale: int = 1) -> None:
    Image.fromarray(cells.repeat(scale, 0).repeat(scale, 1)).save(path, optimize=True)


def preview(pairs: list[tuple[np.ndarray, np.ndarray]], path: Path, scale: int, back=(190, 190, 190)) -> None:
    """Each source next to its sprite, drawn with whole pixels, at about the same size."""
    rows = []
    for src, cells in pairs:
        height = cells.shape[0] * scale
        im = Image.fromarray(src).resize((max(1, round(src.shape[1] * height / src.shape[0])), height), Image.LANCZOS)
        rows.append((im, Image.fromarray(cells.repeat(scale, 0).repeat(scale, 1))))
    gap = 12
    width = max(a.width + b.width + 3 * gap for a, b in rows)
    canvas = Image.new("RGBA", (width, sum(a.height + gap for a, _ in rows) + gap), (*back, 255))
    y = gap
    for a, b in rows:
        canvas.alpha_composite(a, (gap, y))
        canvas.alpha_composite(b, (a.width + 2 * gap, y))
        y += a.height + gap
    canvas.convert("RGB").save(path, optimize=True)


# ---------- the command ----------

class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        self.exit(2, f"{self.prog}: {message}\n")


def _number(kind, lo: float, hi: float):
    def parse(text: str):
        try:
            value = kind(text)
        except ValueError:
            value = math.nan
        if not lo <= value <= hi:  # also false for "nan"
            raise argparse.ArgumentTypeError(f"{text!r} is not a {'whole ' if kind is int else ''}number from {lo} to {hi:g}")
        return value
    return parse


def _layout(text: str) -> tuple[int, int]:
    found = re.fullmatch(r"([1-9]\d?)[xX]([1-9]\d?)", text.strip())
    if not found:
        raise argparse.ArgumentTypeError(f"{text!r} is not a layout like 4x2, four across and two down")
    return int(found[1]), int(found[2])


def _origin(text: str) -> tuple[float, float]:
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        x = y = math.nan
    if not (math.isfinite(x) and math.isfinite(y)):
        raise argparse.ArgumentTypeError(f"{text!r} is not a place like 3,5")
    return x, y


def _parser() -> argparse.ArgumentParser:
    lo, hi = CELL_RANGE
    ap = _Parser(prog="defauxel", description="Generated 'pixel art' -> real pixel art on a true grid.")
    ap.add_argument("pictures", nargs="+", type=Path, help="pictures on a transparent or one flat background")
    ap.add_argument("-o", "--out", type=Path, required=True, help="folder for the sprites")
    ap.add_argument("--layout", type=_layout, default=(1, 1), help="sprites on a sheet, across x down, like 4x2")
    ap.add_argument("--names", help="comma-separated names: one a picture or, with --layout, one a tile, left to right, "
                    "top to bottom")
    size = ap.add_mutually_exclusive_group()
    size.add_argument("--cell", type=_number(float, 2, 1000), help="cell size in source pixels, like 4.6 (if left out, "
                      f"it is looked for from {lo} to {hi})")
    size.add_argument("--grid", type=_number(float, 2, 1000), metavar="CELL", help="the pictures were edited from one on "
                      "a true grid of this cell size: use that grid, and keep all of them on one canvas")
    ap.add_argument("--origin", type=_origin, help="with --grid: x,y of any corner of a cell (0,0)")
    ap.add_argument("--slack", type=_number(float, 0, 0.5), help="with --grid: how far lines may follow the drawing, in "
                    "cells (0.3)")
    ap.add_argument("--keep-background", action="store_true", help="take no background away")
    ap.add_argument("--holes", type=_number(float, 0, 1e6), metavar="CELLS", help="an enclosed area of the background's "
                    f"colour is background from this many cells up (any size if that colour is vivid, else {HOLE_CELLS})")
    ap.add_argument("--colours", type=_number(int, 1, 256), default=64, help="most colours in the palette all the "
                    "pictures share (64)")
    ap.add_argument("--apart", type=_number(float, 0, 1), default=0.03, help="shades nearer than this in OKLab become one "
                    "(0.03)")
    ap.add_argument("--palette", type=Path, help="use the colours of this picture instead, all of them")
    ap.add_argument("--frames", nargs="?", const="", metavar="NAMES", help="these sprites (all, if no names are given) are "
                    "one animation: one canvas, lined up, the still part the same in all")
    ap.add_argument("--scale", type=_number(int, 1, 64), default=4, help="the enlarged copy's factor (4)")
    ap.add_argument("--force", action="store_true", help="write over files that are there already, never over a source")
    return ap


def _warn(text: str) -> None:
    print(f"warning: {text}", file=sys.stderr)


def sprite_names(pictures: list[Path], given: str | None, tiles: int) -> list[str]:
    """One name a sprite: the picture's own or a given one; on a sheet, the picture's and the tile's."""
    stems = [p.stem for p in pictures]
    if given is None:
        return stems if tiles == 1 else [f"{s}-{k + 1}" for s in stems for k in range(tiles)]
    own = [n.strip() for n in given.split(",")]
    for n in own:
        if not n:
            raise InputError("--names: a name is empty")
        if re.search(r'[/\\:*?"<>|\x00-\x1f]', n) or n[0] == "." or n[-1] == ".":
            raise InputError(f"--names: {n!r} cannot be a file name")
        if re.fullmatch(r"(?i)(con|prn|aux|nul|com\d|lpt\d)", n.split(".")[0]):
            raise InputError(f"--names: {n!r} cannot be a file name on Windows")
    count = len(pictures) if tiles == 1 else tiles
    if len(own) != count:
        raise InputError(f"--names: {len(own)} names for {count} {'pictures' if tiles == 1 else 'tiles'}")
    return own if tiles == 1 else [f"{s}-{n}" for s in stems for n in own]


def check_outputs(out: Path, names: list[str], scale: int, sources: list[Path], force: bool) -> None:
    """Refuses, before any work, to write two things to one file, over a source, or over a file that is there."""
    if out.exists() and not out.is_dir():
        raise InputError(f"{out} is not a folder")
    taken = {str(p.resolve()).casefold() for p in sources}  # casefold: on many disks Cat.png and cat.png are one file
    seen: set[str] = set()
    there = []
    for path in [out / "preview.png"] + [out / f"{n}{big}.png" for n in names for big in ("", f"@{scale}x")]:
        key = str(path.resolve()).casefold()
        if key in taken or (path.exists() and any(p.exists() and path.samefile(p) for p in sources)):
            raise InputError(f"{path} is one of the sources: choose another folder with -o")
        if key in seen:
            raise InputError(f"{path} would be written twice: give every sprite a name of its own with --names")
        seen.add(key)
        if path.exists():
            there.append(path)
    if there and not force:
        more = f" and {len(there) - 1} more files are" if len(there) > 1 else " is"
        raise InputError(f"{there[0]}{more} there already: choose another folder, or --force to write over them")


def read_palette(path: Path) -> np.ndarray:
    """Every solid colour in the picture. Its background, if it has one, is a colour like the others."""
    ref = read(path)
    palette = np.unique(ref[ref[..., 3] >= SOLID][:, :3], axis=0)
    if not len(palette):
        raise InputError(f"{path}: no solid colour in this palette")
    if len(palette) > 256:
        raise InputError(f"{path}: {len(palette)} colours are not a palette, 256 is the most")
    return palette


def frame_numbers(names: list[str], wanted: str) -> list[int]:
    """Which sprites --frames means: by a sprite's whole name or, on a sheet, its tile's."""
    if not wanted:
        return list(range(len(names)))
    found, missing = set(), []
    for w in (v.strip() for v in wanted.split(",")):
        fits = [k for k, n in enumerate(names) if n == w] or [k for k, n in enumerate(names) if w and n.endswith(f"-{w}")]
        if not fits:
            missing.append(w or "(empty)")
        elif len(fits) > 1:
            raise InputError(f"--frames: {w} may be any of {', '.join(names[k] for k in fits)}")
        found.update(fits)
    if missing:
        raise InputError(f"--frames: no sprite {', '.join(missing)} among {', '.join(names)}")
    return sorted(found)


def _cleared(args, path: Path, picture: np.ndarray, cell: float | None) -> tuple[np.ndarray, list[str]]:
    """-> the picture without its background, warnings. The cell size is None while it is not known yet."""
    solid = picture[..., 3] >= SOLID
    if not solid.any():
        raise InputError(f"{path}: nothing in it is solid")
    if args.keep_background:
        return np.where(solid[..., None], picture, 0).astype(np.uint8), []
    if cell is None:
        clear = drop_background(picture)
    elif args.holes is None:
        clear = drop_background(picture, HOLE_CELLS * cell ** 2)
    else:
        clear = drop_background(picture, args.holes * cell ** 2, args.holes * cell ** 2)
    if not clear[..., 3].any():
        raise InputError(f"{path}: all of it is like the border's colour, so nothing is left; try --keep-background")
    rim = np.concatenate([clear[0], clear[-1], clear[:, 0], clear[:, -1]])[:, 3] > 0
    if solid.all() and rim.mean() > 0.05:
        return clear, [f"{path}: {rim.mean():.0%} of the border is still solid without the background: either that is not "
                       "one flat colour, or the drawing touches the border"]
    return clear, []


def _sprites(args, pictures: list[np.ndarray], cell: float | None) -> tuple[list[np.ndarray], list[str]]:
    """The pictures without their background, cut into tiles. -> one picture a name (empty for an empty tile), warnings"""
    across, down = args.layout
    sprites, notes = [], []
    for path, picture in zip(args.pictures, pictures):
        clear, note = _cleared(args, path, picture, cell)
        notes += note
        if across * down == 1:
            sprites.append(clear)
            continue
        cut, torn = cut_sheet(clear, across, down)
        notes += [f"{path}: a large piece of tile {k + 1} lies partly in other tiles: is the layout {across}x{down}?" for k in torn]
        notes += [f"{path}: tile {k + 1} is empty: is the layout {across}x{down}?" for k, c in enumerate(cut) if not c.size]
        sprites += cut
    return sprites, notes


def _on_known_grid(args, names: list[str], sources: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """-> the sprites' cells on one canvas, the same part of the sources"""
    if len({s.shape for s in sources}) > 1:
        raise InputError("--grid: the pictures have different sizes")
    cell, corner = args.grid, args.origin or (0.0, 0.0)
    h, w = sources[0].shape[:2]
    if min(h, w) < 2 * cell:
        raise InputError(f"--grid: a picture of {w} x {h} pixels has no two cells of {cell:g}")
    x0, y0 = even_lines(w, cell, corner[0]), even_lines(h, cell, corner[1])

    def pixels(lines: np.ndarray, first: int, last: int, size: int) -> slice:
        return slice(max(0, int(round(lines[first]))), min(size, int(round(lines[last]))))

    inside = pixels(y0, 0, -1, h), pixels(x0, 0, -1, w)
    for name, s in zip(names, sources):
        lost = np.count_nonzero(s[..., 3]) - np.count_nonzero(s[inside][..., 3])
        if lost:
            _warn(f"{name}: {lost} pixels at the border are lost: less than half of their cell is in the picture")
    slack = 0.3 if args.slack is None else args.slack
    cells = [cell_colours(s, *known_grid(s, cell, corner, slack), cell) for s in sources]
    solid = np.any([c[..., 3] > 0 for c in cells], 0)  # one canvas: what any of them fills
    if not solid.any():
        raise InputError(f"--grid: no cell of {cell:g} pixels is solid")
    ys, xs = np.flatnonzero(solid.any(1)), np.flatnonzero(solid.any(0))
    crop = pixels(y0, ys[0], ys[-1] + 1, h), pixels(x0, xs[0], xs[-1] + 1, w)
    return [c[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] for c in cells], [s[crop] for s in sources]


def _on_found_grid(names: list[str], sources: list[np.ndarray], cell: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """-> each sprite's cells, the sources trimmed to the sprite"""
    cells, trimmed = [], []
    for name, s in zip(names, sources):
        s = trim(drop_specks(s, cell), margin=8)
        if s.size and min(s.shape[:2]) < 3 * cell:  # a sprite of a cell or two still needs room for the lines around it
            s = np.pad(s, ((math.ceil(cell),) * 2, (math.ceil(cell),) * 2, (0, 0)))
        got, odd = to_cells(s, cell) if s.size else (s, [])
        cells.append(trim(got) if got.size else got)
        trimmed.append(s)
        for line in odd:
            print(f"  look at {name}: {line}")
    return cells, trimmed


def _run(args) -> None:
    tiles = args.layout[0] * args.layout[1]
    if args.grid and tiles > 1:
        raise InputError("--grid is for pictures of one sprite each, not for a --layout")
    if not args.grid and (args.origin is not None or args.slack is not None):
        raise InputError("--origin and --slack go with --grid")
    names = sprite_names(args.pictures, args.names, tiles)
    check_outputs(args.out, names, args.scale, args.pictures + ([args.palette] if args.palette else []), args.force)
    if args.frames is not None:
        frame_numbers(names, args.frames)  # a wrong name shows before the work
    palette = read_palette(args.palette) if args.palette else None
    pictures = [read(p) for p in args.pictures]
    for path, p in zip(args.pictures, pictures):
        if min(p.shape[:2]) < 8:
            raise InputError(f"{path}: {p.shape[1]} x {p.shape[0]} pixels are too few")
        if p.shape[0] * p.shape[1] > LARGE:
            _warn(f"{path}: {p.shape[1]} x {p.shape[0]} pixels will take long and much memory; the sensible most is 2048 x 2048")

    cell = args.grid or args.cell
    if not cell:
        # how large a hole must be depends on the cell, and the cell shows without the background: a first guess will do
        cell = find_pitch([trim(s, margin=8) for s in _sprites(args, pictures, None)[0] if s.size])
    sources, notes = _sprites(args, pictures, cell)
    for note in notes:
        _warn(note)
    filled = [k for k, s in enumerate(sources) if s.size]
    names, sources = [names[k] for k in filled], [sources[k] for k in filled]
    cells, sources = _on_known_grid(args, names, sources) if args.grid else _on_found_grid(names, sources, cell)
    filled = [k for k, c in enumerate(cells) if c.size and c[..., 3].any()]
    for k, name in enumerate(names):
        if k not in filled:
            _warn(f"{name}: no cell of {cell:.2f} pixels is solid, so there is no sprite")
    if not filled:
        raise InputError(f"no cell of {cell:.2f} pixels is solid in any picture")
    names, sources, cells = ([every[k] for k in filled] for every in (names, sources, cells))

    if palette is None:
        palette = shared_palette(cells, args.colours, args.apart)
    done = [paint(c, palette) for c in cells]
    if args.frames is not None:
        one = frame_numbers(names, args.frames)
        frames = [done[k] for k in one]
        for k, frame in zip(one, hold_still(frames if args.grid else line_up(frames))[0]):
            done[k] = frame

    args.out.mkdir(parents=True, exist_ok=True)
    for name, sprite in zip(names, done):
        save(sprite, args.out / f"{name}.png")
        save(sprite, args.out / f"{name}@{args.scale}x.png", args.scale)
        used = len(np.unique(sprite[sprite[..., 3] > 0][:, :3], axis=0))
        print(f"{name}: {sprite.shape[1]} x {sprite.shape[0]}, {used} colours")
    preview(list(zip(sources, done if args.grid else [trim(d) for d in done])), args.out / "preview.png", args.scale)
    how = "given" if args.grid or args.cell else "found; if that is wrong, give it with --cell"
    print(f"cell {cell:.2f} px ({how}), {len(palette)} colours in the palette, {len(done)} sprites in {args.out}")


def main(argv: list[str] | None = None) -> None:
    ap = _parser()
    args = ap.parse_args(argv)
    try:
        _run(args)
    except InputError as problem:
        ap.error(str(problem))
    except OSError as problem:  # reading is caught where it happens, so this is the output folder
        ap.error(f"cannot write to {args.out}: {problem.strerror or problem}")


if __name__ == "__main__":
    main()
