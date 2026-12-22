"""python -m unittest test_defauxel: sprites drawn here in code, blown up the way an image model draws, and converted back."""
import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

import defauxel


def potion() -> np.ndarray:
    """A 40 x 48 potion bottle: dark outline, a five-step ramp with a hue shift, one-pixel glints."""
    h, w = 48, 40
    y, x = np.mgrid[:h, :w]
    body = (x - 19.5) ** 2 / 17.5 ** 2 + (y - 30) ** 2 / 16.5 ** 2 < 1
    neck = (abs(x - 19.5) < 6) & (y >= 4) & (y < 18)
    solid = body | neck
    out = np.zeros((h, w, 4), np.uint8)
    ramp = np.array([[255, 214, 232], [255, 160, 205], [240, 100, 180], [185, 70, 190], [120, 60, 175]], np.uint8)
    out[solid, :3] = ramp[np.clip((x + 2 * y) // 26, 0, 4)][solid]
    out[(y < 9) & neck, :3] = (170, 215, 250)
    out[solid & ~ndimage.binary_erosion(solid, np.ones((3, 3))), :3] = (62, 14, 70)
    for gy, gx in ((22, 11), (23, 10), (23, 12), (24, 11), (23, 11), (34, 27), (12, 18)):
        out[gy, gx, :3] = 255
    out[solid, 3] = 255
    return out


def sparkle(core=(255, 255, 255)) -> np.ndarray:
    art = ["..o..", ".opo.", "opwpo", ".opo.", "..o.."]
    ink = {".": (0, 0, 0, 0), "o": (110, 20, 120, 255), "p": (250, 110, 190, 255), "w": (*core, 255)}
    return np.array([[ink[c] for c in row] for row in art], np.uint8)


def scene() -> np.ndarray:
    """The bottle with two loose sparkles."""
    out = np.zeros((52, 60, 4), np.uint8)
    out[2:50, 10:50] = potion()
    out[4:9, 2:7] = sparkle()
    out[8:13, 52:57] = sparkle()
    return out


def drawn(true: np.ndarray, pitch: float, uneven: float = 0.0, bend: float = 0.0, thick: tuple = (),
          seed: int = 1, over: int = 4) -> np.ndarray:
    """What an image model makes of a sprite: uneven cells, a grid that bends, soft edges, noise. The rows in `thick`
    come out one and a half cells high. Drawn `over` times as large first."""
    rng = np.random.default_rng(seed)
    h, w = true.shape[:2]

    def lines(n, thick=()):
        size = 1 + np.clip(rng.normal(0, uneven, n), -0.3, 0.3) if uneven else np.ones(n)
        size *= n / size.sum()
        size[list(thick)] = 1.5
        return np.concatenate([[0], np.cumsum(size * pitch)]) + 10

    lx, ly = lines(w), lines(h, thick)
    size = int(ly[-1]) + 10, int(lx[-1]) + 10
    gy, gx = (np.mgrid[:size[0] * over, :size[1] * over] + 0.5) / over
    if bend:
        for g in (gx, gy):
            wave = ndimage.gaussian_filter(rng.normal(size=size), 6 * pitch)
            g += np.kron(wave * bend * pitch / np.abs(wave).max(), np.ones((over, over)))
    c, r = np.searchsorted(lx, gx, "right") - 1, np.searchsorted(ly, gy, "right") - 1
    ok = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    big = np.zeros((*gx.shape, 4))
    big[ok] = true[r[ok], c[ok]]
    big[..., :3] *= big[..., 3:] / 255
    small = ndimage.gaussian_filter(big.reshape(size[0], over, size[1], over, 4).mean((1, 3)), (0.45, 0.45, 0))
    alpha = small[..., 3:]
    rgb = np.where(alpha > 1, small[..., :3] * 255 / np.maximum(alpha, 1), 0) + rng.normal(0, 2.5, (*size, 3))
    out = np.clip(np.round(np.concatenate([rgb, alpha * 0.98], -1)), 0, 255).astype(np.uint8)
    out[out[..., 3] < defauxel.SOLID] = 0
    return out


def wrong(true: np.ndarray, got: np.ndarray, tol: float = 0.05) -> float:
    """The share of cells that differ, sizes having to match."""
    true, got = defauxel.trim(true), defauxel.trim(got)
    if true.shape != got.shape:
        return 1.0
    a, b = true[..., 3] > 0, got[..., 3] > 0
    far = ((defauxel.to_oklab(true[..., :3]) - defauxel.to_oklab(got[..., :3])) ** 2).sum(-1) > tol ** 2
    return float(((a != b) | (a & b & far)).sum() / a.sum())


def patchwork(height: int, width: int) -> np.ndarray:
    """Cells of random colours: no two places look alike."""
    colours = np.array([(240, 100, 180, 255), (62, 14, 70, 255), (250, 214, 120, 255), (90, 130, 240, 255)], np.uint8)
    return colours[np.random.default_rng(5).integers(0, len(colours), (height, width))]


def on_flat(art: np.ndarray, colour=(206, 192, 234)) -> np.ndarray:
    """The picture on one flat colour, opaque."""
    return np.array(Image.alpha_composite(Image.new("RGBA", art.shape[1::-1], (*colour, 255)), Image.fromarray(art)))


class Convert(unittest.TestCase):
    def check(self, limit, **how):
        art = drawn(scene(), **how)
        self.assertLessEqual(wrong(scene(), defauxel.to_cells(art, defauxel.find_pitch([art]))[0]), limit)

    def test_uneven_factor(self):
        self.check(0.005, pitch=4.6)
        self.check(0.005, pitch=8.7)

    def test_uneven_cells(self):
        self.check(0.02, pitch=4.6, uneven=0.12)

    def test_bent_grid(self):
        self.check(0.03, pitch=4.6, uneven=0.1, bend=0.4)
        self.check(0.03, pitch=8.7, uneven=0.1, bend=0.4)

    def test_a_row_drawn_one_and_a_half_cells_high_stays_one_row(self):
        self.check(0.02, pitch=4.6, uneven=0.08, thick=(6, 27))
        self.check(0.02, pitch=8.7, uneven=0.08, thick=(6, 27))

    def test_odd_lines_are_named(self):
        art = drawn(potion(), 8, thick=(20,))
        x, y = defauxel.find_grid(art, 8)
        odd = defauxel.odd_lines(x, y, defauxel.cell_colours(art, x, y, 8))
        self.assertTrue(any(line.startswith("row") for line in odd), odd)
        art = drawn(potion(), 8)
        x, y = defauxel.find_grid(art, 8)
        self.assertEqual(defauxel.odd_lines(x, y, defauxel.cell_colours(art, x, y, 8)), [])

    def test_flat_background_goes(self):
        art = drawn(scene(), 6)
        cells, _ = defauxel.to_cells(defauxel.drop_background(on_flat(art)), 6)
        self.assertLessEqual(wrong(scene(), cells), 0.01)

    def test_large_cells(self):
        small = potion()[::2, ::2]  # 20 x 24 cells
        for pitch in (21.5, 24, 32, 47, 64):
            with self.subTest(pitch=pitch):
                art = drawn(small, pitch, uneven=0.04, over=1)
                found = defauxel.find_pitch([art])
                self.assertLess(abs(found / pitch - 1), 0.03)
                self.assertLessEqual(wrong(small, defauxel.to_cells(art, found)[0]), 0.02)

    def test_a_multiple_of_the_cell_is_not_the_cell(self):
        for pitch in (10.6, 13, 16.2, 19):
            with self.subTest(pitch=pitch):
                self.assertLess(abs(defauxel.find_pitch([drawn(scene(), pitch, uneven=0.08, over=2)]) / pitch - 1), 0.03)

    def test_a_loose_piece_does_not_cover_other_cells(self):
        true = patchwork(32, 32)
        true[6:10, 6:10] = 0  # a window of four cells, and in it a piece of five smaller ones
        art = true.repeat(8, 0).repeat(8, 1)
        piece = np.array([(20, 200, 220, 255), (30, 20, 60, 255)], np.uint8)[np.indices((5, 5)).sum(0) % 2]
        art[49:79, 49:79] = piece.repeat(6, 0).repeat(6, 1)
        cells = defauxel.trim(defauxel.to_cells(np.pad(art, ((9, 9), (9, 9), (0, 0))), 8)[0])
        self.assertEqual(cells.shape, true.shape)
        frame = true[..., 3] > 0
        np.testing.assert_array_equal(cells[frame], true[frame])

    def test_real_pixel_art_comes_back_as_it_was(self):
        art = np.pad(scene().repeat(6, 0).repeat(6, 1), ((9, 9), (9, 9), (0, 0)))
        cells = defauxel.trim(defauxel.to_cells(art, 6)[0])
        np.testing.assert_array_equal(cells, defauxel.trim(scene()))


class Palette(unittest.TestCase):
    def test_every_shade_survives(self):
        art = drawn(scene(), pitch=6.2)
        cells = defauxel.to_cells(art, 6.2)[0]
        done = defauxel.paint(cells, defauxel.shared_palette([cells]))
        shades = np.unique(scene()[scene()[..., 3] > 0][:, :3], axis=0)
        used = np.unique(done[done[..., 3] > 0][:, :3], axis=0)
        far = np.sqrt(((defauxel.to_oklab(shades)[:, None] - defauxel.to_oklab(used)[None]) ** 2).sum(-1)).min(1)
        self.assertLess(far.max(), 0.02)
        self.assertLessEqual(len(used), len(shades) + 8)
        self.assertLessEqual(wrong(scene(), done), 0.005)


class Sheets(unittest.TestCase):
    def test_command(self):
        a, b = drawn(potion(), 5.3), drawn(scene(), 5.3)
        sheet = np.zeros((max(a.shape[0], b.shape[0]), 2 * max(a.shape[1], b.shape[1]), 4), np.uint8)
        sheet[:a.shape[0], :a.shape[1]] = a
        sheet[:b.shape[0], sheet.shape[1] // 2:][:, :b.shape[1]] = b
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(sheet).save(Path(tmp) / "art.png")
            defauxel.main([f"{tmp}/art.png", "-o", f"{tmp}/out", "--layout", "2x1", "--names", "plain,sparkling"])
            one = np.array(Image.open(f"{tmp}/out/art-plain.png").convert("RGBA"))
            big = np.array(Image.open(f"{tmp}/out/art-sparkling@4x.png").convert("RGBA"))
        self.assertLessEqual(wrong(potion(), one), 0.01)
        self.assertLessEqual(wrong(scene(), big[::4, ::4]), 0.01)
        np.testing.assert_array_equal(big, big[::4, ::4].repeat(4, 0).repeat(4, 1))
        self.assertEqual(set(np.unique(big[..., 3])), {0, 255})

    def test_known_grid_keeps_one_canvas(self):
        first = np.zeros((60, 70, 4), np.uint8)
        second = first.copy()
        first[6:54, 10:50] = potion()
        second[6:54, 10:50] = potion()
        second[3:8, 58:63] = sparkle()
        with tempfile.TemporaryDirectory() as tmp:
            for name, true in (("a", first), ("b", second)):
                art = drawn(true, 9, bend=0.15)
                Image.fromarray(art).save(Path(tmp) / f"{name}.png")
            defauxel.main([f"{tmp}/a.png", f"{tmp}/b.png", "-o", f"{tmp}/out", "--grid", "9", "--origin", "10,10"])
            a, b = (np.array(Image.open(f"{tmp}/out/{n}.png").convert("RGBA")) for n in "ab")
        self.assertEqual(a.shape, b.shape)
        self.assertEqual(a.shape[:2], (50, 50))  # from the sparkle's top to the bottle's foot
        self.assertLessEqual(wrong(second, b), 0.01)
        np.testing.assert_array_equal(a[..., 3], first[3:53, 13:63, 3])

    def test_frames_line_up(self):
        still = potion()
        winged = np.zeros((48, 60, 4), np.uint8)
        winged[:, 20:] = still
        winged[20:30, 2:21] = (170, 215, 250, 255)
        a, b = defauxel.line_up([still, winged])
        self.assertEqual(a.shape, b.shape)
        same = a[..., 3] > 0
        np.testing.assert_array_equal(a[same], b[same])

    def test_a_small_frame_lines_up(self):
        first = patchwork(43, 34)
        for top, left in ((33, 10), (0, 12), (14, 4)):
            with self.subTest(top=top):
                small = first[top:top + 10, left:left + 12]
                a, b = defauxel.line_up([first, small])
                self.assertEqual(a.shape, first.shape)
                want = np.zeros_like(first)
                want[top:top + 10, left:left + 12] = small
                np.testing.assert_array_equal(b, want)

    def test_shift_past_the_edge(self):
        cells = potion()
        for dy, dx in ((-60, 0), (0, -60), (60, 0), (0, 60)):
            self.assertFalse(defauxel._shift(cells, dy, dx, (50, 50)).any())
        np.testing.assert_array_equal(defauxel._shift(cells, -5, -3, (50, 50))[:43, :37], cells[5:, 3:])

    def test_still_part_is_the_same_and_a_change_stays(self):
        first = potion()
        second = first.copy()
        second[30:36, 15:25] = first[30:36, 16:26]  # the same spot drawn one cell off
        second[24:28, 24:28, :3] = (20, 200, 220)  # and something new
        (a, b), body = defauxel.hold_still([first, second])
        self.assertGreater(body.sum(), 0.8 * (first[..., 3] > 0).sum())
        np.testing.assert_array_equal(b[30:36, 14:22], a[30:36, 14:22])
        np.testing.assert_array_equal(b[24:28, 24:28], second[24:28, 24:28])


class Command(unittest.TestCase):
    """What the command does with input that is not as it should be."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)

    def picture(self, name: str, art: np.ndarray) -> Path:
        path = self.dir / name
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(art).save(path)
        return path

    def run_it(self, *words) -> tuple[str, str]:
        """-> what it prints, what it warns of"""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            defauxel.main([str(w) for w in words])
        return out.getvalue(), err.getvalue()

    def refused(self, *words) -> str:
        """The one line with which it refuses, exit code 2 and nothing written."""
        before = {p: p.read_bytes() for p in self.dir.rglob("*") if p.is_file()}
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            defauxel.main([str(w) for w in words])
        self.assertEqual(stop.exception.code, 2)
        lines = [line for line in err.getvalue().splitlines() if not line.startswith("warning: ")]
        self.assertEqual(len(lines), 1, err.getvalue())
        self.assertEqual({p: p.read_bytes() for p in self.dir.rglob("*") if p.is_file()}, before)
        return lines[0]

    def sprite(self, name: str) -> np.ndarray:
        return np.array(Image.open(self.dir / "out" / f"{name}.png").convert("RGBA"))

    # nothing is lost by writing

    def test_a_source_is_never_written_over(self):
        flask = self.picture("flask.png", drawn(potion(), 6))
        self.assertIn("one of the sources", self.refused(flask, "-o", self.dir))
        self.assertIn("one of the sources", self.refused(flask, "-o", self.dir, "--force"))
        shown = self.picture("preview.png", drawn(potion(), 6))
        self.assertIn("one of the sources", self.refused(shown, "-o", self.dir, "--names", "flask", "--force"))
        colours = self.picture("flask@4x.png", potion())
        self.assertIn("one of the sources", self.refused(self.picture("a/flask.png", drawn(potion(), 6)), "-o", self.dir,
                                                         "--palette", colours, "--force"))

    def test_two_sprites_never_share_a_file(self):
        a, b = self.picture("a/flask.png", drawn(potion(), 6)), self.picture("b/Flask.png", drawn(potion(), 6))
        self.assertIn("written twice", self.refused(a, b, "-o", self.dir / "out"))
        self.assertIn("written twice", self.refused(a, b, "-o", self.dir / "out", "--names", "x,X"))
        self.assertIn("written twice", self.refused(a, b, "-o", self.dir / "out", "--names", "x,preview"))
        self.assertIn("written twice", self.refused(a, b, "-o", self.dir / "out", "--names", "x,x@4x"))
        self.assertIn("written twice", self.refused(a, "-o", self.dir / "out", "--layout", "2x1", "--names", "x,x"))
        self.run_it(a, b, "-o", self.dir / "out", "--names", "x, y")
        self.assertEqual(self.sprite("x").shape, self.sprite("y").shape)

    def test_files_that_are_there_need_force(self):
        flask = self.picture("flask.png", drawn(potion(), 6))
        self.run_it(flask, "-o", self.dir / "out")
        self.assertIn("--force", self.refused(flask, "-o", self.dir / "out"))
        self.run_it(flask, "-o", self.dir / "out", "--force")

    # the cell size that was found is said

    def test_the_found_cell_size_is_said(self):
        flask = self.picture("flask.png", drawn(potion()[::2, ::2], 32, over=1))
        out, _ = self.run_it(flask, "-o", self.dir / "out")
        self.assertRegex(out, r"cell 3[12]\.\d\d px \(found")
        self.assertLessEqual(wrong(potion()[::2, ::2], self.sprite("flask")), 0.02)
        out, _ = self.run_it(flask, "-o", self.dir / "out", "--force", "--cell", "32")
        self.assertIn("cell 32.00 px (given)", out)

    # a background or a layout that does not fit

    def test_a_background_that_is_not_flat_is_named(self):
        art = on_flat(drawn(potion(), 6))
        _, err = self.run_it(self.picture("flat.png", art), "-o", self.dir / "out")
        self.assertEqual(err, "")
        y, x = np.mgrid[:art.shape[0], :art.shape[1]]
        gradient, checks = art.copy(), art.copy()
        back = defauxel.drop_background(art)[..., 3] == 0
        gradient[back, :3] = np.stack([40 + 200 * y / y.max(), 60 + 100 * x / x.max(), 0 * x + 160], -1)[back]
        checks[back, :3] = np.where((y // 12 + x // 12) % 2, 255, 200)[back][:, None]
        for name, picture in (("gradient", gradient), ("checks", checks)):
            _, err = self.run_it(self.picture(f"{name}.png", picture), "-o", self.dir / "out", "--force", "--cell", "6")
            self.assertRegex(err, rf"{name}\.png: \d+% of the border is still solid")

    def test_a_layout_that_does_not_fit_is_named(self):
        a = drawn(potion(), 6)
        gap = np.zeros((a.shape[0], a.shape[1], 4), np.uint8)
        sheet = self.picture("sheet.png", np.concatenate([a, gap, a], 1))
        _, err = self.run_it(sheet, "-o", self.dir / "out", "--layout", "3x1")
        self.assertIn("tile 2 is empty", err)
        self.assertNotIn("partly", err)
        self.assertEqual(sorted(p.name for p in (self.dir / "out").glob("sheet-?.png")), ["sheet-1.png", "sheet-3.png"])
        _, err = self.run_it(sheet, "-o", self.dir / "two", "--layout", "1x2")
        self.assertIn("partly in other tiles", err)

    # what counts as background

    def test_keep_background(self):
        art = on_flat(drawn(potion(), 6))
        flask = self.picture("flask.png", art)
        self.run_it(flask, "-o", self.dir / "out", "--keep-background")
        kept = self.sprite("flask")
        self.assertTrue((kept[..., 3] == 255).all())
        self.assertLess(np.abs(kept[0, 0, :3].astype(int) - (206, 192, 234)).max(), 6)

    def test_holes_are_measured_in_cells(self):
        true = np.zeros((40, 48, 4), np.uint8)
        true[4:36, 4:44] = (62, 14, 70, 255)
        true[6:34, 6:42] = (240, 100, 180, 255)
        true[10:12, 10:12] = 0  # 4 cells: may well be drawn in that colour
        true[20:24, 20:26] = 0  # 24 cells: a window
        for pitch in (4, 16):
            with self.subTest(pitch=pitch):
                art = on_flat(np.pad(true.repeat(pitch, 0).repeat(pitch, 1), ((9, 9), (9, 9), (0, 0))))
                frame = self.picture("frame.png", art)
                self.run_it(frame, "-o", self.dir / "out", "--cell", pitch, "--force")
                got = self.sprite("frame")[..., 3] > 0
                self.assertTrue(got[6:8, 6:8].all())
                self.assertFalse(got[16:20, 16:22].any())
                self.run_it(frame, "-o", self.dir / "out", "--cell", pitch, "--force", "--holes", "0")
                self.assertFalse(self.sprite("frame")[6:8, 6:8, 3].any())

    def test_a_vivid_background_goes_from_every_gap(self):
        true = np.zeros((40, 48, 4), np.uint8)
        true[2:38, 2:46] = patchwork(36, 44)
        true[10:12, 10:12] = true[20, 20] = 0
        art = on_flat(drawn(true, 9), (0, 250, 220))
        self.run_it(self.picture("frame.png", art), "-o", self.dir / "out", "--cell", "9")
        got = self.sprite("frame")
        self.assertLessEqual(wrong(true, got), 0.01)
        self.assertFalse(got[8:10, 8:10, 3].any() or got[18, 18, 3])
        self.run_it(self.picture("frame.png", art), "-o", self.dir / "out", "--cell", "9", "--holes", "5", "--force")
        self.assertTrue((self.sprite("frame")[8:10, 8:10, 3] > 0).all())

    def test_no_tint_of_a_vivid_background_is_left(self):
        true = np.zeros((40, 40, 4), np.uint8)
        true[4:36, 4:36] = (20, 12, 24, 255)
        art = on_flat(np.pad(true.repeat(8, 0).repeat(8, 1), ((9, 9), (9, 9), (0, 0))), (0, 250, 220))
        art[60:220, 100:103] = (0, 250, 220, 255)  # a slit narrower than a cell, soft on both sides
        art[60:220, 98:100] = art[60:220, 103:105] = (10, 130, 122, 255)
        got = defauxel.drop_background(art)
        self.assertFalse(got[60:220, 98:105, 3].any())
        self.assertEqual((got[..., 3] > 0).sum(), 32 * 32 * 64 - 160 * 7)

    def test_a_shade_like_a_pale_background_is_not_background(self):
        true = np.zeros((40, 40, 4), np.uint8)
        true[4:36, 4:36] = (62, 14, 70, 255)
        true[8:18, 8:12] = 0  # a gap
        true[8:18, 24:28] = (216, 190, 244, 255)  # an area drawn in a shade a little off the background's
        art = on_flat(true.repeat(9, 0).repeat(9, 1)).astype(int)
        art[..., :3] += np.random.default_rng(2).integers(-3, 4, (*art.shape[:2], 1))
        self.run_it(self.picture("frame.png", art.clip(0, 255).astype(np.uint8)), "-o", self.dir / "out", "--cell", "9")
        got = self.sprite("frame")[..., 3] > 0
        self.assertFalse(got[4:14, 4:8].any())
        self.assertTrue(got[4:14, 20:24].all())

    def test_a_picture_all_in_the_background_colour(self):
        plain = self.picture("plain.png", np.full((64, 64, 4), (200, 40, 40, 255), np.uint8))
        self.assertIn("like the border's colour", self.refused(plain, "-o", self.dir / "out"))
        empty = self.picture("empty.png", np.zeros((64, 64, 4), np.uint8))
        self.assertIn("nothing in it is solid", self.refused(empty, "-o", self.dir / "out"))

    # the palette

    def test_every_colour_of_a_palette_counts(self):
        colours = np.unique(potion()[potion()[..., 3] > 0], axis=0)
        strip = self.picture("strip.png", colours[None].repeat(10, 0).repeat(10, 1))
        flask = self.picture("flask.png", drawn(potion(), 6))
        out, _ = self.run_it(flask, "-o", self.dir / "out", "--palette", strip)
        self.assertIn(f"{len(colours)} colours in the palette", out)
        self.assertLessEqual(wrong(potion(), self.sprite("flask")), 0.005)
        none = self.picture("none.png", np.zeros((8, 8, 4), np.uint8))
        self.assertIn("no solid colour", self.refused(flask, "-o", self.dir / "new", "--palette", none))
        many = self.picture("many.png", np.dstack([*np.mgrid[:20, :20] * 10, np.zeros((20, 20)), np.full((20, 20), 255)]).astype(np.uint8))
        self.assertIn("400 colours", self.refused(flask, "-o", self.dir / "new", "--palette", many))

    # dirt

    def test_specks_do_not_stretch_the_sprite(self):
        art = np.pad(drawn(potion(), 8), ((60, 60), (60, 60), (0, 0)))
        art[5:8, 5:8] = art[-9:-6, 40:43] = (250, 250, 250, 255)  # 9 pixels, a seventh of a cell
        self.run_it(self.picture("flask.png", art), "-o", self.dir / "out", "--cell", "8")
        self.assertLessEqual(wrong(potion(), self.sprite("flask")), 0.01)

    # names

    def test_names_for_single_pictures(self):
        a, b = self.picture("a.png", drawn(potion(), 6)), self.picture("b.png", drawn(potion(), 6))
        self.run_it(a, b, "-o", self.dir / "out", "--names", " red , blue")
        self.assertEqual({p.name for p in (self.dir / "out").iterdir()},
                         {"red.png", "red@4x.png", "blue.png", "blue@4x.png", "preview.png"})
        self.assertIn("1 names for 2 pictures", self.refused(a, b, "-o", self.dir / "new", "--names", "red"))

    def test_names_that_are_no_file_names(self):
        a = self.picture("a.png", drawn(potion(), 6))
        for name in ("../a", "x/y", "x\\y", "..", "", "  ", "c:x", "nul", "x."):
            with self.subTest(name=name):
                self.assertIn("--names", self.refused(a, "-o", self.dir / "out", "--names", name))
                self.assertIn("--names", self.refused(a, "-o", self.dir / "out", "--layout", "2x1", "--names", f"{name},b"))

    # frames

    def test_every_frame_name_is_looked_for(self):
        a = drawn(potion(), 6)
        sheet = self.picture("s.png", np.concatenate([a, a, a], 1))
        words = sheet, "-o", self.dir / "out", "--layout", "3x1", "--names", "up,mid,down"
        self.assertRegex(self.refused(*words, "--frames", "up,left,right"), "no sprite left, right among")
        # as many as were asked for, and yet one is missing
        both = self.picture("t.png", np.concatenate([a, a, a], 1))
        self.assertIn("up may be any of", self.refused(sheet, both, *words[1:], "--frames", "up,left"))
        self.run_it(*words, "--frames", "up, down")
        np.testing.assert_array_equal(self.sprite("s-up"), self.sprite("s-down"))

    # ordinary mistakes

    def test_mistakes_get_one_line(self):
        a = self.picture("a.png", drawn(potion(), 6))
        text = self.dir / "text.png"
        text.write_text("not a picture")
        tiny = self.picture("tiny.png", np.full((5, 5, 4), 255, np.uint8))
        out = "-o", self.dir / "out"
        for words in ((a, *out, "--layout", "2by1"), (a, *out, "--layout", "0x1"), (a, *out, "--layout", "2"),
                      (a, *out, "--grid", "6", "--origin", "1"), (a, *out, "--grid", "6", "--origin", "a,b"),
                      (a, *out, "--grid", "6", "--origin", "nan,0"), (a, *out, "--origin", "1,1"),
                      (self.dir / "gone.png", *out), (text, *out), (self.dir, *out), (tiny, *out),
                      (a, *out, "--cell", "0"), (a, *out, "--cell", "-3"), (a, *out, "--cell", "nan"), (a, *out, "--grid", "0"),
                      (a, *out, "--cell", "6", "--grid", "6"), (a, *out, "--scale", "0"), (a, *out, "--colours", "0"),
                      (a, *out, "--colours", "4.5"), (a, *out, "--apart", "-1"), (a, *out, "--grid", "900"),
                      (a, *out, "--grid", "6", "--layout", "2x1"), (a, *out, "--palette", self.dir / "gone.png"),
                      (a, "-o", text), (a,)):
            with self.subTest(words=[str(w) for w in words[1:]]):
                self.assertRegex(self.refused(*words), "^defauxel: .+")

    def test_a_cell_larger_than_the_sprite(self):
        art = np.zeros((60, 60, 4), np.uint8)
        art[20:40, 20:40] = (240, 100, 180, 255)
        self.run_it(self.picture("dot.png", art), "-o", self.dir / "out", "--cell", "20")
        self.assertEqual(self.sprite("dot").shape, (1, 1, 4))

    # a cell that the picture's edge cuts

    def test_known_grid_at_the_edge(self):
        true = np.concatenate([potion()[8:40, 4:36], potion()[8:40, 4:36][:, ::-1]], 1)
        true[..., 3] = 255
        art = true.repeat(10, 0).repeat(10, 1)
        most = self.picture("most.png", art[3:-3, 3:-3])  # 7 of 10 pixels of the outer cells are left
        _, err = self.run_it(most, "-o", self.dir / "out", "--grid", "10", "--origin", "7,7", "--keep-background")
        self.assertEqual(err, "")
        self.assertLessEqual(wrong(true, self.sprite("most")), 0.03)
        few = self.picture("few.png", art[7:-7, 7:-7])  # 3 of 10
        _, err = self.run_it(few, "-o", self.dir / "few", "--grid", "10", "--origin", "3,3", "--keep-background")
        self.assertRegex(err, r"few: \d+ pixels at the border are lost")

    # size

    def test_a_large_picture_is_named(self):
        art = np.zeros((2100, 2100, 4), np.uint8)
        art[500:980, 500:900] = potion().repeat(10, 0).repeat(10, 1)
        _, err = self.run_it(self.picture("large.png", art), "-o", self.dir / "out", "--cell", "10")
        self.assertIn("2100 x 2100 pixels will take long", err)
        self.assertLessEqual(wrong(potion(), self.sprite("large")), 0.01)


if __name__ == "__main__":
    unittest.main()
