# defauxel

Turns a generated "pixel art" picture into real pixel art: one colour per cell of a true grid, hard alpha, the
shading kept. Python, one file.

The name: a faux pixel is what image models draw. This takes the faux out.

Good for sprites, icons and animation steps from an image model: they look like pixel art, but their cells are uneven
and blurred. To try it at once, after [installing three packages](#requirements):

    python defauxel.py samples/in/dragon.png -o out

![The dragon: a piece of the generated picture, the same piece of the sprite, the whole sprite](samples/dragon.png)

    # one picture, everything found by itself
    python defauxel.py fox.png -o out

    # a sheet of sprites, four across and two down
    python defauxel.py plants.png -o out --layout 4x2 --names rose,fern,moss,ivy,oak,palm,reed,lily

    # pictures edited from one on a true grid of 9 px cells: the same grid, one canvas, one given palette
    python defauxel.py knight.png knight-left.png knight-jump.png -o out --grid 9 --palette knight-colours.png

    # steps of one thing: lined up, the part that does not change the same in all
    python defauxel.py torch.png -o out --layout 5x1 --frames
    python defauxel.py yard.png -o out --layout 3x1 --names door-shut,door-open,well --frames door-shut,door-open

For every picture `out/` gets `fox.png` (one pixel a cell) and `fox@4x.png`, for every tile of a sheet
`plants-rose.png` and `plants-rose@4x.png` (`plants-1.png` without `--names`), and one `preview.png` with each source
next to its result. Nothing is written if two sprites would get the same file or if a file is there already (`--force`
writes over it, but never over a source).

| option | meaning |
|---|---|
| `-o out` | folder for the results |
| `--layout 4x2` | the picture is a sheet: sprites across x down |
| `--names a,b` | names: one a picture or, with `--layout`, one a tile, left to right, top to bottom |
| `--cell 4.6` | cell size in source pixels, the grid still searched for; found by itself, from 3 to 80 px, if left out |
| `--grid 9`, `--origin 0,0` | the grid is known: cell size, and x,y of any cell's corner. No line can be added or lost, and all pictures stay on one canvas |
| `--slack 0.3` | with `--grid`: how far lines may follow the drawing, in cells; 0 is a rigid grid |
| `--keep-background` | take no background away |
| `--holes 5` | how large, in cells, an enclosed area of the background's colour must be to be background; see below |
| `--palette ref.png` | use the colours of this picture, all of them, its background too if it has one; 256 at most |
| `--colours 64`, `--apart 0.03` | otherwise: palette limit; shades nearer than this in OKLab become one |
| `--frames [names]` | these sprites (all, if none are named) are one animation |
| `--scale 4` | factor of the enlarged copy |
| `--force` | write over files that are there already |

Give pictures drawn at one density together: they share the cell size and the palette.

The command says what it found and what looks wrong. The last line has the cell size: if the sprite has far too few or
too many pixels, that is the number to look at. `look at NAME: row 12 is 1.45 of its neighbours` points at a place where
the source itself is uneven. A mistake in the options or a file that cannot be read gives one line and exit code 2.

## Background

The background is transparent or one flat colour, opaque; small variations of that colour do no harm. In a picture
without transparent parts, two things are taken for background:

1. everything like the border's colour that is joined to the border;
2. enclosed areas of that colour: the inside of a handle, the gap between two rungs. If the colour is vivid (turquoise,
   magenta, bright green), all of them, for such a colour is chosen because the drawing does not have it. The tint that
   such a background leaves on the outline, up to 2 px wide, goes as well. If it is pale, grey, white or black, only
   areas of 5 cells or more, for smaller ones may well be drawn in it: a glint, an eye. An area in a shade a little off
   the background's stays.

`--holes` sets the size in cells for either kind. So the best background is a vivid colour that the drawing does not
have. If the drawing has the background's colour in a large area, that is lost: raise `--holes`, or use
`--keep-background`. Gradients and painted checkerboards are not removed; the command warns when much of the border stays
solid. Loose specks of less than a quarter of a cell are dropped.

## Samples

Made with an image model for this repository. Left a piece of the generated picture, in the middle the same piece of the
sprite, right the whole sprite. Each is what the command above it gives, nothing touched up; the pictures are in
`samples/in/`, the results in `samples/out/`; to make them again, add `--force`.

Loose drops, and two things that keep their places. One pale drop is almost the background's colour and goes with it.

    python defauxel.py samples/in/robot.png -o samples/out/robot

![robot](samples/robot.png)

The bars of the lantern.

    python defauxel.py samples/in/fox.png -o samples/out/fox

![fox](samples/fox.png)

Small windows and a railing one can see through.

    python defauxel.py samples/in/lighthouse.png -o samples/out/lighthouse

![lighthouse](samples/lighthouse.png)

Steam that thins out to one cell.

    python defauxel.py samples/in/ramen.png -o samples/out/ramen

![ramen](samples/ramen.png)

Many shades of one green.

    python defauxel.py samples/in/dragon.png -o samples/out/dragon

![dragon](samples/dragon.png)

The hard case: ropes and ladders. Their outline is drawn thinner than a cell, so it comes out broken, and one gap in the
railing keeps a trace of the background.

    python defauxel.py samples/in/ship.png -o samples/out/ship

![ship](samples/ship.png)

## Best input

Ask the image model for an edit of a picture that is on a true grid already, at the model's own output size and with
whole-pixel cells, one figure a picture. Then the grid is known. New pictures have no steady grid; those are searched.

## Size

Measured with the whole command on a GitHub runner, for one picture full of cells:

| picture | cells | time | memory |
|---|---|---|---|
| 1254 x 1254 | 8 px | 6 s | 0.3 GB |
| 2048 x 2048 | 8 px | 18 s | 0.6 GB |
| 2048 x 2048 | 13 px | 11 s | 0.6 GB |
| 4096 x 4096 | 8 px | 99 s | 2.0 GB |
| 4096 x 4096 | 26 px | 30 s | 1.9 GB |

2048 x 2048 is a sensible most; the command warns above it. `python tools/measure.py` measures it again.

## Why not one straight grid

Image models draw the cells one by one: their size jitters and the grid bends from place to place. defauxel
gives every row and column of cells its own lines. They follow the drawn edges (a small Viterbi search), stay about a cell apart
and stay close to their neighbours. Every line has a price, so a row drawn one and a half cells high stays one row.
Small loose pieces, such as sparkles, get a grid of their own. A cell takes the colour most of its inside has, never
an average.

## Requirements

Python 3.12 or later (tested on Linux with 3.12 and 3.13), numpy 2.5.2, scipy 1.18.1, Pillow 13.0.0; all three have
permissive licences.

    python -m venv .venv && .venv/bin/pip install -r requirements.txt

## Tests

In the folder with `defauxel.py` and `test_defauxel.py`. The sprites are drawn in code, no pictures are needed:

    .venv/bin/python -m unittest test_defauxel

## Licence

MIT, see `LICENSE`.

## Sources

No third-party code is copied into this folder; see also `THIRD_PARTY_NOTICES.md`. Ideas and formulas come from:

| what | source | commit | licence |
|---|---|---|---|
| lines on the edges, a pitch apart, by dynamic programming (`straight_lines`, written anew) | github.com/jenissimo/unfake.js, `crates/unfake-core/src/detect/elastic.rs` | 663686899e8394dfda25efd7f2a947f008c6f676 | MIT |
| OKLab matrices | Bjorn Ottosson, "A perceptual color space for image processing" | - | public domain / MIT |

Compared, not used: spritefusion-pixel-snapper 02f9315d73d3219274d17767b36d9a231a6b1f4b (MIT), proper-pixel-art
d10e3a07bfbff912e96130512fbd5488cb7bd3b6 (MIT). `unfake-core` links `imagequant` 4.4.1, which is GPL-3.0-or-later
(or commercial): a program that ships it could not be published under MIT alone. defauxel does not use it.
