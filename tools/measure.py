"""Time and memory of the whole command for square pictures: python tools/measure.py [side ...]"""
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from test_defauxel import scene  # noqa: E402

if len(sys.argv) == 4 and sys.argv[1] == "one":
    import defauxel
    begin = time.time()
    defauxel.main([sys.argv[2], "-o", sys.argv[3]])
    print(f"RESULT {time.time() - begin:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    sys.exit()

for side in [int(v) for v in sys.argv[1:]] or [1254, 2048, 4096]:
    for cell in sorted({8, round(side / 157)}):  # more cells of the same size; as many cells as in 1254 / 8, but larger
        tile = scene()
        cells = np.tile(tile, (side // cell // tile.shape[0] + 1, side // cell // tile.shape[1] + 1, 1))
        art = np.zeros((side, side, 4), np.uint8)
        art[:] = (0, 250, 220, 255)
        big = cells[:side // cell, :side // cell].repeat(cell, 0).repeat(cell, 1)
        spot = art[:big.shape[0], :big.shape[1]]
        spot[big[..., 3] > 0] = big[big[..., 3] > 0]
        with tempfile.TemporaryDirectory() as tmp:
            Image.fromarray(art).save(f"{tmp}/art.png")
            run = subprocess.run([sys.executable, __file__, "one", f"{tmp}/art.png", f"{tmp}/out"], capture_output=True, text=True)
        result = [line[7:] for line in run.stdout.splitlines() if line.startswith("RESULT ")]
        print(f"{side} x {side}, cells of {cell} px:", *(result or [f"failed, exit code {run.returncode}", run.stderr[-300:]]), flush=True)
