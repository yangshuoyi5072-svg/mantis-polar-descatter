"""
Loader for UMPD v1.0 (Underwater Multi-Scene Polarization Dataset) -> polar_pipeline.run_one().

Raw files are 8-bit DoFP mosaics (H, W): each 2x2 pixel block holds the 4 polarizer angles.
After splitting, each angle image is (H/2, W/2).

Usage:
    from umpd_loader import list_samples, load_angles, clear_reference, check_pairing
    samples = list_samples("~/polar_data/UMPD")
    s = [x for x in samples if x["scene"] == 1 and x["ntu"] == 22.8][0]
    I0, I45, I90, I135 = load_angles(s["path"])
    ref = clear_reference(samples, s)          # same scene, Clear condition (None for S11)
"""

import re
from pathlib import Path
import numpy as np

SCENE_RE = re.compile(r"^S(\d{2})_(HPol|LPol|MPol)_(.+)_D(\d{2})cm$")
COND_RE = re.compile(r"^C(\d{2})_(.+)$")
NTU_RE = re.compile(r"NTU(\d+(?:p\d+)?)")

# 2x2 layout of the polarizers on the sensor. UMPD's README does not state it.
# Sony IMX250MZR-type sensors use [[90, 45], [135, 0]]. Run check_pairing() to verify the
# PAIRING (which pixels are orthogonal); see note in check_pairing about what the rest affects.
DEFAULT_PATTERN = ((90, 45), (135, 0))


def parse_condition(cond):
    """'NTU36p8_LightEnhanced03' -> dict(kind='ntu', ntu=36.8, light=3, repositioned=False)"""
    d = dict(kind=None, ntu=None, light=0, repositioned="TargetRepositioned" in cond)
    if cond.startswith("Clear"):
        d["kind"], d["ntu"] = "clear", 0.0
    elif cond.startswith("Unmixed"):
        d["kind"] = "unmixed"                       # non-uniform turbidity, no single NTU value
    else:
        m = NTU_RE.search(cond)
        if m:
            d["kind"], d["ntu"] = "ntu", float(m.group(1).replace("p", "."))
    m = re.search(r"LightEnhanced(\d{2})", cond)
    if m:
        d["light"] = int(m.group(1))
    return d


def list_samples(root):
    """Walk main_experiments/ and return one dict per raw image."""
    root = Path(root).expanduser()
    out = []
    for scene_dir in sorted((root / "main_experiments").iterdir()):
        ms = SCENE_RE.match(scene_dir.name)
        if not ms or not scene_dir.is_dir():
            continue
        for cap_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir()):
            mc = COND_RE.match(cap_dir.name)
            if not mc:
                continue
            for f in sorted(cap_dir.glob("*_DoFPraw.tif*")):
                d = dict(path=str(f), scene=int(ms.group(1)), pol=ms.group(2),
                         target=ms.group(3), distance_cm=int(ms.group(4)),
                         capture=int(mc.group(1)), condition=mc.group(2))
                d.update(parse_condition(mc.group(2)))
                out.append(d)
    return out


def load_raw(path):
    """-> (H, W) float in [0, 1]. 8-bit raw sensor values are already linear (no gamma)."""
    from PIL import Image
    raw = np.asarray(Image.open(path))
    if raw.ndim == 3:                                # some writers store 3 identical channels
        raw = raw[..., 0]
    scale = 255.0 if raw.dtype == np.uint8 else float(np.iinfo(raw.dtype).max)
    return raw.astype(np.float64) / scale


def split(raw, pattern=DEFAULT_PATTERN):
    """(H, W) mosaic -> dict {angle: (H/2, W/2)}."""
    H, W = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2
    raw = raw[:H, :W]
    return {pattern[r][c]: raw[r::2, c::2] for r in range(2) for c in range(2)}


def load_angles(path, pattern=DEFAULT_PATTERN):
    a = split(load_raw(path), pattern)
    return a[0], a[45], a[90], a[135]


def clear_reference(samples, s):
    """Clear-water image of the same scene (None if the scene has none, e.g. S11)."""
    for x in samples:
        if x["scene"] == s["scene"] and x["kind"] == "clear":
            return x
    return None


def check_pairing(raw):
    """Which pixels are orthogonal pairs? For a correct pairing, I0 + I90 = I45 + I135 (= S0).
    Returns the mean |difference| for the 3 possible pairings; the smallest one is right.

    Why this is enough for us: once the pairing is right, the remaining ambiguities
    (0<->90, 45<->135, or swapping the two pairs) only flip the sign of S1/S2 or swap them.
    DoLP = sqrt(S1^2 + S2^2)/S0, I_min and the Schechner descattering are UNCHANGED by that.
    Only the absolute AoLP direction would be wrong (needs the camera datasheet)."""
    p = [raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 0::2], raw[1::2, 1::2]]  # TL, TR, BL, BR
    h, w = min(x.shape[0] for x in p), min(x.shape[1] for x in p)
    tl, tr, bl, br = [x[:h, :w] for x in p]
    return {
        "diagonal pairs (TL+BR vs TR+BL)  <- Sony default": float(np.mean(np.abs(tl + br - tr - bl))),
        "row pairs (TL+TR vs BL+BR)": float(np.mean(np.abs(tl + tr - bl - br))),
        "column pairs (TL+BL vs TR+BR)": float(np.mean(np.abs(tl + bl - tr - br))),
    }


def bg_box_mask(shape, r0, r1, c0, c1):
    """Background region (water/tank wall, no target) as a bool mask on the (H/2, W/2) grid.
    The camera is fixed within a scene, so one box per scene works for every turbidity level."""
    m = np.zeros(shape, bool)
    m[r0:r1, c0:c1] = True
    return m


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "~/polar_data/UMPD"
    S = list_samples(root)
    print(len(S), "main-experiment images")
    from collections import Counter
    print(Counter(x["kind"] for x in S))
    print("scenes without clear reference:",
          sorted({x["scene"] for x in S} - {x["scene"] for x in S if x["kind"] == "clear"}))
    if S:
        print("pairing check on", Path(S[0]["path"]).name)
        for k, v in check_pairing(load_raw(S[0]["path"])).items():
            print(f"  {v:.4f}  {k}")
