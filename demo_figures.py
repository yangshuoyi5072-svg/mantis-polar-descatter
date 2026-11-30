"""
demo_figures.py - everything for slides 7-9 of the VISION presentation.

Three sub-commands (run them in this order):

  1) python demo_figures.py check   --root ~/polar_data/UMPD
        Data sanity check: file counts, sizes, image shape, saturation, mosaic pairing,
        and a table of every scene with its turbidity levels.

  2) python demo_figures.py preview --root ~/polar_data/UMPD --scene 2
        Saves figures/preview_S02.png with a coordinate grid, the automatic background box
        (yellow) and your box from BG_BOXES (green, if set). Use it to choose BG_BOXES below.

  3) python demo_figures.py run     --root ~/polar_data/UMPD --scene 2 --ntu 30
        All figures + metrics for one scene:
          fig1_decode_Sxx.png        raw mosaic zoom -> 4 angles -> S0 / DoLP / AoLP
          fig2_torsion_Sxx.gif       virtual eye/sensor rotation (theta 0..180 deg)
          fig2_torsion_curve_Sxx.png background brightness vs theta, theta* marked
          fig3_compare_Sxx.png       raw | B | C | A | clear reference (+ zoomed crops)
          fig4_psnr_ntu_Sxx.png      PSNR and SSIM vs turbidity, all methods
          metrics_Sxx.csv            every condition x method
          cost_table.md              runtime, channels per pixel, resolution

     Optional:  python demo_figures.py summary --root ~/polar_data/UMPD
          fig5_by_poltype.png        mean PSNR gain per method, grouped HPol / LPol / MPol

Methods compared (all produce an image J of shape (H, W) = (1024, 1224)):
  raw   : S0, the ordinary unpolarized image (what a normal camera sees)
  A     : conventional DoFP camera, 4 channels/pixel, per-pixel Stokes + Schechner descattering
  B     : "torsion eye", 1 channel. Sensor rotated to theta* = theta_B + 90 deg (orthogonal to
          the backscatter polarization), one image I(theta*). No further processing.
  C     : "torsion + opponent", 2 channels: I(theta*) and I(theta_B). Their difference estimates
          the backscatter, then Schechner recovery. Only scalar maths per pixel.
B and C images are SYNTHESIZED from the 4 angles with Malus' law (what a rotated sensor would
record). A real rotating sensor would capture them directly at full resolution (2048 x 2448).

Needs: numpy pillow scikit-image matplotlib, plus polar_pipeline.py and umpd_loader.py
in the same folder.
"""

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np

import polar_pipeline as pp
import umpd_loader as ul

# ------------------------------------------------------------------------------------------
# Background boxes (rows r0:r1, cols c0:c1) on the 1024 x 1224 angle-image grid.
# A region of WATER ONLY (no target), close to the target. Same box for every turbidity
# level of a scene (camera is fixed). Fill these in after looking at `preview`.
# If a scene is missing here, the automatic box is used (check it in the preview!).
# ------------------------------------------------------------------------------------------
BG_BOXES = {
    # One box, or a LIST of boxes. Give one box on the dark (left) side and one on the bright
    # (right) side: the water brightness A_inf is then fitted as a ramp between them.
    1:  [(100, 300, 120, 220), (100, 300, 950, 1150)],    # steel ruler: water left and right of it
    6:  [(860, 1000, 80, 330), (40, 150, 900, 1150)],     # coral: bottom-left and top-right corners
    21: [(700, 950, 80, 300), (80, 250, 800, 1100)],      # diver: bottom-left and top-right
}

# Evaluation boxes (r0, r1, c0, c1): region around the TARGET where PSNR/SSIM are computed.
# Why: the method treats the background box as "water at infinite distance", so far background
# (tank wall) is pushed to black. Scoring the whole frame would measure the wall, not the target.
# If a scene is missing here, the whole frame is scored (and a warning is printed).
EVAL_BOXES = {
    1:  (50, 1000, 280, 900),      # the ruler
    6:  (170, 830, 40, 1180),      # the coral
    21: (60, 620, 200, 700),       # diver head + torso + hands
}

OUT = Path("figures")
SMOOTH_B_SIGMA = 3.0      # backscatter varies slowly: smoothing B reduces noise in J
T_MIN = 0.1               # floor on transmission to avoid dividing by ~0 (higher = less noise)
EPS = 1.0                 # fraction of the estimated backscatter removed (0.8-0.9 = keep a bit of haze, less noise)
DENOISE = 0.0             # Gaussian sigma (pixels) applied to the 4 angle images BEFORE every method,
                          # raw included, so the comparison stays fair. 0 = off. Reference is never denoised.


# ==========================================================================================
# Helpers
# ==========================================================================================
def scene_samples(samples, scene):
    s = [x for x in samples if x["scene"] == scene]
    if not s:
        raise SystemExit(f"scene {scene} not found")
    return s


def load_stokes(path):
    I0, I45, I90, I135 = ul.load_angles(path)
    S0, S1, S2 = pp.stokes_from_4(I0, I45, I90, I135)
    return (I0, I45, I90, I135), (S0, S1, S2)


def auto_bg_box(S0, size=96, stride=48):
    """Flattest bright-enough window: low std (no texture -> probably no target),
    mean above the 30th percentile (avoid black vignetted corners). Always CHECK in preview."""
    H, W = S0.shape
    thr = np.percentile(S0, 30)
    best, best_score = None, np.inf
    for r in range(0, H - size, stride):
        for c in range(0, W - size, stride):
            w = S0[r:r + size, c:c + size]
            if w.mean() < thr:
                continue
            score = w.std() / (w.mean() + 1e-6)
            if score < best_score:
                best, best_score = (r, r + size, c, c + size), score
    return best


def as_list(b):
    """A box (r0, r1, c0, c1) or a list of boxes -> list of boxes (or None)."""
    if b is None:
        return None
    return [b] if isinstance(b[0], (int, np.integer)) else list(b)


def get_box(scene, S0_ref):
    return as_list(BG_BOXES.get(scene)) or [auto_bg_box(S0_ref)]


def box_mask(shape, boxes):
    m = np.zeros(shape, bool)
    for b in as_list(boxes):
        m |= ul.bg_box_mask(shape, *b)
    return m


def water_brightness(S0, bg):
    """A_inf = brightness of the water (backscatter at 'infinite' distance).
    One background box -> a single number.
    Boxes spread across the image (e.g. one left, one right) -> a smooth plane
    A_inf(x, y) = a + b*x + c*y fitted to the boxes, to follow the uneven active lighting.
    Returns a scalar or an (H, W) map."""
    rr, cc = np.nonzero(bg)
    if cc.max() - cc.min() < 300 and rr.max() - rr.min() < 300:
        return S0[bg].mean()
    X = np.stack([np.ones_like(rr), cc, rr], 1).astype(float)
    coef, *_ = np.linalg.lstsq(X, S0[bg], rcond=None)
    H, W = S0.shape
    yy, xx = np.mgrid[0:H, 0:W]
    return np.clip(coef[0] + coef[1] * xx + coef[2] * yy, 1e-3, None)


def smooth(x, sigma):
    if sigma <= 0:
        return x
    from skimage.filters import gaussian
    return gaussian(x, sigma=sigma, preserve_range=True)


def show(img, ref=None):
    """Display normalisation used for EVERY image in the figures: global gain to match the
    clear reference (if given), then clip to [0, 1]. Same rule for all methods = fair."""
    if ref is not None:
        img = pp.match_gain(img, ref)
    else:
        img = img / (np.percentile(img, 99.5) + 1e-6)
    return np.clip(img, 0, 1)


# ==========================================================================================
# The three methods
# ==========================================================================================
def method_A(I4, bg):
    """Conventional DoFP: 4 channels per pixel, full per-pixel Stokes, Schechner."""
    S0, S1, S2 = pp.stokes_from_4(*I4)
    P = np.sqrt(S1 ** 2 + S2 ** 2)
    A_inf = water_brightness(S0, bg)                     # scalar or (H, W)
    p_B = P[bg].mean() / (S0[bg].mean() + 1e-6)          # scalar
    B = EPS * smooth(np.clip(P / (p_B + 1e-6), 0, S0), SMOOTH_B_SIGMA)
    t = np.clip(1 - B / (A_inf + 1e-6), T_MIN, 1)
    return np.clip((S0 - B) / t, 0, None)


def theta_B_from_bg(S1, S2, bg):
    """Backscatter polarization orientation (one number, radians) = AoLP of the background."""
    return 0.5 * np.arctan2(S2[bg].mean(), S1[bg].mean())


def rotated_captures(S, th_B):
    """What the rotated sensor records: I(theta*) (backscatter darkest) and I(theta_B) (brightest)."""
    S0, S1, S2 = S
    deg = np.rad2deg(th_B)
    I_dark = pp.intensity_at(S0, S1, S2, deg + 90)
    I_bright = pp.intensity_at(S0, S1, S2, deg)
    return I_dark, I_bright


def method_B(I_dark):
    """Torsion eye, 1 channel: the image itself. Zero computation."""
    return I_dark


def method_C(I_dark, I_bright, bg):
    """Torsion + opponent pair, 2 channels: Schechner with two orthogonal images."""
    S0 = I_dark + I_bright                       # total intensity  (H, W)
    P = I_bright - I_dark                        # polarized part along backscatter axis (H, W)
    A_inf = water_brightness(S0, bg)             # scalar or (H, W)
    p_B = P[bg].mean() / (S0[bg].mean() + 1e-6)  # scalar
    B = EPS * smooth(np.clip(P / (p_B + 1e-6), 0, S0), SMOOTH_B_SIGMA)
    t = np.clip(1 - B / (A_inf + 1e-6), T_MIN, 1)
    return np.clip((S0 - B) / t, 0, None)


def run_methods(I4, S, bg):
    if DENOISE > 0:
        I4 = [smooth(I, DENOISE) for I in I4]
        S = pp.stokes_from_4(*I4)
    th_B = theta_B_from_bg(S[1], S[2], bg)
    I_dark, I_bright = rotated_captures(S, th_B)
    out, times = {"raw": S[0]}, {}
    t0 = time.perf_counter(); out["A"] = method_A(I4, bg); times["A"] = time.perf_counter() - t0
    t0 = time.perf_counter(); out["B"] = method_B(I_dark); times["B"] = time.perf_counter() - t0
    t0 = time.perf_counter(); out["C"] = method_C(I_dark, I_bright, bg); times["C"] = time.perf_counter() - t0
    return out, times, th_B


METHODS = ["raw", "B", "C", "A"]
LABELS = {"raw": "Raw (no polarizer)", "B": "B: torsion, 1 ch",
          "C": "C: torsion + opponent, 2 ch", "A": "A: DoFP per-pixel, 4 ch"}
COLORS = {"raw": "#888888", "B": "#e69f00", "C": "#009e73", "A": "#0072b2"}


# ==========================================================================================
# 1) check
# ==========================================================================================
def cmd_check(root):
    root = Path(root).expanduser()
    S = ul.list_samples(root)
    print(f"main_experiments images found: {len(S)}  (expected 203)")
    from collections import Counter
    print("by condition kind:", dict(Counter(x["kind"] for x in S)), "(expected clear 20, unmixed 44, ntu 139)")

    # Files are compressed TIFF, so size says nothing. Decode every file fully instead.
    bad = []
    for x in S:
        try:
            r = ul.load_raw(x["path"])
            if r.shape != (2048, 2448):
                bad.append((x["path"], f"shape {r.shape}"))
        except Exception as e:
            bad.append((x["path"], str(e)[:60]))
    print(f"files that fail to decode or have a wrong shape: {len(bad)}  (expected 0)")
    for p, why in bad:
        print("   ", p, "->", why)

    raw = ul.load_raw(S[0]["path"])
    print(f"\nraw image shape (H, W) = {raw.shape}, value range = [{raw.min():.3f}, {raw.max():.3f}]")
    I0, *_ = ul.load_angles(S[0]["path"])
    print(f"each angle image (H, W) = {I0.shape}")

    print("\nsaturation check (pixels at 0 or 255 break the Stokes maths):")
    for x in [y for y in S if y["kind"] == "clear"][:3] + [y for y in S if y["kind"] == "ntu"][:3]:
        r = np.round(ul.load_raw(x["path"]) * 255)
        print(f"   {Path(x['path']).name:55s} at 255: {100*np.mean(r >= 255):5.2f}%   at 0: {100*np.mean(r <= 0):5.2f}%")

    print("\nmosaic pairing check on the most turbid images (needs polarized light; "
          "smallest value = correct pairing, should be clearly smaller than the other two):")
    for x in sorted([y for y in S if y["kind"] == "ntu"], key=lambda y: -y["ntu"])[:3]:
        print("  ", Path(x["path"]).name)
        for k, v in ul.check_pairing(ul.load_raw(x["path"])).items():
            print(f"      {v:.4f}  {k}")

    print("\nscenes:")
    print(f"  {'S':>3} {'pol':5} {'target':40} {'dist':>4} {'clear':5}  NTU levels (light 0)   +unmixed +lightEnh")
    for sc in sorted({x["scene"] for x in S}):
        ss = scene_samples(S, sc)
        ntus = sorted(x["ntu"] for x in ss if x["kind"] == "ntu" and x["light"] == 0 and not x["repositioned"])
        clear = any(x["kind"] == "clear" for x in ss)
        nu = sum(x["kind"] == "unmixed" for x in ss)
        nl = sum(x["light"] > 0 for x in ss)
        print(f"  {sc:>3} {ss[0]['pol']:5} {ss[0]['target'][:40]:40} {ss[0]['distance_cm']:>4} {'yes' if clear else 'NO':5}  "
              f"{', '.join(f'{v:g}' for v in ntus):30} {nu:>3} {nl:>3}")
    print("\nScenes with clear='NO' cannot be scored with PSNR (use them only for pictures).")


# ==========================================================================================
# 2) preview
# ==========================================================================================
def cmd_preview(root, scene):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    S = ul.list_samples(root)
    ss = scene_samples(S, scene)
    ref = ul.clear_reference(S, ss[0])
    turbid = sorted([x for x in ss if x["kind"] == "ntu" and x["light"] == 0], key=lambda x: x["ntu"])
    first = ref or turbid[0]
    _, (S0r, _, _) = load_stokes(first["path"])
    show_list = [(first, S0r)]
    if turbid:
        mid = turbid[len(turbid) // 2]
        _, (S0t, _, _) = load_stokes(mid["path"])
        show_list.append((mid, S0t))

    auto = auto_bg_box(S0r)
    fig, axes = plt.subplots(1, len(show_list), figsize=(8 * len(show_list), 7))
    axes = np.atleast_1d(axes)
    for ax, (x, img) in zip(axes, show_list):
        ax.imshow(show(img), cmap="gray")
        ax.set_xticks(range(0, img.shape[1], 100)); ax.set_yticks(range(0, img.shape[0], 100))
        ax.grid(color="red", alpha=0.35, lw=0.6); ax.tick_params(labelsize=7)
        ax.set_title(f"S{scene:02d} {x['condition']}  (rows = y, cols = x)")
        for boxes, col, name in [(auto, "yellow", "auto bg"), (BG_BOXES.get(scene), "lime", "BG_BOXES"),
                                 (EVAL_BOXES.get(scene), "cyan", "EVAL_BOXES")]:
            for box in as_list(boxes) or []:
                r0, r1, c0, c1 = box
                ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec=col, lw=2))
                ax.text(c0, r0 - 8, name, color=col, fontsize=9)
    OUT.mkdir(exist_ok=True)
    p = OUT / f"preview_S{scene:02d}.png"
    fig.tight_layout(); fig.savefig(p, dpi=110); plt.close(fig)
    print(f"saved {p}")
    print(f"auto box (r0, r1, c0, c1) = {auto}")
    print("If it covers the target, pick a water-only area near the target and add to BG_BOXES:")
    print(f"    {scene}: (r0, r1, c0, c1),")
    print("And a box around the TARGET (used for PSNR/SSIM) in EVAL_BOXES:")
    print(f"    {scene}: (r0, r1, c0, c1),")


# ==========================================================================================
# 3) run
# ==========================================================================================
def fig_decode(path, scene):
    import matplotlib.pyplot as plt
    raw = ul.load_raw(path)
    I4 = ul.load_angles(path)
    S0, S1, S2 = pp.stokes_from_4(*I4)
    dolp, aolp, _ = pp.dolp_aolp(S0, S1, S2)
    H, W = raw.shape
    r, c = H // 2, W // 2
    zoom = raw[r:r + 8, c:c + 8]

    fig = plt.figure(figsize=(16, 7))
    gs = fig.add_gridspec(2, 5)
    ax = fig.add_subplot(gs[:, 0]); ax.imshow(zoom, cmap="gray", interpolation="nearest")
    ax.set_title(f"Raw DoFP mosaic\n(8x8 zoom of {H}x{W})"); ax.set_xticks([]); ax.set_yticks([])
    for k, (a, I) in enumerate(zip([0, 45, 90, 135], I4)):
        ax = fig.add_subplot(gs[k // 2, 1 + k % 2]); ax.imshow(show(I), cmap="gray")
        ax.set_title(f"I_{a}  ({I.shape[0]}x{I.shape[1]})"); ax.axis("off")
    for k, (img, title, cm) in enumerate([(show(S0), "S0 (intensity)", "gray"),
                                          (dolp, "DoLP", "viridis")]):
        ax = fig.add_subplot(gs[0, 3 + k]); im = ax.imshow(img, cmap=cm, vmin=0,
                                                          vmax=1 if title == "DoLP" else None)
        ax.set_title(title); ax.axis("off")
        if title == "DoLP":
            fig.colorbar(im, ax=ax, fraction=0.04)
    ax = fig.add_subplot(gs[1, 3:]); ax.imshow(pp.polar_hsv(dolp, aolp, S0))
    ax.set_title("AoLP (hue) x DoLP (saturation)"); ax.axis("off")
    fig.suptitle(f"S{scene:02d}: from one raw frame to polarization maps", fontsize=13)
    fig.tight_layout(); p = OUT / f"fig1_decode_S{scene:02d}.png"; fig.savefig(p, dpi=130); plt.close(fig)
    print("saved", p)


def fig_torsion(S, bg, th_B, scene, cond):
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    S0, S1, S2 = S
    thetas = np.arange(0, 181, 10)
    frames_raw = [pp.intensity_at(S0, S1, S2, t) for t in thetas]
    scale = np.percentile(np.stack(frames_raw), 99.5)       # SAME scale for all frames
    th_star = (np.rad2deg(th_B) + 90) % 180
    frames = []
    for t, f in zip(thetas, frames_raw):
        im = Image.fromarray((np.clip(f / scale, 0, 1) * 255).astype(np.uint8)).resize(
            (f.shape[1] // 3, f.shape[0] // 3))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 300, 24], fill=0)
        near = abs(((t - th_star + 90) % 180) - 90) < 5
        d.text((6, 6), f"sensor angle = {t:3d} deg" + ("   <- theta*" if near else ""), fill=255)
        frames.append(im.convert("P"))
    p = OUT / f"fig2_torsion_S{scene:02d}.gif"
    frames[0].save(p, save_all=True, append_images=frames[1:] + frames[-2:0:-1], duration=180, loop=0)
    print("saved", p)

    bg_curve = [f[bg].mean() for f in frames_raw]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(thetas, bg_curve, "o-", color="#0072b2", ms=3, label="backscatter (background mean)")
    ax.axvline(th_star, color="#009e73", ls="--", label=f"theta* = {th_star:.0f} deg (darkest)")
    ax.set_xlabel("sensor roll angle theta (deg)"); ax.set_ylabel("brightness")
    ax.set_title(f"S{scene:02d} {cond}: rotating the sensor"); ax.legend(fontsize=8)
    fig.tight_layout(); p = OUT / f"fig2_torsion_curve_S{scene:02d}.png"; fig.savefig(p, dpi=130); plt.close(fig)
    print("saved", p)


def display_common(imgs, gt, box=None, gamma=0.8):
    """Display only, ONE common scale for every image (fair, keeps the haze visible):
      1) each image gets the same brightness alignment to the clear reference as in the metrics
         (least-squares gain on the target region);
      2) all images, reference included, are divided by the SAME number: the 99.5th percentile
         of the reference's target region; then the same mild gamma for visibility.
    A per-image contrast stretch would itself 'dehaze' the raw image and hide the difference."""
    g = crop(gt, box)
    scale = np.percentile(g, 99.5) + 1e-6
    out = {}
    for k, im in imgs.items():
        if k != "clear":
            p = crop(im, box)
            im = im * (np.sum(p * g) / (np.sum(p * p) + 1e-12))
        out[k] = np.clip(im / scale, 0, 1) ** gamma
    return out


def fig_compare(outs, gt, scene, cond, metrics, ebox_draw=None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    cols = METHODS + (["clear"] if gt is not None else [])
    H, W = outs["raw"].shape
    if ebox_draw is not None:
        r0, r1, c0, c1 = ebox_draw
        zoom_label = "target region (cyan box)"
    else:
        r0, r1, c0, c1 = H // 2 - 150, H // 2 + 150, W // 2 - 150, W // 2 + 150
        zoom_label = "center crop"
    fig, axes = plt.subplots(2, len(cols), figsize=(3.6 * len(cols), 7.2),
                             gridspec_kw=dict(height_ratios=[1, 1.15]))
    shown = display_common({**{m: outs[m] for m in METHODS}, "clear": gt}, gt, ebox_draw)
    for j, m in enumerate(cols):
        img = shown[m]
        axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[1, j].imshow(img[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1)
        t = "Clear-water reference" if m == "clear" else LABELS[m]
        if m in metrics:
            t += f"\nPSNR {metrics[m]['psnr']:.1f} dB | SSIM {metrics[m]['ssim']:.2f}"
        axes[0, j].set_title(t, fontsize=9)
        if ebox_draw is not None:
            axes[0, j].add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="cyan", lw=1))
        for a in axes[:, j]:
            a.set_xticks([]); a.set_yticks([])
    axes[1, 0].set_ylabel(zoom_label, fontsize=9)
    fig.suptitle(f"S{scene:02d}, {cond}   (t_min={T_MIN}, eps={EPS}, denoise={DENOISE}; "
                 f"display: one common scale for all)", fontsize=11)
    fig.tight_layout(); p = OUT / f"fig3_compare_S{scene:02d}.png"; fig.savefig(p, dpi=130); plt.close(fig)
    print("saved", p)


def fig_curve(rows, scene):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for m in METHODS:
        rr = sorted([r for r in rows if r["method"] == m], key=lambda r: r["ntu"])
        x = [r["ntu"] for r in rr]
        style = dict(color=COLORS[m], label=LABELS[m], marker="o", ms=4)
        if m == "C":
            style.update(lw=4, alpha=0.6)                 # thick, behind
        elif m == "A":
            style.update(lw=1.5, ls="--", ms=3)           # dashed on top -> both visible
        axes[0].plot(x, [r["psnr"] for r in rr], **style)
        axes[1].plot(x, [r["ssim"] for r in rr], **style)
    axes[0].set_ylabel("PSNR vs clear water (dB)"); axes[1].set_ylabel("SSIM vs clear water")
    for a in axes:
        a.set_xlabel("turbidity (NTU)"); a.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"S{scene:02d}: restoration quality vs turbidity (gain-matched)")
    fig.tight_layout(); p = OUT / f"fig4_psnr_ntu_S{scene:02d}.png"; fig.savefig(p, dpi=130); plt.close(fig)
    print("saved", p)


def crop(x, box):
    return x if box is None else x[box[0]:box[1], box[2]:box[3]]


def score(img, gt, ebox=None):
    img, gt = crop(img, ebox), crop(gt, ebox)
    g = pp.match_gain(img, gt)
    return dict(psnr=pp.psnr(g, gt), ssim=pp.ssim(g, gt), contrast=pp.rms_contrast(show(img, gt)))


def evaluate_scene(S, scene, verbose=True):
    """Metrics for every scored condition of a scene. Returns rows, times, extra info."""
    ss = scene_samples(S, scene)
    ref = ul.clear_reference(S, ss[0])
    if ref is None:
        return None
    _, (gt, _, _) = load_stokes(ref["path"])
    box = get_box(scene, gt)
    bg = box_mask(gt.shape, box)
    ebox = EVAL_BOXES.get(scene)
    if ebox is None and verbose:
        print("  WARNING: no EVAL_BOXES entry, scoring the whole frame (background counts too)")
    rows, times_all = [], []
    for x in sorted([x for x in ss if x["kind"] == "ntu" and x["light"] == 0 and not x["repositioned"]],
                    key=lambda x: x["ntu"]):
        I4, Sx = load_stokes(x["path"])
        outs, times, th_B = run_methods(I4, Sx, bg)
        times_all.append(times)
        for m in METHODS:
            rows.append(dict(scene=scene, pol=x["pol"], condition=x["condition"], ntu=x["ntu"],
                             method=m, **score(outs[m], gt, ebox)))
        if verbose:
            print(f"  {x['condition']:12s} theta*={(np.rad2deg(th_B)+90)%180:5.1f} deg  " +
                  "  ".join(f"{m}:{rows[-4 + k]['psnr']:5.1f}dB/{rows[-4 + k]['ssim']:.2f}" for k, m in enumerate(METHODS)))
    return dict(rows=rows, times=times_all, gt=gt, bg=bg, box=box, ebox=ebox, ref=ref, samples=ss)


def cmd_run(root, scene, ntu_target):
    OUT.mkdir(exist_ok=True)
    S = ul.list_samples(root)
    print(f"evaluating scene S{scene:02d} ...")
    ev = evaluate_scene(S, scene)
    if ev is None:
        raise SystemExit("this scene has no clear-water reference; choose another scene")
    print(f"background box used: {ev['box']}" + ("" if scene in BG_BOXES else "  (AUTO - check preview!)"))

    with open(OUT / f"metrics_S{scene:02d}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ev["rows"][0].keys()))
        w.writeheader(); w.writerows(ev["rows"])
    print("saved", OUT / f"metrics_S{scene:02d}.csv")

    turbid = sorted({r["ntu"] for r in ev["rows"]})
    chosen_ntu = min(turbid, key=lambda v: abs(v - ntu_target))
    x = [s for s in ev["samples"] if s["kind"] == "ntu" and s["ntu"] == chosen_ntu and s["light"] == 0][0]
    I4, Sx = load_stokes(x["path"])
    outs, _, th_B = run_methods(I4, Sx, ev["bg"])
    metrics = {m: score(outs[m], ev["gt"], ev["ebox"]) for m in METHODS}

    fig_decode(x["path"], scene)
    fig_torsion(Sx, ev["bg"], th_B, scene, x["condition"])
    fig_compare(outs, ev["gt"], scene, x["condition"], metrics, ev["ebox"])
    fig_curve(ev["rows"], scene)

    t = {m: 1000 * np.median([d[m] for d in ev["times"]]) for m in ["A", "B", "C"]}
    H, W = ev["gt"].shape
    table = (
        "| Method | Channels / pixel | Per-pixel operations | Resolution (real sensor) | Runtime / frame (ms, this laptop) |\n"
        "|---|---|---|---|---|\n"
        f"| A: DoFP per-pixel | 4 | Stokes, sqrt, Schechner | {H}x{W} (mosaic halves it) | {t['A']:.1f} |\n"
        f"| B: torsion | 1 | none | {2*H}x{2*W} (no mosaic) | {t['B']:.2f} |\n"
        f"| C: torsion + opponent | 2 | add, subtract, divide | {2*H}x{2*W} (no mosaic) | {t['C']:.1f} |\n"
        "\nB and C runtimes exclude the rotation itself (mechanical, done by the servo).\n"
    )
    (OUT / "cost_table.md").write_text(table)
    print("saved", OUT / "cost_table.md"); print(table)


# ==========================================================================================
# 4) summary over all scenes
# ==========================================================================================
def cmd_sweep(root, scene):
    """Try several (t_min, eps, denoise) settings on one scene; print mean PSNR / SSIM over all
    scored turbidity levels, and in how many levels each method beats raw on BOTH metrics."""
    global T_MIN, EPS, DENOISE
    S = ul.list_samples(root)
    ss = scene_samples(S, scene)
    ref = ul.clear_reference(S, ss[0])
    if ref is None:
        raise SystemExit("no clear reference for this scene")
    _, (gt, _, _) = load_stokes(ref["path"])
    bg = box_mask(gt.shape, get_box(scene, gt))
    ebox = EVAL_BOXES.get(scene)
    conds = sorted([x for x in ss if x["kind"] == "ntu" and x["light"] == 0 and not x["repositioned"]],
                   key=lambda x: x["ntu"])
    print(f"S{scene:02d}: loading {len(conds)} turbidity levels ...")
    data = [[I.astype(np.float32) for I in ul.load_angles(x["path"])] for x in conds]
    grid = [(tm, ep, dn) for dn in (0.0, 1.0, 2.0) for tm in (0.1, 0.2, 0.3) for ep in (1.0, 0.9, 0.8)]
    results = []
    print(f"{'t_min':>5} {'eps':>4} {'dnz':>4} | " + " | ".join(f"{m:>3} PSNR  SSIM" for m in METHODS)
          + " | C wins / A wins (both metrics > raw)")
    for tm, ep, dn in grid:
        T_MIN, EPS, DENOISE = tm, ep, dn
        agg = {m: [] for m in METHODS}
        for I4 in data:
            I4d = [I.astype(np.float64) for I in I4]
            outs, _, _ = run_methods(I4d, pp.stokes_from_4(*I4d), bg)
            for m in METHODS:
                agg[m].append(score(outs[m], gt, ebox))
        mean = {m: (np.mean([r["psnr"] for r in agg[m]]), np.mean([r["ssim"] for r in agg[m]])) for m in METHODS}
        wins = {m: sum(a["psnr"] > r["psnr"] and a["ssim"] > r["ssim"] for a, r in zip(agg[m], agg["raw"]))
                for m in ["C", "A"]}
        results.append(((tm, ep, dn), mean, wins))
        print(f"{tm:5.1f} {ep:4.1f} {dn:4.1f} | " + " | ".join(f"{mean[m][0]:8.2f} {mean[m][1]:5.3f}" for m in METHODS)
              + f" | {wins['C']:2d} / {wins['A']:2d}  of {len(conds)}")
    best = max(results, key=lambda r: (r[2]["C"], round(r[1]["C"][1], 3), r[1]["C"][0]))   # wins, then SSIM, then PSNR
    (tm, ep, dn), mean, wins = best
    print(f"\nsuggested setting for S{scene:02d}: --tmin {tm} --eps {ep} --denoise {dn}"
          f"  (C beats raw on both metrics in {wins['C']}/{len(conds)} levels)")


def cmd_summary(root):
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    S = ul.list_samples(root)
    all_rows = []
    for sc in sorted({x["scene"] for x in S}):
        print(f"S{sc:02d}")
        ev = evaluate_scene(S, sc, verbose=False)
        if ev is None:
            print("   no clear reference, skipped"); continue
        all_rows += ev["rows"]
    with open(OUT / "metrics_all.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)

    # PSNR gain over raw, per (scene, condition), averaged per polarization type
    key = lambda r: (r["scene"], r["condition"])
    raw = {key(r): r["psnr"] for r in all_rows if r["method"] == "raw"}
    pols = ["LPol", "MPol", "HPol"]
    gains = {m: [np.mean([r["psnr"] - raw[key(r)] for r in all_rows if r["method"] == m and r["pol"] == p] or [np.nan])
                 for p in pols] for m in ["B", "C", "A"]}
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(len(pols))
    for k, m in enumerate(["B", "C", "A"]):
        ax.bar(xs + (k - 1) * 0.26, gains[m], 0.26, color=COLORS[m], label=LABELS[m])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(["low-polarization\ntargets", "mixed", "high-polarization\ntargets"])
    ax.set_ylabel("mean PSNR gain over raw (dB)"); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Where polarization descattering helps (all scenes, all NTU)")
    fig.tight_layout(); p = OUT / "fig5_by_poltype.png"; fig.savefig(p, dpi=130); plt.close(fig)
    print("saved", p, "and", OUT / "metrics_all.csv")


# ==========================================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "preview", "run", "sweep", "summary"])
    ap.add_argument("--root", default="~/polar_data/UMPD")
    ap.add_argument("--scene", type=int, default=2)
    ap.add_argument("--ntu", type=float, default=30.0, help="turbidity for the comparison figure")
    ap.add_argument("--tmin", type=float, default=None, help="floor on transmission t (default 0.1)")
    ap.add_argument("--eps", type=float, default=None, help="fraction of backscatter removed (default 1.0)")
    ap.add_argument("--denoise", type=float, default=None, help="Gaussian sigma on angle images (default 0)")
    a = ap.parse_args()
    if a.tmin is not None:
        T_MIN = a.tmin
    if a.eps is not None:
        EPS = a.eps
    if a.denoise is not None:
        DENOISE = a.denoise
    root = str(Path(a.root).expanduser())
    if a.cmd == "check":
        cmd_check(root)
    elif a.cmd == "preview":
        cmd_preview(root, a.scene)
    elif a.cmd == "run":
        cmd_run(root, a.scene, a.ntu)
    elif a.cmd == "sweep":
        cmd_sweep(root, a.scene)
    else:
        cmd_summary(root)
