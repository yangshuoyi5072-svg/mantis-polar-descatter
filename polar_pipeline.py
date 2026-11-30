"""
Polarization pipeline: 4 angle images -> Stokes -> DoLP / AoLP -> glare / backscatter removal -> evaluation.

Works with any dataset that gives the four polarizer-angle images (0, 45, 90, 135 deg),
grayscale (H, W) or colour (H, W, 3). Only needs numpy (+ scikit-image for SSIM, matplotlib for plots).

Shapes used everywhere below:
    I      : (N_angles, H, W) or (N_angles, H, W, C)  one intensity image per polarizer angle
    S0,S1,S2 : (H, W) or (H, W, C)                    Stokes maps, one value per pixel (per channel)
    dolp   : same shape as S0, values in [0, 1]
    aolp   : same shape as S0, radians in [-pi/2, pi/2)

Authors: Freyja Feeney, YANG Shuoyi
"""

import numpy as np

EPS = 1e-6


# ----------------------------------------------------------------------------------------
# 0. Loading helpers
# ----------------------------------------------------------------------------------------
def to_float(img, gamma=None):
    """uint8/uint16 -> float in [0, 1]. If the images are gamma-encoded (e.g. sRGB PNG for display),
    pass gamma=2.2 to go back to linear intensity. Stokes maths is only valid on LINEAR intensity."""
    img = np.asarray(img)
    if img.dtype == np.uint8:
        img = img.astype(np.float64) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float64) / 65535.0
    else:
        img = img.astype(np.float64)
    if gamma is not None:
        img = np.clip(img, 0, 1) ** gamma
    return img


def split_mosaic(raw, pattern=((90, 45), (135, 0))):
    """Raw division-of-focal-plane image (H, W), one polarizer per pixel in a repeating 2x2 block,
    -> dict {angle: (H/2, W/2) image}. Default pattern = Sony IMX250MZR layout:
        [90  45]
        [135  0]
    Check your camera's datasheet. (Simple sub-sampling, no interpolation.)"""
    out = {}
    for r in range(2):
        for c in range(2):
            out[pattern[r][c]] = raw[r::2, c::2]
    return out


# ----------------------------------------------------------------------------------------
# 1. Stokes parameters
# ----------------------------------------------------------------------------------------
def stokes_from_4(I0, I45, I90, I135):
    """Standard formulas for the 4 angles. Each input (H, W) or (H, W, C)."""
    S0 = 0.5 * (I0 + I45 + I90 + I135)   # total intensity (uses all 4 -> less noise than I0+I90)
    S1 = I0 - I90                        # horizontal vs vertical
    S2 = I45 - I135                      # +45 vs -45
    return S0, S1, S2


def stokes_least_squares(I, angles_deg):
    """General version for ANY set of >= 3 angles (useful for the sensor co-design experiment:
    4 angles vs 3 angles). Malus: I_theta = 0.5 * (S0 + S1 cos 2theta + S2 sin 2theta).
    I: (N, ...)  -> S0, S1, S2 each (...)"""
    th = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    A = 0.5 * np.stack([np.ones_like(th), np.cos(2 * th), np.sin(2 * th)], axis=1)  # (N, 3)
    A_pinv = np.linalg.pinv(A)                                                      # (3, N)
    S = np.tensordot(A_pinv, I, axes=(1, 0))                                         # (3, ...)
    return S[0], S[1], S[2]


def dolp_aolp(S0, S1, S2):
    """DoLP in [0,1]: fraction of the light that is linearly polarized.
    AoLP in radians [-pi/2, pi/2): orientation of that polarization."""
    P = np.sqrt(S1 ** 2 + S2 ** 2)              # polarized intensity
    dolp = np.clip(P / (S0 + EPS), 0.0, 1.0)
    aolp = 0.5 * np.arctan2(S2, S1)
    return dolp, aolp, P


def intensity_at(S0, S1, S2, theta_deg):
    """What a polarizer at angle theta would see (Malus). Used to synthesize angle images."""
    t = np.deg2rad(theta_deg)
    return 0.5 * (S0 + S1 * np.cos(2 * t) + S2 * np.sin(2 * t))


# ----------------------------------------------------------------------------------------
# 2. Glare / backscatter removal
# ----------------------------------------------------------------------------------------
def remove_polarized_component(S0, P):
    """Method A (simplest, "virtual polarizer at best angle").
    I_max = (S0 + P)/2, I_min = (S0 - P)/2. The unpolarized part U = S0 - P = 2*I_min keeps the
    diffuse light and drops the polarized glare (surface reflection or polarized backscatter).
    Returned at the same brightness scale as S0."""
    return np.clip(S0 - P, 0, None)


def estimate_backscatter_params(S0, S1, S2, bg_mask):
    """From a background region (pure water, no object):
        A_inf : scalar per channel, brightness of water at 'infinite' distance
        p_B   : scalar per channel, DoLP of the backscatter
        th_B  : scalar per channel, AoLP of the backscatter (radians)
    bg_mask: (H, W) bool. E.g. the complement of the dataset's foreground mask, or a hand-drawn box."""
    sel = lambda X: X[bg_mask]                       # (N_bg,) or (N_bg, C)
    A_inf = sel(S0).mean(axis=0)
    s1, s2 = sel(S1).mean(axis=0), sel(S2).mean(axis=0)
    p_B = np.sqrt(s1 ** 2 + s2 ** 2) / (A_inf + EPS)
    th_B = 0.5 * np.arctan2(s2, s1)
    return A_inf, p_B, th_B


def descatter_schechner(S0, S1, S2, A_inf, p_B, th_B=None, t_min=0.1):
    """Method B: Schechner & Karpel underwater descattering (passive polarization).
    Model:  S0 = J * t + B,   with   B = A_inf * (1 - t)     (B = backscatter, t = transmission)
    Assumption: object light is ~unpolarized, backscatter has DoLP p_B
        -> polarized intensity P comes only from B:  B = P / p_B
    If th_B is given, only the polarization ALONG the backscatter orientation is counted
    (more robust when the object itself is a bit polarized).
    Returns J (recovered scene), B (backscatter map), t (transmission map), all shape of S0."""
    if th_B is None:
        P_B = np.sqrt(S1 ** 2 + S2 ** 2)
    else:
        P_B = S1 * np.cos(2 * th_B) + S2 * np.sin(2 * th_B)   # projection on backscatter axis
        P_B = np.clip(P_B, 0, None)
    B = np.clip(P_B / (p_B + EPS), 0, S0)
    t = np.clip(1.0 - B / (A_inf + EPS), t_min, 1.0)
    J = (S0 - B) / t
    return np.clip(J, 0, None), B, t


# ----------------------------------------------------------------------------------------
# 3. Evaluation
# ----------------------------------------------------------------------------------------
def match_gain(pred, gt):
    """Least-squares global gain so brightness differences don't dominate PSNR.
    Report metrics both with and without it (say which in the slides)."""
    a = np.sum(pred * gt) / (np.sum(pred * pred) + EPS)
    return a * pred


def psnr(pred, gt, data_range=1.0):
    mse = np.mean((np.clip(pred, 0, data_range) - gt) ** 2)
    return 10 * np.log10(data_range ** 2 / (mse + 1e-12))


def ssim(pred, gt, data_range=1.0):
    from skimage.metrics import structural_similarity
    ch = -1 if pred.ndim == 3 else None
    return structural_similarity(np.clip(pred, 0, data_range), gt,
                                 data_range=data_range, channel_axis=ch)


def rms_contrast(img):
    """No-reference: std of luminance. Higher = less hazy. Use when there is no ground truth."""
    lum = img.mean(axis=-1) if img.ndim == 3 else img
    return float(lum.std())


def uciqe(rgb):
    """No-reference underwater colour quality (Yang & Sowmya 2015). rgb: (H, W, 3) in [0, 1].
    0.4680 * chroma std + 0.2745 * luminance contrast + 0.2576 * mean saturation."""
    from skimage.color import rgb2lab
    lab = rgb2lab(np.clip(rgb, 0, 1))
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std()
    con_l = np.percentile(L, 99) - np.percentile(L, 1)
    sat = chroma / (np.sqrt(chroma ** 2 + L ** 2) + EPS)
    return float(0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * sat.mean())


# ----------------------------------------------------------------------------------------
# 4. Visualisation
# ----------------------------------------------------------------------------------------
def polar_hsv(dolp, aolp, S0=None):
    """Standard polarization picture: hue = AoLP, saturation = DoLP, value = intensity.
    Inputs (H, W) (take one channel or the mean for colour). Output (H, W, 3) RGB."""
    from matplotlib.colors import hsv_to_rgb
    h = (aolp + np.pi / 2) / np.pi
    s = np.clip(dolp / max(np.percentile(dolp, 99), EPS), 0, 1)
    v = np.ones_like(dolp) if S0 is None else np.clip(S0 / max(np.percentile(S0, 99), EPS), 0, 1)
    return hsv_to_rgb(np.stack([h, s, v], axis=-1))


# ----------------------------------------------------------------------------------------
# 5. Full pipeline for one sample
# ----------------------------------------------------------------------------------------
def run_one(I0, I45, I90, I135, bg_mask, gt=None):
    S0, S1, S2 = stokes_from_4(I0, I45, I90, I135)
    dolp, aolp, P = dolp_aolp(S0, S1, S2)

    out = {"S0": S0, "dolp": dolp, "aolp": aolp}
    out["unpolarized"] = remove_polarized_component(S0, P)
    A_inf, p_B, th_B = estimate_backscatter_params(S0, S1, S2, bg_mask)
    out["schechner"], out["B"], out["t"] = descatter_schechner(S0, S1, S2, A_inf, p_B)
    out["schechner_aolp"], _, _ = descatter_schechner(S0, S1, S2, A_inf, p_B, th_B)
    out["params"] = dict(A_inf=A_inf, p_B=p_B, th_B=th_B)

    if gt is not None:
        rows = {}
        for name in ["S0", "unpolarized", "schechner", "schechner_aolp"]:
            pred = out[name]
            rows[name] = dict(psnr=psnr(pred, gt), psnr_gain=psnr(match_gain(pred, gt), gt),
                              ssim=ssim(match_gain(pred, gt), gt), contrast=rms_contrast(pred))
        out["metrics"] = rows
    return out


# ----------------------------------------------------------------------------------------
# 6. Self-test on synthetic data (no dataset needed): checks the code recovers a known scene
# ----------------------------------------------------------------------------------------
def make_synthetic(H=128, W=128, A_inf=0.8, p_B=0.4, th_B_deg=0.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W] / H
    J = 0.25 + 0.5 * (np.sin(12 * xx) * np.cos(9 * yy) > 0)          # clear scene (checkerboard-ish)
    obj = (xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.12                      # object in the middle
    t = np.where(obj, 0.35, 0.0)                                        # background: t=0 (pure water)
    J = np.where(obj, J, 0.0)
    B = A_inf * (1 - t)                                                  # backscatter (H, W)
    th = np.deg2rad(th_B_deg)
    S0 = J * t + B
    S1 = p_B * B * np.cos(2 * th)                                        # only backscatter polarized
    S2 = p_B * B * np.sin(2 * th)
    I = [intensity_at(S0, S1, S2, a) + rng.normal(0, 0.003, (H, W)) for a in (0, 45, 90, 135)]
    gt = np.where(obj, J, 0.0)
    return I, gt, obj


if __name__ == "__main__":
    (I0, I45, I90, I135), gt, obj = make_synthetic()
    out = run_one(I0, I45, I90, I135, bg_mask=~obj)
    print("estimated params:", {k: np.round(v, 3) for k, v in out["params"].items()},
          "(true A_inf=0.8, p_B=0.4, th_B=0)")
    for name in ["S0", "unpolarized", "schechner", "schechner_aolp"]:
        pred = out[name][obj]
        print(f"{name:15s} PSNR on object = {psnr(pred, gt[obj]):6.2f} dB")
    # least-squares Stokes with only 3 angles gives the same answer (co-design check)
    S = stokes_least_squares(np.stack([I0, I45, I90]), [0, 45, 90])
    print("3-angle vs 4-angle S1 max diff:", float(np.abs(S[1] - (I0 - I90)).max()))
