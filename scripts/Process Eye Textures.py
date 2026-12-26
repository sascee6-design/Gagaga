from collections import deque

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage


def remove_outer_background_smooth(
    im: Image.Image,
    bg_thresh: int = 232,
    feather_px: float = 1.6,
    defringe: bool = True,
) -> Image.Image:
    """Flood-fills from borders to remove outer white background with smooth
    anti-aliased alpha feathering and white-halo color decontamination."""
    rgba = im.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    h, w = arr.shape[:2]

    rgb = arr[:, :, :3]
    is_near_white = (
        (rgb[:, :, 0] >= bg_thresh)
        & (rgb[:, :, 1] >= bg_thresh)
        & (rgb[:, :, 2] >= bg_thresh)
    )

    bg = np.zeros((h, w), dtype=bool)
    queue = deque()

    for x in range(w):
        if is_near_white[0, x] and not bg[0, x]:
            queue.append((0, x))
            bg[0, x] = True
        if is_near_white[h - 1, x] and not bg[h - 1, x]:
            queue.append((h - 1, x))
            bg[h - 1, x] = True
    for y in range(h):
        if is_near_white[y, 0] and not bg[y, 0]:
            queue.append((y, 0))
            bg[y, 0] = True
        if is_near_white[y, w - 1] and not bg[y, w - 1]:
            queue.append((y, w - 1))
            bg[y, w - 1] = True

    while queue:
        cy, cx = queue.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w:
                if not bg[ny, nx] and is_near_white[ny, nx]:
                    bg[ny, nx] = True
                    queue.append((ny, nx))

    fg = ~bg
    # Smooth anti-aliased edge ramp using distance inside the foreground
    dist_in = ndimage.distance_transform_edt(fg)
    # Slight 0.6 px inset strips remaining 1-pixel jagged white fringe
    alpha = np.clip((dist_in - 0.6) / max(feather_px, 1e-3), 0.0, 1.0)

    # Extra softening of very bright fringe pixels touching the background
    if defringe:
        touch_band = (dist_in > 0.0) & (dist_in <= 3.0)
        luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        sat = rgb.max(axis=2) - rgb.min(axis=2)
        white_spill = np.clip((luma - 210.0) / 45.0, 0.0, 1.0) * np.clip(1.0 - sat / 35.0, 0.0, 1.0)
        # Attenuate bright neutral pixels right on the outer silhouette edge
        alpha = np.where(touch_band, alpha * (1.0 - 0.65 * white_spill), alpha)

        # Color decontamination: remove white background contribution from semi-transparent pixels
        safe_a = np.maximum(alpha, 0.08)[:, :, None]
        semi = (alpha > 0.0) & (alpha < 0.99)
        defringed = (rgb - (1.0 - alpha[:, :, None]) * 255.0) / safe_a
        rgb = np.where(semi[:, :, None], np.clip(defringed, 0.0, 255.0), rgb)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    out[:, :, 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def refine_closed_eye(im: Image.Image) -> Image.Image:
    """Clean, gently thicken and soften the closed-eye lash arc for smooth blinking."""
    clean = remove_outer_background_smooth(im, bg_thresh=232, feather_px=1.8, defringe=True)
    arr = np.array(clean, dtype=np.float32)
    alpha = arr[:, :, 3] / 255.0
    # Slight dilation + soft Gaussian smoothing gives a confident, continuous lash line
    dilated = ndimage.maximum_filter(alpha, size=3)
    smooth_a = ndimage.gaussian_filter(dilated * 0.85 + alpha * 0.15, sigma=0.7)
    arr[:, :, 3] = np.clip(smooth_a * 255.0, 0.0, 255.0)
    # Darken slightly toward warm espresso-charcoal for clean readability over porcelain skin
    fg = arr[:, :, 3] > 8
    arr[fg, :3] = arr[fg, :3] * 0.72
    return Image.fromarray(arr.astype(np.uint8), mode="RGBA")


def main() -> None:
    master = Image.open("textures/anime_eye_master.png")

    # 1. Front View Open Eye (Character Right / Viewer Left, -X)
    crop_open_l = master.crop((15, 15, 385, 245))
    clean_open_l = remove_outer_background_smooth(
        crop_open_l, bg_thresh=232, feather_px=1.6, defringe=True
    )
    clean_open_l.save("textures/eye_open_L.png", compress_level=0)

    # 2. Front View Open Eye (Character Left / Viewer Right, +X): exact mirror symmetry
    clean_open_r = ImageOps.mirror(clean_open_l)
    clean_open_r.save("textures/eye_open_R.png", compress_level=0)

    # 3. Closed Eye: refined continuous arc
    crop_closed = master.crop((890, 380, 1260, 520))
    clean_closed = refine_closed_eye(crop_closed)
    clean_closed.save("textures/eye_closed.png", compress_level=0)

    print("Saved lossless anti-aliased, defringed eye textures (compress_level=0)!")


if __name__ == "__main__":
    main()