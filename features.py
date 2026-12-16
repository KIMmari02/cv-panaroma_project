import numpy as np


def gaussian_kernel_1d(sigma):
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / np.sum(k)


def gaussian_blur_np(img, sigma):
    """Separable 1D Gaussian convolution implemented purely in NumPy."""
    if sigma <= 0.05:
        return img.astype(np.float64, copy=True)
    k = gaussian_kernel_1d(sigma)
    r = len(k) // 2
    img_f = img.astype(np.float64)

    # Horizontal convolution
    pad_x = np.pad(img_f, ((0, 0), (r, r)), mode="reflect")
    temp = np.zeros_like(img_f)
    for idx, w in enumerate(k):
        temp += w * pad_x[:, idx:idx + img_f.shape[1]]

    # Vertical convolution
    pad_y = np.pad(temp, ((r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(img_f)
    for idx, w in enumerate(k):
        out += w * pad_y[idx:idx + img_f.shape[0], :]
    return out


def compute_gradients(img):
    """Central difference gradients Ix, Iy."""
    img_f = img.astype(np.float64)
    ix = np.zeros_like(img_f)
    iy = np.zeros_like(img_f)
    ix[:, 1:-1] = 0.5 * (img_f[:, 2:] - img_f[:, :-2])
    iy[1:-1, :] = 0.5 * (img_f[2:, :] - img_f[:-2, :])
    return ix, iy


def detect_harris(gray, sigma=1.5, k=0.04, thresh_rel=0.01, nms_radius=4, max_points=1500):
    """
    Single-scale Harris corner detector.
    Returns keypoints array of shape (N, 4): [x, y, sigma, octave]
    """
    smooth = gaussian_blur_np(gray, 1.0)
    ix, iy = compute_gradients(smooth)

    sxx = gaussian_blur_np(ix * ix, sigma)
    syy = gaussian_blur_np(iy * iy, sigma)
    sxy = gaussian_blur_np(ix * iy, sigma)

    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    R = det - k * (trace ** 2)

    # Border margin & threshold
    border = 16
    R[:border, :] = 0
    R[-border:, :] = 0
    R[:, :border] = 0
    R[:, -border:] = 0

    thresh = thresh_rel * np.max(R)
    if thresh <= 0:
        return np.zeros((0, 4), dtype=np.float64)

    # Non-maximum suppression via local window max
    h, w = R.shape
    ys, xs = np.where(R > thresh)
    if len(xs) == 0:
        return np.zeros((0, 4), dtype=np.float64)

    # Sort candidates by response descending and suppress neighbors
    order = np.argsort(R[ys, xs])[::-1]
    ys, xs = ys[order], xs[order]
    suppressed = np.zeros((h, w), dtype=bool)
    kpts = []
    for x, y in zip(xs, ys):
        if suppressed[y, x]:
            continue
        kpts.append([float(x), float(y), float(sigma), 0.0])
        y0, y1 = max(0, y - nms_radius), min(h, y + nms_radius + 1)
        x0, x1 = max(0, x - nms_radius), min(w, x + nms_radius + 1)
        suppressed[y0:y1, x0:x1] = True
        if len(kpts) >= max_points:
            break

    return np.array(kpts, dtype=np.float64) if kpts else np.zeros((0, 4), dtype=np.float64)


def detect_sift(gray, num_octaves=3, s=3, sigma0=1.6, contrast_thresh=0.022, edge_ratio=10.0, max_points=2500):
    """
    SIFT key-point detector using Gaussian scale space, DoG, and 26-neighbor 3D extrema.
    Returns keypoints array of shape (N, 4): [x, y, effective_sigma, octave]
    """
    img = gray.astype(np.float64) / 255.0
    k = 2.0 ** (1.0 / s)
    num_scales = s + 3  # s+3 blurred images -> s+2 DoG images per octave

    # Precompute incremental sigmas within an octave
    sigmas = [sigma0 * (k ** i) for i in range(num_scales)]
    inc_sigmas = [sigma0] + [np.sqrt(sigmas[i] ** 2 - sigmas[i - 1] ** 2) for i in range(1, num_scales)]

    gauss_pyr = []
    dog_pyr = []
    base = gaussian_blur_np(img, sigma0)

    for o in range(num_octaves):
        octave_imgs = [base]
        for i in range(1, num_scales):
            octave_imgs.append(gaussian_blur_np(octave_imgs[-1], inc_sigmas[i]))
        gauss_pyr.append(octave_imgs)

        dogs = [octave_imgs[i + 1] - octave_imgs[i] for i in range(num_scales - 1)]
        dog_pyr.append(np.stack(dogs, axis=0))  # (s+2, H_o, W_o)

        # Next octave base is the image with sigma = 2*sigma0 (index s), downsampled by 2
        base = octave_imgs[s][::2, ::2]
        if min(base.shape) < 32:
            break

    kpts = []
    r_thresh = ((edge_ratio + 1.0) ** 2) / edge_ratio

    for o, dog in enumerate(dog_pyr):
        n_dog, h, w = dog.shape
        scale_mult = 2.0 ** o
        border = 12
        if h <= 2 * border or w <= 2 * border:
            continue

        for sc in range(1, n_dog - 1):
            center = dog[sc, border:-border, border:-border]
            mask = np.abs(center) >= contrast_thresh
            if not np.any(mask):
                continue

            # Compare with all 26 neighbors in 3x3x3 neighborhood
            is_max = mask.copy()
            is_min = mask.copy()
            for ds in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if ds == 0 and dy == 0 and dx == 0:
                            continue
                        nb = dog[sc + ds, border + dy:h - border + dy, border + dx:w - border + dx]
                        is_max &= (center > nb)
                        is_min &= (center < nb)

            extrema_y, extrema_x = np.where(is_max | is_min)
            extrema_y += border
            extrema_x += border

            # Hessian edge response check on current DoG slice
            d_slice = dog[sc]
            for y, x in zip(extrema_y, extrema_x):
                dxx = d_slice[y, x + 1] + d_slice[y, x - 1] - 2.0 * d_slice[y, x]
                dyy = d_slice[y + 1, x] + d_slice[y - 1, x] - 2.0 * d_slice[y, x]
                dxy = 0.25 * (d_slice[y + 1, x + 1] - d_slice[y + 1, x - 1]
                              - d_slice[y - 1, x + 1] + d_slice[y - 1, x - 1])
                det_h = dxx * dyy - dxy * dxy
                tr_h = dxx + dyy
                if det_h <= 0 or (tr_h * tr_h) / det_h >= r_thresh:
                    continue

                eff_sigma = sigmas[sc] * scale_mult
                resp = abs(d_slice[y, x])
                kpts.append([x * scale_mult, y * scale_mult, eff_sigma, float(o), resp])

    if not kpts:
        return np.zeros((0, 4), dtype=np.float64), gauss_pyr

    kpts = np.array(kpts, dtype=np.float64)
    # Keep strongest keypoints up to max_points
    order = np.argsort(kpts[:, 4])[::-1][:max_points]
    return kpts[order, :4], gauss_pyr


def _bilinear_sample(img, x, y):
    """Vectorized bilinear interpolation at float coordinates (x, y)."""
    h, w = img.shape
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    dx = np.clip(x - x0, 0.0, 1.0)
    dy = np.clip(y - y0, 0.0, 1.0)
    return (
        img[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + img[y0, x0 + 1] * dx * (1.0 - dy)
        + img[y0 + 1, x0] * (1.0 - dx) * dy
        + img[y0 + 1, x0 + 1] * dx * dy
    )


def describe_sift(
    gray,
    keypoints,
    use_scale_pyramid=True,
    gaussian_weight=True,
    clip_val=0.2,
    rootsift=False,
    multi_orientation=False,
):
    """
    SIFT 128-D descriptor (lecture baseline + toggles for E1b ablation study).
    - Lecture baseline: use_scale_pyramid=False, gaussian_weight=False, clip_val=None, rootsift=False
    - Improved SIFT: scale-adaptive blur, Gaussian spatial weighting, 0.2 clipping + re-norm, RootSIFT
    Returns:
      valid_xy: (M, 2) array of (x, y) coordinates
      descriptors: (M, 128) float32 array
    """
    if len(keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 128), dtype=np.float32)

    img = gray.astype(np.float64) / 255.0
    h, w = img.shape

    # Precompute blurred layers for scale-adaptive sampling (or single base image for lecture baseline)
    base_img = gaussian_blur_np(img, 1.2)
    ix_base, iy_base = compute_gradients(base_img)
    mag_base = np.hypot(ix_base, iy_base)
    ori_base = (np.degrees(np.arctan2(iy_base, ix_base)) + 360.0) % 360.0

    scale_cache = {}
    if use_scale_pyramid:
        for s_bin in (1.6, 2.5, 4.0, 6.4, 10.0):
            b = gaussian_blur_np(img, s_bin)
            gx, gy = compute_gradients(b)
            scale_cache[s_bin] = (np.hypot(gx, gy), (np.degrees(np.arctan2(gy, gx)) + 360.0) % 360.0)

    # Precompute 16x16 grid offsets centered at 0: -7.5 .. +7.5
    grid_1d = np.arange(-7.5, 8.0, 1.0)
    gy_grid, gx_grid = np.meshgrid(grid_1d, grid_1d, indexing="ij")  # (16, 16)
    cell_y = np.floor((gy_grid + 8.0) / 4.0).astype(int)  # 0..3
    cell_x = np.floor((gx_grid + 8.0) / 4.0).astype(int)  # 0..3

    if gaussian_weight:
        win_weight = np.exp(-(gx_grid ** 2 + gy_grid ** 2) / (2.0 * (8.0 ** 2)))
    else:
        win_weight = np.ones((16, 16), dtype=np.float64)

    valid_xy = []
    descs = []

    for kp in keypoints:
        kx, ky, ksigma = kp[0], kp[1], kp[2]
        if use_scale_pyramid and scale_cache:
            best_s = min(scale_cache.keys(), key=lambda s_val: abs(s_val - ksigma))
            mag_map, ori_map = scale_cache[best_s]
            step = max(1.0, ksigma / 1.6)
        else:
            mag_map, ori_map = mag_base, ori_base
            step = 1.0

        # 1. Dominant orientation from 36-bin histogram over circular patch
        rad = int(round(8 * step))
        x0, x1 = int(round(kx)) - rad, int(round(kx)) + rad + 1
        y0, y1 = int(round(ky)) - rad, int(round(ky)) + rad + 1
        if x0 < 1 or y0 < 1 or x1 >= w - 1 or y1 >= h - 1:
            continue

        patch_mag = mag_map[y0:y1, x0:x1]
        patch_ori = ori_map[y0:y1, x0:x1]
        py, px = np.mgrid[y0:y1, x0:x1]
        dist2 = (px - kx) ** 2 + (py - ky) ** 2
        w_ori = patch_mag * np.exp(-dist2 / (2.0 * ((1.5 * max(1.5, ksigma)) ** 2)))

        hist36 = np.zeros(36, dtype=np.float64)
        bins36 = np.floor(patch_ori / 10.0).astype(int) % 36
        np.add.at(hist36, bins36.ravel(), w_ori.ravel())

        # Smooth 36-bin histogram slightly [1, 2, 1] / 4
        hist36 = 0.25 * np.roll(hist36, 1) + 0.5 * hist36 + 0.25 * np.roll(hist36, -1)
        max_val = np.max(hist36)
        if max_val <= 1e-8:
            continue

        peak_bins = [int(np.argmax(hist36))]
        if multi_orientation:
            for b_idx in range(36):
                if b_idx == peak_bins[0]:
                    continue
                prev_v = hist36[(b_idx - 1) % 36]
                next_v = hist36[(b_idx + 1) % 36]
                if hist36[b_idx] > 0.8 * max_val and hist36[b_idx] > prev_v and hist36[b_idx] > next_v:
                    peak_bins.append(b_idx)

        for b_idx in peak_bins:
            # Parabolic interpolation for sub-bin orientation accuracy
            l_v = hist36[(b_idx - 1) % 36]
            c_v = hist36[b_idx]
            r_v = hist36[(b_idx + 1) % 36]
            denom = l_v - 2.0 * c_v + r_v
            offset = 0.5 * (l_v - r_v) / denom if abs(denom) > 1e-8 else 0.0
            dom_angle = ((b_idx + offset + 0.5) * 10.0) % 360.0

            # 2. Rotate 16x16 sampling grid by dominant orientation
            theta = np.radians(dom_angle)
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            sx = kx + step * (cos_t * gx_grid - sin_t * gy_grid)
            sy = ky + step * (sin_t * gx_grid + cos_t * gy_grid)

            if np.min(sx) < 1 or np.max(sx) >= w - 2 or np.min(sy) < 1 or np.max(sy) >= h - 2:
                continue

            s_mag = _bilinear_sample(mag_map, sx, sy) * win_weight
            s_ori = (_bilinear_sample(ori_map, sx, sy) - dom_angle + 360.0) % 360.0

            # 3. Accumulate 4x4 cells x 8-bin orientation histograms (128-D)
            vec = np.zeros((4, 4, 8), dtype=np.float64)
            bin8 = (s_ori / 45.0) % 8.0
            b0 = np.floor(bin8).astype(int) % 8
            b1 = (b0 + 1) % 8
            wb1 = bin8 - np.floor(bin8)
            wb0 = 1.0 - wb1

            np.add.at(vec, (cell_y.ravel(), cell_x.ravel(), b0.ravel()), (s_mag * wb0).ravel())
            np.add.at(vec, (cell_y.ravel(), cell_x.ravel(), b1.ravel()), (s_mag * wb1).ravel())

            desc = vec.ravel()
            norm = np.linalg.norm(desc)
            if norm < 1e-8:
                continue
            desc = desc / norm

            if clip_val is not None:
                desc = np.minimum(desc, clip_val)
                norm2 = np.linalg.norm(desc)
                if norm2 < 1e-8:
                    continue
                desc = desc / norm2

            if rootsift:
                # L1 normalize then element-wise square root (Arandjelovic & Zisserman, CVPR 2012)
                l1 = np.sum(np.abs(desc))
                if l1 > 1e-8:
                    desc = np.sqrt(np.maximum(desc / l1, 0.0))

            valid_xy.append([kx, ky])
            descs.append(desc.astype(np.float32))

    if not valid_xy:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 128), dtype=np.float32)

    return np.array(valid_xy, dtype=np.float64), np.array(descs, dtype=np.float32)