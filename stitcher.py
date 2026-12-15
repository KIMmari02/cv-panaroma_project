import numpy as np


def match_features(desc_a, desc_b, ratio_thresh=0.75):
    """
    Nearest-neighbor matching with optional Lowe's ratio test.
    If ratio_thresh is None or >= 1.0, returns all 1-NN matches (ratio test off).
    Returns (K, 2) array of matched index pairs [idx_a, idx_b].
    """
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros((0, 2), dtype=int)

    # Squared Euclidean distance matrix: ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b
    da2 = np.sum(desc_a.astype(np.float64) ** 2, axis=1, keepdims=True)
    db2 = np.sum(desc_b.astype(np.float64) ** 2, axis=1, keepdims=True).T
    dist2 = np.maximum(da2 + db2 - 2.0 * (desc_a.astype(np.float64) @ desc_b.astype(np.float64).T), 0.0)
    dist = np.sqrt(dist2)

    order = np.argsort(dist, axis=1)[:, :2]
    idx_a = np.arange(len(desc_a))
    d1 = dist[idx_a, order[:, 0]]
    d2 = dist[idx_a, order[:, 1]]

    if ratio_thresh is None or ratio_thresh >= 1.0:
        keep = np.ones(len(desc_a), dtype=bool)
    else:
        keep = d1 < ratio_thresh * np.maximum(d2, 1e-12)

    return np.column_stack([idx_a[keep], order[keep, 0]])


def _normalize_points(pts):
    """Hartley normalization: zero-mean and mean distance = sqrt(2)."""
    centroid = np.mean(pts, axis=0)
    shifted = pts - centroid
    mean_dist = np.mean(np.hypot(shifted[:, 0], shifted[:, 1]))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-12)
    T = np.array([
        [scale, 0.0, -scale * centroid[0]],
        [0.0, scale, -scale * centroid[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    norm_pts = (pts_h @ T.T)[:, :2]
    return norm_pts, T


def compute_homography_dlt(pts_src, pts_dst, normalize=True):
    """
    Direct Linear Transform (Ah = 0) via SVD.
    Maps pts_src (x, y) -> pts_dst (x', y').
    """
    n = len(pts_src)
    if n < 4:
        return np.eye(3, dtype=np.float64)

    if normalize:
        src_n, T_src = _normalize_points(pts_src)
        dst_n, T_dst = _normalize_points(pts_dst)
    else:
        src_n = pts_src
        dst_n = pts_dst

    A = np.zeros((2 * n, 9), dtype=np.float64)
    x, y = src_n[:, 0], src_n[:, 1]
    xp, yp = dst_n[:, 0], dst_n[:, 1]

    A[0::2, 0] = x
    A[0::2, 1] = y
    A[0::2, 2] = 1.0
    A[0::2, 6] = -xp * x
    A[0::2, 7] = -xp * y
    A[0::2, 8] = -xp

    A[1::2, 3] = x
    A[1::2, 4] = y
    A[1::2, 5] = 1.0
    A[1::2, 6] = -yp * x
    A[1::2, 7] = -yp * y
    A[1::2, 8] = -yp

    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)

    if normalize:
        H = np.linalg.inv(T_dst) @ H @ T_src

    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def apply_homography(H, pts):
    """Applies 3x3 homography H to (N, 2) points."""
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    proj = pts_h @ H.T
    w = np.where(np.abs(proj[:, 2:3]) < 1e-12, 1e-12, proj[:, 2:3])
    return proj[:, :2] / w


def ransac_homography(
    pts_src,
    pts_dst,
    num_iters=500,
    thresh_px=3.0,
    normalize=True,
    refit=True,
    seed=42,
):
    """
    RANSAC loop for homography estimation.
    Returns:
      best_H: (3, 3) homography matrix
      inlier_mask: boolean array of length N
      first_best_iter: iteration index when the best model was first found
    """
    n = len(pts_src)
    if n < 4:
        return np.eye(3, dtype=np.float64), np.zeros(n, dtype=bool), 0

    rng = np.random.default_rng(seed)
    best_H = np.eye(3, dtype=np.float64)
    best_inliers = np.zeros(n, dtype=bool)
    best_count = -1
    first_best_iter = 0

    for it in range(1, num_iters + 1):
        idx = rng.choice(n, size=4, replace=False)
        H_cand = compute_homography_dlt(pts_src[idx], pts_dst[idx], normalize=normalize)
        if not np.all(np.isfinite(H_cand)):
            continue

        proj = apply_homography(H_cand, pts_src)
        err = np.linalg.norm(proj - pts_dst, axis=1)
        inliers = err < thresh_px
        count = int(np.sum(inliers))

        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_H = H_cand
            first_best_iter = it

    if refit and best_count >= 4:
        H_refit = compute_homography_dlt(pts_src[best_inliers], pts_dst[best_inliers], normalize=normalize)
        if np.all(np.isfinite(H_refit)):
            best_H = H_refit
            # Re-evaluate inliers with refitted H
            err = np.linalg.norm(apply_homography(best_H, pts_src) - pts_dst, axis=1)
            best_inliers = err < thresh_px

    return best_H, best_inliers, first_best_iter


def chain_homographies(pairwise_H, ref_idx):
    """
    Given pairwise_H[i] mapping frame i -> frame i+1 (length N-1),
    returns list H_to_ref of length N mapping each frame i -> ref_idx.
    """
    n = len(pairwise_H) + 1
    H_to_ref = [np.eye(3, dtype=np.float64) for _ in range(n)]

    # Frames before ref_idx: compose forward i -> i+1 -> ... -> ref_idx
    for i in range(ref_idx - 1, -1, -1):
        H_to_ref[i] = H_to_ref[i + 1] @ pairwise_H[i]

    # Frames after ref_idx: compose inverse i -> i-1 -> ... -> ref_idx
    for i in range(ref_idx + 1, n):
        H_to_ref[i] = H_to_ref[i - 1] @ np.linalg.inv(pairwise_H[i - 1])

    for i in range(n):
        if abs(H_to_ref[i][2, 2]) > 1e-12:
            H_to_ref[i] /= H_to_ref[i][2, 2]
    return H_to_ref


def compute_canvas_bounds(images, H_list, max_canvas_dim=5000):
    """Computes bounding box (x_min, y_min, width, height) of all warped images."""
    all_corners = []
    for img, H in zip(images, H_list):
        h, w = img.shape[:2]
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        warped_c = apply_homography(H, corners)
        all_corners.append(warped_c)
    pts = np.vstack(all_corners)
    x_min, y_min = np.floor(np.min(pts, axis=0)).astype(int)
    x_max, y_max = np.ceil(np.max(pts, axis=0)).astype(int)

    cw = int(np.clip(x_max - x_min, 1, max_canvas_dim))
    ch = int(np.clip(y_max - y_min, 1, max_canvas_dim))
    return x_min, y_min, cw, ch


def warp_image(img, H, out_shape, mode="inverse", interp="bilinear"):
    """
    Warps img into out_shape=(H_out, W_out) using homography H (src -> dst).
    mode: 'inverse' or 'forward'
    interp: 'bilinear' or 'nearest'
    Returns (warped_img, valid_mask)
    """
    h_out, w_out = out_shape
    h_src, w_src = img.shape[:2]
    c = img.shape[2] if img.ndim == 3 else 1
    img_f = img.astype(np.float64)

    if mode == "forward":
        yy, xx = np.mgrid[0:h_src, 0:w_src]
        src_pts = np.column_stack([xx.ravel(), yy.ravel()])
        dst_pts = apply_homography(H, src_pts)
        dx = np.round(dst_pts[:, 0]).astype(int)
        dy = np.round(dst_pts[:, 1]).astype(int)

        in_bounds = (dx >= 0) & (dx < w_out) & (dy >= 0) & (dy < h_out)
        dx, dy = dx[in_bounds], dy[in_bounds]
        vals = img_f.reshape(-1, c)[in_bounds]

        accum = np.zeros((h_out, w_out, c), dtype=np.float64)
        counts = np.zeros((h_out, w_out), dtype=np.int32)
        np.add.at(accum, (dy, dx), vals)
        np.add.at(counts, (dy, dx), 1)

        mask = counts > 0
        out = np.zeros_like(accum)
        out[mask] = accum[mask] / counts[mask, None]
        if img.ndim == 2:
            out = out[:, :, 0]
        return out, mask

    # Inverse warping: target grid (x', y') -> source (x, y) via H^-1
    H_inv = np.linalg.inv(H)
    yy, xx = np.mgrid[0:h_out, 0:w_out]
    dst_pts = np.column_stack([xx.ravel(), yy.ravel()])
    src_pts = apply_homography(H_inv, dst_pts)
    sx = src_pts[:, 0].reshape(h_out, w_out)
    sy = src_pts[:, 1].reshape(h_out, w_out)

    if interp == "nearest":
        ix = np.round(sx).astype(int)
        iy = np.round(sy).astype(int)
        mask = (ix >= 0) & (ix < w_src) & (iy >= 0) & (iy < h_src)
        out = np.zeros((h_out, w_out, c) if img.ndim == 3 else (h_out, w_out), dtype=np.float64)
        out[mask] = img_f[iy[mask], ix[mask]]
        return out, mask

    # Bilinear interpolation
    mask = (sx >= 0) & (sx <= w_src - 1) & (sy >= 0) & (sy <= h_src - 1)
    x0 = np.clip(np.floor(sx).astype(int), 0, w_src - 2)
    y0 = np.clip(np.floor(sy).astype(int), 0, h_src - 2)
    wx = np.clip(sx - x0, 0.0, 1.0)
    wy = np.clip(sy - y0, 0.0, 1.0)

    if img.ndim == 3:
        wx = wx[:, :, None]
        wy = wy[:, :, None]

    interp_val = (
        img_f[y0, x0] * (1.0 - wx) * (1.0 - wy)
        + img_f[y0, x0 + 1] * wx * (1.0 - wy)
        + img_f[y0 + 1, x0] * (1.0 - wx) * wy
        + img_f[y0 + 1, x0 + 1] * wx * wy
    )
    out = np.zeros_like(interp_val)
    out[mask] = interp_val[mask]
    return out, mask


def blend_images(warped_list, mask_list, band_width=None):
    """
    Linearly blends a sequence of warped images into a single panorama.
    band_width:
      - None: feathering over the entire overlapping region (distance transform ramp)
      - 0: hard seam (each pixel takes from the closer image center)
      - > 0 (e.g., 10, 50, 200 px): linear alpha ramp from 1 to 0 across a band of `band_width` px
        centered at the midpoint seam between overlapping images.
    """
    h, w, c = warped_list[0].shape
    canvas = np.zeros((h, w, c), dtype=np.float64)
    has_canvas = np.zeros((h, w), dtype=bool)

    for img, mask in zip(warped_list, mask_list):
        if not np.any(has_canvas):
            canvas[mask] = img[mask]
            has_canvas |= mask
            continue

        overlap = has_canvas & mask
        only_new = mask & (~has_canvas)
        canvas[only_new] = img[only_new]

        if np.any(overlap):
            # Signed horizontal coordinate relative to the horizontal center of the overlap region
            _, ov_xs = np.where(overlap)
            x_mid = 0.5 * (np.min(ov_xs) + np.max(ov_xs))
            ov_width = max(1.0, float(np.max(ov_xs) - np.min(ov_xs)))

            # Determine left-to-right direction: existing canvas center vs new image center
            _, c_xs = np.where(has_canvas)
            _, n_xs = np.where(mask)
            left_to_right = np.mean(c_xs) <= np.mean(n_xs)

            yy, xx = np.where(overlap)
            # d > 0 means closer to existing canvas side; d < 0 means closer to new image side
            d = (x_mid - xx) if left_to_right else (xx - x_mid)

            bw = ov_width if band_width is None else float(band_width)
            if bw <= 0.0:
                alpha = (d >= 0).astype(np.float64)
            else:
                alpha = np.clip(0.5 + d / bw, 0.0, 1.0)

            alpha_3d = alpha[:, None]
            canvas[yy, xx] = alpha_3d * canvas[yy, xx] + (1.0 - alpha_3d) * img[yy, xx]

        has_canvas |= mask

    return np.clip(canvas, 0, 255).astype(np.uint8)