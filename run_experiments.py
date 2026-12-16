import argparse
import json
import os
import subprocess
import sys
import time
import cv2
import numpy as np

from features import detect_harris, detect_sift, describe_sift
from stitcher import (
    apply_homography,
    blend_images,
    chain_homographies,
    compute_canvas_bounds,
    compute_homography_dlt,
    match_features,
    ransac_homography,
    warp_image,
)

RESULTS_DIR = "results"


def ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, "figures"), exist_ok=True)


def load_frames_from_dir(frames_dir):
    files = sorted(
        f for f in os.listdir(frames_dir)
        if f.startswith("frame_") and f.lower().endswith((".jpg", ".png"))
    )
    imgs = []
    for f in files:
        im = cv2.imread(os.path.join(frames_dir, f))
        if im is not None:
            imgs.append(im)
    if not imgs:
        raise FileNotFoundError(f"No frames found in {frames_dir}")
    return imgs, files


def run_stitch_pipeline(
    images,
    detector="sift",
    desc_kwargs=None,
    ratio_thresh=0.75,
    ransac_iters=500,
    ransac_thresh=3.0,
    normalize=True,
    refit=True,
    ref_mode="middle",
    warp_mode="inverse",
    interp="bilinear",
    band_width=None,
    seed=42,
):
    """End-to-end stitching pipeline using modular step functions."""
    if desc_kwargs is None:
        desc_kwargs = {}

    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in images]
    kpts_list = []
    descs_list = []

    for g in grays:
        if detector == "harris":
            kp = detect_harris(g)
        else:
            kp, _ = detect_sift(g)
        xy, desc = describe_sift(g, kp, **desc_kwargs)
        kpts_list.append(xy)
        descs_list.append(desc)

    pairwise_H = []
    pair_stats = []
    for i in range(len(images) - 1):
        matches = match_features(descs_list[i], descs_list[i + 1], ratio_thresh=ratio_thresh)
        if len(matches) < 4:
            H = np.eye(3, dtype=np.float64)
            inliers = np.zeros(len(matches), dtype=bool)
            first_iter = 0
        else:
            pts_src = kpts_list[i][matches[:, 0]]
            pts_dst = kpts_list[i + 1][matches[:, 1]]
            H, inliers, first_iter = ransac_homography(
                pts_src,
                pts_dst,
                num_iters=ransac_iters,
                thresh_px=ransac_thresh,
                normalize=normalize,
                refit=refit,
                seed=seed + i,
            )
        pairwise_H.append(H)
        n_m = len(matches)
        n_in = int(np.sum(inliers))
        pair_stats.append({
            "pair": f"{i}-{i+1}",
            "num_matches": n_m,
            "num_inliers": n_in,
            "inlier_ratio": round(n_in / max(1, n_m), 4),
            "first_best_iter": first_iter,
        })

    ref_idx = (len(images) // 2) if ref_mode == "middle" else 0
    H_to_ref = chain_homographies(pairwise_H, ref_idx)
    x_min, y_min, cw, ch = compute_canvas_bounds(images, H_to_ref)

    T_shift = np.array([
        [1.0, 0.0, -float(x_min)],
        [0.0, 1.0, -float(y_min)],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    warped_list = []
    mask_list = []
    for im, H in zip(images, H_to_ref):
        H_canvas = T_shift @ H
        w_im, w_mask = warp_image(im, H_canvas, (ch, cw), mode=warp_mode, interp=interp)
        warped_list.append(w_im)
        mask_list.append(w_mask)

    pano = blend_images(warped_list, mask_list, band_width=band_width)
    return pano, {
        "canvas_size": [cw, ch],
        "ref_idx": ref_idx,
        "pairwise": pair_stats,
        "pairwise_H": [H.tolist() for H in pairwise_H],
        "H_to_ref": [H.tolist() for H in H_to_ref],
    }


def _evaluate_synthetic_transform(img_a, img_b, H_gt, detector="sift", desc_kwargs=None, ratio_thresh=0.75):
    """Helper for E1a / E1b: matches img_a -> img_b against known ground-truth H_gt."""
    if desc_kwargs is None:
        desc_kwargs = {}
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    kpa = detect_harris(ga) if detector == "harris" else detect_sift(ga)[0]
    kpb = detect_harris(gb) if detector == "harris" else detect_sift(gb)[0]

    xya, da = describe_sift(ga, kpa, **desc_kwargs)
    xyb, db = describe_sift(gb, kpb, **desc_kwargs)

    matches = match_features(da, db, ratio_thresh=ratio_thresh)
    if len(matches) == 0:
        return {"kpts_a": len(xya), "kpts_b": len(xyb), "matches": 0, "correct": 0, "precision": 0.0}

    pts_a = xya[matches[:, 0]]
    pts_b = xyb[matches[:, 1]]
    proj_b = apply_homography(H_gt, pts_a)
    err = np.linalg.norm(proj_b - pts_b, axis=1)
    correct = int(np.sum(err < 4.0))
    return {
        "kpts_a": len(xya),
        "kpts_b": len(xyb),
        "matches": len(matches),
        "correct": correct,
        "precision": round(correct / max(1, len(matches)), 4),
    }


def exp_E1a(set1_imgs):
    """E1a: Harris vs SIFT across adjacent frames and 1.5x, 2x, 3x downscaled versions."""
    print("[E1a] Comparing Harris vs SIFT detector...")
    out = {}
    img0, img1 = set1_imgs[0], set1_imgs[1]
    h, w = img0.shape[:2]

    # Estimate reference H between frame 0 and frame 1 using full SIFT
    g0, g1 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    xy0, d0 = describe_sift(g0, detect_sift(g0)[0])
    xy1, d1 = describe_sift(g1, detect_sift(g1)[0])
    m01 = match_features(d0, d1, 0.75)
    H_01, _, _ = ransac_homography(xy0[m01[:, 0]], xy1[m01[:, 1]])

    for det in ["harris", "sift"]:
        out[det] = {}
        # Adjacent pair (1.0x)
        out[det]["adj_1.0x"] = _evaluate_synthetic_transform(img0, img1, H_01, detector=det)
        # Scale changes (1.5x, 2x, 3x downscaled)
        for sc in [1.5, 2.0, 3.0]:
            nw, nh = int(round(w / sc)), int(round(h / sc))
            img_scaled = cv2.resize(img0, (nw, nh), interpolation=cv2.INTER_AREA)
            S = np.array([[1.0 / sc, 0, 0], [0, 1.0 / sc, 0], [0, 0, 1.0]], dtype=np.float64)
            out[det][f"scale_{sc}x"] = _evaluate_synthetic_transform(img0, img_scaled, S, detector=det)
    return out


def exp_E1b(set1_imgs):
    """E1b: Improving SIFT descriptor (ablation across scale and 15, 30, 90 deg rotations)."""
    print("[E1b] Running SIFT descriptor ablation study...")
    img0 = set1_imgs[0]
    h, w = img0.shape[:2]

    configs = {
        "1_lecture_baseline": {
            "use_scale_pyramid": False, "gaussian_weight": False, "clip_val": None, "rootsift": False
        },
        "2_+scale_adaptive": {
            "use_scale_pyramid": True, "gaussian_weight": False, "clip_val": None, "rootsift": False
        },
        "3_+gaussian_win": {
            "use_scale_pyramid": True, "gaussian_weight": True, "clip_val": None, "rootsift": False
        },
        "4_+clip_0.2": {
            "use_scale_pyramid": True, "gaussian_weight": True, "clip_val": 0.2, "rootsift": False
        },
        "5_+rootsift_full": {
            "use_scale_pyramid": True, "gaussian_weight": True, "clip_val": 0.2, "rootsift": True
        },
    }

    transforms = {}
    for sc in [1.5, 2.0]:
        nw, nh = int(round(w / sc)), int(round(h / sc))
        transforms[f"scale_{sc}x"] = (
            cv2.resize(img0, (nw, nh), interpolation=cv2.INTER_AREA),
            np.array([[1.0 / sc, 0, 0], [0, 1.0 / sc, 0], [0, 0, 1.0]], dtype=np.float64),
        )
    for ang in [15, 30, 90]:
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, 1.0)
        H_rot = np.vstack([M, [0.0, 0.0, 1.0]])
        rot_img = cv2.warpAffine(img0, M, (w, h))
        transforms[f"rot_{ang}deg"] = (rot_img, H_rot)

    out = {}
    for cfg_name, kw in configs.items():
        out[cfg_name] = {}
        for t_name, (t_img, H_gt) in transforms.items():
            out[cfg_name][t_name] = _evaluate_synthetic_transform(img0, t_img, H_gt, detector="sift", desc_kwargs=kw)
    return out


def exp_E2(set1_imgs):
    """E2: Ratio test threshold comparison (off, 0.6, 0.75, 0.9)."""
    print("[E2] Comparing Lowe's ratio test thresholds...")
    out = {}
    for rt in [None, 0.6, 0.75, 0.9]:
        key = "off" if rt is None else str(rt)
        _, stats = run_stitch_pipeline(set1_imgs, ratio_thresh=rt)
        out[key] = stats["pairwise"]
    return out


def exp_E3(set1_imgs):
    """E3: Homography estimation (4-point vs all-inlier refit x normalized vs unnormalized)."""
    print("[E3] Comparing homography estimation methods on checkpoints.json...")
    with open("checkpoints.json", "r", encoding="utf-8") as f:
        ckpts = json.load(f)

    out = {}
    for norm in [False, True]:
        for refit in [False, True]:
            label = f"norm={norm}_refit={refit}"
            _, stats = run_stitch_pipeline(set1_imgs, normalize=norm, refit=refit)
            pair_errors = {}
            all_errs = []
            for p_idx, H_list in enumerate(stats["pairwise_H"]):
                p_key = f"{p_idx}-{p_idx+1}"
                if p_key not in ckpts:
                    continue
                pts = np.array(ckpts[p_key], dtype=np.float64)
                H = np.array(H_list, dtype=np.float64)
                proj = apply_homography(H, pts[:, :2])
                errs = np.linalg.norm(proj - pts[:, 2:], axis=1)
                pair_errors[p_key] = {
                    "per_point_px": [round(float(e), 3) for e in errs],
                    "mean_rmse_px": round(float(np.sqrt(np.mean(errs ** 2))), 3),
                }
                all_errs.extend(errs.tolist())
            out[label] = {
                "pairs": pair_errors,
                "overall_rmse_px": round(float(np.sqrt(np.mean(np.array(all_errs) ** 2))), 3) if all_errs else None,
            }
    return out


def exp_E4(set1_imgs):
    """E4: RANSAC iterations (20/100/500) x threshold (1/3/10 px) & 10-run variance."""
    print("[E4] Comparing RANSAC iterations, thresholds, and 10-run variance...")
    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in set1_imgs[:2]]
    xy0, d0 = describe_sift(grays[0], detect_sift(grays[0])[0])
    xy1, d1 = describe_sift(grays[1], detect_sift(grays[1])[0])
    m = match_features(d0, d1, 0.75)
    pts0, pts1 = xy0[m[:, 0]], xy1[m[:, 1]]

    with open("checkpoints.json", "r", encoding="utf-8") as f:
        ckpts = json.load(f)["0-1"]
    ck_arr = np.array(ckpts, dtype=np.float64)

    out = {}
    for iters in [20, 100, 500]:
        for tau in [1.0, 3.0, 10.0]:
            inlier_counts = []
            ckpt_rmses = []
            for run_idx in range(10):
                H, inl, _ = ransac_homography(pts0, pts1, num_iters=iters, thresh_px=tau, seed=100 + run_idx)
                inlier_counts.append(int(np.sum(inl)))
                err = np.linalg.norm(apply_homography(H, ck_arr[:, :2]) - ck_arr[:, 2:], axis=1)
                ckpt_rmses.append(float(np.sqrt(np.mean(err ** 2))))
            out[f"iter={iters}_tau={tau}"] = {
                "inliers_mean": round(float(np.mean(inlier_counts)), 2),
                "inliers_std": round(float(np.std(inlier_counts)), 2),
                "ckpt_rmse_mean_px": round(float(np.mean(ckpt_rmses)), 3),
                "ckpt_rmse_std_px": round(float(np.std(ckpt_rmses)), 3),
            }
    return out


def exp_E5(set1_imgs):
    """E5: Forward vs Inverse warping x Nearest vs Bilinear interpolation."""
    print("[E5] Comparing warping modes and interpolations...")
    # Compute reference homographies once
    _, base_stats = run_stitch_pipeline(set1_imgs)
    H_to_ref = [np.array(h, dtype=np.float64) for h in base_stats["H_to_ref"]]
    x_min, y_min, cw, ch = compute_canvas_bounds(set1_imgs, H_to_ref)
    T_shift = np.array([[1.0, 0.0, -float(x_min)], [0.0, 1.0, -float(y_min)], [0.0, 0.0, 1.0]])

    out = {}
    for mode, interp in [("forward", "nearest"), ("inverse", "nearest"), ("inverse", "bilinear")]:
        label = f"{mode}_{interp}"
        warped_list, mask_list = [], []
        total_holes = 0
        for im, H in zip(set1_imgs, H_to_ref):
            w_im, w_mask = warp_image(im, T_shift @ H, (ch, cw), mode=mode, interp=interp)
            warped_list.append(w_im)
            mask_list.append(w_mask)
            # Count interior holes inside bounding polygon of valid pixels
            ys, xs = np.where(w_mask)
            if len(xs) > 0:
                closed = cv2.morphologyEx(w_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                holes = int(np.sum((closed > 0) & (~w_mask)))
                total_holes += holes
        pano = blend_images(warped_list, mask_list, band_width=None)
        cv2.imwrite(os.path.join(RESULTS_DIR, "figures", f"E5_{label}.jpg"), pano)
        out[label] = {"interior_holes_px": total_holes}
    return out


def exp_E6(set1_imgs):
    """E6: Blending band width (0, 10, 50, 200 px, and full overlap)."""
    print("[E6] Comparing blending band widths...")
    out = {}
    for bw in [0, 10, 50, 200, None]:
        label = "full_overlap" if bw is None else f"{bw}px"
        pano, _ = run_stitch_pipeline(set1_imgs, band_width=bw)
        fname = f"E6_blend_{label}.jpg"
        cv2.imwrite(os.path.join(RESULTS_DIR, "figures", fname), pano)
        out[label] = {"saved_figure": fname}
    return out


def exp_E7(video1_path):
    """E7: Frame extraction interval (every 5 / 15 / 30 / 60 frames)."""
    print("[E7] Comparing frame extraction intervals...")
    if not os.path.exists(video1_path):
        return {"error": f"Video not found at {video1_path}. Pass --video1 <path> to run E7."}

    out = {}
    for step in [5, 15, 30, 60]:
        tmp_dir = os.path.join(RESULTS_DIR, f"_tmp_e7_every_{step}")
        cmd = [sys.executable, "extract_frames.py", video1_path, "--every", str(step), "--out", tmp_dir]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        imgs, _ = load_frames_from_dir(tmp_dir)
        pano, stats = run_stitch_pipeline(imgs)
        cv2.imwrite(os.path.join(RESULTS_DIR, "figures", f"E7_every_{step}.jpg"), pano)
        inliers = [p["num_inliers"] for p in stats["pairwise"]]
        out[f"every_{step}"] = {
            "num_frames": len(imgs),
            "min_inliers": int(min(inliers)) if inliers else 0,
            "mean_inliers": round(float(np.mean(inliers)), 2) if inliers else 0.0,
            "canvas_size": stats["canvas_size"],
        }
    return out


def exp_E8(set1_imgs):
    """E8: Reference frame selection (first frame vs middle frame)."""
    print("[E8] Comparing reference frame selection (first vs middle)...")
    out = {}
    for ref_mode in ["first", "middle"]:
        pano, stats = run_stitch_pipeline(set1_imgs, ref_mode=ref_mode)
        cv2.imwrite(os.path.join(RESULTS_DIR, "figures", f"E8_ref_{ref_mode}.jpg"), pano)
        # Measure area stretch of the end frames relative to original image area
        orig_area = float(set1_imgs[0].shape[0] * set1_imgs[0].shape[1])
        stretches = []
        for im, H_list in zip(set1_imgs, stats["H_to_ref"]):
            h, w = im.shape[:2]
            corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
            wc = apply_homography(np.array(H_list, dtype=np.float64), corners)
            # Polygon area via shoelace formula
            area = 0.5 * abs(np.dot(wc[:, 0], np.roll(wc[:, 1], 1)) - np.dot(wc[:, 1], np.roll(wc[:, 0], 1)))
            stretches.append(round(area / orig_area, 3))
        out[ref_mode] = {
            "canvas_size": stats["canvas_size"],
            "frame_area_stretch_ratios": stretches,
            "max_stretch_ratio": max(stretches),
        }
    return out


def exp_E9(set2_imgs):
    """E9: Run the exact same pipeline on Set 2 (parallax video)."""
    print("[E9] Running best Set 1 pipeline on Set 2 (parallax)...")
    pano, stats = run_stitch_pipeline(set2_imgs)
    cv2.imwrite(os.path.join(RESULTS_DIR, "figures", "E9_set2_parallax.jpg"), pano)
    return stats


def main():
    parser = argparse.ArgumentParser(description="CV Panorama Stitching & Experiment Runner")
    parser.add_argument(
        "--exp",
        type=str,
        default="main",
        choices=["main", "E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "all"],
        help="Which experiment or pipeline mode to run",
    )
    parser.add_argument("--set1", type=str, default="set1_frames", help="Directory of Set 1 frames")
    parser.add_argument("--set2", type=str, default="set2_frames", help="Directory of Set 2 frames")
    parser.add_argument("--video1", type=str, default="set1.mp4", help="Path to Set 1 raw video (for E7)")
    args = parser.parse_args()

    ensure_dirs()
    set1_imgs, _ = load_frames_from_dir(args.set1)

    t0 = time.time()
    summary = {}

    if args.exp in ("main", "all"):
        print("[Main] Stitching final Set 1 panorama...")
        pano, stats = run_stitch_pipeline(set1_imgs)
        cv2.imwrite(os.path.join(RESULTS_DIR, "final_panorama_set1.jpg"), pano)
        summary["main"] = stats

    if args.exp in ("E1a", "all"):
        summary["E1a"] = exp_E1a(set1_imgs)
    if args.exp in ("E1b", "all"):
        summary["E1b"] = exp_E1b(set1_imgs)
    if args.exp in ("E2", "all"):
        summary["E2"] = exp_E2(set1_imgs)
    if args.exp in ("E3", "all"):
        summary["E3"] = exp_E3(set1_imgs)
    if args.exp in ("E4", "all"):
        summary["E4"] = exp_E4(set1_imgs)
    if args.exp in ("E5", "all"):
        summary["E5"] = exp_E5(set1_imgs)
    if args.exp in ("E6", "all"):
        summary["E6"] = exp_E6(set1_imgs)
    if args.exp in ("E7", "all"):
        summary["E7"] = exp_E7(args.video1)
    if args.exp in ("E8", "all"):
        summary["E8"] = exp_E8(set1_imgs)
    if args.exp in ("E9", "all"):
        set2_imgs, _ = load_frames_from_dir(args.set2)
        summary["E9"] = exp_E9(set2_imgs)

    out_json = os.path.join(RESULTS_DIR, f"stats_{args.exp}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone in {time.time() - t0:.1f}s! Results saved to {out_json}")


if __name__ == "__main__":
    main()