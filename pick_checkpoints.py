import json
import os
import cv2
import numpy as np

FRAMES_DIR = "set1_frames"
PAIRS = [("0-1", "frame_000.jpg", "frame_001.jpg"),
         ("1-2", "frame_001.jpg", "frame_002.jpg")]
NUM_POINTS = 5


def pick_for_pair(pair_key, file_a, file_b):
    img_a = cv2.imread(os.path.join(FRAMES_DIR, file_a))
    img_b = cv2.imread(os.path.join(FRAMES_DIR, file_b))
    if img_a is None or img_b is None:
        raise FileNotFoundError(f"Cannot load {file_a} or {file_b} from {FRAMES_DIR}/")

    h, w = img_a.shape[:2]
    # 화면에 보기 편하게 0.7배 축소해서 표시 (저장은 원본 1280px 기준 좌표로 변환)
    disp_scale = 0.7
    da = cv2.resize(img_a, (int(w * disp_scale), int(h * disp_scale)))
    db = cv2.resize(img_b, (int(w * disp_scale), int(h * disp_scale)))
    dw = da.shape[1]

    points = []       # [[x, y, x', y'], ...]
    pending_a = None  # (x, y) waiting for (x', y')

    def redraw():
        vis = np.hstack([da.copy(), db.copy()])
        for idx, (x, y, xp, yp) in enumerate(points):
            pa = (int(round(x * disp_scale)), int(round(y * disp_scale)))
            pb = (int(round(xp * disp_scale)) + dw, int(round(yp * disp_scale)))
            cv2.circle(vis, pa, 5, (0, 255, 0), -1)
            cv2.circle(vis, pb, 5, (0, 255, 0), -1)
            cv2.line(vis, pa, pb, (0, 255, 255), 1)
            cv2.putText(vis, str(idx + 1), (pa[0] + 6, pa[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(vis, str(idx + 1), (pb[0] + 6, pb[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if pending_a is not None:
            pa = (int(round(pending_a[0] * disp_scale)), int(round(pending_a[1] * disp_scale)))
            cv2.circle(vis, pa, 6, (0, 0, 255), -1)
            msg = f"[{pair_key}] Point {len(points)+1}/{NUM_POINTS}: Now click SAME spot on RIGHT image (r: reset, z: undo)"
        else:
            msg = f"[{pair_key}] Point {len(points)+1}/{NUM_POINTS}: Click a distinct corner on LEFT image (Enter when 5 done)"
        cv2.putText(vis, msg, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow("Pick Checkpoints", vis)

    def on_mouse(event, x, y, flags, param):
        nonlocal pending_a
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(points) >= NUM_POINTS:
            print("Already picked 5 points. Press Enter/Space to confirm, or 'z' to undo.")
            return
        if pending_a is None:
            if x >= dw:
                print("Click on the LEFT image first.")
                return
            orig_x = round(x / disp_scale, 2)
            orig_y = round(y / disp_scale, 2)
            pending_a = (orig_x, orig_y)
        else:
            if x < dw:
                print("Now click the corresponding point on the RIGHT image.")
                return
            orig_xp = round((x - dw) / disp_scale, 2)
            orig_yp = round(y / disp_scale, 2)
            points.append([pending_a[0], pending_a[1], orig_xp, orig_yp])
            print(f"  {pair_key} #{len(points)}: ({pending_a[0]}, {pending_a[1]}) -> ({orig_xp}, {orig_yp})")
            pending_a = None
        redraw()

    cv2.namedWindow("Pick Checkpoints")
    cv2.setMouseCallback("Pick Checkpoints", on_mouse)
    redraw()

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):  # Enter or Space
            if len(points) == NUM_POINTS:
                break
            print(f"Need {NUM_POINTS} points (currently {len(points)}).")
        elif key == ord('z'):
            if pending_a is not None:
                pending_a = None
            elif points:
                points.pop()
            redraw()
        elif key == ord('r'):
            pending_a = None
            points.clear()
            redraw()

    cv2.destroyAllWindows()
    return points


def main():
    result = {}
    for pair_key, fa, fb in PAIRS:
        print(f"\n=== Picking {NUM_POINTS} check points for pair {pair_key} ({fa} vs {fb}) ===")
        result[pair_key] = pick_for_pair(pair_key, fa, fb)

    with open("checkpoints.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("\nSaved checkpoints.json successfully!")


if __name__ == "__main__":
    main()