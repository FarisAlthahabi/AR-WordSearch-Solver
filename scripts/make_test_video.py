"""Make a synthetic 1280x720 test video from a flat word-search sheet:
the sheet rotates, tilts, moves closer/further, and a skin-coloured "hand"
covers part of it for a while. Used to test the live pipeline offline.

    python scripts/make_test_video.py examples/example_1.png results/test_video.mp4
"""
import sys

import cv2
import numpy as np

W, H, N = 1280, 720, 300


def main(sheet_path, out_path):
    sheet = cv2.imread(sheet_path)
    sh, sw = sheet.shape[:2]
    src = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])
    rng = np.random.default_rng(0)
    bg = (rng.normal(0, 8, (H, W, 3)) + (95, 125, 160)).clip(0, 255).astype(np.uint8)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    for i in range(N):
        t = i / N
        ang = np.deg2rad(25 * np.sin(2 * np.pi * t))           # rotation
        scale = 0.42 + 0.08 * np.sin(4 * np.pi * t)            # distance
        tilt = 0.18 * np.sin(2 * np.pi * t + 1)                # perspective tilt
        cx, cy = W / 2 + 120 * np.sin(2 * np.pi * t), H / 2 + 20
        hw, hh = sw * scale / 2 * (H / sh) * 1.6, sh * scale / 2 * (H / sh) * 1.6 / 1.0
        hw, hh = hw * 0.62, hh * 0.62
        base = np.float32([[-hw * (1 - tilt), -hh], [hw * (1 - tilt), -hh],
                           [hw * (1 + tilt), hh], [-hw * (1 + tilt), hh]])
        R = np.float32([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        dst = base @ R.T + np.float32([cx, cy])
        M = cv2.getPerspectiveTransform(src, dst)
        frame = bg.copy()
        warped = cv2.warpPerspective(sheet, M, (W, H))
        mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), M, (W, H))
        frame[mask > 0] = warped[mask > 0]
        # lighting gradient
        grad = np.linspace(0.75, 1.05, W, dtype=np.float32)[None, :, None]
        frame = (frame * grad).clip(0, 255).astype(np.uint8)
        # a "hand" between frames 150 and 230
        if 150 <= i < 230:
            hx = int(dst[:, 0].min() + (i - 150) * 4)
            hy = int(dst[:, 1].max() - 80)
            cv2.ellipse(frame, (hx, hy), (75, 115), 30, 0, 360, (120, 160, 215), -1)
            cv2.ellipse(frame, (hx + 55, hy - 105), (18, 65), 30, 0, 360, (120, 160, 215), -1)
        frame = (frame + rng.normal(0, 4, frame.shape)).clip(0, 255).astype(np.uint8)
        vw.write(frame)
    vw.release()
    print("wrote", out_path)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
