import cv2
import numpy as np

from ..core.fisheye import project_ds
from ..hands.rigid import BONES


def _put_text(im: np.ndarray, text: str, pos: tuple[int, int], color=(255, 255, 255), scale=0.6):
    cv2.putText(im, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def _draw_hand(frame, t_cam_tag, pts_cam, ref_cam, status, is_left, intrinsics):
    h_img, w_img = frame.shape[:2]
    is_obs = status == "TAG_OBSERVED"
    axis_len = 0.038 if is_obs else 0.028
    tag_pts = np.array([[0, 0, 0], [axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len]], float)
    uv_tag, val_tag = project_ds(tag_pts @ t_cam_tag[:3, :3].T + t_cam_tag[:3, 3], intrinsics)
    uv_ref, val_ref = project_ds(ref_cam[None, :], intrinsics)
    uv_h, val_h = project_ds(pts_cam, intrinsics)
    if np.sum(val_h) < 5:
        return

    palm_idx = [0, 1, 6, 11, 16, 21]
    if np.all(val_h[palm_idx]):
        poly = np.rint(uv_h[palm_idx]).astype(np.int32)
        if np.all(
            (poly[:, 0] >= -200)
            & (poly[:, 0] < w_img + 200)
            & (poly[:, 1] >= -200)
            & (poly[:, 1] < h_img + 200)
        ):
            overlay = frame.copy()
            cv2.fillPoly(overlay, [poly], (210, 190, 0) if is_left else (170, 60, 220), cv2.LINE_AA)
            alpha = 0.16 if is_obs else 0.11
            cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    line_col = (
        ((255, 235, 0) if is_obs else (220, 185, 40))
        if is_left
        else ((210, 65, 255) if is_obs else (180, 95, 225))
    )
    gold_col = (0, 215, 255)
    bone_depths = sorted(
        [(0.5 * (pts_cam[u, 2] + pts_cam[v, 2]), u, v) for u, v in BONES if val_h[u] and val_h[v]],
        reverse=True,
    )
    for _, u, v in bone_depths:
        p1, p2 = tuple(np.rint(uv_h[u]).astype(int)), tuple(np.rint(uv_h[v]).astype(int))
        if max(abs(p1[0]), abs(p1[1]), abs(p2[0]), abs(p2[1])) > 8000:
            continue
        is_ref_bone = (u, v) in ((0, 10), (10, 11))
        lw = 4 if is_ref_bone else 3
        cv2.line(frame, p1, p2, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.line(frame, p1, p2, gold_col if is_ref_bone else line_col, lw, cv2.LINE_AA)

    for idx_n in np.argsort(pts_cam[:, 2])[::-1]:
        if not val_h[idx_n]:
            continue
        pt = tuple(np.rint(uv_h[idx_n]).astype(int))
        if abs(pt[0]) > 8000 or abs(pt[1]) > 8000:
            continue
        if idx_n == 0:
            nc, r_px = (60, 60, 255), 5
        elif idx_n in (4, 9, 14, 19, 24):
            nc, r_px = (120, 255, 120), 5
        elif idx_n in (10, 11):
            nc, r_px = gold_col, 5
        else:
            nc, r_px = (255, 255, 255), 4
        cv2.circle(frame, pt, r_px + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, r_px, nc, -1, cv2.LINE_AA)

    if val_tag[0] and val_ref[0]:
        o_pt, r_pt = tuple(np.rint(uv_tag[0]).astype(int)), tuple(np.rint(uv_ref[0]).astype(int))
        if max(abs(o_pt[0]), abs(o_pt[1]), abs(r_pt[0]), abs(r_pt[1])) < 8000:
            for step_i in range(0, 10, 2):
                a_p = tuple(
                    np.rint(uv_tag[0] + (step_i / 10.0) * (uv_ref[0] - uv_tag[0])).astype(int)
                )
                b_p = tuple(
                    np.rint(uv_tag[0] + ((step_i + 1) / 10.0) * (uv_ref[0] - uv_tag[0])).astype(int)
                )
                cv2.line(frame, a_p, b_p, (0, 255, 100), 2, cv2.LINE_AA)
            cv2.circle(frame, r_pt, 7, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(frame, r_pt, 5, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.drawMarker(frame, r_pt, (0, 0, 0), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)

    if np.all(val_tag):
        o_pt = tuple(np.rint(uv_tag[0]).astype(int))
        if max(abs(o_pt[0]), abs(o_pt[1])) < 8000:
            for j, ac in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0)), 1):
                end_pt = tuple(np.rint(uv_tag[j]).astype(int))
                cv2.arrowedLine(
                    frame, o_pt, end_pt, ac, 3 if is_obs else 2, cv2.LINE_AA, tipLength=0.28
                )
                if is_obs:
                    _put_text(frame, "XYZ"[j - 1], (end_pt[0] + 4, end_pt[1] - 4), ac, scale=0.5)
            cv2.circle(
                frame,
                o_pt,
                6 if is_obs else 5,
                (255, 255, 255) if is_obs else gold_col,
                -1 if is_obs else 2,
                cv2.LINE_AA,
            )
            if is_obs:
                cv2.circle(frame, o_pt, 8, (0, 0, 0), 2, cv2.LINE_AA)
