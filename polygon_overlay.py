# polygon_overlay.py
import json
import os
import cv2
import numpy as np


class PolygonOverlay:
    def __init__(self, polygons_json="polygons.json", alpha=0.25, thickness=2, font_scale=0.45):
        self.polygons_json = polygons_json
        self.alpha = float(alpha)
        self.thickness = int(thickness)
        self.font_scale = float(font_scale)

        self.polygons = []          # list of {"points":[[x,y],...], "label":str, "weight":float}
        self.label_registry = {}    # label -> {"id": int, "color": [B,G,R]}
        self._ok = False

        self.reload()

    def reload(self):
        self.polygons = []
        self.label_registry = {}
        self._ok = False

        if not os.path.exists(self.polygons_json):
            return

        try:
            with open(self.polygons_json, "r") as f:
                data = json.load(f)

            self.polygons = data.get("polygons", []) or []
            self.label_registry = data.get("labels", {}) or {}

            # normalize registry keys: labels dict might be saved as label->info OR id->label in some older variants
            # We want label->info with "color".
            # If it's id->label, we can’t draw colors; just mark not-ok.
            if self.label_registry and all(isinstance(k, str) and k.isdigit() for k in self.label_registry.keys()):
                # looks like {"0":"All"} style
                self._ok = False
                return

            self._ok = True
        except Exception:
            self._ok = False

    @staticmethod
    def _map_points(points, crop, disp_w, disp_h, full_w, full_h):
        """
        points: list[[x,y],...], in FULL-frame coords.
        crop: (px,py,cw,ch) in FULL coords (PanZoomProcessor.current_crop) OR None => full frame.
        returns np.int32 Nx2 in DISPLAY coords.
        """
        if crop is None:
            px, py, cw, ch = 0, 0, int(full_w), int(full_h)
        else:
            px, py, cw, ch = map(int, crop)

        cw = max(1, cw)
        ch = max(1, ch)

        sx = float(disp_w) / float(cw)
        sy = float(disp_h) / float(ch)

        pts = np.asarray(points, dtype=np.float32)
        pts[:, 0] = (pts[:, 0] - px) * sx
        pts[:, 1] = (pts[:, 1] - py) * sy

        return np.round(pts).astype(np.int32)

    @staticmethod
    def _centroid(pts_int32):
        m = cv2.moments(pts_int32)
        if m["m00"] != 0:
            return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        return int(pts_int32[0, 0]), int(pts_int32[0, 1])

    def draw(self, frame_bgr, crop, disp_w, disp_h, full_w, full_h):
        """
        Draw polygons onto *frame_bgr* (DISPLAY image).
        Returns drawn frame (new array). If not loaded, returns original.
        """
        if (not self._ok) or (not self.polygons) or (frame_bgr is None):
            return frame_bgr

        out = frame_bgr
        overlay = frame_bgr.copy()

        for poly in self.polygons:
            label = str(poly.get("label", "")).strip()
            pts = poly.get("points", None)
            if not label or not pts or len(pts) < 3:
                continue

            info = self.label_registry.get(label, None)
            if not info or "color" not in info:
                continue

            color = tuple(int(x) for x in info["color"])  # BGR
            pts_d = self._map_points(pts, crop, disp_w, disp_h, full_w, full_h)

            cv2.polylines(overlay, [pts_d], True, color, self.thickness, lineType=cv2.LINE_AA)

            # ---- label with outline (bold/clear) ----
            cx, cy = self._centroid(pts_d)
            txt = label

            # outline (black, thicker)
            cv2.putText(
                overlay, txt, (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                (0, 0, 0),
                thickness=2,
                lineType=cv2.LINE_AA
            )

            # foreground (label color)
            cv2.putText(
                overlay, txt, (cx, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                color,
                thickness=1,
                lineType=cv2.LINE_AA
            )

        # blend
        cv2.addWeighted(overlay, self.alpha, out, 1.0 - self.alpha, 0, dst=out)
        return out
