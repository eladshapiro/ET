"""
SAM Click-to-Polygon: Interactive object segmentation for semi-automated polygon drawing.

Click on objects (bushes, trees, walls, etc.) in a video frame to generate
segmentation masks, then accept them as polygons compatible with the ET pipeline.

Usage:
    python sam_click_to_polygon.py                      # use first video source from config
    python sam_click_to_polygon.py --sensor 0            # specific sensor
    python sam_click_to_polygon.py --video path/to.mp4   # direct video path
    python sam_click_to_polygon.py --image path/to.png   # single image

Controls:
    Left-click       Add positive point (include this object)
    Right-click      Add negative point (exclude this area)
    1 / 2 / 3        Switch between SAM's 3 mask candidates
    Enter            Accept current mask as polygon
    R                Reset points (start over on same frame)
    Space            Advance to next frame
    +/-              Increase/decrease polygon simplification
    S                Save all accepted polygons to polygons.json
    H                Toggle help overlay
    ESC              Exit
"""

import argparse
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=".*smallest subnormal.*")

import cv2
import numpy as np
import torch

# Compat shim: transformers 5.x references torch.float8_e8m0fnu, a dtype that only
# exists in torch >= 2.6. This env runs torch 2.5.1, so the SAM model module fails
# to import ("Could not import module 'SamModel'") without this placeholder. SAM
# (sam-vit-base) does not use this dtype, so aliasing it is safe.
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = torch.uint8

from transformers import SamModel, SamProcessor
from PIL import Image

# ---------------------------------------------------------------------------
# Config loading (optional — works standalone too)
# ---------------------------------------------------------------------------

def load_video_source(sensor_id=0):
    """Try to load video source from ET config.yml."""
    try:
        from config_loader import load_config, per_sensor
        cfg = load_config()
        vs = per_sensor(cfg, "videoSource", sensor_id)
        return vs["source"]
    except Exception as e:
        print(f"Could not load config: {e}")
        return None


# ---------------------------------------------------------------------------
# SAM wrapper
# ---------------------------------------------------------------------------

class SAMSegmentor:
    """Wraps HuggingFace transformers SAM for point-prompt segmentation."""

    MODEL_ID = "facebook/sam-vit-base"  # ~375 MB, smallest SAM variant

    def __init__(self, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"Loading SAM model ({self.MODEL_ID}) on {device}...")
        t0 = time.time()
        # Try local cache first, fall back to download
        try:
            self.processor = SamProcessor.from_pretrained(
                self.MODEL_ID, local_files_only=True, use_fast=False)
            self.model = SamModel.from_pretrained(
                self.MODEL_ID, local_files_only=True).to(device)
        except OSError:
            print("Model not cached locally, downloading...")
            self.processor = SamProcessor.from_pretrained(
                self.MODEL_ID, use_fast=False)
            self.model = SamModel.from_pretrained(self.MODEL_ID).to(device)
        self.model.eval()
        print(f"SAM loaded in {time.time() - t0:.1f}s")

        # Cache image embeddings for repeated queries on same image
        self._cached_embedding = None
        self._cached_image_hash = None

    def _get_image_embedding(self, image_rgb: np.ndarray):
        """Compute and cache the image embedding."""
        h = hash(image_rgb.tobytes()[:4096])  # quick hash from first bytes
        if h == self._cached_image_hash and self._cached_embedding is not None:
            return self._cached_embedding

        pil_image = Image.fromarray(image_rgb)
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            self._cached_embedding = self.model.get_image_embeddings(inputs["pixel_values"])
        self._cached_image_hash = h
        return self._cached_embedding

    def segment(self, image_rgb: np.ndarray,
                positive_points: list,
                negative_points: list = None):
        """
        Run SAM with point prompts.

        Args:
            image_rgb: H×W×3 uint8 array (RGB)
            positive_points: list of (x, y) tuples — include these regions
            negative_points: list of (x, y) tuples — exclude these regions

        Returns:
            masks: 3×H×W bool array (3 candidate masks, sorted by confidence)
            scores: 3-element float array (IoU scores for each mask)
        """
        if not positive_points:
            return np.zeros((3, image_rgb.shape[0], image_rgb.shape[1]), dtype=bool), \
                   np.zeros(3)

        # Build point coords and labels
        all_points = list(positive_points)
        labels = [1] * len(positive_points)
        if negative_points:
            all_points.extend(negative_points)
            labels.extend([0] * len(negative_points))

        input_points = [all_points]  # batch dim
        input_labels = [labels]

        image_embedding = self._get_image_embedding(image_rgb)

        pil_image = Image.fromarray(image_rgb)
        inputs = self.processor(
            images=pil_image,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt",
        ).to(self.device)

        # Replace pixel_values with cached embedding
        inputs.pop("pixel_values", None)

        with torch.no_grad():
            outputs = self.model(
                image_embeddings=image_embedding,
                input_points=inputs["input_points"],
                input_labels=inputs["input_labels"],
            )

        # Post-process masks to original image size
        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )

        masks_np = masks[0].squeeze(0).numpy()  # 3×H×W
        scores_np = outputs.iou_scores[0].squeeze(0).cpu().numpy()  # 3

        # Sort by score descending
        order = np.argsort(-scores_np)
        masks_np = masks_np[order]
        scores_np = scores_np[order]

        return masks_np, scores_np


# ---------------------------------------------------------------------------
# Mask → Polygon conversion
# ---------------------------------------------------------------------------


def mask_to_polygons(mask: np.ndarray, epsilon_frac: float = 0.003,
                     min_area: int = 100):
    """
    Convert a binary mask to a list of polygon contours.

    Args:
        mask: H×W bool/uint8 array
        epsilon_frac: Douglas-Peucker simplification factor (fraction of perimeter)
        min_area: minimum contour area to keep

    Returns:
        list of Nx2 int arrays (polygon vertices)
    """
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

    polygons = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        eps = epsilon_frac * peri
        approx = cv2.approxPolyDP(cnt, eps, True)
        if len(approx) >= 3:
            polygons.append(approx.reshape(-1, 2))

    # Sort by area descending — largest polygon first
    polygons.sort(key=lambda p: cv2.contourArea(p), reverse=True)
    return polygons


# ---------------------------------------------------------------------------
# Interactive UI
# ---------------------------------------------------------------------------

COLOR_PALETTE = [
    (255,   0,   0), (  0, 255,   0), (  0,   0, 255),
    (255, 255,   0), (255,   0, 255), (  0, 255, 255),
    (255, 128,   0), (128,   0, 255), (  0, 128, 255),
    (128, 128,   0),
]
FONT = cv2.FONT_HERSHEY_SIMPLEX
WIN = "SAM Click-to-Polygon"


class ClickToPolygonUI:
    """Interactive OpenCV UI for SAM-based polygon generation."""

    def __init__(self, sam: SAMSegmentor, frame_bgr: np.ndarray,
                 display_width: int = 1200):
        self.sam = sam
        self.frame_bgr = frame_bgr
        self.frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self.h, self.w = frame_bgr.shape[:2]

        # Display scaling
        if self.w > display_width:
            self.scale = display_width / self.w
        else:
            self.scale = 1.0
        self.disp_w = int(self.w * self.scale)
        self.disp_h = int(self.h * self.scale)

        # Interaction state
        self.positive_points = []   # [(x,y), ...] in original resolution
        self.negative_points = []
        self.masks = None           # 3×H×W
        self.scores = None          # 3
        self.active_mask_idx = 1    # default to mask 2 (medium scope)
        self.epsilon_frac = 0.003   # polygon simplification
        self.current_polygons = []  # polygon contours from current mask

        # Accepted polygons (ready to save)
        self.accepted_polygons = []  # [{"points": [[x,y],...], "label": str}, ...]
        self.help_visible = True

    def _disp_to_orig(self, dx, dy):
        """Convert display coords to original frame coords."""
        return int(dx / self.scale), int(dy / self.scale)

    def _orig_to_disp(self, ox, oy):
        """Convert original frame coords to display coords."""
        return int(ox * self.scale), int(oy * self.scale)

    def _run_sam(self):
        """Run SAM with current points."""
        if not self.positive_points:
            self.masks = None
            self.scores = None
            self.current_polygons = []
            return

        t0 = time.time()
        self.masks, self.scores = self.sam.segment(
            self.frame_rgb, self.positive_points, self.negative_points
        )
        dt = time.time() - t0
        print(f"SAM inference: {dt*1000:.0f}ms | "
              f"scores: {', '.join(f'{s:.3f}' for s in self.scores)}")
        self._update_polygons()

    def _update_polygons(self):
        """Extract polygons from current active mask."""
        if self.masks is None:
            self.current_polygons = []
            return
        mask = self.masks[self.active_mask_idx]
        self.current_polygons = mask_to_polygons(mask, self.epsilon_frac)

    def _render(self):
        """Render the current state."""
        # Start with display-sized frame
        canvas = cv2.resize(self.frame_bgr, (self.disp_w, self.disp_h))

        # Draw accepted polygons
        for i, poly_data in enumerate(self.accepted_polygons):
            color = COLOR_PALETTE[i % len(COLOR_PALETTE)]
            pts = np.array(poly_data["points"], dtype=np.float32)
            disp_pts = (pts * self.scale).astype(np.int32)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [disp_pts], color)
            cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0, dst=canvas)
            cv2.polylines(canvas, [disp_pts], True, color, 2)
            cx, cy = self._poly_centroid(disp_pts)
            label = poly_data.get("label", f"poly_{i}")
            cv2.putText(canvas, label, (cx - 20, cy),
                        FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw only the polygon that Enter will accept (largest one)
        if self.current_polygons:
            poly = self.current_polygons[0]  # largest = what Enter accepts
            disp_pts = (poly.astype(np.float32) * self.scale).astype(np.int32)
            # Filled cyan overlay
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [disp_pts], (255, 255, 0))
            cv2.addWeighted(overlay, 0.4, canvas, 0.6, 0, dst=canvas)
            # Green outline
            cv2.polylines(canvas, [disp_pts], True, (0, 255, 0), 2)

        # Draw positive points (green circles)
        for px, py in self.positive_points:
            dx, dy = self._orig_to_disp(px, py)
            cv2.circle(canvas, (dx, dy), 6, (0, 255, 0), -1)
            cv2.circle(canvas, (dx, dy), 6, (255, 255, 255), 1)

        # Draw negative points (red circles with X)
        for px, py in self.negative_points:
            dx, dy = self._orig_to_disp(px, py)
            cv2.circle(canvas, (dx, dy), 6, (0, 0, 255), -1)
            cv2.circle(canvas, (dx, dy), 6, (255, 255, 255), 1)
            cv2.line(canvas, (dx-4, dy-4), (dx+4, dy+4), (255,255,255), 1)
            cv2.line(canvas, (dx-4, dy+4), (dx+4, dy-4), (255,255,255), 1)

        # Status bar
        self._draw_status_bar(canvas)

        # Help overlay
        if self.help_visible:
            self._draw_help(canvas)

        return canvas

    def _draw_status_bar(self, canvas):
        h, w = canvas.shape[:2]
        bar_h = 32
        cv2.rectangle(canvas, (0, h - bar_h), (w, h), (30, 30, 30), -1)

        score_str = ""
        if self.scores is not None:
            score_str = (f"  Mask {self.active_mask_idx+1}/3 "
                         f"(IoU={self.scores[self.active_mask_idx]:.3f})")

        n_pos = len(self.positive_points)
        n_neg = len(self.negative_points)
        n_acc = len(self.accepted_polygons)

        text = (f"Points: {n_pos}+ {n_neg}-{score_str}  |  "
                f"eps={self.epsilon_frac:.4f}  |  "
                f"Accepted: {n_acc}  |  [H]=help")
        cv2.putText(canvas, text, (8, h - 10),
                    FONT, 0.42, (200, 200, 200), 1, cv2.LINE_AA)

    def _draw_help(self, canvas):
        lines = [
            "SAM CLICK-TO-POLYGON",
            "",
            "Left-click      add point (include)",
            "Right-click     add point (exclude)",
            "1 / 2 / 3       switch mask candidate",
            "Enter           accept polygon",
            "R               reset points",
            "Space           next frame",
            "+ / -           adjust simplification",
            "S               save polygons.json",
            "H               toggle this help",
            "ESC             exit",
        ]
        pad, line_h = 12, 20
        panel_w = 300
        panel_h = pad * 2 + line_h * len(lines)
        x0, y0 = 10, 10

        # Semi-transparent background
        y1 = min(y0 + panel_h, canvas.shape[0])
        x1 = min(x0 + panel_w, canvas.shape[1])
        roi = canvas[y0:y1, x0:x1]
        dark = np.zeros_like(roi)
        cv2.addWeighted(dark, 0.75, roi, 0.25, 0, dst=roi)
        canvas[y0:y1, x0:x1] = roi

        for i, line in enumerate(lines):
            if i == 0:
                color, scale = (0, 220, 255), 0.5
            else:
                color, scale = (220, 220, 220), 0.4
            cv2.putText(canvas, line,
                        (x0 + pad, y0 + pad + line_h * (i + 1) - 4),
                        FONT, scale, color, 1, cv2.LINE_AA)

    @staticmethod
    def _poly_centroid(pts):
        m = cv2.moments(pts)
        if m["m00"] != 0:
            return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        return int(pts[0, 0]), int(pts[0, 1])

    def _accept_polygon(self):
        """Accept the current best polygon from SAM mask."""
        if not self.current_polygons:
            print("No polygon to accept.")
            return

        # Take the largest polygon from the current mask
        poly = self.current_polygons[0]
        label = f"object_{len(self.accepted_polygons) + 1}"
        self.accepted_polygons.append({
            "points": poly.tolist(),
            "label": label,
            "weight": 1.0,
        })
        print(f"Accepted polygon '{label}' with {len(poly)} vertices")

        # Reset for next object
        self.positive_points.clear()
        self.negative_points.clear()
        self.masks = None
        self.scores = None
        self.current_polygons = []

    def save_polygons(self, path="polygons_sam.json"):
        """Save accepted polygons in ET-compatible format."""
        if not self.accepted_polygons:
            print("No polygons to save.")
            return

        # Build label registry
        labels = {}
        for i, poly_data in enumerate(self.accepted_polygons):
            label = poly_data["label"]
            if label not in labels:
                color = list(COLOR_PALETTE[i % len(COLOR_PALETTE)])
                labels[label] = {"id": i + 1, "color": color}

        data = {
            "polygons": self.accepted_polygons,
            "labels": labels,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Saved {len(self.accepted_polygons)} polygons to {path}")

        # Also save mask
        mask = np.zeros((self.h, self.w), dtype=np.uint8)
        for poly_data in self.accepted_polygons:
            label = poly_data["label"]
            label_id = labels[label]["id"]
            pts = np.array(poly_data["points"], dtype=np.int32)
            cv2.fillPoly(mask, [pts], label_id)
        mask_path = path.replace(".json", "_mask.npy")
        np.save(mask_path, mask)
        print(f"Saved mask to {mask_path}")

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            ox, oy = self._disp_to_orig(x, y)
            self.positive_points.append((ox, oy))
            self._run_sam()
        elif event == cv2.EVENT_RBUTTONDOWN:
            ox, oy = self._disp_to_orig(x, y)
            self.negative_points.append((ox, oy))
            if self.positive_points:
                self._run_sam()

    def run(self):
        """Main event loop."""
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self._on_mouse)

        print("\nReady! Click on objects to segment them.")
        print("Press H for help.\n")

        while True:
            canvas = self._render()
            cv2.imshow(WIN, canvas)

            key = cv2.waitKey(30)
            if key == -1:
                continue

            k = key & 0xFF

            if k == 27:  # ESC
                break
            elif k == ord('h') or k == ord('H'):
                self.help_visible = not self.help_visible
            elif k == ord('r') or k == ord('R'):
                self.positive_points.clear()
                self.negative_points.clear()
                self.masks = None
                self.scores = None
                self.current_polygons = []
                print("Reset points.")
            elif k == ord('1'):
                if self.masks is not None:
                    self.active_mask_idx = 0
                    self._update_polygons()
            elif k == ord('2'):
                if self.masks is not None:
                    self.active_mask_idx = 1
                    self._update_polygons()
            elif k == ord('3'):
                if self.masks is not None:
                    self.active_mask_idx = 2
                    self._update_polygons()
            elif k == 13 or k == 0x8d:  # Enter
                self._accept_polygon()
            elif k == ord('+') or k == ord('='):
                self.epsilon_frac = min(0.05, self.epsilon_frac * 1.5)
                self._update_polygons()
                print(f"Simplification: {self.epsilon_frac:.4f}")
            elif k == ord('-') or k == ord('_'):
                self.epsilon_frac = max(0.0005, self.epsilon_frac / 1.5)
                self._update_polygons()
                print(f"Simplification: {self.epsilon_frac:.4f}")
            elif k == ord('s') or k == ord('S'):
                self.save_polygons()

        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Frame grabbing
# ---------------------------------------------------------------------------

def grab_frame(source):
    """Open video source and return first valid frame (BGR)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video source: {source}")
        sys.exit(1)

    ret, frame = cap.read()
    if not ret:
        print("ERROR: Cannot read frame from video source.")
        cap.release()
        sys.exit(1)

    print(f"Frame: {frame.shape[1]}x{frame.shape[0]}")
    cap.release()
    return frame


class VideoFrameIterator:
    """Yields frames from a video source on demand."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open: {source}")
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1

    def next_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def release(self):
        self.cap.release()


# ---------------------------------------------------------------------------
# Multi-frame interactive loop
# ---------------------------------------------------------------------------

def run_interactive(source, display_width=1200):
    """Full interactive session: load SAM, iterate frames, click to segment."""
    sam = SAMSegmentor()

    video = VideoFrameIterator(source)
    frame = video.next_frame()
    if frame is None:
        print("ERROR: no frames in source")
        return

    ui = ClickToPolygonUI(sam, frame, display_width)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, ui._on_mouse)

    print("\nReady! Click on objects to segment them.")
    print("Press H for help, Space for next frame.\n")

    while True:
        canvas = ui._render()
        cv2.imshow(WIN, canvas)

        key = cv2.waitKey(30)
        if key == -1:
            continue

        k = key & 0xFF

        if k == 27:  # ESC
            break
        elif k == ord(' '):
            # Next frame — keep accepted polygons
            next_f = video.next_frame()
            if next_f is not None:
                accepted = ui.accepted_polygons  # carry over
                ui = ClickToPolygonUI(sam, next_f, display_width)
                ui.accepted_polygons = accepted
                cv2.setMouseCallback(WIN, ui._on_mouse)
                print("Advanced to next frame.")
            else:
                print("No more frames.")
        elif k == ord('h') or k == ord('H'):
            ui.help_visible = not ui.help_visible
        elif k == ord('r') or k == ord('R'):
            ui.positive_points.clear()
            ui.negative_points.clear()
            ui.masks = None
            ui.scores = None
            ui.current_polygons = []
            print("Reset points.")
        elif k == ord('1'):
            if ui.masks is not None:
                ui.active_mask_idx = 0
                ui._update_polygons()
        elif k == ord('2'):
            if ui.masks is not None:
                ui.active_mask_idx = 1
                ui._update_polygons()
        elif k == ord('3'):
            if ui.masks is not None:
                ui.active_mask_idx = 2
                ui._update_polygons()
        elif k == 13 or k == 0x8d:  # Enter
            ui._accept_polygon()
        elif k == ord('+') or k == ord('='):
            ui.epsilon_frac = min(0.05, ui.epsilon_frac * 1.5)
            ui._update_polygons()
            print(f"Simplification: {ui.epsilon_frac:.4f}")
        elif k == ord('-') or k == ord('_'):
            ui.epsilon_frac = max(0.0005, ui.epsilon_frac / 1.5)
            ui._update_polygons()
            print(f"Simplification: {ui.epsilon_frac:.4f}")
        elif k == ord('s') or k == ord('S'):
            ui.save_polygons()

    video.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="SAM Click-to-Polygon: click objects to generate polygons"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sensor", type=int, default=None,
                       help="Sensor ID from config.yml")
    group.add_argument("--video", type=str, default=None,
                       help="Direct path to video file")
    group.add_argument("--image", type=str, default=None,
                       help="Direct path to an image file")

    parser.add_argument("--display-width", type=int, default=1200,
                        help="Max display width (default: 1200)")
    parser.add_argument("--model", type=str, default=None,
                        help="SAM model ID (default: facebook/sam-vit-base)")

    args = parser.parse_args()

    # Override model if specified
    if args.model:
        SAMSegmentor.MODEL_ID = args.model

    # Determine source
    if args.image:
        source = args.image
        if not os.path.exists(source):
            print(f"ERROR: Image not found: {source}")
            sys.exit(1)
        sam = SAMSegmentor()
        frame = cv2.imread(source)
        if frame is None:
            print(f"ERROR: Cannot read image: {source}")
            sys.exit(1)
        print(f"Image: {frame.shape[1]}x{frame.shape[0]}")
        ui = ClickToPolygonUI(sam, frame, args.display_width)
        ui.run()
    else:
        if args.video:
            source = args.video
        else:
            sensor_id = args.sensor if args.sensor is not None else 0
            source = load_video_source(sensor_id)
            if source is None:
                print("ERROR: No video source. Use --video or --sensor.")
                sys.exit(1)

        if not os.path.exists(source) and not source.startswith("rtsp"):
            print(f"ERROR: Source not found: {source}")
            sys.exit(1)

        print(f"Source: {source}")
        run_interactive(source, args.display_width)


if __name__ == "__main__":
    main()
