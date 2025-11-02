#!/usr/bin/env python3
"""track_anchor.py

Display an input PNG image side-by-side: left is original, right is with bounding boxes.

Usage:
  python track_anchor.py image.png [--bounding boxes.txt]

If --bounding is provided the app will load rectangles from the text file and draw them
on the right image (different color per rectangle). If not provided, a default file
named <basename>__0.txt will be created and the GUI allows the user to draw rectangles
with the mouse and either save ('s') or discard ('q' or Esc) them.

Controls:
  Left mouse drag on right image: draw rectangle
  r: remove last rectangle
  c: clear all rectangles
  s: save rectangles to bounding file
  q or Esc: quit (if not saved, changes are discarded)

The bounding file format: each line contains four integers x1,y1,x2,y2
where coordinates are in the original image pixel space.
"""

import argparse
import os
import sys
import random
from typing import List, Tuple

import cv2
import numpy as np

Rect = Tuple[int, int, int, int]


def parse_bounding_file(path: str) -> List[Rect]:
    rects: List[Rect] = []
    if not os.path.exists(path):
        return rects
    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            # support comma or whitespace separated
            if ',' in s:
                parts = s.split(',')
            else:
                parts = s.split()
            try:
                x1, y1, x2, y2 = [int(p) for p in parts]
                rects.append((x1, y1, x2, y2))
            except Exception:
                # ignore malformed lines
                continue
    return rects


def save_bounding_file(path: str, rects: List[Rect]) -> None:
    with open(path, "w") as f:
        for (x1, y1, x2, y2) in rects:
            f.write(f"{x1},{y1},{x2},{y2}\n")


def random_color_from_index(i: int) -> Tuple[int, int, int]:
    random.seed(i)
    return (int(random.random() * 255), int(random.random() * 255), int(random.random() * 255))


class TrackAnchorGUI:
    def __init__(self, image_path: str, bounding_path: str):
        self.image_path = image_path
        self.bounding_path = bounding_path

        self.img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if self.img is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        # ensure BGR 3-channel for display
        if self.img.ndim == 2:
            self.img = cv2.cvtColor(self.img, cv2.COLOR_GRAY2BGR)
        elif self.img.shape[2] == 4:
            # drop alpha for display
            bgr = cv2.cvtColor(self.img, cv2.COLOR_BGRA2BGR)
            self.img = bgr

        self.h, self.w = self.img.shape[:2]

        self.rects: List[Rect] = parse_bounding_file(bounding_path)

        # drawing state
        self.drawing = False
        self.start_pt = (0, 0)
        self.current_pt = (0, 0)
        # appearance / mode
        # rectangle line thickness (in pixels). minimum 1 for visible thin lines.
        self.rect_thickness = 1
        # dot mode: when True draw a dot at the center of each rectangle instead of rectangle outline
        self.dot_mode = False

        # window names
        self.win_name = "Track Anchor"
        # stretch mode: when True the combined image is scaled to fit the window while
        # keeping aspect ratio. Mouse events are mapped back to original image coords.
        self.stretch_mode = False
        # current scale factor used when stretch_mode is enabled
        self.scale = 1.0

        # create resizable window before the first display so we can query window size
        cv2.namedWindow(self.win_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.win_name, self._mouse_callback)

        # create initial side-by-side display
        self.update_display()

    def update_display(self):
        # left: original; right: overlay copy
        left = self.img.copy()
        right = self.img.copy()

        # draw existing rectangles (or dots) on right
        for i, (x1, y1, x2, y2) in enumerate(self.rects):
            color = random_color_from_index(i)
            if self.dot_mode:
                # draw a small filled circle at the center
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                radius = max(2, self.rect_thickness + 1)
                cv2.circle(right, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)
            else:
                # draw thin rectangle outline using configured thickness
                cv2.rectangle(right, (x1, y1), (x2, y2), color, max(1, int(self.rect_thickness)), lineType=cv2.LINE_AA)

        # if currently drawing, show current rect or center dot on the right
        if self.drawing:
            x1, y1 = self.start_pt
            x2, y2 = self.current_pt
            if self.dot_mode:
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                radius = max(2, self.rect_thickness + 1)
                cv2.circle(right, (cx, cy), radius, (0, 255, 255), -1, lineType=cv2.LINE_AA)
            else:
                cv2.rectangle(right, (x1, y1), (x2, y2), (0, 255, 255), max(1, int(self.rect_thickness)), lineType=cv2.LINE_AA)

        # compose side-by-side
        combined = np.zeros((self.h, self.w * 2, 3), dtype=np.uint8)
        combined[:, : self.w] = left
        combined[:, self.w :] = right

        # draw instructions
        mode_text = "DOT" if self.dot_mode else "RECT"
        stretch_text = "ON" if self.stretch_mode else "OFF"
        text = (
            f"Left: original   Right: overlay | mode={mode_text} thickness={self.rect_thickness} stretch={stretch_text} | "
            "drag to draw | s=save r=undo c=clear +/- thickness d=toggle-mode f=fit q=quit"
        )
        cv2.putText(combined, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        # if stretch mode, scale combined to fit the current window while keeping aspect ratio
        if self.stretch_mode:
            try:
                # get window rect: (x, y, w, h)
                _, _, win_w, win_h = cv2.getWindowImageRect(self.win_name)
            except Exception:
                win_w, win_h = combined.shape[1], combined.shape[0]

            if win_w > 0 and win_h > 0:
                scale_x = win_w / float(combined.shape[1])
                scale_y = win_h / float(combined.shape[0])
                scale = min(scale_x, scale_y)
            else:
                scale = 1.0

            scale = max(0.01, scale)
            self.scale = scale
            new_w = max(1, int(combined.shape[1] * scale))
            new_h = max(1, int(combined.shape[0] * scale))
            # choose interpolation based on scaling direction
            if scale < 1.0:
                interp = cv2.INTER_AREA
            else:
                interp = cv2.INTER_LINEAR
            self.display_image = cv2.resize(combined, (new_w, new_h), interpolation=interp)
        else:
            self.scale = 1.0
            self.display_image = combined

    def _mouse_callback(self, event, x, y, flags, param):
        # x,y are in combined image coords; we only want mouse events on the right image
        if x < self.w:
            return
        # convert to right-image coordinates
        rx = x - self.w
        ry = y

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_pt = (rx, ry)
            self.current_pt = (rx, ry)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.current_pt = (rx, ry)
                self.update_display()
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                x1, y1 = self.start_pt
                x2, y2 = self.current_pt
                # normalize coordinates
                nx1, nx2 = sorted([int(x1), int(x2)])
                ny1, ny2 = sorted([int(y1), int(y2)])
                if nx2 - nx1 > 0 and ny2 - ny1 > 0:
                    self.rects.append((nx1, ny1, nx2, ny2))
                self.drawing = False
                self.update_display()

    def run(self):
        saved = False
        while True:
            self.update_display()
            cv2.imshow(self.win_name, self.display_image)
            key = cv2.waitKey(20) & 0xFF
            if key == 27 or key == ord('q'):
                # quit, discard unless previously saved
                break
            elif key == ord('s'):
                try:
                    save_bounding_file(self.bounding_path, self.rects)
                    print(f"Saved {len(self.rects)} rect(s) to {self.bounding_path}")
                    saved = True
                except Exception as e:
                    print(f"Error saving file: {e}")
            elif key == ord('+') or key == ord('='):
                # increase thickness
                self.rect_thickness = min(10, self.rect_thickness + 1)
                self.update_display()
            elif key == ord('-') or key == ord('_'):
                # decrease thickness, minimum 1
                self.rect_thickness = max(1, self.rect_thickness - 1)
                self.update_display()
            elif key == ord('d'):
                # toggle dot mode
                self.dot_mode = not self.dot_mode
                self.update_display()
            elif key == ord('r'):
                # remove last
                if self.rects:
                    self.rects.pop()
                    self.update_display()
            elif key == ord('c'):
                # clear
                self.rects = []
                self.update_display()

        cv2.destroyAllWindows()


def main(argv):
    p = argparse.ArgumentParser(description="Display PNG side-by-side and manage bounding boxes")
    p.add_argument("image", help="input PNG image file")
    p.add_argument("--bounding", "-b", help="bounding text file with x1,y1,x2,y2 per line", default=None)
    args = p.parse_args(argv)

    image_path = args.image
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        sys.exit(1)

    if args.bounding is None:
        base, _ = os.path.splitext(image_path)
        bounding_path = f"{base}__0.txt"
    else:
        bounding_path = args.bounding

    gui = TrackAnchorGUI(image_path, bounding_path)
    gui.run()


if __name__ == "__main__":
    main(sys.argv[1:])
