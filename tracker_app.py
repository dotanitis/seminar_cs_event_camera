#!/usr/bin/env python3
"""
Simple video object tracker GUI.

Usage:
    python tracker_app.py /path/to/video.mp4

Features:
- Left pane: original frame
- Right pane: annotated frame (bbox shown)
- Left/Right arrow keys: navigate frames
- Click on right pane: attempt automatic bbox detection (template matching);
  if detection fails a manual ROI selector will open.
- Track button: starts playback and tracks the single object using template-matching
- 's' key: save current bbox to a file named <video_basename>__0.txt next to the video
- On startup, if that __0.txt exists it will be loaded and drawn on the right pane

Notes: This implementation uses OpenCV template-matching for simple tracking
so it works with opencv-python (no extra contrib trackers required).
"""

import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk


class TrackerApp:
    def __init__(self, video_path):
        if not os.path.exists(video_path):
            raise FileNotFoundError(video_path)
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open video")

        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # display sizing
        max_panel_w = 640
        scale = min(1.0, max_panel_w / self.width)
        self.disp_w = int(self.width * scale)
        self.disp_h = int(self.height * scale)
        self.scale = scale


        self.current_index = 0
        self.playing = False
        self.tracking = False

        # per-frame bboxes: list of (x1,y1,x2,y2) or None, length == frame_count
        self.bboxes = [None] * max(1, self.frame_count)
        # template used for template-matching tracker (grayscale)
        self.template = None

        # try to load saved bbox
        self.bbox_file = self._bbox_filename()
        if os.path.exists(self.bbox_file):
            try:
                # load per-frame bboxes
                loaded = self._read_bbox_file(self.bbox_file)
                if loaded:
                    # ensure list of correct length
                    for i in range(min(len(loaded), len(self.bboxes))):
                        self.bboxes[i] = loaded[i]
                    print(f"Loaded {sum(1 for x in self.bboxes if x)} bboxes from {self.bbox_file}")
            except Exception:
                print("Failed to load bbox file")

        # Tkinter setup
        self.root = tk.Tk()
        self.root.title(f"Tracker - {os.path.basename(video_path)}")

        self.left_canvas = tk.Canvas(self.root, width=self.disp_w, height=self.disp_h)
        self.right_canvas = tk.Canvas(self.root, width=self.disp_w, height=self.disp_h)
        self.left_canvas.grid(row=0, column=0)
        self.right_canvas.grid(row=0, column=1)

        controls = ttk.Frame(self.root)
        controls.grid(row=1, column=0, columnspan=2, sticky="ew")

        self.track_btn = ttk.Button(controls, text="Track", command=self.toggle_track)
        self.track_btn.pack(side="left", padx=4, pady=4)

        self.play_btn = ttk.Button(controls, text="Play", command=self.toggle_play)
        self.play_btn.pack(side="left", padx=4)

        self.first_btn = ttk.Button(controls, text="First", command=self.goto_first)
        self.first_btn.pack(side="left", padx=4)

        self.last_btn = ttk.Button(controls, text="Last", command=self.goto_last)
        self.last_btn.pack(side="left", padx=4)

        # Save buttons
        self.save_track_btn = ttk.Button(controls, text="save video+bb", command=self.save_video_with_bboxes)
        self.save_track_btn.pack(side="left", padx=4)

        self.save_trace_btn = ttk.Button(controls, text="save video+trace", command=self.save_video_with_trace)
        self.save_trace_btn.pack(side="left", padx=4)

        # Save TXT and Quit buttons
        self.save_txt_btn = ttk.Button(controls, text="Save TXT", command=self.save_bbox)
        self.save_txt_btn.pack(side="left", padx=4)

        self.quit_btn = ttk.Button(controls, text="Quit", command=self._on_close)
        self.quit_btn.pack(side="left", padx=4)

        self.status_var = tk.StringVar()
        self.status_label = ttk.Label(controls, textvariable=self.status_var)
        self.status_label.pack(side="left", padx=10)

        # events
        self.root.bind('<Left>', lambda e: self.goto_frame(self.current_index - 1))
        self.root.bind('<Right>', lambda e: self.goto_frame(self.current_index + 1))
        self.root.bind('s', lambda e: self.save_bbox())
        self.right_canvas.bind('<Button-1>', self.on_right_click)

        # image handles
        self.left_image_tk = None
        self.right_image_tk = None

        # show initial
        self.show_frame(self.current_index)

    def _bbox_filename(self):
        base, _ = os.path.splitext(self.video_path)
        return f"{base}__0.txt"

    def _read_bbox_file(self, path):
        # read file with one line per frame: x1,y1,x2,y2 or -1,-1,-1,-1 for missing
        bboxes = []
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    bboxes.append(None)
                    continue
                parts = [p.strip() for p in line.replace(',', ' ').split() if p.strip()]
                if len(parts) >= 4:
                    try:
                        x1, y1, x2, y2 = map(int, parts[:4])
                        if x1 < 0 and y1 < 0 and x2 < 0 and y2 < 0:
                            bboxes.append(None)
                        else:
                            bboxes.append((x1, y1, x2, y2))
                    except Exception:
                        bboxes.append(None)
                else:
                    bboxes.append(None)
        return bboxes

    def _write_bbox_file(self, path, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        with open(path, 'w') as f:
            f.write(f"{x1},{y1},{x2},{y2}\n")

    def read_frame_at(self, idx):
        idx = max(0, min(idx, max(0, self.frame_count - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = self.cap.read()
        if not ret:
            return None
        return frame

    def show_frame(self, idx):
        frame = self.read_frame_at(idx)
        if frame is None:
            return
        self.current_index = idx
        self.current_frame = frame.copy()

        left_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        left_img = cv2.resize(left_img, (self.disp_w, self.disp_h), interpolation=cv2.INTER_LINEAR)
        left_pil = Image.fromarray(left_img)
        self.left_image_tk = ImageTk.PhotoImage(left_pil)
        self.left_canvas.create_image(0, 0, anchor='nw', image=self.left_image_tk)

        annotated = frame.copy()
        # draw bbox for this frame if present
        cur = self.bboxes[self.current_index] if 0 <= self.current_index < len(self.bboxes) else None
        if cur is not None:
            x1, y1, x2, y2 = cur
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        annotated = cv2.resize(annotated, (self.disp_w, self.disp_h), interpolation=cv2.INTER_LINEAR)
        right_pil = Image.fromarray(annotated)
        self.right_image_tk = ImageTk.PhotoImage(right_pil)
        self.right_canvas.create_image(0, 0, anchor='nw', image=self.right_image_tk)

        self.status_var.set(f"Frame {self.current_index+1}/{self.frame_count}")

    def on_right_click(self, event):
        # convert to video coords
        vx = int(event.x / self.scale)
        vy = int(event.y / self.scale)
        print(f"Click at display ({event.x},{event.y}) -> video ({vx},{vy})")
        frame = self.current_frame
        h, w = frame.shape[:2]
        # template size: 1/8th of width/height, clamped
        tw = max(20, min(200, w // 8))
        th = max(20, min(200, h // 8))
        x1 = max(0, vx - tw // 2)
        y1 = max(0, vy - th // 2)
        x2 = min(w, x1 + tw)
        y2 = min(h, y1 + th)
        template = frame[y1:y2, x1:x2]
        if template.size == 0:
            messagebox.showinfo("Detection", "Click location too close to border, try again")
            return

        found = self._match_template_in_frame(template, frame)
        if found is None:
            # fallback to manual ROI selection
            messagebox.showinfo("Detection", "Automatic detection failed; draw ROI in the OpenCV window")
            r = cv2.selectROI("Select ROI (press Enter/Space when done)", frame, fromCenter=False)
            cv2.destroyWindow("Select ROI (press Enter/Space when done)")
            if r[2] > 0 and r[3] > 0:
                fx, fy, fw, fh = map(int, r)
                bbox = (fx, fy, fx + fw, fy + fh)
                self.bboxes[self.current_index] = bbox
                self.template = cv2.cvtColor(frame[fy:fy+fh, fx:fx+fw], cv2.COLOR_BGR2GRAY)
                self.show_frame(self.current_index)
        else:
            x, y, w_t, h_t = found
            bbox = (x, y, x + w_t, y + h_t)
            self.bboxes[self.current_index] = bbox
            # update template from the selected region (color->gray)
            self.template = cv2.cvtColor(frame[bbox[1]:bbox[3], bbox[0]:bbox[2]], cv2.COLOR_BGR2GRAY)
            self.show_frame(self.current_index)

    def _match_template_in_frame(self, template, frame):
        # Accept template as either BGR or already-grayscale. Convert both to gray.
        if template is None:
            return None
        # template may be 2D (grayscale) or 3D (color)
        try:
            if template.ndim == 3 and template.shape[2] == 3:
                tpl = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
            else:
                tpl = template.copy()
        except Exception:
            # defensive fallback
            tpl = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)

        if frame is None:
            return None
        if frame.ndim == 3 and frame.shape[2] == 3:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            img = frame.copy()
        method = cv2.TM_CCOEFF_NORMED
        try:
            res = cv2.matchTemplate(img, tpl, method)
        except Exception as e:
            print("Template matching failed:", e)
            return None
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
        top_left = max_loc
        h, w = tpl.shape[:2]
        # require some threshold
        if max_val < 0.3:
            print(f"Low match score {max_val}")
            return None
        return (top_left[0], top_left[1], w, h)

    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.config(text="Pause" if self.playing else "Play")
        if self.playing:
            self._play_loop()

    def toggle_track(self):
        if self.tracking:
            # stop tracking
            self.tracking = False
            self.track_btn.config(text="Track")
            self.playing = False
            self.play_btn.config(text="Play")
        else:
            cur = self.bboxes[self.current_index] if 0 <= self.current_index < len(self.bboxes) else None
            if cur is None:
                messagebox.showinfo("Track", "No bounding box defined for this frame. Click to detect or draw one first.")
                return
            # create template from current bbox
            x1, y1, x2, y2 = cur
            tpl = self.current_frame[y1:y2, x1:x2]
            if tpl.size == 0:
                messagebox.showinfo("Track", "Invalid bounding box size")
                return
            self.template = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
            self.tracking = True
            self.track_btn.config(text="Stop Track")
            self.playing = True
            self.play_btn.config(text="Pause")
            self._play_loop()

    def _play_loop(self):
        # playback loop using after
        if not self.playing:
            return
        next_idx = self.current_index + 1
        if next_idx >= self.frame_count:
            self.playing = False
            self.play_btn.config(text="Play")
            return
        frame = self.read_frame_at(next_idx)
        if frame is None:
            self.playing = False
            self.play_btn.config(text="Play")
            return
        self.current_frame = frame.copy()
        if self.tracking and self.template is not None:
            m = self._match_template_in_frame(self.template, frame)
            if m is not None:
                x, y, w_t, h_t = m
                bbox = (x, y, x + w_t, y + h_t)
                # store bbox for this frame
                self.bboxes[self.current_index] = bbox
                # update template for next matches
                try:
                    self.template = cv2.cvtColor(frame[y:y+h_t, x:x+w_t], cv2.COLOR_BGR2GRAY)
                except Exception:
                    pass

        # draw
        left_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        left_img = cv2.resize(left_img, (self.disp_w, self.disp_h), interpolation=cv2.INTER_LINEAR)
        left_pil = Image.fromarray(left_img)
        self.left_image_tk = ImageTk.PhotoImage(left_pil)
        self.left_canvas.create_image(0, 0, anchor='nw', image=self.left_image_tk)

        annotated = frame.copy()
        cur = self.bboxes[self.current_index] if 0 <= self.current_index < len(self.bboxes) else None
        if cur is not None:
            x1, y1, x2, y2 = cur
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        annotated = cv2.resize(annotated, (self.disp_w, self.disp_h), interpolation=cv2.INTER_LINEAR)
        right_pil = Image.fromarray(annotated)
        self.right_image_tk = ImageTk.PhotoImage(right_pil)
        self.right_canvas.create_image(0, 0, anchor='nw', image=self.right_image_tk)

        self.current_index = next_idx
        self.status_var.set(f"Frame {self.current_index+1}/{self.frame_count}")

        # schedule next frame according to fps
        delay = int(1000 / max(1, self.fps))
        self.root.after(delay, self._play_loop)

    def goto_frame(self, idx):
        if idx < 0:
            idx = 0
        if idx >= self.frame_count:
            idx = self.frame_count - 1
        self.playing = False
        self.play_btn.config(text="Play")
        self.show_frame(idx)

    def goto_first(self):
        self.goto_frame(0)

    def goto_last(self):
        self.goto_frame(self.frame_count - 1)

    def save_video_with_bboxes(self):
        """Start background thread to save video with drawn bounding boxes per frame."""
        t = threading.Thread(target=self._worker_save_video_with_bboxes, daemon=True)
        t.start()

    def _worker_save_video_with_bboxes(self):
        base, ext = os.path.splitext(self.video_path)
        out_path = f"{base}_track.mp4"
        self.status_var.set(f"Saving {os.path.basename(out_path)} ...")
        try:
            cap = cv2.VideoCapture(self.video_path)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(out_path, fourcc, max(1.0, self.fps), (self.width, self.height))
            for idx in range(self.frame_count):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    break
                cur = self.bboxes[idx] if 0 <= idx < len(self.bboxes) else None
                if cur is not None:
                    x1, y1, x2, y2 = cur
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                writer.write(frame)
                if idx % 50 == 0:
                    self.status_var.set(f"Saving {os.path.basename(out_path)}: frame {idx+1}/{self.frame_count}")
            writer.release()
            cap.release()
            self.status_var.set(f"Saved {os.path.basename(out_path)}")
            messagebox.showinfo("Save", f"Saved tracked video to {out_path}")
        except Exception as e:
            self.status_var.set("Idle")
            messagebox.showerror("Save", f"Failed to save tracked video: {e}")

    def save_video_with_trace(self):
        """Start background thread to save video with trace lines of rectangle centers."""
        t = threading.Thread(target=self._worker_save_video_with_trace, daemon=True)
        t.start()

    def _worker_save_video_with_trace(self):
        base, ext = os.path.splitext(self.video_path)
        out_path = f"{base}_trace.mp4"
        self.status_var.set(f"Saving {os.path.basename(out_path)} ...")
        try:
            # gather center points per frame (None if no bbox)
            centers = []
            for idx in range(self.frame_count):
                b = self.bboxes[idx] if 0 <= idx < len(self.bboxes) else None
                if b is None:
                    centers.append(None)
                else:
                    x1, y1, x2, y2 = b
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    centers.append((cx, cy))

            cap = cv2.VideoCapture(self.video_path)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(out_path, fourcc, max(1.0, self.fps), (self.width, self.height))

            drawn_points = []
            for idx in range(self.frame_count):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    break
                # accumulate centers up to this frame
                c = centers[idx]
                if c is not None:
                    drawn_points.append(c)

                # draw gradient polyline of drawn_points
                if len(drawn_points) >= 2:
                    # draw segments with gradient from blue to green
                    n = len(drawn_points)
                    for i in range(1, n):
                        a = drawn_points[i-1]
                        bpt = drawn_points[i]
                        tval = (i-1) / max(1, n-2) if n > 2 else 0.0
                        # color interpolation BGR: blue->green
                        blue = int(255 * (1.0 - tval))
                        green = int(255 * (tval))
                        color = (blue, green, 0)
                        cv2.line(frame, a, bpt, color, 2)

                writer.write(frame)
                if idx % 50 == 0:
                    self.status_var.set(f"Saving {os.path.basename(out_path)}: frame {idx+1}/{self.frame_count}")

            writer.release()
            cap.release()
            self.status_var.set(f"Saved {os.path.basename(out_path)}")
            messagebox.showinfo("Save", f"Saved trace video to {out_path}")
        except Exception as e:
            self.status_var.set("Idle")
            messagebox.showerror("Save", f"Failed to save trace video: {e}")

    def save_bbox(self):
        # write per-frame bboxes: for frames without bbox write -1,-1,-1,-1
        try:
            lines = []
            for b in self.bboxes:
                if b is None:
                    lines.append("-1,-1,-1,-1")
                else:
                    x1, y1, x2, y2 = map(int, b)
                    lines.append(f"{x1},{y1},{x2},{y2}")
            with open(self.bbox_file, 'w') as f:
                f.write('\n'.join(lines) + '\n')
            messagebox.showinfo("Save", f"Saved bboxes to {self.bbox_file}")
        except Exception as e:
            messagebox.showerror("Save", f"Failed to save bbox file: {e}")

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        try:
            self.cap.release()
        except Exception:
            pass
        self.root.destroy()


def main():
    if len(sys.argv) < 2:
        print("Usage: python tracker_app.py /path/to/video.mp4")
        sys.exit(1)
    video_path = sys.argv[1]
    app = TrackerApp(video_path)
    app.run()


if __name__ == '__main__':
    main()
