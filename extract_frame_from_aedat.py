from dv import AedatFile
import cv2
import argparse
import sys
import os
import shutil
import subprocess
import tempfile
import numpy as np
import glob


def parse_args():
  parser = argparse.ArgumentParser(
    description="Extract a frame from an AEDAT4 file or just count frames with --dry-run"
  )
  parser.add_argument(
    "-i",
    "--input",
    dest="input_path",
    default="ref/box-2023_08_30_21_05_24.aedat4",
    help="Path to input .aedat4 file",
  )
  parser.add_argument(
    "-o",
    "--output",
    dest="output_path",
    default="ref/box-2023_08_30_21_05_24_frame_000.png",
    help="Path to write extracted frame (ignored in dry-run)",
  )
  parser.add_argument(
    "-s",
    "--save-index",
    dest="save_index",
    type=int,
    default=0,
    help="Which frame index to save (0-based)",
  )
  parser.add_argument(
    "--dry-run",
    dest="dry_run",
    action="store_true",
    help="Only count how many frames are present in the 'frames' section and print the count; do not save files",
  )
  parser.add_argument(
    "--annotation",
    dest="annotation",
    help="Path to annotation text file with lines 'x1,y1,x2,y2' (one per frame). When provided, the script will apply rectangles to frames according to these lines and stop when annotations run out.",
  )
  # keep backward-compatible misspelling if user uses it
  parser.add_argument(
    "--annotatation",
    dest="annotation_alias",
    help=argparse.SUPPRESS,
  )
  parser.add_argument(
    "--movie",
    dest="make_movie",
    action="store_true",
    help="Create a movie from all processed frames (annotated if --annotation provided)",
  )
  parser.add_argument(
    "--movie-output",
    dest="movie_output",
    default="out.mp4",
    help="Path for output movie file (mp4 or avi)",
  )
  parser.add_argument(
    "--movie-format",
    dest="movie_format",
    choices=("mp4", "avi"),
    default="mp4",
    help="Movie container/codec preference (mp4 or avi)",
  )
  parser.add_argument(
    "--movie-fps",
    dest="movie_fps",
    type=float,
    default=30.0,
    help="Frames per second to use when writing the movie",
  )
  parser.add_argument(
    "--delete-frames",
    dest="delete_frames",
    action="store_true",
    help="Delete individual frame files after assembling the movie",
  )
  parser.add_argument(
    "--frame-dir",
    dest="frame_dir",
    default=None,
    help="Directory to store per-frame extracted images. If provided, overrides the default frames folder. When used with --delete-frames the directory will be removed after movie assembly.",
  )
  parser.add_argument(
    "--track-mode",
    dest="track_mode",
    action="store_true",
    help="Instead of drawing rectangles, track rectangle centers over frames and draw a trace line across frames (creates an additional _trace movie)",
  )
  parser.add_argument(
    "--trace-color",
    dest="trace_color",
    choices=("red", "green", "blue", "line"),
    default="red",
    help="Color for the trace line (red, green, blue). 'line' is an alias for blue",
  )
  parser.add_argument(
    "--gradient",
    dest="gradient",
    action="store_true",
    help="Draw the trace line using a gradient along the path",
  )
  return parser.parse_args()


def main():
  args = parse_args()

  input_path = args.input_path
  output_path = args.output_path
  save_index = args.save_index
  dry_run = args.dry_run
  annotation_path = args.annotation or args.annotation_alias
  make_movie = args.make_movie
  movie_output = args.movie_output
  movie_format = args.movie_format
  movie_fps = args.movie_fps
  delete_frames = args.delete_frames
  frame_dir = args.frame_dir
  track_mode = args.track_mode
  trace_color_name = args.trace_color
  gradient = args.gradient

  # normalize movie output extension if missing
  if make_movie:
    mo_base, mo_ext = os.path.splitext(movie_output)
    if mo_ext == "":
      movie_output = f"{movie_output}.{movie_format}"

  # detect ffmpeg and decide whether to use it for assembling the movie
  ffmpeg_path = shutil.which("ffmpeg")
  use_ffmpeg = False
  if make_movie and ffmpeg_path:
    use_ffmpeg = True
    seq_base = os.path.splitext(movie_output)[0]
    try:
      seq_dir = f"{seq_base}_frames"
      trace_seq_dir = f"{seq_base}_trace_frames"
      os.makedirs(seq_dir, exist_ok=True)
      os.makedirs(trace_seq_dir, exist_ok=True)
      fallback_seq_dir = seq_dir
      fallback_trace_seq_dir = trace_seq_dir
      print(f"ffmpeg found on PATH; will write image sequence to {fallback_seq_dir} and assemble with ffmpeg")
    except Exception as e:
      print(f"Failed to prepare ffmpeg image sequence dir {seq_dir}: {e}")
      use_ffmpeg = False

  # directory for per-frame extracted images (None by default)
  saved_frames_dir = None

  # If a frame directory was explicitly provided, use it (create if needed).
  if frame_dir:
    try:
      saved_frames_dir = frame_dir
      os.makedirs(saved_frames_dir, exist_ok=True)
      print(f"Per-frame extracted images will be written to {saved_frames_dir}")
    except Exception as e:
      print(f"Failed to prepare provided frame dir {frame_dir}: {e}")
      saved_frames_dir = None
  # Otherwise, if the user requested deletion of frames after movie creation, prepare a dedicated
  # directory based on the output filename so it can be removed later.
  elif delete_frames:
    try:
      out_dirname = os.path.dirname(output_path) or "."
      out_base = os.path.splitext(os.path.basename(output_path))[0]
      saved_frames_dir = os.path.join(out_dirname, f"{out_base}_frames")
      os.makedirs(saved_frames_dir, exist_ok=True)
      print(f"Per-frame extracted images will be written to {saved_frames_dir} (will be deleted after movie assembly)")
    except Exception as e:
      print(f"Failed to prepare dedicated saved-frames dir: {e}")
      saved_frames_dir = None

  frame_count = 0
  saved = False
  trace_points = []
  writer_trace = None
  movie_trace_frames_written = 0

  # load annotations if requested
  annotations = None
  if annotation_path:
    try:
      with open(annotation_path, "r") as af:
        annotations = []
        for ln in af:
          ln = ln.strip()
          if not ln:
            continue
          parts = ln.split(",")
          if len(parts) != 4:
            print(f"Ignoring malformed annotation line: {ln}")
            continue
          try:
            x1, y1, x2, y2 = [int(float(p)) for p in parts]
          except ValueError:
            print(f"Ignoring invalid numbers in annotation line: {ln}")
            continue
          # normalize coordinates so tl < br
          tl_x = min(x1, x2)
          tl_y = min(y1, y2)
          br_x = max(x1, x2)
          br_y = max(y1, y2)
          annotations.append((tl_x, tl_y, br_x, br_y))
    except FileNotFoundError:
      print(f"Annotation file not found: {annotation_path}")
      sys.exit(2)

  # If dry-run and we have annotations, just report counts
  if dry_run:
    if annotations is not None:
      print(f"Annotation lines: {len(annotations)}")
    # count frames
    try:
      with AedatFile(input_path) as f:
        for _ in f["frames"]:
          frame_count += 1
    except FileNotFoundError:
      print(f"Input file not found: {input_path}")
      sys.exit(2)
    print(f"Total frames in file: {frame_count}")
    print("Dry run: no files were written.")
    return

  # non-dry-run: process frames, optionally annotating and making a movie
  writer = None
  movie_frames_written = 0
  try:
    with AedatFile(input_path) as f:
      for i, frame in enumerate(f["frames"]):
        frame_count += 1

        # if annotations are provided, stop when they run out
        if annotations is not None and i >= len(annotations):
          print(f"Annotations exhausted at frame index {i} — stopping.")
          break

        img = frame.image  # numpy array

        # apply annotation if present for this frame
        trace_frame = None
        if annotations is not None:
          x1, y1, x2, y2 = annotations[i]
          # prepare a clean base image for trace (without rectangle) and a copy for annotated frame
          if len(img.shape) == 2:
            base_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
          else:
            base_img = img.copy()

          # annotated frame: draw rectangle on a different copy
          img_bgr = base_img.copy()
          tl = (x1, y1)
          br = (x2, y2)
          cv2.rectangle(img_bgr, tl, br, (0, 255, 0), 2)

          # if track mode, build a separate trace frame from base_img (no rectangle) with midpoint and polyline
          if track_mode:
            mx = int((x1 + x2) / 2)
            my = int((y1 + y2) / 2)
            trace_points.append((mx, my))
            trace_frame = base_img.copy()
            # draw polyline with either solid color or gradient
            # choose base color in BGR
            cmap = {
              "red": (0, 0, 255),
              "green": (0, 255, 0),
              "blue": (255, 0, 0),
              "line": (255, 0, 0),
            }
            base_color = cmap.get(trace_color_name, (0, 0, 255))
            if len(trace_points) > 1:
              pts = np.array(trace_points, dtype=np.int32)
              if gradient:
                # draw segment by segment with interpolated color from base_color -> black
                n = len(trace_points)
                for idx in range(1, n):
                  t = idx / max(1, n - 1)
                  color = (
                    int(base_color[0] * (1 - t)),
                    int(base_color[1] * (1 - t)),
                    int(base_color[2] * (1 - t)),
                  )
                  cv2.line(trace_frame, tuple(trace_points[idx - 1]), tuple(trace_points[idx]), color, 2)
              else:
                cv2.polylines(trace_frame, [pts], False, base_color, 2)
            # draw current midpoint
            cv2.circle(trace_frame, (mx, my), 3, base_color, -1)
        else:
          # no annotation: ensure image format for movie writing later
          if len(img.shape) == 2:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
          else:
            img_bgr = img

        # Save an image if save_index matches or if annotations were used (we save all annotated frames)
        should_save_image = False
        if annotations is not None:
          should_save_image = True
        elif (not saved) and (i == save_index):
          should_save_image = True

        if should_save_image:
          # build output filename: if contains {index}, format it; else insert index before extension
          out_path = output_path
          if "{index" in out_path:
            try:
              out_path = out_path.format(index=i)
            except Exception:
              out_path = out_path
          else:
            base, ext = os.path.splitext(out_path)
            if ext == "":
              # default to png when no extension supplied
              ext = ".png"
            out_path = f"{base}_{i:03}{ext}"

          # If we have a dedicated saved_frames_dir (requested via --delete-frames),
          # write per-frame extracted images there so the folder can be removed easily.
          if saved_frames_dir is not None:
            fname = os.path.basename(out_path)
            out_path = os.path.join(saved_frames_dir, fname)

          # choose what to write: if original was grayscale and we converted to BGR for drawing,
          # write the img_bgr; otherwise write original img
          # if track mode and we built a trace frame, save that as the per-frame output
          if track_mode and trace_frame is not None:
            to_write = trace_frame
          else:
            to_write = img_bgr if annotations is not None or len(img.shape) == 3 else img
          # write a copy to avoid issues if the underlying buffer is reused by the reader
          success = cv2.imwrite(out_path, to_write.copy())
          print(f"Saved frame index {i} (timestamp={frame.timestamp}) to {out_path}")
          if not success:
            print("cv2.imwrite failed - check permissions / path.")

        # Movie: either write frames to an image sequence for ffmpeg, or try to use VideoWriter
        if make_movie:
          if use_ffmpeg:
            # write PNG frames to prepared sequence dir for ffmpeg assembly
            seq_name = os.path.join(fallback_seq_dir, f"frame_{i:06}.png")
            to_save = img_bgr
            if to_save.dtype != "uint8":
              to_save = to_save.astype("uint8")
            cv2.imwrite(seq_name, to_save.copy())
            movie_frames_written += 1
            # also write trace frame sequence if requested
            if track_mode and trace_frame is not None and fallback_trace_seq_dir is not None:
              trace_name = os.path.join(fallback_trace_seq_dir, f"frame_{i:06}.png")
              tsave = trace_frame
              if tsave.dtype != "uint8":
                tsave = tsave.astype("uint8")
              cv2.imwrite(trace_name, tsave.copy())
              movie_trace_frames_written += 1
          else:
            if writer is None:
              # VideoWriter expects (width, height)
              height, width = img_bgr.shape[:2]
              size = (width, height)

              def _try_open_with_codecs(codecs_list):
                for code in codecs_list:
                  fourcc = cv2.VideoWriter_fourcc(*code)
                  w = cv2.VideoWriter(movie_output, fourcc, float(movie_fps), size)
                  if w.isOpened():
                    return w, code
                  try:
                    w.release()
                  except Exception:
                    pass
                return None, None

              if movie_format == "mp4":
                codecs_try = ["mp4v", "H264", "X264"]
              else:
                codecs_try = ["XVID", "MJPG", "DIVX"]

              writer, used_codec = _try_open_with_codecs(codecs_try)
              if writer is None:
                print(f"Failed to open video writer for {movie_output} with codecs tried: {codecs_try}")
                # fallback to image sequence next (if possible)
                seq_base = os.path.splitext(movie_output)[0]
                seq_dir = f"{seq_base}_frames"
                try:
                  os.makedirs(seq_dir, exist_ok=True)
                  fallback_seq_dir = seq_dir
                  print(f"Falling back to writing image sequence in {fallback_seq_dir}")
                except Exception as e:
                  print(f"Failed to create fallback image sequence directory {seq_dir}: {e}")
                  fallback_seq_dir = None
              else:
                print(f"Opened video writer {movie_output} codec={used_codec} size={size} fps={movie_fps}")

            if writer is not None:
              print(f"Writing frame index {i} (timestamp={frame.timestamp}) to movie")
              writer.write(img_bgr.copy())
              movie_frames_written += 1
              # write trace via writer_trace if enabled
              if track_mode:
                if writer_trace is None:
                  # try to open a second writer for trace
                  fourcc = cv2.VideoWriter_fourcc(*("mp4v" if movie_format == "mp4" else "XVID"))
                  trace_out = os.path.splitext(movie_output)[0] + ("_trace." + movie_format)
                  writer_trace = cv2.VideoWriter(trace_out, fourcc, float(movie_fps), (img_bgr.shape[1], img_bgr.shape[0]))
                  if not writer_trace.isOpened():
                    writer_trace = None
                if writer_trace is not None and trace_frame is not None:
                  writer_trace.write(trace_frame.copy())
                  movie_trace_frames_written += 1
            elif fallback_seq_dir is not None:
              seq_name = os.path.join(fallback_seq_dir, f"frame_{i:06}.png")
              to_save = img_bgr
              if to_save.dtype != "uint8":
                to_save = to_save.astype("uint8")
              cv2.imwrite(seq_name, to_save.copy())
              movie_frames_written += 1
              if track_mode and fallback_trace_seq_dir is not None and trace_frame is not None:
                trace_name = os.path.join(fallback_trace_seq_dir, f"frame_{i:06}.png")
                tsave = trace_frame
                if tsave.dtype != "uint8":
                  tsave = tsave.astype("uint8")
                cv2.imwrite(trace_name, tsave.copy())
                movie_trace_frames_written += 1

        # mark saved if we used save_index behavior
        if (not saved) and (i == save_index) and annotations is None:
          saved = True

  except FileNotFoundError:
    print(f"Input file not found: {input_path}")
    sys.exit(2)
  finally:
    if writer is not None:
      writer.release()
      print(f"Movie frames written: {movie_frames_written} to {movie_output}")
    if writer_trace is not None:
      try:
        writer_trace.release()
        print(f"Trace movie frames written: {movie_trace_frames_written}")
      except Exception:
        pass
    # if we wrote an image sequence as fallback, try to assemble with ffmpeg
    if fallback_seq_dir is not None:
      print(f"Fallback sequence dir: {fallback_seq_dir}, frames written: {movie_frames_written}")
      ffmpeg_path = shutil.which("ffmpeg")
      if ffmpeg_path:
        # assemble frames named frame_000000.png ...
        cmd = [
          ffmpeg_path,
          "-y",
          "-framerate",
          str(int(movie_fps)),
          "-i",
          os.path.join(fallback_seq_dir, "frame_%06d.png"),
          "-c:v",
          "libx264" if movie_format == "mp4" else "mpeg4",
          "-pix_fmt",
          "yuv420p",
          movie_output,
        ]
        print(f"Running: {' '.join(cmd)}")
        try:
          res = subprocess.run(cmd, capture_output=True, text=True)
          print("ffmpeg stdout:", res.stdout)
          print("ffmpeg stderr:", res.stderr)
          if res.returncode == 0:
            print(f"Successfully assembled movie to {movie_output}")
            assembled_main = True
          else:
            print(f"ffmpeg failed (rc={res.returncode}); movie may be missing or invalid")
            assembled_main = False
        except Exception as e:
          print(f"Error running ffmpeg: {e}")
          assembled_main = False
      else:
        print("ffmpeg not found on PATH; image sequence left in", fallback_seq_dir)
        assembled_main = False
    else:
      assembled_main = False

    # assemble trace movie if we produced trace frames
    assembled_trace = False
    if fallback_trace_seq_dir is not None:
      print(f"Fallback trace sequence dir: {fallback_trace_seq_dir}, frames written: {movie_trace_frames_written}")
      ffmpeg_path = shutil.which("ffmpeg")
      if ffmpeg_path:
        trace_out = os.path.splitext(movie_output)[0] + f"_trace.{movie_format}"
        cmd = [
          ffmpeg_path,
          "-y",
          "-framerate",
          str(int(movie_fps)),
          "-i",
          os.path.join(fallback_trace_seq_dir, "frame_%06d.png"),
          "-c:v",
          "libx264" if movie_format == "mp4" else "mpeg4",
          "-pix_fmt",
          "yuv420p",
          trace_out,
        ]
        print(f"Running: {' '.join(cmd)}")
        try:
          res = subprocess.run(cmd, capture_output=True, text=True)
          print("ffmpeg stdout:", res.stdout)
          print("ffmpeg stderr:", res.stderr)
          if res.returncode == 0:
            print(f"Successfully assembled trace movie to {trace_out}")
            assembled_trace = True
          else:
            print(f"ffmpeg failed (rc={res.returncode}); trace movie may be missing or invalid")
            assembled_trace = False
        except Exception as e:
          print(f"Error running ffmpeg for trace movie: {e}")
          assembled_trace = False
      else:
        print("ffmpeg not found on PATH; trace image sequence left in", fallback_trace_seq_dir)
        assembled_trace = False

    # delete frames if requested (delete only PNG files, keep movies)
    if delete_frames:
      # delete main sequence pngs if movie exists
      try:
        main_movie_path = movie_output
        main_movie_exists = os.path.exists(main_movie_path) and os.path.getsize(main_movie_path) > 0
      except Exception:
        main_movie_exists = False

      if fallback_seq_dir is not None:
        if main_movie_exists:
          pngs = glob.glob(os.path.join(fallback_seq_dir, "*.png"))
          for p in pngs:
            try:
              os.remove(p)
            except Exception as e:
              print(f"Failed to remove {p}: {e}")
          # remove dir if empty
          try:
            if not os.listdir(fallback_seq_dir):
              os.rmdir(fallback_seq_dir)
              print(f"Deleted empty frame directory {fallback_seq_dir}")
          except Exception as e:
            print(f"Failed to remove frame dir {fallback_seq_dir}: {e}")
        else:
          print(f"Not deleting frames in {fallback_seq_dir} because movie {main_movie_path} was not found or is empty")

      # delete trace sequence pngs if trace movie exists
      trace_out = os.path.splitext(movie_output)[0] + f"_trace.{movie_format}"
      try:
        trace_movie_exists = os.path.exists(trace_out) and os.path.getsize(trace_out) > 0
      except Exception:
        trace_movie_exists = False

      if fallback_trace_seq_dir is not None:
        if trace_movie_exists:
          pngs = glob.glob(os.path.join(fallback_trace_seq_dir, "*.png"))
          for p in pngs:
            try:
              os.remove(p)
            except Exception as e:
              print(f"Failed to remove {p}: {e}")
          try:
            if not os.listdir(fallback_trace_seq_dir):
              os.rmdir(fallback_trace_seq_dir)
              print(f"Deleted empty trace frame directory {fallback_trace_seq_dir}")
          except Exception as e:
            print(f"Failed to remove trace dir {fallback_trace_seq_dir}: {e}")
        else:
          print(f"Not deleting trace frames in {fallback_trace_seq_dir} because movie {trace_out} was not found or is empty")

      # delete per-frame extracted images folder if requested and movie exists
      if saved_frames_dir is not None:
        if main_movie_exists:
          pngs = glob.glob(os.path.join(saved_frames_dir, "*.png"))
          for p in pngs:
            try:
              os.remove(p)
            except Exception as e:
              print(f"Failed to remove {p}: {e}")
          try:
            if not os.listdir(saved_frames_dir):
              os.rmdir(saved_frames_dir)
              print(f"Deleted empty extracted-frames directory {saved_frames_dir}")
          except Exception as e:
            print(f"Failed to remove extracted frames dir {saved_frames_dir}: {e}")
        else:
          print(f"Not deleting extracted frames in {saved_frames_dir} because movie {main_movie_path} was not found or is empty")

  print(f"Total frames processed: {frame_count}")


if __name__ == "__main__":
  main()
