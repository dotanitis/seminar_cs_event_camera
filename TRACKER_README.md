Tracker GUI
===============

Quick notes for `tracker_app.py`:

- Run: `python tracker_app.py /path/to/video.mp4`
- Controls:
  - Left / Right arrows: navigate frames
  - Click on the right pane: attempt automatic bbox detection around the click; if it fails a manual ROI selector will open
  - Track button: starts tracking and playback using template-matching
  - Play button: play/pause playback
  - 's' key: save current bbox to a file named <video_basename>__0.txt in the same folder as the video

Notes:
- The tracker uses OpenCV template-matching (works with opencv-python). For better tracking you can replace the template-matching step with an OpenCV contrib tracker if available (e.g., CSRT/MOSSE)
- Pillow is required for display (ImageTk). Ensure requirements are installed.
