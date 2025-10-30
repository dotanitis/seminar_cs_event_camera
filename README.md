# Camera connector

Small script to attempt connections to a Metavision event camera and a regular day camera.

Usage:

python main.py [--event-uri <uri>] [--video /dev/video0]

Notes:
- The Metavision SDK Python bindings are usually provided by the camera vendor and are not
  installable from PyPI. Install them according to your platform instructions.
- For the day camera we use OpenCV (package `opencv-python`).

Exit codes:
- 0: both cameras connected
- 2: event connected, day camera failed
- 3: day camera connected, event camera failed
- 4: both failed
