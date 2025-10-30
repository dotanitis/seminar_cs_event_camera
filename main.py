#!/usr/bin/env python3
"""Simple camera connector for Metavision event camera and a day camera (/dev/video2 by default).

This script tries to connect to an event camera using the Metavision SDK and to a regular
UVC camera via OpenCV. It prints success messages or clear errors and exits.

Usage:
  python main.py [--event-uri <uri>] [--video /dev/video2]

Notes:
 - Metavision SDK Python bindings may be provided under different package names depending on
   your installation. This script attempts several common import names and reports a helpful
   message if none are available.
"""

from __future__ import annotations

import argparse
import datetime
import threading
import shutil
import subprocess
import sys
import time
from typing import Optional, Tuple, Any, Dict
import os

try:
    from metavision_core.event_io.raw_reader import initiate_device
    from metavision_core.event_io import EventsIterator
    from metavision_sdk_core import PeriodicFrameGenerationAlgorithm, ColorPalette
    METAVISION_SDK_AVAILABLE = True
except ImportError:
    METAVISION_SDK_AVAILABLE = False


def start_event_recording_thread(device, raw_path):
    """Start a background thread that iterates the EventsIterator to keep the
    device event stream active while logging raw data to raw_path.

    Returns (thread, stop_event).
    """
    stop_event = threading.Event()

    def worker():
        try:
            ev_stream = device.get_i_events_stream()
            if not ev_stream:
                print("Event stream not available on device; cannot record")
                return
            # Start logging to file
            try:
                ev_stream.log_raw_data(raw_path)
                print(f"Started direct logging to: {raw_path}")
            except Exception as e:
                print(f"Failed to start log_raw_data: {e}")
                return

            # Iterate events to keep the stream flowing
            try:
                mv_iter = EventsIterator.from_device(device=device)
                for evs in mv_iter:
                    if stop_event.is_set():
                        break
                    # lightweight loop; no per-event processing required here
                    continue
            except Exception as e:
                # If iteration fails, still ensure we stop logging
                print(f"EventsIterator loop error: {e}")

            # Stop logging
            try:
                ev_stream.stop_log_raw_data()
                print("Stopped direct event logging")
            except Exception:
                pass
        except Exception as e:
            print(f"Event recording thread error: {e}")

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return t, stop_event

# Default recording time in seconds when both cameras are connected. Can be overridden
# via the --recording-time CLI flag.
RECORDING_TIME = int(os.environ.get("RECORDING_TIME", "10"))


def check_sdk(video_device: str = "/dev/video2") -> Dict[str, bool]:
    """Check if all required SDK components and devices are available.
    
    Returns a dictionary with status of each component.
    """
    results = {
        "metavision_sdk": False,
        "opencv": False,
        "video_device": False,
        "metavision_tools": False,
        "event_camera": False
    }
    
    print("Checking SDK and prerequisites...")
    print("\nChecking Python imports...")
    
    # Check Metavision SDK
    found_packages = []
    required_packages = ["metavision_sdk", "metavision_core", "metavision_hal"]
    for pkg in required_packages:
        try:
            __import__(pkg)
            print(f"✓ Found {pkg}")
            found_packages.append(pkg)
        except ImportError:
            print(f"✗ {pkg} not found")
            continue
    
    # We consider the SDK present if at least one package is found
    # (different installations might use different package names)
    results["metavision_sdk"] = len(found_packages) > 0
    if not results["metavision_sdk"]:
        print("✗ Metavision SDK not found. Please install the Python bindings.")

    # Check OpenCV and video device
    try:
        import cv2
        print("✓ OpenCV (cv2) found")
        results["opencv"] = True
        
        cap = cv2.VideoCapture(video_device)
        if cap.isOpened():
            print(f"✓ Can open video device: {video_device}")
            results["video_device"] = True
            cap.release()
        else:
            print(f"✗ Cannot open video device: {video_device}")
    except ImportError:
        print("✗ OpenCV (cv2) not found. Install with: pip install opencv-python")
    except Exception as e:
        print(f"✗ Error checking video device: {e}")

    # Check Metavision CLI tools
    try:
        tools = ["metavision_platform_info", "metavision_player"]
        tools_found = True
        for tool in tools:
            path = shutil.which(tool)
            if path:
                print(f"✓ Found {tool} at: {path}")
            else:
                print(f"✗ {tool} not found in PATH")
                tools_found = False
        
        results["metavision_tools"] = tools_found

        # Check for connected event camera
        if shutil.which("metavision_platform_info"):
            try:
                out = subprocess.check_output(
                    ["metavision_platform_info", "--short"],
                    stderr=subprocess.STDOUT,
                    timeout=5,
                    text=True
                )
                if any(x in out for x in ["Trying to open serial", "Connection:", "device0 name:"]):
                    print("✓ metavision_platform_info detects a device")
                    results["event_camera"] = True
                else:
                    print("✗ No event camera detected by metavision_platform_info")
            except Exception as e:
                print(f"✗ Error running metavision_platform_info: {e}")
    except Exception as e:
        print(f"✗ Error checking Metavision tools: {e}")

    return results

# Delay in seconds between sending space key and closing metavision_player windows
METAVISION_CLOSE_DELAY = float(os.environ.get("METAVISION_CLOSE_DELAY", "1.0"))


def try_import_metavision():
    """Try importing common Metavision Python SDK modules and return the module if found.

    Returns a tuple (module, name) or (None, None) if not found.
    """
    candidates = [
        "metavision_player",
        "metavision_sdk",
        "metavision_core",
        "metavision_hal",
        "metavision_sdk_base",
    ]
    for name in candidates:
        try:
            module = __import__(name)
            return module, name
        except Exception:
            print(f"Metavision package '{name}' not found.")
            continue
    return None, None


def connect_event_camera(event_uri: Optional[str]) -> Tuple[bool, Optional[Any]]:
    """Attempt to open a Metavision event camera.

    If event_uri is None, attempt default discovery/opening depending on SDK.
    Returns True on success, False otherwise.
    """
    # Try direct SDK approach first if available
    if METAVISION_SDK_AVAILABLE:
        try:
            # Use empty string for auto-discovery if no URI provided
            device = initiate_device("" if event_uri is None else event_uri)
            if device and device.get_i_events_stream():
                print("Connected to event camera using Metavision SDK directly")
                return True, device
        except Exception as e:
            print(f"Failed to connect using direct SDK approach: {e}")
    
    # Fall back to older approach if direct SDK connection fails
    module, name = try_import_metavision()
    if module is None:
        print("Metavision SDK not found. Tried common package names.")
        print("Install the Metavision SDK Python bindings or adjust PYTHONPATH.")
        return False, None

    print(f"Found Metavision package: {name}")

    # We don't know the exact API version installed. Try a couple of common ways to
    # open a camera. This section uses dynamic attribute access and provides helpful
    # messages if the expected classes/functions aren't present.
    try:
        # Common newer API: metavision_sdk_player or metavision_core event_io
        if hasattr(module, "EventStream"):
            # hypothetical API
            es = getattr(module, "EventStream")
            if event_uri:
                stream = es.open(event_uri)
            else:
                stream = es.open()
            # If opened without exception, assume success
            print("Connected to event camera (EventStream API)")
            # Close if there's a close method
            if hasattr(stream, "close"):
                stream.close()
            # We couldn't keep an open handle in this branch (API unknown), return success without handle
            return True, None

        # Try metavision_core approach
        if hasattr(module, "Player"):
            Player = getattr(module, "Player")
            try:
                player = Player(event_uri) if event_uri else Player()
                print("Connected to event camera (Player API)")
                # Return the player handle so the main loop can attempt to render frames
                return True, player
            except Exception:
                # If constructing the player raises, still report failure for now
                pass

        # Some installations expose a 'Core' namespace with a camera factory
        if hasattr(module, "Camera"):
            Camera = getattr(module, "Camera")
            try:
                cam = Camera.open(event_uri) if event_uri else Camera.open()
                print("Connected to event camera (Camera API)")
                return True, cam
            except Exception:
                pass

        # If none of the above matched, still report that the package exists but API is unknown
        print("Metavision package found but no known open API detected in Python SDK.")
        print("Falling back to checking SDK CLI tools (metavision_platform_info) to detect a connected device.")
        # Try to use the Metavision CLI to verify a camera is available. This is a robust
        # fallback for systems where only vendor CLIs are installed or the Python bindings
        # don't expose a simple open() API.
        try:
            import shutil
            import subprocess

            cli = shutil.which("metavision_platform_info")
            if not cli:
                print("No metavision Python API detected and 'metavision_platform_info' not found on PATH.")
                return False, None

            # Run the CLI with a short timeout and inspect its output for signs of device presence.
            out = subprocess.check_output([cli, "--short"], stderr=subprocess.STDOUT, timeout=8, text=True)
            # Common useful indicators: 'Trying to open serial', 'Connection:' or device name lines
            indicators = ["Trying to open serial", "Connection:", "device0 name:", "Available Data Encoding Formats"]
            if any(ind in out for ind in indicators):
                print("Metavision CLI reports a connected device:")
                print(out.strip())
                # CLI indicates a device. If metavision_player is available on PATH, return
                # its path so the display loop can spawn it as a fallback viewer.
                import shutil

                player_cli = shutil.which("metavision_player")
                if player_cli:
                    print(f"Found metavision_player CLI at: {player_cli}")
                    return True, {"cli": player_cli, "device": event_uri or ""}
                # No player CLI; still report device presence but no handle
                return True, None
            else:
                print("metavision_platform_info did not report an attached device. Output:\n" + out.strip())
                return False, None
        except subprocess.CalledProcessError as e:
            print(f"metavision_platform_info failed: {e.returncode}\n{e.output}")
            return False, None
        except Exception as e:
            print(f"Error while running metavision_platform_info: {e}")
            return False, None

    except Exception as e:
        print(f"Failed to open Metavision event camera: {e}")
        return False, None


def connect_day_camera(device: str) -> Tuple[bool, Optional[Any]]:
    """Attempt to open a day camera using OpenCV.

    Returns True on success, False otherwise.
    """
    try:
        import cv2
    except Exception:
        print("OpenCV (cv2) not installed. Install with 'pip install opencv-python'.")
        return False, None

    def try_gstreamer_pipeline(device_path):
        """Try to create a GStreamer pipeline for the device"""
        return (f"v4l2src device={device_path} ! "
                "video/x-raw, format=YUY2 ! "
                "videoconvert ! "
                "video/x-raw, format=BGR ! "
                "appsink")

    try:
        # First try: Direct device path with default backend
        cap = cv2.VideoCapture(device)
        time.sleep(0.5)
        ok, frame = cap.read()
        
        if not ok or frame is None:
            cap.release()
            
            # Second try: If it's a /dev/video* path, try numeric index
            if device.startswith("/dev/video"):
                try:
                    idx = int(device.replace("/dev/video", ""))
                    cap = cv2.VideoCapture(idx)
                    time.sleep(0.5)
                    ok, frame = cap.read()
                except Exception:
                    ok = False
                    
            # Third try: GStreamer pipeline
            if not ok or frame is None:
                cap.release()
                gst_pipeline = try_gstreamer_pipeline(device)
                print(f"Trying GStreamer pipeline: {gst_pipeline}")
                cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
                time.sleep(1.0)  # Give GStreamer more time to initialize
                ok, frame = cap.read()
                
            if not ok or frame is None:
                cap.release()
                # Final try: GStreamer with index
                if device.startswith("/dev/video"):
                    gst_pipeline = try_gstreamer_pipeline(f"/dev/video{idx}")
                    print(f"Trying GStreamer pipeline with index: {gst_pipeline}")
                    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
                    time.sleep(1.0)
                    ok, frame = cap.read()

        if ok:
            print(f"Connected to day camera: {device}")
            # Return the open VideoCapture so caller can keep showing frames
            return True, cap
        else:
            print(f"Failed to read from day camera: {device}")
            cap.release()
            return False, None
    except Exception as e:
        print(f"Error while opening day camera {device}: {e}")
        return False, None


def make_status_image(text: str, width: int = 640, height: int = 480):
    """Create a simple BGR image with a centered status text using OpenCV.

    This avoids relying on a working Metavision rendering API when only CLI tools
    are available.
    """
    try:
        import cv2
        import numpy as np
    except Exception:
        return None

    img = np.zeros((height, width, 3), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.7
    thickness = 2
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(10, (width - w) // 2)
    y = max(30, (height + h) // 2)
    cv2.putText(img, text, (x, y), font, scale, (0, 255, 0), thickness, cv2.LINE_AA)
    return img


def display_both(event_handle: Optional[Any], day_cap: Any, duration: int, record: bool = True, out_dir: str = ".") -> None:
    """Display both cameras side-by-side (or status image for event camera) for duration seconds.

    The event_handle may be None (no Python handle available). In that case we show a status image.
    """
    try:
        import cv2
        import time
    except Exception:
        print("OpenCV not available for display loop.")
        return

    start = time.time()
    window_day = "Day Camera"
    cv2.namedWindow(window_day, cv2.WINDOW_NORMAL)

    player_proc = None
    spawn_player = isinstance(event_handle, dict) and "cli" in event_handle
    show_event_window = (event_handle is not None) and not spawn_player

    # Prepare recording writers if requested
    day_writer = None
    event_writer = None
    event_player_record_proc = None
    event_record_thread = None
    event_record_stop = None
    if record:
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        # Ensure output dir exists
        try:
            os.makedirs(out_dir, exist_ok=True)
        except Exception:
            pass

        # Day camera filename and writer
        day_fname = os.path.join(out_dir, f"{ts}_day.mp4")
        try:
            # try to probe a frame to get size and fps
            ok, sample = day_cap.read()
            if ok and sample is not None:
                h, w = sample.shape[:2]
                fps = day_cap.get(5) or 30.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                day_writer = cv2.VideoWriter(day_fname, fourcc, float(fps), (w, h))
                # write the sampled frame
                if sample is not None:
                    day_writer.write(sample)
                print(f"Recording day camera to: {day_fname}")
            else:
                print("Could not sample day camera for recording; skipping day recording.")
        except Exception as e:
            print(f"Failed to start day camera recording: {e}")

        # Event camera recording: try direct SDK recording first, fallback to other methods
        if isinstance(event_handle, object) and hasattr(event_handle, 'get_i_events_stream'):
            try:
                # Start a background thread that iterates EventsIterator and logs raw data
                event_raw = os.path.join(out_dir, f"{ts}_event.raw")
                print(f"Starting direct event recording to: {event_raw}")
                event_record_thread, event_record_stop = start_event_recording_thread(event_handle, event_raw)
            except Exception as e:
                print(f"Failed to start direct event recording thread: {e}")
        elif spawn_player and isinstance(event_handle, dict):
            # Fallback: Spawn metavision_player to record using '-o <raw>' and '--output-bias-file <bias>'
            try:
                import subprocess
                player_cli = event_handle["cli"]
                # create .raw and .bias filenames
                event_raw = os.path.join(out_dir, f"{ts}_event.raw")
                event_bias = os.path.join(out_dir, f"{ts}_event.bias")
                cmd = [player_cli, "-o", event_raw, "--output-bias-file", event_bias]
                # add device argument if provided
                if event_handle.get("device"):
                    cmd += [event_handle["device"]]
                event_player_record_proc = subprocess.Popen(cmd)
                print(f"Spawned metavision_player for recording (pid={event_player_record_proc.pid}) -> {event_raw} (+ bias file)")
            except Exception as e:
                print(f"Failed to spawn metavision_player for recording with -o/--output-bias-file: {e}")
        elif show_event_window and event_handle is not None:
            # We'll record frames read via Python
            try:
                # attempt to sample one event frame to determine size and create writer
                sample_frame = None
                if hasattr(event_handle, "read"):
                    res = event_handle.read()
                    if isinstance(res, tuple) and len(res) >= 2:
                        sample_frame = res[1]
                    else:
                        sample_frame = res
                # fallback to other method names
                for meth in ("get_next_image", "get_next_frame", "get_frame"):
                    if sample_frame is None and hasattr(event_handle, meth):
                        res = getattr(event_handle, meth)()
                        if isinstance(res, tuple) and len(res) >= 2:
                            sample_frame = res[1]
                        else:
                            sample_frame = res

                if sample_frame is not None:
                    # convert grayscale to BGR if needed
                    if len(sample_frame.shape) == 2:
                        sample_frame = cv2.cvtColor(sample_frame, cv2.COLOR_GRAY2BGR)
                    eh_h, eh_w = sample_frame.shape[:2]
                    fps = 30.0
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    event_fname = os.path.join(out_dir, f"{ts}_event.mp4")
                    event_writer = cv2.VideoWriter(event_fname, fourcc, float(fps), (eh_w, eh_h))
                    # write sampled frame
                    event_writer.write(sample_frame)
                    print(f"Recording event camera to: {event_fname}")
                else:
                    print("No sample frame from Python event handle; skipping event recording via Python.")
            except Exception as e:
                print(f"Failed to start event camera recording via Python: {e}")

    # Spawn metavision_player CLI if requested (it will render in its own window)
    if spawn_player:
        try:
            import subprocess

            cmd = [event_handle["cli"]]
            if event_handle.get("device"):
                cmd += [event_handle["device"]]
            player_proc = subprocess.Popen(cmd)
            print(f"Spawned metavision player process (pid={player_proc.pid})")
        except Exception as e:
            print(f"Failed to spawn metavision_player: {e}")

    # If we can display metavision frames via Python, create its window
    if show_event_window:
        window_event = "Metavision"
        cv2.namedWindow(window_event, cv2.WINDOW_NORMAL)

        event_supported_read = None
        for meth in ("read", "get_next_image", "get_next_frame", "get_frame"):
            if hasattr(event_handle, meth):
                event_supported_read = meth
                break

    while time.time() - start < duration:
        # Day camera — display raw frames from OpenCV
        ok_day, frame_day = day_cap.read()
        if not ok_day or frame_day is None:
            frame_day = make_status_image("Day camera: no frame", 640, 480)

        cv2.imshow(window_day, frame_day)

        # Write day frame to file if enabled
        if record and day_writer is not None and frame_day is not None:
            try:
                # ensure frame matches writer size and is BGR
                day_writer.write(frame_day)
            except Exception:
                pass

        # If we have a Python event handle that supports reading frames, display it
        if show_event_window:
            frame_event = None
            try:
                if event_supported_read:
                    fn = getattr(event_handle, event_supported_read)
                    res = fn()
                    if isinstance(res, tuple) and len(res) >= 2:
                        frame_event = res[1]
                    else:
                        frame_event = res
                else:
                    frame_event = make_status_image("Event camera: no frame-read API", 640, 480)
            except Exception:
                frame_event = make_status_image("Event camera: error reading frames", 640, 480)

            try:
                if frame_event is not None:
                    cv2.imshow(window_event, frame_event)
                    # write event frame to file if enabled
                    if record and event_writer is not None:
                        try:
                            event_writer.write(frame_event if len(frame_event.shape) == 3 else cv2.cvtColor(frame_event, cv2.COLOR_GRAY2BGR))
                        except Exception:
                            pass
            except Exception:
                cv2.imshow(window_event, make_status_image("Display error", 640, 480))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Close windows
    cv2.destroyWindow(window_day)
    if show_event_window:
        cv2.destroyWindow(window_event)

    # Stop event recording if a background recording thread was started
    if event_record_stop is not None:
        try:
            event_record_stop.set()
            if event_record_thread is not None:
                event_record_thread.join(timeout=3)
        except Exception as e:
            print(f"Error stopping event recording thread: {e}")
    else:
        # Fallback: try to stop via device API if available
        try:
            if record and isinstance(event_handle, object) and hasattr(event_handle, 'get_i_events_stream'):
                events_stream = event_handle.get_i_events_stream()
                if events_stream:
                    try:
                        events_stream.stop_log_raw_data()
                        print("Event recording stopped (fallback)")
                    except Exception:
                        pass
        except Exception:
            pass

    # Release day camera
    try:
        day_cap.release()
    except Exception:
        pass

    # Terminate spawned player process if any
    if player_proc is not None:
        try:
            # Try to send Space to the player window so it saves recordings (if UI requires it)
            try:
                import shutil
                import subprocess
                import time as _time

                xdotool = shutil.which("xdotool")
                if xdotool:
                    # Try to find window by PID
                    try:
                        wids = subprocess.check_output([xdotool, "search", "--pid", str(player_proc.pid)], text=True).strip().splitlines()
                    except Exception:
                        # fallback: search by window name
                        try:
                            wids = subprocess.check_output([xdotool, "search", "--name", "metavision"], text=True).strip().splitlines()
                        except Exception:
                            wids = []

                    for wid in wids:
                        try:
                            subprocess.check_call([xdotool, "windowactivate", wid])
                            _time.sleep(0.1)
                            subprocess.check_call([xdotool, "key", "space"])  # send space
                            print(f"Sent Space to metavision_player window (wid={wid})")
                            _time.sleep(METAVISION_CLOSE_DELAY)
                            break
                        except Exception:
                            continue
                else:
                    print("xdotool not found; cannot auto-send Space to metavision_player. Press Space manually before the player exits to save recordings.")
            except Exception:
                pass

            player_proc.terminate()
            player_proc.wait(timeout=2)
            print("metavision_player terminated")
        except Exception:
            try:
                player_proc.kill()
            except Exception:
                pass
    # Terminate spawned event recording player process if any
    if event_player_record_proc is not None:
        try:
            # Try to send Space to the recording player window so it saves file
            try:
                import shutil
                import subprocess
                import time as _time

                xdotool = shutil.which("xdotool")
                if xdotool:
                    try:
                        wids = subprocess.check_output([xdotool, "search", "--pid", str(event_player_record_proc.pid)], text=True).strip().splitlines()
                    except Exception:
                        try:
                            wids = subprocess.check_output([xdotool, "search", "--name", "metavision"], text=True).strip().splitlines()
                        except Exception:
                            wids = []

                    for wid in wids:
                        try:
                            subprocess.check_call([xdotool, "windowactivate", wid])
                            _time.sleep(0.1)
                            subprocess.check_call([xdotool, "key", "space"])  # send space
                            print(f"Sent Space to metavision_player recording window (wid={wid})")
                            _time.sleep(METAVISION_CLOSE_DELAY)
                            break
                        except Exception:
                            continue
                else:
                    print("xdotool not found; cannot auto-send Space to metavision_player recording process. Press Space manually before the player exits to save recordings.")
            except Exception:
                pass

            event_player_record_proc.terminate()
            event_player_record_proc.wait(timeout=2)
            print("metavision_player recording process terminated")
        except Exception:
            try:
                event_player_record_proc.kill()
            except Exception:
                pass

    # Release video writers
    try:
        if day_writer is not None:
            day_writer.release()
    except Exception:
        pass
    try:
        if event_writer is not None:
            event_writer.release()
    except Exception:
        pass


def parse_args():
    p = argparse.ArgumentParser(description="Connect to Metavision event camera and day camera.")
    p.add_argument("--event-uri", help="Event camera URI/path or device id (optional)")
    p.add_argument("--video", default="/dev/video2", help="Day camera device (default /dev/video2)")
    p.add_argument("--recording-time", type=int, default=RECORDING_TIME,
                   help=f"How many seconds to display both cameras when connected (default {RECORDING_TIME})")
    p.add_argument("--no-record", dest="record", action="store_false", help="Disable recording (enabled by default)")
    p.add_argument("--out-dir", default="./recordings", help="Directory to store recordings (default ./recording)")
    p.add_argument("--check-sdk", action="store_true", help="Check SDK prerequisites and exit")
    return p.parse_args()


def main():
    args = parse_args()

    if args.check_sdk:
        results = check_sdk(args.video)
        # Exit with status 0 if all checks passed, 1 if any failed
        sys.exit(0 if all(results.values()) else 1)

    print("Starting camera connector...")
    ev_ok, ev_handle = connect_event_camera(args.event_uri)
    vid_ok, vid_handle = connect_day_camera(args.video)

    if ev_ok and vid_ok:
        print("Both cameras connected successfully.")
        # Display both for the requested duration
        try:
            display_both(ev_handle, vid_handle, args.recording_time, record=args.record, out_dir=args.out_dir)
        except Exception as e:
            print(f"Error during display: {e}")

        # Cleanup event handle if it has a close/stop method
        if ev_handle is not None:
            for m in ("close", "stop", "release"):
                if hasattr(ev_handle, m):
                    try:
                        getattr(ev_handle, m)()
                    except Exception:
                        pass

        print("Finished display — exiting.")
        sys.exit(0)
    elif ev_ok:
        print("Event camera connected, but day camera failed.")
        sys.exit(2)
    elif vid_ok:
        print("Day camera connected, but event camera failed.")
        # Release day camera handle if present
        if vid_handle is not None and hasattr(vid_handle, "release"):
            try:
                vid_handle.release()
            except Exception:
                pass
        sys.exit(3)
    else:
        print("Both cameras failed to connect.")
        sys.exit(4)


if __name__ == "__main__":
    main()
