"""Utility functions for Metavision SDK and device checks."""
import shutil
import subprocess
import os
import sys
from typing import Dict, Optional, Any, Tuple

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
    results["metavision_sdk"] = len(found_packages) > 0
    if not results["metavision_sdk"]:
        print("✗ Metavision SDK not found. Please install the Python bindings.")
    # Check OpenCV and the video device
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
    except Exception as e:
        print(f"✗ OpenCV (cv2) not found or error: {e}")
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
