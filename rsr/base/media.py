"""Small helpers for frames: the name of a capture's camera, an image as base64 JPEG."""
from __future__ import annotations

import base64


def cam_name(cap):
    return cap.get("cam", "camera")


def jpeg(img, quality=85):
    import cv2
    ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode()
