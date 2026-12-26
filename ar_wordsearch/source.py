"""T1 - One interface for camera, video file, image folder or single image."""
import glob
import os

import cv2
import numpy as np

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """Read an image from any path, including non-ASCII (e.g. Arabic) paths on Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except OSError:
        return None


def imwrite_unicode(path, img):
    """Write an image to any path, including non-ASCII (e.g. Arabic) paths on Windows."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True


class VideoSource:
    """`read()` returns the next BGR frame, or None at the end.

    source: camera index ("0"), a video file, a folder of images or one image.
    """

    def __init__(self, source, width=1280, height=720, mirror=False, loop_images=True):
        self.mirror = mirror
        self.cap, self.images, self.idx = None, None, 0
        self.loop_images = loop_images
        s = str(source)
        if s.isdigit():
            self.kind = "camera"
            self.cap = cv2.VideoCapture(int(s), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        elif os.path.isdir(s):
            self.kind = "folder"
            self.images = sorted(p for p in glob.glob(os.path.join(s, "*"))
                                 if p.lower().endswith(IMAGE_EXT))
        elif s.lower().endswith(IMAGE_EXT):
            self.kind = "image"
            self.images = [s]
        else:
            self.kind = "video"
            self.cap = cv2.VideoCapture(s)
        if self.cap is not None and not self.cap.isOpened():
            raise IOError("cannot open source %r" % s)
        if self.images is not None and not self.images:
            raise IOError("no images in %r" % s)

    @property
    def fps(self):
        """Frame rate for saving: the file's own rate for a video, otherwise 30."""
        if self.kind == "video":
            rate = self.cap.get(cv2.CAP_PROP_FPS)
            if 1 <= rate <= 240:
                return rate
        return 30.0

    @property
    def is_still(self):
        return self.images is not None

    def read(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            if not ok:
                return None
        else:
            if self.idx >= len(self.images):
                if not self.loop_images:
                    return None
                self.idx = 0
            frame = imread_unicode(self.images[self.idx])
            self.idx += 1
        if frame is not None and self.mirror:     # webcams that deliver a mirrored image
            frame = cv2.flip(frame, 1)
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()