"""Prepare one consenting speaker's local 60 s, 25 fps video for Hush.

    python prepare_video.py --self-test
    python prepare_video.py input.mp4 crops.npz --assets tracking-assets

See VIDEO.md for the separately supplied detector files. No downloads occur.
"""
# Alignment adapted from Auto-AVSR's RetinaFace video_process.py via Chaplin.
# Copyright 2023 Imperial College London (Pingchuan Ma), Apache License 2.0.
# Changes include MediaPipe landmark mapping, YuNet proposals, streamed blocks,
# simultaneous head and mouth crops and strict time and quality checks.
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

FPS, FRAMES, BLOCK = 25, 1500, 125
STABLE = (28, 33, 36, 39, 42, 45, 48, 54)
MESH = {28: 6, 33: 2, 36: 33, 39: 133, 42: 362, 45: 263,
        48: 61, 49: 40, 50: 37, 51: 0, 52: 267, 53: 270, 54: 291,
        55: 321, 56: 314, 57: 17, 58: 84, 59: 91, 60: 78, 61: 81,
        62: 13, 63: 311, 64: 308, 65: 402, 66: 14, 67: 178}
ASSETS = {
    "models/yunet.onnx": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "models/face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "chaplin/pipelines/detectors/retinaface/20words_mean_face.npy":
        "dbf68b2044171e1160716df7c53e8bbfaa0ee8c61fb41171d04cb6092bb81422",
}


def assets(directory):
    files = {}
    for relative, expected in ASSETS.items():
        name = Path(relative).name
        path = directory / name
        if not path.is_file():
            path = directory / relative
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
        files[name] = path
    return files


class Detector:
    def __init__(self, files, width):
        import mediapipe as mp
        from mediapipe.tasks.python import vision, BaseOptions

        self.mp = mp
        self.width = width
        self.yunet = None
        self.yunet_path = str(files["yunet.onnx"])
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(files["face_landmarker.task"])),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def close(self):
        self.landmarker.close()

    def __call__(self, image):
        import cv2
        import numpy as np

        h, w = image.shape[:2]
        scale = min(1., self.width / w)
        small = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1 else image
        if self.yunet is None:
            self.yunet = cv2.FaceDetectorYN.create(self.yunet_path, "", small.shape[1::-1], .6, .3, 50)
        _, boxes = self.yunet.detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
        if boxes is None or not len(boxes):
            return None
        if len(boxes) != 1:
            raise ValueError("Multiple faces. Use a continuous shot of one speaker.")
        x, y, bw, bh = boxes[0, :4] / scale
        side = 2.0 * max(bw, bh)
        x0 = int(round(x + bw / 2 - side / 2))
        y0 = int(round(y + bh / 2 - side / 2))
        size = int(round(side))
        if not 0 < size <= 4 * max(h, w):
            raise ValueError("Invalid face proposal")
        crop = np.zeros((size, size, 3), np.uint8)
        a, b = max(0, x0), max(0, y0)
        c, d = min(w, x0 + size), min(h, y0 + size)
        crop[b-y0:d-y0, a-x0:c-x0] = image[b:d, a:c]
        sample = cv2.resize(crop, (320, 320), interpolation=cv2.INTER_LINEAR)
        result = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=sample))
        if not result.face_landmarks:
            return None
        mesh = result.face_landmarks[0]
        if len(mesh) != 478:
            raise ValueError("Expected 478 landmark points")
        points = np.zeros((68, 2), np.float32)
        for dst, src in MESH.items():
            points[dst] = (mesh[src].x * size + x0, mesh[src].y * size + y0)
        return points if np.isfinite(points).all() else None


def validate_time(index, pts, time_base, corrupt):
    if (index >= FRAMES or corrupt or pts is None or not time_base
            or abs(float(pts * time_base) - index / FPS) > .002):
        raise ValueError("Expected 1,500 consecutive frames at 25 fps starting at zero. See VIDEO.md.")


def frames(path):
    import av

    with path.open("rb") as fp, av.open(fp, format="mov", container_options={"protocol_whitelist": "none"}) as source:
        if len(source.streams.video) != 1:
            raise ValueError("Expected exactly one camera stream")
        track = source.streams.video[0]
        if track.disposition & av.stream.Disposition.attached_pic:
            raise ValueError("Expected video, found an attached image")
        count, shape = 0, None
        for packet in source.demux(track):
            if packet.stream != track:
                continue
            for frame in packet.decode():
                validate_time(count, frame.pts, frame.time_base, frame.is_corrupt)
                if shape is None:
                    shape = frame.width, frame.height
                if shape != (frame.width, frame.height):
                    raise ValueError("Camera resolution changed")
                count += 1
                yield frame.to_ndarray(format="rgb24")
        if count != FRAMES:
            raise ValueError(f"Expected {FRAMES} video frames, found {count}")


def probe_indices(n):
    return sorted(set(range(0, n, 3)) | {n - 1})


def interpolate(landmarks):
    kept = [i for i, points in enumerate(landmarks) if points is not None]
    n = len(landmarks)
    edges = [-1, *kept, n]
    if len(kept) * 5 < len(probe_indices(n)) * 4 or max(b - a for a, b in zip(edges, edges[1:])) > 6:
        raise ValueError("Unreliable face tracking. Check lighting, camera position and obstructions.")
    points = list(landmarks)
    for a, b in zip(kept, kept[1:]):
        for j in range(a + 1, b):
            points[j] = points[a] + (j - a) / (b - a) * (points[b] - points[a])
    for j in range(kept[0]):
        points[j] = points[kept[0]]
    for j in range(kept[-1] + 1, n):
        points[j] = points[kept[-1]]
    return points


def crop_block(images, landmarks, template):
    """Produce the two synchronized streams using independent smoothing windows."""
    import cv2
    import numpy as np

    points = interpolate(landmarks)
    ref = template[list(STABLE)]
    lips, faces = [], []
    for i, gray in enumerate(images):
        radius = min(6, i, len(images) - 1 - i)
        sm = np.mean(points[i-radius:i+radius+1], axis=0)
        sm = sm + points[i].mean(axis=0) - sm.mean(axis=0)
        transform = cv2.estimateAffinePartial2D(sm[list(STABLE)], ref, method=cv2.LMEDS)[0]
        if transform is None or not np.isfinite(transform).all():
            raise ValueError("No stable alignment")
        warped = cv2.warpAffine(gray, transform, (256, 256), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        center = (sm @ transform[:, :2].T + transform[:, 2])[48:68].mean(axis=0)
        x0, y0 = np.rint(np.clip(center - 48, 0, 256)).astype(int)
        x1, y1 = np.rint(np.clip(center + 48, 0, 256)).astype(int)
        patch = warped[y0:y1, x0:x1]
        if not patch.size:
            raise ValueError("Mouth outside the image")
        lips.append(patch if patch.shape == (96, 96) else cv2.resize(patch, (96, 96)))

        avg = np.mean(points[max(i-4, 0):i+5], axis=0)
        left = (avg[36] + avg[39]) / 2
        right = (avg[42] + avg[45]) / 2
        sep = float(np.linalg.norm(left - right))
        if sep < 15:
            raise ValueError("Face too small. Move closer to the camera.")
        u, v = (left + right) / 2
        scale = 96 / (3.75 * sep)
        head = np.array([[scale, 0., 48. - scale*u], [0., scale, 43. - scale*v]])
        faces.append(cv2.warpAffine(gray, head, (96, 96), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE))
    return np.stack(lips), np.stack(faces)


def prepare(path, files, width):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    template = np.load(files["20words_mean_face.npy"], allow_pickle=False)
    detector = Detector(files, width)
    lip = np.empty((FRAMES, 96, 96), np.uint8)
    face = np.empty_like(lip)
    images, found = [], []
    probes = set(probe_indices(BLOCK))
    try:
        for i, rgb in enumerate(frames(path)):
            if rgb[::8, ::8].max() <= 16:
                raise ValueError(f"Missing or dark image at frame {i}")
            found.append(detector(rgb) if len(images) in probes else None)
            images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
            if len(images) == BLOCK:
                dest = slice(i+1-BLOCK, i+1)
                lip[dest], face[dest] = crop_block(images, found, template)
                images.clear()
                found.clear()
    finally:
        detector.close()
    return lip, face


def write(path, lip, face):
    """Publish one complete NPZ exclusively, with no partial result on failure."""
    import numpy as np

    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "crops.npz"
        with pending.open("xb") as fp:
            np.savez(fp, lip=lip, face=face)
        pending.chmod(0o600)
        os.link(pending, path)


def self_test(directory=None):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    template = np.zeros((68, 2), np.float64)
    template[48:68] = (128, 160)
    template[list(STABLE)] = [(128, 105), (128, 120), (80, 90), (112, 90),
                              (144, 90), (176, 90), (96, 160), (160, 160)]
    landmarks = [None] * BLOCK
    for i in probe_indices(BLOCK):
        landmarks[i] = template.astype(np.float32)
    landmarks[3] = None
    grid = np.indices((256, 256)).sum(axis=0).astype(np.uint8)
    lip, face = crop_block([grid] * BLOCK, landmarks, template)
    if (lip.shape != (BLOCK, 96, 96) or face.shape != lip.shape or lip.dtype != np.uint8
            or face.dtype != np.uint8 or not (lip == grid[112:208, 80:176]).all()
            or not (face[:, 43, 48] == grid[90, 128]).all()):
        raise ValueError("Alignment test failed")
    print("Synthetic lip and face alignment passed.")
    if directory is not None:
        files = assets(directory)
        detector = Detector(files, 480)
        try:
            if detector(np.zeros((256, 256, 3), np.uint8)) is not None:
                raise ValueError("Unexpected face in blank image")
        finally:
            detector.close()
        print("Asset digests, detector initialization and blank image rejection passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--assets", type=Path, help="directory containing the three pinned tracking assets")
    parser.add_argument("--width", type=int, default=480, choices=(320, 384, 480))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.video or args.output:
            parser.error("Use --self-test without video or output paths")
        self_test(args.assets)
        return
    if not args.video or not args.video.is_file() or not args.output or not args.assets:
        parser.error("Provide an existing video, a new output.npz path and --assets DIR")
    if args.output.suffix.lower() != ".npz" or args.output.exists() or args.output.is_symlink():
        parser.error("Supply a new .npz output path")
    lip, face = prepare(args.video, assets(args.assets), args.width)
    write(args.output, lip, face)
    print(f"Saved {FRAMES} synchronized mouth and face frames at {FPS} fps.")


if __name__ == "__main__":
    main()
