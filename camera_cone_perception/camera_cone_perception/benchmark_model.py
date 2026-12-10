"""Measure inference speed on THIS machine, the way the node runs it.

Use it to pick `imgsz`, `cpu_threads` and a model format (.pt / .onnx /
_ncnn_model) before deploying, e.g. on the Mac inside Docker:

  ros2 run camera_cone_perception benchmark_model \
      --source runs/detect/predict/test_video.mp4 \
      --weights yolov11_nano.pt /tmp/yolov11_nano.onnx \
      --imgsz 640 480 --threads 1 2 4

Inference runs in the main thread, exactly like the node (PyTorch CPU
inference is ~1.5x slower when called from another Python thread).
Exported static-shape models (.onnx, ncnn, ...) must be exported with the
imgsz they are run at, in the camera's aspect ratio, e.g.
`yolo export model=yolov11_nano.pt format=onnx imgsz=384,640`.
"""

import argparse
import statistics as st
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np

from camera_cone_perception.weights import resolve_weights_path

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}


def load_frames(source: Path, count: int, width: int) -> List[np.ndarray]:
    frames: List[np.ndarray] = []

    def add(img):
        if width > 0 and img.shape[1] != width:
            h = int(round(img.shape[0] * width / img.shape[1]))
            img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        frames.append(img)

    if source.is_dir():
        for p in sorted(q for q in source.rglob('*') if q.suffix.lower() in IMAGE_EXTS)[:count]:
            img = cv2.imread(str(p))
            if img is not None:
                add(img)
    elif source.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(source))
        if img is not None:
            add(img)
    else:
        cap = cv2.VideoCapture(str(source))
        while len(frames) < count:
            ok, img = cap.read()
            if not ok:
                break
            add(img)
        cap.release()
    if not frames:
        raise SystemExit(f'No frames could be read from {source}')
    return frames


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--source', required=True, help='video, image or folder of images')
    ap.add_argument('--weights', nargs='*', default=[],
                    help='model files (default: the package weights yolov11_nano.pt)')
    ap.add_argument('--imgsz', nargs='*', type=int, default=[640])
    ap.add_argument('--threads', nargs='*', type=int, default=[0],
                    help='torch CPU threads to try, 0 = node default (half the cores, max 4)')
    ap.add_argument('--width', type=int, default=1280, help='resize frames to this width like the camera (0: keep)')
    ap.add_argument('--frames', type=int, default=30)
    ap.add_argument('--runs', type=int, default=60)
    ap.add_argument('--conf', type=float, default=0.5)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args(argv)

    import torch
    from ultralytics import YOLO

    from camera_cone_perception.cone_detector_node import auto_cpu_threads

    weights = args.weights or [str(resolve_weights_path(''))]
    frames = load_frames(Path(args.source).expanduser(), args.frames, args.width)
    h, w = frames[0].shape[:2]
    print(f'{len(frames)} frames of {w}x{h}, device={args.device}, {args.runs} runs per row\n')
    print(f'{"model":34s} {"imgsz":>6s} {"thr":>3s} {"median ms":>10s} {"p95 ms":>8s} {"max FPS":>8s} {"dets/frame":>11s}')

    for wpath in weights:
        model = YOLO(wpath, task='detect')
        exported = Path(wpath).suffix != '.pt'
        for imgsz in args.imgsz:
            # static exported models carry their own fixed input size
            size = model.overrides.get('imgsz', imgsz) if exported else imgsz
            model.predict(frames[0], imgsz=size, conf=args.conf, device=args.device, verbose=False)  # warm-up/setup
            for nt in args.threads:
                if args.device == 'cpu':
                    # after the first predict(): ultralytics resets the count there
                    torch.set_num_threads(nt if nt > 0 else auto_cpu_threads())
                for f in frames[:3]:
                    model.predict(f, imgsz=size, conf=args.conf, device=args.device, verbose=False)
                times, dets = [], 0
                for i in range(args.runs):
                    t0 = time.perf_counter()
                    r = model.predict(frames[i % len(frames)], imgsz=size, conf=args.conf,
                                      device=args.device, verbose=False)[0]
                    times.append((time.perf_counter() - t0) * 1e3)
                    dets += len(r.boxes)
                med = st.median(times)
                p95 = sorted(times)[int(0.95 * (len(times) - 1))]
                label = Path(wpath).name
                print(f'{label[:34]:34s} {str(size) if isinstance(size, int) else "x".join(map(str, size)):>6s} '
                      f'{torch.get_num_threads():>3d} {med:10.1f} {p95:8.1f} {1e3 / med:8.1f} '
                      f'{dets / args.runs:11.1f}')
                sys.stdout.flush()


if __name__ == '__main__':
    main()
