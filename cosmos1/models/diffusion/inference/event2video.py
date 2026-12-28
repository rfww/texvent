from pathlib import Path

import cv2
import numpy as np


def event_img(events, height, width):
    """Render the latest event at each pixel. OpenCV stores blue first."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    if len(events):
        x, y = events[:, :2].astype(np.intp).T
        if (x < 0).any() or (x >= width).any() or (y < 0).any() or (y >= height).any():
            raise ValueError("Packet coordinates exceed the specified video size.")
        last = np.full((height, width), -1, dtype=np.intp)
        np.maximum.at(last, (y, x), np.arange(len(events)))
        active = last >= 0
        image[active] = np.where(events[last[active], 3:4] > 0, [255, 0, 0], [0, 0, 255])
    return image


def E2VID(path, video_name, *, width=1280, height=704, fps=24):
    """Render one frame per NPZ packet, including black frames for empty packets."""
    files = sorted(Path(path).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No event packets found in {path}")
    Path(video_name).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(video_name), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        if not writer.isOpened():
            raise OSError(f"Cannot open video writer for {video_name}")
        for file in files:
            with np.load(file, allow_pickle=False) as packet:
                writer.write(event_img(packet["event_data"], height, width))
    finally:
        writer.release()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=float, required=True)
    args = parser.parse_args()
    E2VID(args.packets, args.video, width=args.width, height=args.height, fps=args.fps)
