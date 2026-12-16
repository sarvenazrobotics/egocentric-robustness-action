#!/usr/bin/env python3
"""Sample frames from a video at a fixed time interval.

Usage:
    python src/sample_frames.py VIDEO --out-dir OUT_DIR \
        [--every-seconds 2.0] [--max-frames 300] [--start 0.0] [--end None]

Example (90 s test slice of P01_01):
    python src/sample_frames.py \
        data/videos/EPIC-KITCHENS/P01/videos/P01_01.MP4 \
        --out-dir outputs/frames/P01_01_test \
        --every-seconds 2.0 --max-frames 45 --start 0 --end 90
"""
import argparse
import json
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sample frames from a video.")
    ap.add_argument("video", help="Path to the input video (e.g. .MP4)")
    ap.add_argument("--out-dir", required=True, help="Directory to write frames")
    ap.add_argument("--every-seconds", type=float, default=2.0,
                    help="Sampling interval in seconds (default: 2.0)")
    ap.add_argument("--max-frames", type=int, default=300,
                    help="Maximum number of frames to save (default: 300)")
    ap.add_argument("--start", type=float, default=0.0,
                    help="Start time in seconds (default: 0.0)")
    ap.add_argument("--end", type=float, default=None,
                    help="End time in seconds (default: end of video)")
    ap.add_argument("--jpeg-quality", type=int, default=95,
                    help="JPEG quality 0-100 (default: 95)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS reported for {video_path}: {fps}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / fps) if total_frames else None

    end_time = args.end if args.end is not None else duration
    start_frame = int(round(args.start * fps))
    end_frame = int(round(end_time * fps)) if end_time is not None else total_frames

    step = max(1, int(round(fps * args.every_seconds)))

    # Seek to start
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    saved = 0
    idx = start_frame
    written = []
    jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]

    while saved < args.max_frames and idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        if (idx - start_frame) % step == 0:
            t = idx / fps
            fname = f"frame_{idx:07d}_t{t:07.2f}.jpg"
            fpath = out_dir / fname
            cv2.imwrite(str(fpath), frame, jpeg_params)
            written.append({"frame": idx, "t_seconds": round(t, 3), "file": fname})
            saved += 1

        idx += 1

    cap.release()

    metadata = {
        "video": str(video_path),
        "fps": round(fps, 3),
        "total_frames": total_frames,
        "duration_seconds": round(duration, 2) if duration else None,
        "start_seconds": args.start,
        "end_seconds": round(end_time, 2) if end_time is not None else None,
        "every_seconds": args.every_seconds,
        "step_frames": step,
        "max_frames": args.max_frames,
        "saved_frames": saved,
        "frames": written,
    }
    meta_path = out_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"video:        {video_path}")
    print(f"fps:          {fps:.2f}")
    print(f"duration:     {duration:.1f}s" if duration else "duration:     unknown")
    print(f"range:        {args.start:.1f}s -> "
          f"{end_time:.1f}s" if end_time else f"range:        {args.start:.1f}s -> end")
    print(f"step:         {step} frames ({args.every_seconds}s)")
    print(f"saved:        {saved} frames -> {out_dir}")
    print(f"metadata:     {meta_path}")


if __name__ == "__main__":
    main()
