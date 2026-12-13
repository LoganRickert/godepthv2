"""Stream depth-woven 4:4:4 JPEG frames over the LKG1 TCP protocol.

Connects to a TCP receiver listening on --host:--port, runs a GoDepthV2
checkpoint on each video frame, synthesizes 66 portrait views, weaves a
lenticular frame when --calibration is provided (or encodes the center preview
otherwise), and sends framed LKG1 packets.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from godepthv2.closer import FastDepth, FastPacker, render_views
from godepthv2.geometry import DEFAULT_QUILT_LAYOUT, INPUT_H, INPUT_W, resize_rgb
from godepthv2.protocol import TYPE_END, TYPE_VIDEO, encode_jpeg_444, pack_packet
from godepthv2.strip_weave import RowStripWeaver
from godepthv2.variants import load_checkpoint


def load_uniforms(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def center_crop_portrait(frame_rgb: np.ndarray) -> np.ndarray:
    h, w = frame_rgb.shape[:2]
    target_w = min(w, int(round(h * INPUT_W / INPUT_H)))
    target_h = min(h, int(round(target_w * INPUT_H / INPUT_W)))
    x0 = (w - target_w) // 2
    y0 = (h - target_h) // 2
    return resize_rgb(frame_rgb[y0 : y0 + target_h, x0 : x0 + target_w], INPUT_W, INPUT_H)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream depth-woven 4:4:4 JPEG frames over TCP (LKG1).")
    parser.add_argument("--video", type=Path, required=True, help="Input video file.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="GoDepthV2 checkpoint (e.g. weights/godepth-v2s.pt).")
    parser.add_argument("--host", required=True, help="Receiver IP address or hostname.")
    parser.add_argument("--port", type=int, default=8091, help="Receiver TCP port.")
    parser.add_argument("--fps", type=float, default=12.0, help="Target send cadence in frames per second.")
    parser.add_argument("--quality", type=int, default=40, help="4:4:4 JPEG quality (paper supplement uses 40).")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = full video).")
    parser.add_argument("--calibration", type=Path, default=None, help="Optional JSON display uniforms for RowStripWeaver.")
    parser.add_argument("--dry-run", action="store_true", help="Encode packets locally without opening a TCP socket.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _arch, _meta = load_checkpoint(args.checkpoint, map_location="cpu")
    model = model.to(device).eval()
    depth_runner = FastDepth(model, device)
    weaver = RowStripWeaver(load_uniforms(args.calibration), DEFAULT_QUILT_LAYOUT) if args.calibration else None
    packer = FastPacker(DEFAULT_QUILT_LAYOUT) if weaver is None else None

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"could not open video: {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    step = max(1, int(round(src_fps / max(args.fps, 1e-3))))

    sock = None
    if not args.dry_run:
        sock = socket.create_connection((args.host, args.port), timeout=10.0)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    sent = 0
    raw_idx = 0
    start_t = time.monotonic()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if raw_idx % step != 0:
                raw_idx += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop = center_crop_portrait(rgb)
            nearer = depth_runner(crop)
            if weaver is not None:
                frame_out, _stats = weaver.weave(crop, nearer)
            else:
                views = render_views(crop, nearer)
                frame_out = views[len(views) // 2]
            payload = encode_jpeg_444(frame_out, quality=args.quality)
            media_ms = int(round(sent * 1000.0 / max(args.fps, 1e-3)))
            packet = pack_packet(TYPE_VIDEO, sent, media_ms, payload)
            if sock is not None:
                sock.sendall(packet)
            sent += 1
            raw_idx += 1
            if args.max_frames and sent >= args.max_frames:
                break
            target_t = start_t + sent / max(args.fps, 1e-3)
            sleep_s = target_t - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
        if sock is not None:
            sock.sendall(pack_packet(TYPE_END, sent, int((time.monotonic() - start_t) * 1000), b""))
    finally:
        cap.release()
        if packer is not None:
            packer.close()
        if sock is not None:
            sock.close()
    elapsed = max(time.monotonic() - start_t, 1e-6)
    print(f"sent {sent} frames in {elapsed:.2f}s ({sent / elapsed:.2f} fps)")


if __name__ == "__main__":
    main()
