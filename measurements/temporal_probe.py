"""Offline experiments only. Run from go-realtime-streaming with .venv/Scripts/python.exe ../measurements/temporal_probe.py."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "go-realtime-streaming" / "server"))

from go_realtime_streaming.calibration import DEFAULT_CALIBRATION, weave_uniforms
from go_realtime_streaming.depth import shape_stream_disparity
from go_realtime_streaming.paths import DEFAULT_CHECKPOINT
from go_realtime_streaming.pipeline import StreamPipeline, render_views_from_disparity
from go_realtime_streaming.protocol import encode_jpeg_420
from go_realtime_streaming.weave import small_layers
import cv2
import numpy as np

QUALITY = 60
FRAMES = 24


def jpeg(image):
    return encode_jpeg_420(image, QUALITY)


def decode(blob):
    return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)


def tile_cost(image, reference, full_size):
    """Estimate transport bytes only. Track the last transmitted source per tile."""
    tiles = image.reshape(80, 32, 45, 32, 3).transpose(0, 2, 1, 3, 4).reshape(3600, 32, 32, 3)
    if reference is None:
        return full_size, tiles.copy()
    diff = cv2.absdiff(tiles.reshape(-1, 32, 3), reference.reshape(-1, 32, 3)).reshape(3600, -1)
    changed = (diff.mean(1) > 2) | (diff.max(1) > 48)
    count = int(changed.sum())
    size = 450  # one bit per tile
    if count:
        packed = np.zeros(((count + 44) // 45 * 45, 32, 32, 3), np.uint8)
        packed[:count] = tiles[changed]
        atlas = packed.reshape(-1, 45, 32, 32, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 1440, 3)
        size += len(jpeg(atlas))
    if size >= full_size:
        return full_size, tiles.copy()
    reference[changed] = tiles[changed]
    return size, reference


def probe(pipeline, source, motion, stabilize):
    # dy, dx in top-origin panel pixels. Wrap only for these cyclic synthetic pans.
    shifts = [(0, 0), (0, 10), (2, 12)] if motion == "pan" else [(0, 0)]
    predictions = {}
    tile_reference = None
    rows = []
    for i in range(FRAMES):
        frame = source.copy()
        if motion == "local":
            frame[80:144, 60:124] = np.roll(source[80:144, 60:124], i, axis=1)
        else:
            frame = np.roll(source, i, axis=1)
        disparity = shape_stream_disparity(pipeline.depth_fn(frame), depth=200)
        if i and stabilize:
            lock = (cv2.absdiff(frame, last).max(2) <= 2) & (np.abs(disparity - prev) < 0.20)
            disparity[lock] = prev[lock]
        last, prev = frame, disparity
        views = render_views_from_disparity(frame, disparity)
        image = pipeline.weaver.weave_layers(small_layers(views))
        blob = jpeg(image)
        base = decode(blob)
        tile_bytes, tile_reference = tile_cost(image, tile_reference, len(blob))
        row = [tile_bytes, len(blob), cv2.PSNR(image, base)]
        for shift in shifts:
            size, reconstructed = len(blob), base
            if i:
                pred = predictions[shift]
                if shift != (0, 0):
                    pred = np.roll(pred, shift, axis=(0, 1))
                # Saturating 8-bit signed residual. Large errors can clip.
                residual = jpeg(cv2.addWeighted(image, 1, pred, -1, 128))
                if len(residual) < size:
                    size = len(residual)
                    reconstructed = cv2.addWeighted(pred, 1, decode(residual), 1, -128)
            predictions[shift] = reconstructed
            row.extend([size, cv2.PSNR(image, reconstructed)])
        rows.append(row)
        pipeline.release_woven(image)
    print(motion, "stabilized" if stabilize else "original", np.mean(rows, axis=0).round(2), flush=True)


def main():
    uniforms = weave_uniforms(DEFAULT_CALIBRATION)
    uniforms.update(pitch=234., tilt=-.268, center=.3076)
    pipeline = StreamPipeline(DEFAULT_CHECKPOINT, uniforms)
    print("Mean tile bytes, then (bytes, PSNR dB) for full, residual, and on pans dx10 dy0, dx12 dy2")
    try:
        for name in ("fig06_sensor_qualitative", "fig04_street_profiles_parallax"):
            print(name)
            image = cv2.imread(str(ROOT / "paper" / "final-figures" / (name + ".png")))
            h, w = image.shape[:2]
            crop = image[h // 6:5 * h // 6, w // 8:w // 2]
            source = cv2.resize(crop, (176, 256), interpolation=cv2.INTER_AREA)
            for motion in ("local", "pan"):
                for stabilize in (False, True):
                    probe(pipeline, source, motion, stabilize)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()

