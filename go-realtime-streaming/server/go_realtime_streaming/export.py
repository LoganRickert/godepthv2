"""Write a Looking Glass Go quilt from a still or a video.

The picture goes through ``StreamPipeline``, the same crop, depth, and weave
the live streamer uses.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from go_realtime_streaming.audio import probe_audio_streams
from go_realtime_streaming.calibration import load_calibration, weave_uniforms
from go_realtime_streaming.depth import DEFAULT_DEPTH, DEFAULT_EASE
from go_realtime_streaming.dotenv import merged_export_env
from go_realtime_streaming.paths import DEFAULT_CHECKPOINT
from go_realtime_streaming.pipeline import StreamPipeline
from go_realtime_streaming.video import FPS, PacedStream, PrefetchStream, probe_video

# libx264 quality for an offline video. Lower is sharper. Pass --crf to change it.
DEFAULT_CRF = 23
# The Go's video player scales this frame onto the 1440×2560 panel.
# Stills and the live JPEG stream stay at the panel size.
PLAYER_SIZE = (1440, 2304)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ExportSettings:
    """Resolved weave controls. Flags already won over the environment."""

    calibration: Path | None
    zoom: float | None
    offset_x: int | None
    focus: float | None
    depth: float
    ease: float
    checkpoint: Path


def _text(flag: str | Path | None, env: dict[str, str], key: str) -> str | None:
    if flag is not None:
        text = str(flag).strip()
        return text or None
    raw = env.get(key)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


def resolve_export_settings(args: argparse.Namespace, env: dict[str, str]) -> ExportSettings:
    """Combine CLI flags and export env values. A passed flag replaces the env value."""

    calibration = _text(args.calibration, env, "GO_CALIBRATION")
    checkpoint = _text(args.checkpoint, env, "GO_CHECKPOINT")
    zoom = args.zoom if args.zoom is not None else _optional_float(env.get("GO_ZOOM"))
    offset_x = args.offset_x if args.offset_x is not None else _optional_int(env.get("GO_OFFSET_X"))
    focus = args.focus if args.focus is not None else _optional_float(env.get("GO_FOCUS"))
    depth = args.depth if args.depth is not None else _optional_float(env.get("GO_DEPTH"))
    ease = args.depth_ease if args.depth_ease is not None else _optional_float(env.get("GO_DEPTH_EASE"))
    return ExportSettings(
        calibration=Path(calibration) if calibration else None,
        zoom=zoom,
        offset_x=offset_x,
        focus=focus,
        depth=DEFAULT_DEPTH if depth is None else depth,
        ease=DEFAULT_EASE if ease is None else ease,
        checkpoint=Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT,
    )


def _optional_float(raw: str | None) -> float | None:
    if raw is None or not raw.strip():
        return None
    return float(raw)


def _optional_int(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    return int(raw)


def build_parser() -> argparse.ArgumentParser:
    """Build the quilt export argument parser."""

    parser = argparse.ArgumentParser(description="Weave a still or video into a Looking Glass Go quilt.")
    parser.add_argument("source", type=Path, help="Input photo or video.")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output PNG or video.")
    parser.add_argument("--env", type=Path, help="Env file. The default is go-realtime-streaming/.env.")
    parser.add_argument("--calibration", type=Path, help="visual.json from the Go.")
    parser.add_argument("--offset-x", type=int, default=None, help="Portrait-window origin in source pixels.")
    parser.add_argument("--zoom", type=float, default=None, help="Default 1.00 fits the entire video. Increase to crop.")
    parser.add_argument("--focus", type=float, default=None, help="Focus plane from 0 to 1.")
    parser.add_argument("--depth", type=float, default=None, help="Depth from 0 to 200.")
    parser.add_argument("--depth-ease", type=float, default=None, help="Depth ease from 0 to 100.")
    parser.add_argument("--checkpoint", type=Path, help="GoDepthV2 checkpoint. The default is weights/godepth-v2.pt.")
    parser.add_argument("--crf", type=int, default=DEFAULT_CRF, help="H.264 CRF for a video. The default is 23. Lower is sharper.")
    return parser


def open_pipeline(settings: ExportSettings, output_size: tuple[int, int] | None = None) -> StreamPipeline:
    """Open the shared streamer pipeline for one export."""

    uniforms = weave_uniforms(load_calibration(settings.calibration))
    return StreamPipeline(
        settings.checkpoint,
        uniforms,
        offset_x=settings.offset_x,
        focus=settings.focus,
        depth=settings.depth,
        ease=settings.ease,
        zoom=settings.zoom,
        output_size=output_size,
    )


def export_still(source: Path, output: Path, pipeline: StreamPipeline) -> None:
    """Weave one photo and write a PNG."""

    bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(source)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    woven = pipeline.render(rgb)
    if woven is None:
        raise RuntimeError("weave returned no image")
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), woven):
            raise RuntimeError(f"could not write {output}")
    finally:
        pipeline.release_woven(woven)


def source_has_audio(path: Path) -> bool:
    """Return whether ffprobe lists an audio track."""

    return bool(probe_audio_streams(path))


def export_video_command(
    source: Path, output: Path, width: int, height: int, fps: float, audio: bool, crf: int = DEFAULT_CRF
) -> list[str]:
    """H.264 command for one offline weave. The rate is the source rate, not the live 24 fps."""

    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
    ]
    if audio:
        command.extend(["-i", str(source), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"])
    command.extend(
        ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", str(output)]
    )
    return command


def export_video(source: Path, output: Path, pipeline: StreamPipeline, crf: int = DEFAULT_CRF) -> None:
    """Weave each source frame and mux the source audio when it exists."""

    info = probe_video(source)
    width = pipeline.weaver.screen_w
    height = pipeline.weaver.screen_h
    fps = float(info.get("fps") or FPS)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = export_video_command(source, output, width, height, fps, source_has_audio(source), crf)
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    stream = PrefetchStream(PacedStream(source, int(info["width"]), int(info["height"]), None))
    try:
        if encoder.stdin is None:
            raise RuntimeError("ffmpeg stdin missing")
        while True:
            frame = stream.read()
            if frame is None:
                break
            woven = None
            try:
                woven = pipeline.render(frame)
                if woven is None:
                    continue
                encoder.stdin.write(np.ascontiguousarray(woven).tobytes())
            finally:
                stream.release(frame)
                pipeline.release_woven(woven)
        encoder.stdin.close()
        code = encoder.wait(timeout=30)
        if code != 0:
            raise RuntimeError(f"ffmpeg exited {code}")
    finally:
        stream.close()
        if encoder.poll() is None:
            encoder.kill()
            encoder.wait(timeout=5)


def main(argv: list[str] | None = None) -> int:
    """Export one still or video quilt."""

    args = build_parser().parse_args(argv)
    if not args.source.is_file():
        print(f"input file not found: {args.source}", file=sys.stderr)
        return 1
    settings = resolve_export_settings(args, merged_export_env(args.env))
    pitch = float(weave_uniforms(load_calibration(settings.calibration))["pitch"])
    if abs(pitch) < 1.0:
        print(
            "calibration pitch is zero, so the picture is one view. Pass --calibration with the Go visual.json.",
            file=sys.stderr,
        )
    if not settings.checkpoint.is_file():
        print(f"checkpoint not found: {settings.checkpoint}", file=sys.stderr)
        return 1
    video = args.source.suffix.lower() not in IMAGE_EXTS
    pipeline = open_pipeline(settings, PLAYER_SIZE if video else None)
    try:
        if not video:
            export_still(args.source, args.output, pipeline)
        else:
            export_video(args.source, args.output, pipeline, args.crf)
    finally:
        pipeline.close()
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
