"""Command-line streamer for a waiting Looking Glass Go listener."""

from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

from go_realtime_streaming.audio import DEFAULT_VOLUME_DB
from go_realtime_streaming.depth import DEFAULT_DEPTH, DEFAULT_EASE
from go_realtime_streaming.discovery import discover
from go_realtime_streaming.paths import DEFAULT_CHECKPOINT
from go_realtime_streaming.stream import StreamError, StreamOptions, stream_clip


def build_parser() -> argparse.ArgumentParser:
    """Build the streamer argument parser."""

    parser = argparse.ArgumentParser(description="Stream a video to a waiting Looking Glass Go listener.")
    parser.add_argument("video", type=Path, help="Video file to stream")
    parser.add_argument("--host", help="Go address. Omit to discover with UDP DISC on port 8059.")
    parser.add_argument("--calibration", type=Path, help="Optional visual.json from the Go")
    parser.add_argument("--offset-x", type=int, default=None, help="Portrait-window origin in source pixels")
    parser.add_argument(
        "--zoom",
        type=float,
        default=None,
        help="1.0 fits the video width to the frame. Omit to fit the video height.",
    )
    parser.add_argument("--focus", type=float, default=None, help="Focus plane from 0 to 1")
    parser.add_argument("--depth", type=float, default=DEFAULT_DEPTH, help="Depth from 0 to 200")
    parser.add_argument("--depth-ease", type=float, default=DEFAULT_EASE, help="Depth ease from 0 to 100")
    parser.add_argument("--volume-db", type=float, default=DEFAULT_VOLUME_DB, help="Audio gain in dB")
    parser.add_argument(
        "--min-jpeg-quality",
        type=int,
        default=None,
        help="Lowest JPEG quality from 1 to 40. Omit to leave quality automatic.",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="GoDepthV2 checkpoint")
    return parser


def resolve_host(host: str | None) -> str:
    """Return ``host``, or the first discovered Go when ``host`` is omitted."""

    if host:
        return host
    try:
        found = discover()
    except OSError as exc:
        raise StreamError(f"Discovery failed: {exc}") from exc
    if not found:
        raise StreamError("Discovery found no Looking Glass Go. Pass --host or start the device on this network.")
    print("discovered", ", ".join(item.label for item in found), flush=True)
    return found[0].host


def print_stats(stats: dict) -> None:
    """Print one live status line."""

    print(
        "sender_fps",
        round(float(stats.get("sender_fps") or 0.0), 2),
        "painted_fps",
        round(float(stats.get("painted_fps") or 0.0), 2),
        "sent",
        int(stats.get("frames_sent") or 0),
        "skipped",
        int(stats.get("frames_skipped") or 0),
        "dropped",
        int(stats.get("frames_dropped") or 0),
        "quality",
        int(stats.get("jpeg_quality") or 0),
        "jpeg_bytes",
        round(float(stats.get("jpeg_bytes_mean") or 0.0), 1),
        "send_ms",
        round(float(stats.get("send_latency_ms") or 0.0), 2),
        "audio",
        int(stats.get("audio_packets") or 0),
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, connect to the listener, and stream until the clip ends."""

    args = build_parser().parse_args(argv)
    stop = threading.Event()

    def handle_stop(_signum, _frame) -> None:
        stop.set()

    signal.signal(signal.SIGINT, handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, handle_stop)

    try:
        host = resolve_host(args.host)
        options = StreamOptions(
            video=args.video,
            host=host,
            calibration=args.calibration,
            offset_x=args.offset_x,
            zoom=args.zoom,
            focus=args.focus,
            depth=args.depth,
            ease=args.depth_ease,
            volume_db=args.volume_db,
            min_jpeg_quality=args.min_jpeg_quality,
            checkpoint=args.checkpoint,
        )
        stats = stream_clip(options, stop=stop, on_stats=print_stats)
    except StreamError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - CLI exits cleanly on unexpected stream errors
        print(str(exc), file=sys.stderr)
        return 1
    print_stats(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
