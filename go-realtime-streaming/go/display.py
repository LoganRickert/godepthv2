"""Framebuffer paint and TurboJPEG worker processes for the Go listener."""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import multiprocessing
import os
import struct
import time
from multiprocessing import shared_memory
from pathlib import Path

KDSETMODE = 0x4B3A
KD_TEXT = 0
KD_GRAPHICS = 1
FBIOGET_VSCREENINFO = 0x4600
SCREEN_W = 1440
SCREEN_H = 2560
BGRX_BYTES = SCREEN_W * SCREEN_H * 4
WORKERS = 4
SLOTS = 8
TJPF_BGRX = 3
TJFLAG_FASTDCT = 2048
TJFLAG_FASTUPSAMPLE = 256

_WORKER = {}


def _bind(symbol, argtypes):
    symbol.argtypes = argtypes
    symbol.restype = None
    return symbol


def load_painter():
    """Load the optional companion library matching the Python process ABI."""
    bits = ctypes.sizeof(ctypes.c_void_p) * 8
    try:
        lib = ctypes.CDLL(str(Path(__file__).with_name("align%d.so" % bits).resolve()))
        paint = lib.paint_aligned_v1
    except (OSError, AttributeError):
        return None, None, None
    paint = _bind(paint, [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 5)
    try:
        scatter = _bind(lib.scatter_tiles_v1, [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 5)
        residual = _bind(lib.paint_residual_v1, [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 3)
    except AttributeError:
        scatter = residual = None
    return paint, scatter, residual


PAINT_ALIGNED, SCATTER_TILES, PAINT_RESIDUAL = load_painter()


class VarScreen:
    """The subset of ``fb_var_screeninfo`` needed to paint the panel."""

    def __init__(self, blob: bytes) -> None:
        values = struct.unpack_from("8I", blob, 0)
        self.xres = values[0]
        self.yres = values[1]
        self.xres_virtual = values[2]
        self.yres_virtual = values[3]
        self.xoffset = values[4]
        self.yoffset = values[5]
        self.bits_per_pixel = values[6]
        self.red_offset = struct.unpack_from("I", blob, 32)[0]
        self.green_offset = struct.unpack_from("I", blob, 44)[0]
        self.blue_offset = struct.unpack_from("I", blob, 56)[0]


def pixel_mode(screen: VarScreen) -> str:
    """Return ``bgr0``, ``rgb0``, or ``unknown`` from the framebuffer channel order."""

    if screen.red_offset == 16 and screen.blue_offset == 0:
        return "bgr0"
    if screen.red_offset == 0 and screen.blue_offset == 16:
        return "rgb0"
    return "unknown"


class Framebuffer:
    """Map ``/dev/fb0`` and copy decoded BGRX frames onto the visible page."""

    def __init__(self) -> None:
        self.tty = os.open("/dev/tty1", os.O_RDWR)
        fcntl.ioctl(self.tty, KDSETMODE, KD_GRAPHICS)
        self.fd = os.open("/dev/fb0", os.O_RDWR)
        blob = bytearray(160)
        fcntl.ioctl(self.fd, FBIOGET_VSCREENINFO, blob)
        self.screen = VarScreen(bytes(blob))
        self.stride = int(Path("/sys/class/graphics/fb0/stride").read_text().strip())
        self.mode = pixel_mode(self.screen)
        height = max(SCREEN_H, int(self.screen.yres_virtual or SCREEN_H))
        self.mm = mmap.mmap(self.fd, self.stride * height, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.origin = int(self.screen.yoffset) * self.stride

    def paint_aligned(self, raw, blue: int, red: int) -> None:
        """Undo the two signed row shifts as pixels enter the framebuffer."""
        if PAINT_ALIGNED is None or len(raw) != BGRX_BYTES or max(abs(blue), abs(red)) > 6:
            raise ValueError("Invalid aligned frame or unavailable native painter")
        if (self.stride < SCREEN_W * 4 or self.stride % 4 or self.origin < 0 or
                self.origin + SCREEN_H * self.stride > len(self.mm)):
            raise ValueError("Invalid framebuffer geometry")
        src = ctypes.c_char.from_buffer(raw)
        dst = ctypes.c_char.from_buffer(self.mm, self.origin)
        PAINT_ALIGNED(ctypes.addressof(dst), ctypes.addressof(src),
                      SCREEN_W, SCREEN_H, self.stride, blue, red)

    def scatter_tiles(self, raw, bitmap, mosaic_w: int, mosaic_h: int) -> None:
        """Copy decoded mosaic tiles into the framebuffer."""
        if SCATTER_TILES is None or mosaic_w <= 0 or mosaic_h <= 0 or len(bitmap) < 450:
            raise ValueError("Invalid tile frame or unavailable hybrid painter")
        if (self.stride < SCREEN_W * 4 or self.stride % 4 or self.origin < 0 or
                self.origin + SCREEN_H * self.stride > len(self.mm)):
            raise ValueError("Invalid framebuffer geometry")
        src = ctypes.c_char.from_buffer(raw)
        dst = ctypes.c_char.from_buffer(self.mm, self.origin)
        bits = ctypes.create_string_buffer(bytes(bitmap), 450)
        SCATTER_TILES(ctypes.addressof(dst), ctypes.addressof(src), ctypes.addressof(bits),
                      SCREEN_W, SCREEN_H, self.stride, 32, 45)

    def paint_residual(self, raw) -> None:
        """Saturated-add one decoded residual onto the framebuffer."""
        if PAINT_RESIDUAL is None or len(raw) < BGRX_BYTES:
            raise ValueError("Invalid residual frame or unavailable hybrid painter")
        if (self.stride < SCREEN_W * 4 or self.stride % 4 or self.origin < 0 or
                self.origin + SCREEN_H * self.stride > len(self.mm)):
            raise ValueError("Invalid framebuffer geometry")
        src = ctypes.c_char.from_buffer(raw)
        dst = ctypes.c_char.from_buffer(self.mm, self.origin)
        PAINT_RESIDUAL(ctypes.addressof(dst), ctypes.addressof(src), SCREEN_W, SCREEN_H, self.stride)

    def paint_raw(self, raw) -> None:
        """Copy one decoded BGRX frame into the framebuffer."""

        row_bytes = SCREEN_W * 4
        if len(raw) != row_bytes * SCREEN_H:
            raise RuntimeError("decoded frame is %s bytes" % len(raw))
        if self.stride == row_bytes:
            start = self.origin
            self.mm[start : start + len(raw)] = raw
            return
        for y in range(SCREEN_H):
            src = y * row_bytes
            dst = self.origin + y * self.stride
            self.mm[dst : dst + row_bytes] = raw[src : src + row_bytes]

    def close(self) -> None:
        """Unmap the framebuffer and restore text mode on the console."""

        try:
            self.mm.close()
        finally:
            os.close(self.fd)
            try:
                fcntl.ioctl(self.tty, KDSETMODE, KD_TEXT)
            finally:
                os.close(self.tty)


def load_tj():
    """Load libturbojpeg and declare the decode entry points."""

    tj = ctypes.CDLL("/usr/lib/libturbojpeg.so.0")
    tj.tjInitDecompress.restype = ctypes.c_void_p
    tj.tjDestroy.argtypes = [ctypes.c_void_p]
    tj.tjDecompress2.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    return tj


def flags_for(fastdct: bool) -> int:
    """Return TurboJPEG flags for a fast decode."""

    flags = TJFLAG_FASTUPSAMPLE
    if fastdct:
        flags |= TJFLAG_FASTDCT
    return flags


def decode_bgrx(tj, handle, blob: bytes, dest, fastdct: bool,
                width: int = SCREEN_W, height: int = SCREEN_H) -> None:
    """Decode one JPEG into a BGRX destination buffer."""

    jpeg = ctypes.create_string_buffer(blob, len(blob))
    rc = tj.tjDecompress2(
        handle,
        ctypes.addressof(jpeg),
        len(blob),
        dest,
        width,
        0,
        height,
        TJPF_BGRX,
        flags_for(fastdct),
    )
    if rc != 0:
        raise RuntimeError("tjDecompress2 failed")


def init_worker(shm_name: str) -> None:
    """Open the shared decode slots and a reused TurboJPEG handle."""

    tj = load_tj()
    shm = shared_memory.SharedMemory(name=shm_name)
    _WORKER["tj"] = tj
    _WORKER["shm"] = shm
    _WORKER["handle"] = tj.tjInitDecompress()


def worker_main(job_q, result_q, shm_name: str) -> None:
    """Decode queued JPEGs into shared slots until a None job arrives."""

    init_worker(shm_name)
    while True:
        job = job_q.get()
        if job is None:
            break
        if len(job) == 5:
            slot, index, blob, width, height = job
        else:
            slot, index, blob = job
            width, height = SCREEN_W, SCREEN_H
        view = None
        try:
            view = ctypes.c_char.from_buffer(_WORKER["shm"].buf, slot * BGRX_BYTES)
            dest = ctypes.addressof(view)
            start = time.perf_counter()
            decode_bgrx(_WORKER["tj"], _WORKER["handle"], blob, dest, True, width, height)
            elapsed = (time.perf_counter() - start) * 1000.0
            result_q.put((index, slot, elapsed, ""))
        except Exception as exc:  # noqa: BLE001 - the parent records the worker error
            result_q.put((index, slot, 0.0, str(exc)))
        finally:
            if view is not None:
                del view


def start_workers(shm_name: str):
    """Start the TurboJPEG decode processes."""

    job_q = multiprocessing.Queue()
    result_q = multiprocessing.Queue()
    workers = [
        multiprocessing.Process(target=worker_main, args=(job_q, result_q, shm_name), daemon=True)
        for _ in range(WORKERS)
    ]
    for worker in workers:
        worker.start()
    return job_q, result_q, workers


def stop_workers(job_q, workers) -> None:
    """Ask each decode process to exit and wait briefly."""

    for _ in workers:
        job_q.put(None)
    for worker in workers:
        worker.join(timeout=2)
        if worker.is_alive():
            worker.terminate()
