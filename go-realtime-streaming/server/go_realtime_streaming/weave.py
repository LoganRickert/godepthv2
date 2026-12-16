"""Upload flipped 140×256 views as a texture array and weave the Go panel."""

from __future__ import annotations

import sys
import warnings

import numpy as np

from godepthv2.cy_fast import flip_readback
from go_realtime_streaming.shaders import ARRAY_SHADER, VERTEX_SHADER


def make_context():
    """Create a standalone OpenGL context, preferring EGL on Linux."""

    import moderngl

    errors = []
    attempts = []
    if sys.platform.startswith("linux"):
        attempts.append({"standalone": True, "backend": "egl"})
    attempts.append({"standalone": True})
    for kwargs in attempts:
        try:
            return moderngl.create_context(**kwargs)
        except Exception as exc:  # noqa: BLE001 - the next backend is the fallback
            errors.append(f"{kwargs}: {exc}")
    raise RuntimeError("no OpenGL context: " + " | ".join(errors))


def set_array_uniforms(program, uniforms: dict) -> None:
    """Copy weave uniforms onto the array fragment program."""

    program["tile"].value = uniforms["tile"]
    program["pitch"].value = uniforms["pitch"]
    program["tilt"].value = uniforms["tilt"]
    program["center"].value = uniforms["center"]
    program["subp"].value = uniforms["subp"]
    program["invView"].value = uniforms["invView"]
    program["ri"].value = uniforms["ri"]
    program["bi"].value = uniforms["bi"]
    program["flipImageX"].value = uniforms["flipImageX"]
    program["flipImageY"].value = uniforms["flipImageY"]
    program["cellCount"].value = uniforms["cellCount"]
    program["screenSize"].value = uniforms["screenSize"]
    program["subpixelCells"].write(np.asarray(uniforms["subpixelCells"], dtype="f4").tobytes())


_LAYERS = None


def small_layers(views: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """Flip each original 140×256 view vertically into a reused texture-array buffer."""

    global _LAYERS
    packed = views if isinstance(views, np.ndarray) else None
    count = packed.shape[0] if packed is not None else len(views)
    height = packed.shape[1] if packed is not None else views[0].shape[0]
    width = packed.shape[2] if packed is not None else views[0].shape[1]
    if _LAYERS is None or _LAYERS.shape != (count, height, width, 3):
        _LAYERS = np.empty((count, height, width, 3), np.uint8)
    if packed is not None:
        _LAYERS[:] = packed[:, ::-1]
    else:
        for index, view in enumerate(views):
            _LAYERS[index] = np.flipud(view)
    return _LAYERS


class ArrayWeaver:
    """Keep one context, one program, and one texture array across frames."""

    def __init__(self, uniforms: dict, async_readback: bool = False, output_size: tuple[int, int] | None = None) -> None:
        self.uniforms = uniforms
        self.context = make_context()
        self.moderngl = __import__("moderngl")
        screen_w, screen_h = (int(value) for value in uniforms["screenSize"])
        if output_size is not None:
            screen_w, screen_h = (int(output_size[0]), int(output_size[1]))
        self.screen_w = screen_w
        self.screen_h = screen_h
        target = self.context.texture((screen_w, screen_h), 4)
        self.framebuffer = self.context.framebuffer(color_attachments=[target])
        self.program = self.context.program(vertex_shader=VERTEX_SHADER, fragment_shader=ARRAY_SHADER)
        self.program["views"].value = 0
        set_array_uniforms(self.program, uniforms)
        self.program["flipLayerY"].value = 0
        vertices = self.context.buffer(np.array([0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1], dtype="f4"))
        self.quad = self.context.vertex_array(self.program, [(vertices, "2f", "a_position")])
        self.texture = None
        self._readback = np.empty((screen_h, screen_w, 3), np.uint8)
        self._pending = None
        self._buffers = []
        if async_readback:
            self._prepare_readback()
        # One encoder, two queued frames and one being produced.
        self._pool = [np.empty_like(self._readback) for _ in range(4)]
        self._free = list(self._pool)

    def _prepare_readback(self) -> None:
        """Check the actual GL transfer path independently of the Torch device."""
        try:
            for _ in range(2):
                self._buffers.append(self.context.buffer(reserve=self._readback.nbytes))
            self.framebuffer.clear(1.0, 0.0, 0.0, 1.0)
            self.framebuffer.read_into(self._buffers[0], components=3, alignment=1)
            self._buffers[0].read_into(self._readback)
            if not np.all(self._readback[::64, ::64] == (255, 0, 0)):
                raise RuntimeError("incorrect pixels in buffered transfer")
        except (self.moderngl.Error, RuntimeError, MemoryError) as exc:
            for buffer in self._buffers:
                buffer.release()
            self._buffers.clear()
            warnings.warn(f"Async GPU readback unavailable, using direct readback: {exc}", RuntimeWarning)

    def _ensure(self, width: int, height: int, depth: int) -> None:
        if self.texture is None or self.texture.size != (width, height, depth) or self.texture.components != 3:
            if self.texture is not None:
                self.texture.release()
            self.texture = self.context.texture_array((width, height, depth), 3)
            self.texture.filter = (self.moderngl.LINEAR, self.moderngl.LINEAR)
            self.texture.repeat_x = False
            self.texture.repeat_y = False

    def weave_layers(self, layers: np.ndarray) -> np.ndarray | None:
        """Return the current weave, or the previous one in asynchronous mode."""

        depth, height, width = layers.shape[0], layers.shape[1], layers.shape[2]
        self._ensure(width, height, depth)
        packed = layers if layers.flags["C_CONTIGUOUS"] else np.ascontiguousarray(layers)
        self.texture.write(packed)
        self.framebuffer.use()
        self.context.viewport = (0, 0, self.screen_w, self.screen_h)
        self.texture.use(0)
        self.quad.render(self.moderngl.TRIANGLES)
        if not self._buffers:
            self.framebuffer.read_into(self._readback, components=3, alignment=1)
            return self._flip()

        # Issue the new transfer before mapping the older pixel pack buffer.
        current = self._buffers.pop()
        self.framebuffer.read_into(current, components=3, alignment=1)
        previous = self.drain()
        self._pending = current
        return previous

    def drain(self) -> np.ndarray | None:
        """Collect the last queued transfer on the GL thread at clip end."""
        if self._pending is None:
            return None
        self._pending.read_into(self._readback)
        self._buffers.append(self._pending)
        self._pending = None
        return self._flip()

    def _flip(self) -> np.ndarray:
        if self._free:
            dst = self._free.pop()
        else:
            dst = np.empty((self.screen_h, self.screen_w, 3), np.uint8)
            self._pool.append(dst)
        flip_readback(self._readback, dst)
        return dst

    def release(self, woven: np.ndarray | None) -> None:
        """Return a weave buffer after JPEG encode has finished with it."""

        if woven is None:
            return
        if any(woven is buf for buf in self._pool) and all(woven is not held for held in self._free):
            self._free.append(woven)

    def close(self) -> None:
        """Release the OpenGL context."""

        for buffer in self._buffers:
            buffer.release()
        if self._pending is not None:
            self._pending.release()
        self.context.release()
