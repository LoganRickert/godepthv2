"""Tile and residual framebuffer updates using only the standard library."""

TILE = 32
GRID_COLS = 45
GRID_ROWS = 80
TILES = GRID_COLS * GRID_ROWS
BITMAP_BYTES = TILES // 8
SCREEN_W = 1440
SCREEN_H = 2560

MODE_FULL = 0
MODE_SKIP = 1
MODE_TILES = 2
MODE_RESIDUAL = 3


def tile_bit(bitmap: bytes, index: int) -> int:
    """Return the row-major tile bit. Byte 0 holds tiles 0 through 7, lowest bit first."""

    return (bitmap[index >> 3] >> (index & 7)) & 1


def tile_count(bitmap: bytes) -> int:
    """Count set tiles in a 3,600-bit bitmap."""

    return sum(tile_bit(bitmap, index) for index in range(TILES))


def mosaic_size(bitmap: bytes) -> tuple[int, int]:
    """Return the packed mosaic width and height in pixels."""

    count = tile_count(bitmap)
    if count == 0:
        return 0, 0
    columns = min(count, GRID_COLS)
    rows = (count + columns - 1) // columns
    return columns * TILE, rows * TILE


def jpeg_size(blob: bytes) -> tuple[int, int]:
    """Read the width and height from a baseline JPEG SOF marker."""

    index = 0
    limit = len(blob) - 8
    while index < limit:
        if blob[index] != 0xFF:
            index += 1
            continue
        marker = blob[index + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            height = int.from_bytes(blob[index + 5 : index + 7], "big")
            width = int.from_bytes(blob[index + 7 : index + 9], "big")
            return width, height
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            index += 2
            continue
        if index + 4 > len(blob):
            break
        length = int.from_bytes(blob[index + 2 : index + 4], "big")
        if length < 2:
            break
        index += 2 + length
    raise ValueError("JPEG size missing")


def scatter_bgrx(dest: bytearray, mosaic: bytes | bytearray | memoryview, bitmap: bytes,
                 screen_w: int = SCREEN_W, stride: int | None = None) -> None:
    """Copy each set tile from a packed BGRX mosaic into ``dest``."""

    if stride is None:
        stride = screen_w * 4
    count = tile_count(bitmap)
    if count == 0:
        return
    columns = min(count, GRID_COLS)
    src_stride = columns * TILE * 4
    placed = 0
    for index in range(TILES):
        if not tile_bit(bitmap, index):
            continue
        tile_x = (index % GRID_COLS) * TILE
        tile_y = (index // GRID_COLS) * TILE
        mosaic_x = (placed % columns) * TILE
        mosaic_y = (placed // columns) * TILE
        for row in range(TILE):
            src = (mosaic_y + row) * src_stride + mosaic_x * 4
            dst = (tile_y + row) * stride + tile_x * 4
            dest[dst : dst + TILE * 4] = mosaic[src : src + TILE * 4]
        placed += 1


def add_residual(dest: bytearray, src: bytes | bytearray | memoryview, width: int = SCREEN_W,
                 height: int = SCREEN_H, stride: int | None = None) -> None:
    """Saturated-add a BGRX residual centered at 128. The X byte stays put."""

    if stride is None:
        stride = width * 4
    src_stride = width * 4
    for y in range(height):
        src_row = y * src_stride
        dst_row = y * stride
        for x in range(width):
            s = src_row + x * 4
            d = dst_row + x * 4
            for channel in range(3):
                value = dest[d + channel] + src[s + channel] - 128
                if value < 0:
                    value = 0
                elif value > 255:
                    value = 255
                dest[d + channel] = value
