# cython: boundscheck=False, wraparound=False, cdivision=True, language_level=3
"""Optional Cython host loops for hole-copy cropping and framebuffer flips."""

from libc.string cimport memcpy


def crop_plain(unsigned char[:, :, :] wide, unsigned char[:, :, :] tile, int x0):
    cdef int y, x, c
    cdef int height = tile.shape[0]
    cdef int width = tile.shape[1]
    with nogil:
        for y in range(height):
            for x in range(width):
                for c in range(3):
                    tile[y, x, c] = wide[y, x0 + x, c]


def crop_holes(
    unsigned char[:, :, :] wide,
    unsigned char[:, :, :] softened,
    unsigned char[:, :] holes,
    unsigned char[:, :, :] tile,
    int x0,
):
    cdef int y, x, c, src
    cdef int height = tile.shape[0]
    cdef int width = tile.shape[1]
    with nogil:
        for y in range(height):
            for x in range(width):
                src = x0 + x
                if holes[y, src]:
                    for c in range(3):
                        tile[y, x, c] = softened[y, src, c]
                else:
                    for c in range(3):
                        tile[y, x, c] = wide[y, src, c]


def place_flipped(
    unsigned char[:, :, :] canvas,
    unsigned char[:, :, :] tile,
    int x,
    int y,
):
    cdef int row
    cdef int height = tile.shape[0]
    cdef int width = tile.shape[1]
    cdef int src_row
    cdef int stride = width * 3
    with nogil:
        for row in range(height):
            src_row = height - 1 - row
            memcpy(&canvas[y + row, x, 0], &tile[src_row, 0, 0], stride)


def flip_readback(const unsigned char[:, :, :] src, unsigned char[:, :, :] dst):
    cdef int row
    cdef int height = src.shape[0]
    cdef int width = src.shape[1]
    cdef int src_row
    cdef int stride = width * 3
    with nogil:
        for row in range(height):
            src_row = height - 1 - row
            memcpy(&dst[row, 0, 0], &src[src_row, 0, 0], stride)
