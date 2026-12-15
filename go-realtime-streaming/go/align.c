// Fused inverse channel rotation and framebuffer copy. Little-endian BGRX.
// Build commands and target ABIs are in README.md. No libc dependency.
#if defined(_WIN32)
__declspec(dllexport)
#endif
void paint_aligned_v1(unsigned char *restrict dst, const unsigned char *restrict src,
                      int width, int height, int stride, int blue, int red) {
    for (int y = 0; y < height; ++y) {
        int by = y + blue, ry = y + red;
        by += (by < 0) * height - (by >= height) * height;
        ry += (ry < 0) * height - (ry >= height) * height;
        const unsigned *b = (const unsigned *)src + by * width;
        const unsigned *g = (const unsigned *)src + y * width;
        const unsigned *r = (const unsigned *)src + ry * width;
        unsigned *out = (unsigned *)(dst + y * stride);
        for (int x = 0; x < width; ++x)
            out[x] = (b[x] & 0xffu) | (g[x] & 0xff00ff00u) | (r[x] & 0xff0000u);
    }
}

static int tile_bit(const unsigned char *bitmap, int index) {
    return (bitmap[index >> 3] >> (index & 7)) & 1;
}

/* Kept at -O0 so the compiler does not replace it with a libc memcpy. */
__attribute__((noinline, optnone))
static void copy_bytes(unsigned char *to, const unsigned char *from, int count) {
    for (int col = 0; col < count; ++col)
        to[col] = from[col];
}

/* Copy changed 32x32 tiles from a packed BGRX mosaic into the framebuffer.
   Tile 0 is the least-significant bit of bitmap byte 0, in row-major order. */
#if defined(_WIN32)
__declspec(dllexport)
#endif
void scatter_tiles_v1(unsigned char *restrict dst, const unsigned char *restrict src,
                      const unsigned char *restrict bitmap,
                      int screen_w, int screen_h, int stride, int tile, int grid_cols) {
    int grid_rows = screen_h / tile;
    int total = grid_cols * grid_rows;
    int count = 0;
    for (int i = 0; i < total; ++i)
        count += tile_bit(bitmap, i);
    if (count == 0)
        return;
    int mcols = count < grid_cols ? count : grid_cols;
    int src_stride = mcols * tile * 4;
    int n = 0;
    for (int i = 0; i < total; ++i) {
        if (!tile_bit(bitmap, i))
            continue;
        int tx = (i % grid_cols) * tile;
        int ty = (i / grid_cols) * tile;
        int mx = (n % mcols) * tile;
        int my = (n / mcols) * tile;
        for (int row = 0; row < tile; ++row) {
            copy_bytes(dst + (ty + row) * stride + tx * 4,
                       src + (my + row) * src_stride + mx * 4, tile * 4);
        }
        n += 1;
    }
    (void)screen_w;
}

static unsigned char sat_add(int base, int delta) {
    int value = base + delta - 128;
    if (value < 0)
        return 0;
    if (value > 255)
        return 255;
    return (unsigned char)value;
}

/* Add a BGRX residual centered at 128 onto the framebuffer. X stays put. */
#if defined(_WIN32)
__declspec(dllexport)
#endif
void paint_residual_v1(unsigned char *restrict dst, const unsigned char *restrict src,
                       int width, int height, int stride) {
    int src_stride = width * 4;
    for (int y = 0; y < height; ++y) {
        const unsigned char *in = src + y * src_stride;
        unsigned char *out = dst + y * stride;
        for (int x = 0; x < width; ++x) {
            int s = x * 4;
            out[s] = sat_add(out[s], in[s]);
            out[s + 1] = sat_add(out[s + 1], in[s + 1]);
            out[s + 2] = sat_add(out[s + 2], in[s + 2]);
        }
    }
}
