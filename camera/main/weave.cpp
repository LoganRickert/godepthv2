// Disparity shaping, back-to-front scanline splatting, dual-core lenticular weave, and 4:4:4 JPEG encoding.

#include "pipeline.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "esp_attr.h"
#include "esp_crc.h"
#include "esp_heap_caps.h"
#include "esp_jpeg_common.h"
#include "esp_jpeg_enc.h"
#include "esp_timer.h"

namespace godepth {

namespace {

struct SrcTap {
    uint8_t x0;
    uint8_t x1;
    uint16_t fx;
};

SrcTap g_src_tap[kTileW];
int32_t g_rel_q16[kScreenW];
uint8_t g_cx_col[kCanvas];
uint16_t g_cx_dx[kCanvas];

struct FastTap {
    uint16_t dx0;
    uint16_t dx1;
    uint8_t fx;
    uint8_t cross;
};
static_assert(sizeof(FastTap) == 6, "FastTap stride");
static_assert(offsetof(FastTap, cross) == 5, "FastTap cross");

FastTap g_fast[kScreenW];
uint32_t g_phase_step = 0;
bool g_geom_ready = false;
// Three native source rows for every view. A screen line touches at most three
// source rows, and the two cores of a pair share that set. 3*66*140*3 = 83160.
// This lives in PSRAM so the internal heap can start Wi-Fi.
EXT_RAM_BSS_ATTR uint8_t g_src[3][kViews][kSrcW * 3];
const uint8_t *g_plane[3][kViews];
TaskHandle_t g_weave_task = nullptr;
TaskHandle_t g_weave_main = nullptr;


}  // namespace

int cmp_float(const void *left, const void *right) {
    const float a = *static_cast<const float *>(left);
    const float b = *static_cast<const float *>(right);
    if (a < b) {
        return -1;
    }
    if (a > b) {
        return 1;
    }
    return 0;
}

float percentile_sorted(const float *sorted, int count, float percent) {
    const float rank = (percent / 100.0f) * static_cast<float>(count - 1);
    const int low = static_cast<int>(std::floor(rank));
    const int high = low + 1 < count ? low + 1 : count - 1;
    const float mix = rank - static_cast<float>(low);
    return sorted[low] * (1.0f - mix) + sorted[high] * mix;
}

float median_of(float *values, int count) {
    std::qsort(values, static_cast<size_t>(count), sizeof(float), cmp_float);
    if (count % 2 == 1) {
        return values[count / 2];
    }
    return 0.5f * (values[count / 2 - 1] + values[count / 2]);
}

void blur_disparity() {
    const int radius = static_cast<int>(std::ceil(3.0f * kBlurSigma));
    const int taps = radius * 2 + 1;
    float *kernel = static_cast<float *>(psram_alloc(static_cast<size_t>(taps) * sizeof(float)));
    float *temp = static_cast<float *>(psram_alloc(static_cast<size_t>(kInW * kInH) * sizeof(float)));
    if (kernel == nullptr || temp == nullptr) {
        heap_caps_free(kernel);
        heap_caps_free(temp);
        return;
    }
    float weight = 0.0f;
    for (int index = -radius; index <= radius; ++index) {
        const float value = std::exp(-static_cast<float>(index * index) / (2.0f * kBlurSigma * kBlurSigma));
        kernel[index + radius] = value;
        weight += value;
    }
    for (int index = 0; index < taps; ++index) {
        kernel[index] /= weight;
    }
    for (int y = 0; y < kInH; ++y) {
        for (int x = 0; x < kInW; ++x) {
            float sum = 0.0f;
            for (int tap = -radius; tap <= radius; ++tap) {
                int xx = x + tap;
                if (xx < 0) {
                    xx = 0;
                }
                if (xx >= kInW) {
                    xx = kInW - 1;
                }
                sum += g_disp[y * kInW + xx] * kernel[tap + radius];
            }
            temp[y * kInW + x] = sum;
        }
    }
    for (int y = 0; y < kInH; ++y) {
        for (int x = 0; x < kInW; ++x) {
            float sum = 0.0f;
            for (int tap = -radius; tap <= radius; ++tap) {
                int yy = y + tap;
                if (yy < 0) {
                    yy = 0;
                }
                if (yy >= kInH) {
                    yy = kInH - 1;
                }
                sum += temp[yy * kInW + x] * kernel[tap + radius];
            }
            g_disp[y * kInW + x] = sum;
        }
    }
    heap_caps_free(kernel);
    heap_caps_free(temp);
}

void shape_disparity() {
    float *sorted = static_cast<float *>(psram_alloc(static_cast<size_t>(kInW * kInH) * sizeof(float)));
    if (sorted == nullptr) {
        return;
    }
    const int count = kInW * kInH;
    std::memcpy(sorted, g_depth, static_cast<size_t>(count) * sizeof(float));
    std::qsort(sorted, static_cast<size_t>(count), sizeof(float), cmp_float);
    const float low = percentile_sorted(sorted, count, 1.0f);
    const float high = percentile_sorted(sorted, count, 99.0f);
    for (int index = 0; index < count; ++index) {
        float value = g_depth[index];
        if (high - low < 1.0e-6f) {
            value = 0.0f;
        } else {
            value = (value - low) / (high - low);
            if (value < 0.0f) {
                value = 0.0f;
            }
            if (value > 1.0f) {
                value = 1.0f;
            }
        }
        g_disp[index] = value;
    }
    std::memcpy(sorted, g_disp, static_cast<size_t>(count) * sizeof(float));
    std::qsort(sorted, static_cast<size_t>(count), sizeof(float), cmp_float);
    const float p5 = percentile_sorted(sorted, count, 5.0f);
    const float p95 = percentile_sorted(sorted, count, 95.0f);
    const int y0 = static_cast<int>(kInH * 0.18f);
    const int y1 = static_cast<int>(kInH * 0.50f);
    const int x0 = static_cast<int>(kInW * 0.20f);
    const int x1 = static_cast<int>(kInW * 0.80f);
    const int focus_count = (y1 - y0) * (x1 - x0);
    int filled = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            sorted[filled++] = g_disp[y * kInW + x];
        }
    }
    const float focus = median_of(sorted, focus_count);
    const float spread = p95 - p5;
    const float scale = spread < 1.0e-4f ? 1.0f : (kAdjacent * static_cast<float>(kViews - 1)) / (2.0f * spread);
    for (int index = 0; index < count; ++index) {
        g_disp[index] = (g_disp[index] - focus) * scale;
    }
    heap_caps_free(sorted);
    blur_disparity();
    for (int y = 0; y < kInH; ++y) {
        float keys[kInW];
        uint8_t index[kInW];
        for (int x = 0; x < kInW; ++x) {
            keys[x] = g_disp[y * kInW + x];
            index[x] = static_cast<uint8_t>(x);
        }
        for (int i = 1; i < kInW; ++i) {
            const float key = keys[i];
            const uint8_t at = index[i];
            int j = i - 1;
            while (j >= 0 && keys[j] > key) {
                keys[j + 1] = keys[j];
                index[j + 1] = index[j];
                --j;
            }
            keys[j + 1] = key;
            index[j + 1] = at;
        }
        std::memcpy(g_order + y * kInW, index, kInW);
    }
}

int nearest_int(float value) {
    // Half to even, the same rule numpy uses when it places a splat.
    const float whole = std::floor(value);
    const float frac = value - whole;
    const int base = static_cast<int>(whole);
    if (frac > 0.5f) {
        return base + 1;
    }
    if (frac < 0.5f) {
        return base;
    }
    if ((base & 1) == 0) {
        return base;
    }
    return base + 1;
}

void fill_holes(uint8_t *canvas, const float *depth_at, const uint8_t *known) {
    static int present[kInW];
    int present_count = 0;
    static uint8_t hole[kInW];
    for (int x = 0; x < kInW; ++x) {
        hole[x] = known[x] ? 0 : 1;
        if (known[x]) {
            present[present_count++] = x;
        }
    }
    if (present_count == 0 || present_count == kInW) {
        return;
    }
    for (int x = 0; x < kInW; ++x) {
        if (!hole[x]) {
            continue;
        }
        int right = 0;
        while (right < present_count && present[right] < x) {
            ++right;
        }
        int left = right - 1;
        if (left < 0) {
            left = 0;
        }
        if (right >= present_count) {
            right = present_count - 1;
        }
        const int left_x = present[left];
        const int right_x = present[right];
        const int choose = depth_at[left_x] <= depth_at[right_x] ? left_x : right_x;
        canvas[x * 3] = canvas[choose * 3];
        canvas[x * 3 + 1] = canvas[choose * 3 + 1];
        canvas[x * 3 + 2] = canvas[choose * 3 + 2];
    }
    static float scale[5];
    static bool scale_ready = false;
    if (!scale_ready) {
        float kernel[5];
        float weight = 0.0f;
        const float sigma = 1.1f;
        for (int tap = -2; tap <= 2; ++tap) {
            kernel[tap + 2] = std::exp(-static_cast<float>(tap * tap) / (2.0f * sigma * sigma));
            weight += kernel[tap + 2];
        }
        for (int tap = 0; tap < 5; ++tap) {
            scale[tap] = kernel[tap] / weight;
        }
        scale_ready = true;
    }
    for (int x = 0; x < kInW; ++x) {
        if (!hole[x]) {
            continue;
        }
        float rgb[3] = {};
        for (int tap = -2; tap <= 2; ++tap) {
            int xx = x + tap;
            if (xx < 0) {
                xx = 0;
            }
            if (xx >= kInW) {
                xx = kInW - 1;
            }
            rgb[0] += canvas[xx * 3] * scale[tap + 2];
            rgb[1] += canvas[xx * 3 + 1] * scale[tap + 2];
            rgb[2] += canvas[xx * 3 + 2] * scale[tap + 2];
        }
        for (int channel = 0; channel < 3; ++channel) {
            int value = static_cast<int>(std::floor(rgb[channel] + 0.5f));
            if (value < 0) {
                value = 0;
            }
            if (value > 255) {
                value = 255;
            }
            canvas[x * 3 + channel] = static_cast<uint8_t>(value);
        }
    }
}

void splat_into(int view, int row, uint8_t *tile) {
    static uint8_t canvas[kInW * 3];
    static float depth_at[kInW];
    static uint8_t known[kInW];
    std::memset(canvas, 0, sizeof(canvas));
    std::memset(known, 0, sizeof(known));
    for (int x = 0; x < kInW; ++x) {
        depth_at[x] = 1.0e9f;
    }
    const float beta = -1.0f + (2.0f * static_cast<float>(view)) / static_cast<float>(kViews - 1);
    const uint8_t *order = g_order + row * kInW;
    const float *disp = g_disp + row * kInW;
    const uint8_t *color = g_color + row * kInW * 3;
    for (int index = 0; index < kInW; ++index) {
        const int src = order[index];
        const int dest = nearest_int(static_cast<float>(src) - disp[src] * beta);
        if (dest < 0 || dest >= kInW) {
            continue;
        }
        canvas[dest * 3] = color[src * 3];
        canvas[dest * 3 + 1] = color[src * 3 + 1];
        canvas[dest * 3 + 2] = color[src * 3 + 2];
        depth_at[dest] = disp[src];
        known[dest] = 1;
    }
    fill_holes(canvas, depth_at, known);
    std::memcpy(tile, canvas + kMargin * 3, kSrcW * 3);
}

uint8_t *splat_cached(int view, int row) {
    const int key_index = view * kInH + row;
    const uint32_t key = static_cast<uint32_t>(key_index) + 1;
    const int resident = g_splat_index[key_index];
    if (resident >= 0 && g_splats[resident].key == key) {
        return g_splats[resident].rgb;
    }
    const int slot = g_splat_clock % kSplatSlots;
    ++g_splat_clock;
    if (g_splats[slot].key != 0) {
        g_splat_index[g_splats[slot].key - 1] = -1;
    }
    g_splats[slot].key = key;
    g_splat_index[key_index] = static_cast<int16_t>(slot);
    const int64_t splat_started = esp_timer_get_time();
    splat_into(view, row, g_splats[slot].rgb);
    g_splat_us += esp_timer_get_time() - splat_started;
    return g_splats[slot].rgb;
}

struct Blend {
    int16_t y0;
    int16_t y1;
    int fy;
    int8_t slot0;
    int8_t slot1;
};

struct RowGeom {
    int16_t row0[kRows];
    int16_t local0[kRows];
    int16_t row1[kRows];
    int16_t local1[kRows];
    int fy[kRows];
    uint8_t map[kTileH];
    Blend blends[8];
    int blend_count;
};

RowGeom g_geom[2];
RowGeom *g_job_geom = nullptr;
int g_job_top = 0;
uint8_t *g_job_dest = nullptr;
int g_job_kind = 0;
uint32_t g_job_bytes = 0;
constexpr int kPixCap = 80;
constexpr int kCrossCap = 16;
uint16_t g_pix_x[2][kViews][kPixCap];
uint8_t g_pix_c[2][kViews][kPixCap];
uint8_t g_pix_n[2][kViews];
uint16_t g_cross_x[2][kViews][kCrossCap];
uint8_t g_cross_c[2][kViews][kCrossCap];
uint8_t g_cross_n[2][kViews];
int64_t g_part_bucket[2] = {0, 0};
int64_t g_part_fast[2] = {0, 0};
int64_t g_part_slow[2] = {0, 0};
int64_t g_part_crc = 0;

int clamp_q16(long long value) {
    if (value < 0) {
        return 0;
    }
    if (value > 256) {
        return 256;
    }
    return static_cast<int>(value);
}

void prepare_geom_tables() {
    if (g_geom_ready) {
        return;
    }
    for (int dx = 0; dx < kTileW; ++dx) {
        double sx = (static_cast<double>(dx) + 0.5) * static_cast<double>(kSrcW) / static_cast<double>(kTileW) - 0.5;
        if (sx < 0.0) {
            sx = 0.0;
        }
        if (sx > static_cast<double>(kSrcW - 1)) {
            sx = static_cast<double>(kSrcW - 1);
        }
        const int x0 = static_cast<int>(std::floor(sx));
        g_src_tap[dx].x0 = static_cast<uint8_t>(x0);
        g_src_tap[dx].x1 = static_cast<uint8_t>(x0 + 1 < kSrcW ? x0 + 1 : kSrcW - 1);
        const int fx = clamp_q16(std::llround((sx - x0) * 256.0));
        g_src_tap[dx].fx = static_cast<uint16_t>(fx);
    }
    for (int x = 0; x < kScreenW; ++x) {
        const double rel = (static_cast<double>(x) + 0.5) * static_cast<double>(kTileW) / static_cast<double>(kScreenW) - 0.5;
        g_rel_q16[x] = static_cast<int32_t>(std::llround(rel * 256.0));
        const int q = g_rel_q16[x];
        g_fast[x].cross = (q < 0 || q >= (kTileW - 1) * 256) ? 1 : 0;
        int dx0 = q >> 8;
        if (dx0 < 0) {
            dx0 = 0;
        }
        if (dx0 > kTileW - 2) {
            dx0 = kTileW - 2;
        }
        g_fast[x].dx0 = static_cast<uint16_t>(dx0);
        g_fast[x].dx1 = static_cast<uint16_t>(dx0 + 1);
        g_fast[x].fx = static_cast<uint8_t>(q & 255);
    }
    for (int slot = 0; slot < 3; ++slot) {
        for (int view = 0; view < kViews; ++view) {
            g_plane[slot][view] = g_src[slot][view];
        }
    }
    for (int x = 0; x < kCanvas; ++x) {
        const int col = x / kTileW;
        g_cx_col[x] = static_cast<uint8_t>(col);
        g_cx_dx[x] = static_cast<uint16_t>(x - col * kTileW);
    }
    const double step = static_cast<double>(g_pitch) / static_cast<double>(kScreenW);
    const double frac = step - std::floor(step);
    g_phase_step = static_cast<uint32_t>(std::llround(frac * 4294967296.0));
    g_geom_ready = true;
}

void note_local(RowGeom &geom, int loc) {
    if (loc < 0 || loc >= kTileH || geom.map[loc] != 0xff) {
        return;
    }
    Blend &blend = geom.blends[geom.blend_count];
    double sy = (static_cast<double>(loc) + 0.5) * static_cast<double>(kInH) / static_cast<double>(kTileH) - 0.5;
    if (sy < 0.0) {
        sy = 0.0;
    }
    if (sy > static_cast<double>(kInH - 1)) {
        sy = static_cast<double>(kInH - 1);
    }
    const int y0 = static_cast<int>(std::floor(sy));
    const int y1 = y0 + 1 < kInH ? y0 + 1 : kInH - 1;
    blend.y0 = static_cast<int16_t>(y0);
    blend.y1 = static_cast<int16_t>(y1);
    blend.fy = clamp_q16(std::llround((sy - y0) * 256.0));
    blend.slot0 = -1;
    blend.slot1 = -1;
    geom.map[loc] = static_cast<uint8_t>(geom.blend_count);
    ++geom.blend_count;
}

void prepare_row_geom(int j_from_bottom, RowGeom &geom) {
    const double uv = (static_cast<double>(j_from_bottom) + 0.5) / static_cast<double>(kScreenH);
    const double local_f = 681.5 - uv * 682.0;
    std::memset(geom.map, 0xff, sizeof(geom.map));
    geom.blend_count = 0;
    for (int tile = 0; tile < kRows; ++tile) {
        const double start = static_cast<double>(kCanvas - (tile + 1) * kTileH);
        double ty = start + local_f;
        if (ty < 0.0) {
            ty = 0.0;
        }
        if (ty > static_cast<double>(kCanvas - 1)) {
            ty = static_cast<double>(kCanvas - 1);
        }
        const int y0 = static_cast<int>(std::floor(ty));
        const int y1 = y0 + 1 < kCanvas ? y0 + 1 : kCanvas - 1;
        const int row0 = (kCanvas - 1 - y0) / kTileH;
        const int row1 = (kCanvas - 1 - y1) / kTileH;
        const int local0 = y0 - (kCanvas - (row0 + 1) * kTileH);
        const int local1 = y1 - (kCanvas - (row1 + 1) * kTileH);
        geom.row0[tile] = static_cast<int16_t>(row0);
        geom.local0[tile] = static_cast<int16_t>(local0);
        geom.row1[tile] = static_cast<int16_t>(row1);
        geom.local1[tile] = static_cast<int16_t>(local1);
        geom.fy[tile] = clamp_q16(std::llround((ty - y0) * 256.0));
        note_local(geom, local0);
        note_local(geom, local1);
    }
}

void bind_and_fill(RowGeom *geoms, int ngeom) {
    int want[8];
    int nwant = 0;
    for (int g = 0; g < ngeom; ++g) {
        for (int b = 0; b < geoms[g].blend_count; ++b) {
            const int ys[2] = {geoms[g].blends[b].y0, geoms[g].blends[b].y1};
            for (int item = 0; item < 2; ++item) {
                bool seen = false;
                for (int i = 0; i < nwant; ++i) {
                    if (want[i] == ys[item]) {
                        seen = true;
                        break;
                    }
                }
                if (!seen && nwant < 8) {
                    want[nwant++] = ys[item];
                }
            }
        }
    }
    int8_t slot_of[kInH];
    for (int y = 0; y < kInH; ++y) {
        slot_of[y] = -1;
    }
    bool taken[3] = {false, false, false};
    for (int i = 0; i < nwant; ++i) {
        for (int s = 0; s < 3; ++s) {
            if (g_slot_y[s] == want[i]) {
                slot_of[want[i]] = static_cast<int8_t>(s);
                taken[s] = true;
                break;
            }
        }
    }
    for (int i = 0; i < nwant; ++i) {
        if (slot_of[want[i]] >= 0) {
            continue;
        }
        int slot = 0;
        while (slot < 3 && taken[slot]) {
            ++slot;
        }
        if (slot >= 3) {
            slot = 0;
        }
        taken[slot] = true;
        for (int view = 0; view < kViews; ++view) {
            const uint8_t *src = splat_cached(view, want[i]);
            const int64_t copy_started = esp_timer_get_time();
            std::memcpy(g_src[slot][view], src, kSrcW * 3);
            g_paint_us += esp_timer_get_time() - copy_started;
        }
        g_slot_y[slot] = want[i];
        slot_of[want[i]] = static_cast<int8_t>(slot);
        for (int view = 0; view < kViews; ++view) {
            g_plane[slot][view] = g_src[slot][view];
        }
    }
    for (int g = 0; g < ngeom; ++g) {
        for (int b = 0; b < geoms[g].blend_count; ++b) {
            geoms[g].blends[b].slot0 = slot_of[geoms[g].blends[b].y0];
            geoms[g].blends[b].slot1 = slot_of[geoms[g].blends[b].y1];
        }
    }
}

int blend_rows(const uint8_t *row0, const uint8_t *row1, int dx, int channel, int fy);

extern "C" void paint_fast_view_asm(
    uint8_t *dest,
    const uint16_t *xs,
    const uint8_t *channels,
    int count,
    const uint8_t *u0,
    const uint8_t *u1,
    const uint8_t *l0,
    const uint8_t *l1,
    int fy_u,
    int fy_l,
    int yfy,
    const void *fast,
    const void *taps);

void paint_fast_view(
    uint8_t *dest,
    const uint16_t *xs,
    const uint8_t *channels,
    int count,
    const uint8_t *u0,
    const uint8_t *u1,
    const uint8_t *l0,
    const uint8_t *l1,
    int fy_u,
    int fy_l,
    int yfy) {
    paint_fast_view_asm(dest, xs, channels, count, u0, u1, l0, l1, fy_u, fy_l, yfy, g_fast, g_src_tap);
}

inline int blend_rows(const uint8_t *row0, const uint8_t *row1, int dx, int channel, int fy) {
    const SrcTap tap = g_src_tap[dx];
    const int fx = tap.fx;
    const int a = row0[tap.x0 * 3 + channel];
    const int b = row0[tap.x1 * 3 + channel];
    const int c = row1[tap.x0 * 3 + channel];
    const int d = row1[tap.x1 * 3 + channel];
    const int top = a * (256 - fx) + b * fx;
    const int bottom = c * (256 - fx) + d * fx;
    return (top * (256 - fy) + bottom * fy + 32768) >> 16;
}

void render_prepared_row(int top_y, uint8_t *dest, const RowGeom &geom, int list_index) {
    const int j_from_bottom = kScreenH - 1 - top_y;
    const double uv = (static_cast<double>(j_from_bottom) + 0.5) / static_cast<double>(kScreenH);
    uint32_t phase[3];
    for (int channel = 0; channel < 3; ++channel) {
        const double raw = (0.5 / static_cast<double>(kScreenW) + static_cast<double>(channel) * static_cast<double>(g_subp) +
                            uv * static_cast<double>(g_tilt)) *
                               static_cast<double>(g_pitch) -
                           static_cast<double>(kCenter);
        const double shifted = raw + std::ceil(std::fabs(raw));
        const double fract = shifted - std::floor(shifted);
        phase[channel] = static_cast<uint32_t>(std::llround(fract * 4294967296.0));
    }
    std::memset(g_pix_n[list_index], 0, sizeof(g_pix_n[list_index]));
    std::memset(g_cross_n[list_index], 0, sizeof(g_cross_n[list_index]));
    const int64_t bucket_started = esp_timer_get_time();
    for (int x = 0; x < kScreenW; ++x) {
        const bool cross = g_fast[x].cross != 0;
        for (int channel = 0; channel < 3; ++channel) {
            const uint32_t inv = ~phase[channel];
            int z = static_cast<int>((static_cast<uint64_t>(inv) * static_cast<uint64_t>(kViews)) >> 32);
            if (z < 0) {
                z = 0;
            }
            if (z >= kViews) {
                z = kViews - 1;
            }
            if (cross) {
                const int n = g_cross_n[list_index][z];
                if (n < kCrossCap) {
                    g_cross_x[list_index][z][n] = static_cast<uint16_t>(x);
                    g_cross_c[list_index][z][n] = static_cast<uint8_t>(channel);
                    g_cross_n[list_index][z] = static_cast<uint8_t>(n + 1);
                }
            } else {
                const int n = g_pix_n[list_index][z];
                if (n < kPixCap) {
                    g_pix_x[list_index][z][n] = static_cast<uint16_t>(x);
                    g_pix_c[list_index][z][n] = static_cast<uint8_t>(channel);
                    g_pix_n[list_index][z] = static_cast<uint8_t>(n + 1);
                }
            }
            phase[channel] += g_phase_step;
        }
    }
    g_part_bucket[list_index] += esp_timer_get_time() - bucket_started;
    const int limit = (kCanvas - 1) * 256;
    for (int view = 0; view < kViews; ++view) {
        const int tile = view / kColumns;
        const int column = view - tile * kColumns;
        const int count = g_pix_n[list_index][view];
        const int yfy = geom.fy[tile];
        const Blend &upper = geom.blends[geom.map[geom.local0[tile]]];
        const Blend &lower = geom.blends[geom.map[geom.local1[tile]]];
        const int row_u = geom.row0[tile] * kColumns;
        const int row_l = geom.row1[tile] * kColumns;
        const uint8_t *u0 = g_plane[upper.slot0][row_u + column];
        const uint8_t *u1 = g_plane[upper.slot1][row_u + column];
        const uint8_t *l0 = g_plane[lower.slot0][row_l + column];
        const uint8_t *l1 = g_plane[lower.slot1][row_l + column];
        const int fy_u = upper.fy;
        const int fy_l = lower.fy;
        const int64_t fast_started = esp_timer_get_time();
        paint_fast_view(
            dest,
            g_pix_x[list_index][view],
            g_pix_c[list_index][view],
            count,
            u0,
            u1,
            l0,
            l1,
            fy_u,
            fy_l,
            yfy);
        g_part_fast[list_index] += esp_timer_get_time() - fast_started;
        const int cross_count = g_cross_n[list_index][view];
        const int64_t slow_started = esp_timer_get_time();
        for (int item = 0; item < cross_count; ++item) {
            const int x = g_cross_x[list_index][view][item];
            const int channel = g_cross_c[list_index][view][item];
            int c00;
            int c10;
            int c01;
            int c11;
            int fx;
            int texel = column * kTileW * 256 + g_rel_q16[x];
            if (texel < 0) {
                texel = 0;
            }
            if (texel > limit) {
                texel = limit;
            }
            const int x0 = texel >> 8;
            const int x1 = x0 + 1 < kCanvas ? x0 + 1 : kCanvas - 1;
            fx = texel & 255;
            c00 = blend_rows(g_plane[upper.slot0][row_u + g_cx_col[x0]], g_plane[upper.slot1][row_u + g_cx_col[x0]], g_cx_dx[x0], channel, fy_u);
            c10 = blend_rows(g_plane[upper.slot0][row_u + g_cx_col[x1]], g_plane[upper.slot1][row_u + g_cx_col[x1]], g_cx_dx[x1], channel, fy_u);
            c01 = blend_rows(g_plane[lower.slot0][row_l + g_cx_col[x0]], g_plane[lower.slot1][row_l + g_cx_col[x0]], g_cx_dx[x0], channel, fy_l);
            c11 = blend_rows(g_plane[lower.slot0][row_l + g_cx_col[x1]], g_plane[lower.slot1][row_l + g_cx_col[x1]], g_cx_dx[x1], channel, fy_l);
            const int top = c00 * (256 - fx) + c10 * fx;
            const int bottom = c01 * (256 - fx) + c11 * fx;
            int value = (top * (256 - yfy) + bottom * yfy + 32768) >> 16;
            if (value < 0) {
                value = 0;
            }
            if (value > 255) {
                value = 255;
            }
            dest[x * 3 + channel] = static_cast<uint8_t>(value);
        }
        g_part_slow[list_index] += esp_timer_get_time() - slow_started;
    }
}

void weave_worker(void *) {
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (g_job_kind == 2) {
            const int64_t crc_started = esp_timer_get_time();
            g_frame_crc = esp_crc32_le(g_frame_crc, g_job_dest, g_job_bytes);
            g_part_crc += esp_timer_get_time() - crc_started;
        } else {
            render_prepared_row(g_job_top, g_job_dest, *g_job_geom, 1);
        }
        xTaskNotifyGive(g_weave_main);
    }
}

void ensure_worker() {
    if (g_weave_task != nullptr) {
        return;
    }
    g_weave_main = xTaskGetCurrentTaskHandle();
    xTaskCreatePinnedToCore(weave_worker, "weave", 8192, nullptr, 5, &g_weave_task, 1);
}

bool encode_holo() {
    const int64_t encode_started = esp_timer_get_time();
    prepare_geom_tables();
    ensure_worker();
    ulTaskNotifyTake(pdTRUE, 0);
    g_frame_crc = 0;
    std::memset(g_row_crc_done, 0, sizeof(g_row_crc_done));
    g_slot_y[0] = -1;
    g_slot_y[1] = -1;
    g_slot_y[2] = -1;
    g_paint_us = 0;
    g_splat_us = 0;
    g_render_us = 0;
    g_jpeg_us = 0;
    g_part_bucket[0] = 0;
    g_part_bucket[1] = 0;
    g_part_fast[0] = 0;
    g_part_fast[1] = 0;
    g_part_slow[0] = 0;
    g_part_slow[1] = 0;
    g_part_crc = 0;
    jpeg_enc_config_t cfg = DEFAULT_JPEG_ENC_CONFIG();
    cfg.width = kScreenW;
    cfg.height = kScreenH;
    cfg.src_type = JPEG_PIXEL_FORMAT_RGB888;
    cfg.subsampling = JPEG_SUBSAMPLE_444;
    cfg.quality = kJpegQuality;
    cfg.task_enable = false;
    jpeg_enc_handle_t enc = nullptr;
    const jpeg_error_t opened = jpeg_enc_open(&cfg, &enc);
    if (opened != JPEG_ERR_OK || enc == nullptr) {
        std::printf("JPEG_OPEN %d\n", static_cast<int>(opened));
        std::fflush(stdout);
        return false;
    }
    const int block = jpeg_enc_get_block_size(enc);
    const int row_bytes = kScreenW * 3;
    const int strip_rows = row_bytes > 0 && block > 0 && block % row_bytes == 0 ? block / row_bytes : 0;
    std::printf("JPEG_BLOCK %d rows %d\n", block, strip_rows);
    std::fflush(stdout);
    if (strip_rows < 2 || (strip_rows % 2) != 0 || (kScreenH % strip_rows) != 0) {
        jpeg_enc_close(enc);
        std::printf("JPEG_BLOCK mismatch\n");
        std::fflush(stdout);
        return false;
    }
    uint8_t *strips[2] = {
        static_cast<uint8_t *>(heap_caps_aligned_alloc(16, static_cast<size_t>(block), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)),
        static_cast<uint8_t *>(heap_caps_aligned_alloc(16, static_cast<size_t>(block), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)),
    };
    if (strips[0] == nullptr || strips[1] == nullptr) {
        std::printf("JPEG_STRIP alloc failed\n");
        std::fflush(stdout);
        heap_caps_free(strips[0]);
        heap_caps_free(strips[1]);
        jpeg_enc_close(enc);
        return false;
    }
    int out_len = 0;
    const int bands = kScreenH / strip_rows;
    g_band_count = 0;
    g_band_rows = strip_rows;
    for (int band = 0; band < bands; ++band) {
        uint8_t *strip = strips[band & 1];
        const int64_t band_started = esp_timer_get_time();
        for (int pair = 0; pair < strip_rows / 2; ++pair) {
            const int top = band * strip_rows + pair * 2;
            const int64_t started = esp_timer_get_time();
            prepare_row_geom(kScreenH - 1 - top, g_geom[0]);
            prepare_row_geom(kScreenH - 1 - (top + 1), g_geom[1]);
            bind_and_fill(g_geom, 2);
            g_job_kind = 1;
            g_job_top = top + 1;
            g_job_dest = strip + (pair * 2 + 1) * kScreenW * 3;
            g_job_geom = &g_geom[1];
            xTaskNotifyGive(g_weave_task);
            render_prepared_row(top, strip + pair * 2 * kScreenW * 3, g_geom[0], 0);
            ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
            g_render_us += esp_timer_get_time() - started;
            g_row_crc_done[top] = 1;
            g_row_crc_done[top + 1] = 1;
            if (top % 256 == 0) {
                std::printf("WEAVE %d\n", top);
                std::fflush(stdout);
            }
        }
        const int64_t band_weave = esp_timer_get_time() - band_started;
        g_job_kind = 2;
        g_job_dest = strip;
        g_job_bytes = static_cast<uint32_t>(block);
        xTaskNotifyGive(g_weave_task);
        const int64_t jpeg_started = esp_timer_get_time();
        const int ret = static_cast<int>(jpeg_enc_process_with_block(
            enc, strip, block, g_jpeg_out, static_cast<int>(kJpegCap), &out_len));
        const int64_t band_jpeg = esp_timer_get_time() - jpeg_started;
        g_jpeg_us += band_jpeg;
        if (band < kWeaveBands) {
            g_band_weave_us[band] = band_weave;
            g_band_jpeg_us[band] = band_jpeg;
            g_band_count = band + 1;
        }
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        if (ret < static_cast<int>(JPEG_ERR_OK)) {
            std::printf("JPEG_FAIL %d\n", ret);
            std::fflush(stdout);
            heap_caps_free(strips[0]);
            heap_caps_free(strips[1]);
            jpeg_enc_close(enc);
            return false;
        }
        breathe();
    }
    g_jpeg_len = static_cast<size_t>(out_len > 0 ? out_len : 0);
    g_encode_wall = esp_timer_get_time() - encode_started;
    g_encode_yield = g_yield_us;
    heap_caps_free(strips[0]);
    heap_caps_free(strips[1]);
    jpeg_enc_close(enc);
    return g_jpeg_len > 4 && g_jpeg_out[0] == 0xff && g_jpeg_out[1] == 0xd8;
}


void clear_caches() {
    if (g_splats != nullptr) {
        for (int index = 0; index < kSplatSlots; ++index) {
            g_splats[index].key = 0;
        }
    }
    if (g_splat_index != nullptr) {
        for (int index = 0; index < kViews * kInH; ++index) {
            g_splat_index[index] = -1;
        }
    }
    g_splat_clock = 0;
    g_slot_y[0] = -1;
    g_slot_y[1] = -1;
    g_slot_y[2] = -1;
    std::memset(g_row_crc_done, 0, sizeof(g_row_crc_done));
    g_frame_crc = 0;
}


}  // namespace godepth
