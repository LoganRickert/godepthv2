// OV5640 camera initialization, streaming JPEG decode/crop/resize, RGB quantization, and depth inference.

#include "pipeline.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "esp32s3/rom/tjpgd.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"

namespace godepth {

struct DecodeJob {
    uint8_t *crop;
    uint32_t *sum;
    uint16_t *count;
    const uint8_t *jpeg;
    size_t jpeg_len;
    size_t read_pos;
    int x0;
    int y0;
    int crop_w;
    int crop_h;
    int blocks;
};

size_t jpeg_reader(void *arg, size_t index, uint8_t *buf, size_t len) {
    auto *source = static_cast<DecodeJob *>(arg);
    if (index >= source->jpeg_len) {
        return 0;
    }
    const size_t available = source->jpeg_len - index;
    if (len > available) {
        len = available;
    }
    if (buf != nullptr && len > 0) {
        std::memcpy(buf, source->jpeg + index, len);
    }
    return len;
}

bool jpeg_writer(void *arg, uint16_t x, uint16_t y, uint16_t w, uint16_t h, uint8_t *data) {
    if (data == nullptr || w == 0 || h == 0) {
        return true;
    }
    auto *job = static_cast<DecodeJob *>(arg);
    for (int row = 0; row < h; ++row) {
        const int sy = static_cast<int>(y) + row;
        if (sy < job->y0 || sy >= job->y0 + job->crop_h) {
            continue;
        }
        for (int col = 0; col < w; ++col) {
            const int sx = static_cast<int>(x) + col;
            if (sx < job->x0 || sx >= job->x0 + job->crop_w) {
                continue;
            }
            const uint8_t *pixel = data + (row * w + col) * 3;
            const int cx = sx - job->x0;
            const int cy = sy - job->y0;
            if (job->crop != nullptr) {
                uint8_t *dest = job->crop + (static_cast<size_t>(cy) * static_cast<size_t>(job->crop_w) + static_cast<size_t>(cx)) * 3;
                dest[0] = pixel[0];
                dest[1] = pixel[1];
                dest[2] = pixel[2];
            } else {
                int dx = cx * kInW / job->crop_w;
                int dy = cy * kInH / job->crop_h;
                if (dx >= kInW) {
                    dx = kInW - 1;
                }
                if (dy >= kInH) {
                    dy = kInH - 1;
                }
                const int at = (dy * kInW + dx) * 3;
                job->sum[at] += pixel[0];
                job->sum[at + 1] += pixel[1];
                job->sum[at + 2] += pixel[2];
                job->count[dy * kInW + dx] += 1;
            }
        }
    }
    if ((++job->blocks & 63) == 0) {
        breathe();
    }
    return true;
}

void center_crop(int image_w, int image_h, int &x0, int &y0, int &crop_w, int &crop_h) {
    const float aspect = static_cast<float>(kInW) / static_cast<float>(kInH);
    if (static_cast<float>(image_w) / static_cast<float>(image_h) >= aspect) {
        crop_h = image_h;
        crop_w = static_cast<int>(std::lround(static_cast<float>(image_h) * aspect));
        if (crop_w > image_w) {
            crop_w = image_w;
        }
        if (crop_w < 1) {
            crop_w = 1;
        }
    } else {
        crop_w = image_w;
        crop_h = static_cast<int>(std::lround(static_cast<float>(image_w) / aspect));
        if (crop_h > image_h) {
            crop_h = image_h;
        }
        if (crop_h < 1) {
            crop_h = 1;
        }
    }
    x0 = (image_w - crop_w) / 2;
    y0 = (image_h - crop_h) / 2;
}

void resize_area(const uint8_t *src, int src_w, int src_h) {
    for (int dy = 0; dy < kInH; ++dy) {
        const float y_start = static_cast<float>(dy) * static_cast<float>(src_h) / static_cast<float>(kInH);
        const float y_end = static_cast<float>(dy + 1) * static_cast<float>(src_h) / static_cast<float>(kInH);
        for (int dx = 0; dx < kInW; ++dx) {
            const float x_start = static_cast<float>(dx) * static_cast<float>(src_w) / static_cast<float>(kInW);
            const float x_end = static_cast<float>(dx + 1) * static_cast<float>(src_w) / static_cast<float>(kInW);
            int ix0 = static_cast<int>(std::floor(x_start));
            int ix1 = static_cast<int>(std::ceil(x_end)) - 1;
            int iy0 = static_cast<int>(std::floor(y_start));
            int iy1 = static_cast<int>(std::ceil(y_end)) - 1;
            if (ix0 < 0) {
                ix0 = 0;
            }
            if (iy0 < 0) {
                iy0 = 0;
            }
            if (ix1 >= src_w) {
                ix1 = src_w - 1;
            }
            if (iy1 >= src_h) {
                iy1 = src_h - 1;
            }
            if (ix1 < ix0) {
                ix1 = ix0;
            }
            if (iy1 < iy0) {
                iy1 = iy0;
            }
            float acc[3] = {};
            float covered = 0.0f;
            for (int iy = iy0; iy <= iy1; ++iy) {
                const float top = static_cast<float>(iy) > y_start ? static_cast<float>(iy) : y_start;
                const float bottom = static_cast<float>(iy + 1) < y_end ? static_cast<float>(iy + 1) : y_end;
                const float wy = bottom - top;
                if (wy <= 0.0f) {
                    continue;
                }
                for (int ix = ix0; ix <= ix1; ++ix) {
                    const float left = static_cast<float>(ix) > x_start ? static_cast<float>(ix) : x_start;
                    const float right = static_cast<float>(ix + 1) < x_end ? static_cast<float>(ix + 1) : x_end;
                    const float wx = right - left;
                    if (wx <= 0.0f) {
                        continue;
                    }
                    const float weight = wx * wy;
                    const uint8_t *pixel = src + (static_cast<size_t>(iy) * static_cast<size_t>(src_w) + static_cast<size_t>(ix)) * 3;
                    acc[0] += pixel[0] * weight;
                    acc[1] += pixel[1] * weight;
                    acc[2] += pixel[2] * weight;
                    covered += weight;
                }
            }
            uint8_t *dest = g_color + (dy * kInW + dx) * 3;
            if (covered <= 0.0f) {
                dest[0] = dest[1] = dest[2] = 0;
                continue;
            }
            for (int channel = 0; channel < 3; ++channel) {
                int value = static_cast<int>(std::floor(acc[channel] / covered + 0.5f));
                if (value < 0) {
                    value = 0;
                }
                if (value > 255) {
                    value = 255;
                }
                dest[channel] = static_cast<uint8_t>(value);
            }
        }
    }
}

void normalize_bins(const uint32_t *sum, const uint16_t *count) {
    for (int index = 0; index < kInW * kInH; ++index) {
        uint8_t *dest = g_color + index * 3;
        if (count[index] == 0) {
            dest[0] = dest[1] = dest[2] = 0;
            continue;
        }
        dest[0] = static_cast<uint8_t>(sum[index * 3] / count[index]);
        dest[1] = static_cast<uint8_t>(sum[index * 3 + 1] / count[index]);
        dest[2] = static_cast<uint8_t>(sum[index * 3 + 2] / count[index]);
    }
}

bool quantize_rgb(dl::TensorBase *model_input) {
    if (model_input->get_dtype() != dl::DATA_TYPE_INT8) {
        return false;
    }
    const float inv_scale = DL_RESCALE(model_input->get_exponent());
    auto *dest = model_input->get_element_ptr<int8_t>();
    const int count = kInH * kInW * 3;
    for (int index = 0; index < count; ++index) {
        dest[index] = dl::quantize<int8_t>(static_cast<float>(g_color[index]) / 255.0f, inv_scale);
    }
    return true;
}

bool lift_depth(dl::TensorBase *output) {
    const float scale = DL_SCALE(output->get_exponent());
    if (output->shape.size() != 4) {
        return false;
    }
    const int height = output->shape[1];
    const int width = output->shape[2];
    float *head = static_cast<float *>(psram_alloc(static_cast<size_t>(height * width) * sizeof(float)));
    if (head == nullptr) {
        return false;
    }
    if (output->get_dtype() == dl::DATA_TYPE_INT8) {
        const auto *quantized = static_cast<const int8_t *>(output->get_element_ptr());
        for (int index = 0; index < height * width; ++index) {
            head[index] = dl::dequantize(quantized[index], scale);
        }
    } else if (output->get_dtype() == dl::DATA_TYPE_INT16) {
        const auto *quantized = static_cast<const int16_t *>(output->get_element_ptr());
        for (int index = 0; index < height * width; ++index) {
            head[index] = dl::dequantize(quantized[index], scale);
        }
    } else {
        heap_caps_free(head);
        return false;
    }
    for (int dy = 0; dy < kInH; ++dy) {
        const float sy = (static_cast<float>(dy) + 0.5f) * static_cast<float>(height) / static_cast<float>(kInH) - 0.5f;
        int y0 = static_cast<int>(std::floor(sy));
        if (y0 < 0) {
            y0 = 0;
        }
        int y1 = y0 + 1;
        if (y0 >= height) {
            y0 = height - 1;
        }
        if (y1 >= height) {
            y1 = height - 1;
        }
        const float fy = sy - static_cast<float>(y0);
        for (int dx = 0; dx < kInW; ++dx) {
            const float sx = (static_cast<float>(dx) + 0.5f) * static_cast<float>(width) / static_cast<float>(kInW) - 0.5f;
            int x0 = static_cast<int>(std::floor(sx));
            if (x0 < 0) {
                x0 = 0;
            }
            int x1 = x0 + 1;
            if (x0 >= width) {
                x0 = width - 1;
            }
            if (x1 >= width) {
                x1 = width - 1;
            }
            const float fx = sx - static_cast<float>(x0);
            const float top = head[y0 * width + x0] * (1.0f - fx) + head[y0 * width + x1] * fx;
            const float bottom = head[y1 * width + x0] * (1.0f - fx) + head[y1 * width + x1] * fx;
            float value = top * (1.0f - fy) + bottom * fy;
            if (value < 0.0f) {
                value = 0.0f;
            }
            if (value > 1.0f) {
                value = 1.0f;
            }
            g_depth[dy * kInW + dx] = value;
        }
    }
    heap_caps_free(head);
    return true;
}

void depth_stats(Stage &stage) {
    float low = g_depth[0];
    float high = g_depth[0];
    double total = 0.0;
    for (int index = 0; index < kInW * kInH; ++index) {
        const float value = g_depth[index];
        if (value < low) {
            low = value;
        }
        if (value > high) {
            high = value;
        }
        total += value;
    }
    stage.depth_min = low;
    stage.depth_max = high;
    stage.depth_mean = static_cast<float>(total / static_cast<double>(kInW * kInH));
}

const framesize_t kSizes[] = {
    FRAMESIZE_QVGA, FRAMESIZE_VGA, FRAMESIZE_SVGA, FRAMESIZE_XGA, FRAMESIZE_HD,
    FRAMESIZE_SXGA, FRAMESIZE_UXGA, FRAMESIZE_FHD, FRAMESIZE_QXGA, FRAMESIZE_QHD, FRAMESIZE_QSXGA};

const char *frame_slug(framesize_t size) {
    switch (size) {
    case FRAMESIZE_QVGA: return "qvga";
    case FRAMESIZE_VGA: return "vga";
    case FRAMESIZE_SVGA: return "svga";
    case FRAMESIZE_XGA: return "xga";
    case FRAMESIZE_HD: return "hd";
    case FRAMESIZE_SXGA: return "sxga";
    case FRAMESIZE_UXGA: return "uxga";
    case FRAMESIZE_FHD: return "fhd";
    case FRAMESIZE_QXGA: return "qxga";
    case FRAMESIZE_QHD: return "qhd";
    case FRAMESIZE_QSXGA: return "qsxga";
    default: return "other";
    }
}

UINT tjpg_read(JDEC *decoder, BYTE *buf, UINT len) {
    auto *job = static_cast<DecodeJob *>(decoder->device);
    const size_t got = jpeg_reader(job, job->read_pos, buf, len);
    job->read_pos += got;
    return static_cast<UINT>(got);
}

UINT tjpg_write(JDEC *decoder, void *bitmap, JRECT *rect) {
    if (bitmap == nullptr || rect == nullptr) {
        return 1;
    }
    auto *job = static_cast<DecodeJob *>(decoder->device);
    const uint16_t x = rect->left;
    const uint16_t y = rect->top;
    const uint16_t w = static_cast<uint16_t>(rect->right + 1 - rect->left);
    const uint16_t h = static_cast<uint16_t>(rect->bottom + 1 - rect->top);
    return jpeg_writer(job, x, y, w, h, static_cast<uint8_t *>(bitmap)) ? 1 : 0;
}

esp_err_t decode_jpeg(DecodeJob &job) {
    job.read_pos = 0;
    JDEC decoder;
    const JRESULT prepared = jd_prepare(&decoder, tjpg_read, g_jpg_work, 48 * 1024, &job);
    if (prepared != JDR_OK) {
        std::printf("JPEG prepare %d\n", static_cast<int>(prepared));
        std::fflush(stdout);
        return ESP_FAIL;
    }
    const JRESULT decoded = jd_decomp(&decoder, tjpg_write, 0);
    if (decoded != JDR_OK) {
        std::printf("JPEG decode %d\n", static_cast<int>(decoded));
        std::fflush(stdout);
        return ESP_FAIL;
    }
    return ESP_OK;
}

esp_err_t init_camera(framesize_t size) {
    camera_config_t config = {};
    config.pin_pwdn = -1;
    config.pin_reset = -1;
    config.pin_xclk = kXclk;
    config.pin_sccb_sda = kSda;
    config.pin_sccb_scl = kScl;
    config.pin_d7 = kData[7];
    config.pin_d6 = kData[6];
    config.pin_d5 = kData[5];
    config.pin_d4 = kData[4];
    config.pin_d3 = kData[3];
    config.pin_d2 = kData[2];
    config.pin_d1 = kData[1];
    config.pin_d0 = kData[0];
    config.pin_vsync = kVsync;
    config.pin_href = kHref;
    config.pin_pclk = kPclk;
    config.xclk_freq_hz = 20000000;
    config.ledc_timer = LEDC_TIMER_0;
    config.ledc_channel = LEDC_CHANNEL_0;
    config.pixel_format = PIXFORMAT_JPEG;
    config.frame_size = size;
    config.jpeg_quality = 12;
    config.fb_count = 1;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
    return esp_camera_init(&config);
}


bool prepare_buffers() {
    g_color = static_cast<uint8_t *>(psram_alloc(kInW * kInH * 3));
    g_depth = static_cast<float *>(psram_alloc(kInW * kInH * sizeof(float)));
    g_disp = static_cast<float *>(psram_alloc(kInW * kInH * sizeof(float)));
    g_order = static_cast<uint8_t *>(psram_alloc(kInW * kInH));
    g_photo_cap = 700000;
    g_photo = static_cast<uint8_t *>(psram_alloc(g_photo_cap));
    g_jpeg_out = static_cast<uint8_t *>(psram_alloc(kJpegCap));
    g_splats = static_cast<SplatSlot *>(psram_alloc(kSplatSlots * sizeof(SplatSlot)));
    g_splat_index = static_cast<int16_t *>(psram_alloc(kViews * kInH * sizeof(int16_t)));
    g_jpg_work = static_cast<uint8_t *>(psram_alloc(48 * 1024));
    if (g_color == nullptr || g_depth == nullptr || g_disp == nullptr || g_order == nullptr || g_photo == nullptr ||
        g_jpeg_out == nullptr || g_splats == nullptr || g_splat_index == nullptr || g_jpg_work == nullptr) {
        return false;
    }
    clear_caches();
    return true;
}


void remember_stage(const Stage &stage) {
    g_log.slug = stage.slug;
    g_log.photo_w = stage.jpeg_w;
    g_log.photo_h = stage.jpeg_h;
    g_log.crop_w = stage.crop_w;
    g_log.crop_h = stage.crop_h;
    g_log.decode_mode = stage.mode;
    g_log.photo_bytes = stage.photo_bytes;
    g_log.weave_bytes = stage.holo_bytes;
    g_log.depth_min = stage.depth_min;
    g_log.depth_max = stage.depth_max;
    g_log.depth_mean = stage.depth_mean;
    g_log.decoded = stage.decoded;
    g_log.inferred = stage.inferred;
    g_log.woven = stage.woven;
    g_log.camera_init_us = stage.init_us;
    g_log.warm_us = stage.warm_us;
    g_log.photo_us = stage.capture_us;
    g_log.decode_us = stage.decode_us;
    g_log.infer_us = stage.infer_us;
    g_log.weave_us = stage.weave_us;
    g_log.weave_wall_us = stage.wall_us;
    g_log.render_us = g_render_us;
    g_log.jpeg_us = g_jpeg_us;
    g_log.crc_us = g_part_crc;
    g_log.yield_us = g_yield_us;
}

void run_size(dl::Model *model, framesize_t size, bool send_images) {
    g_photo_len = 0;
    g_depth_ready = false;
    Stage stage;
    stage.slug = frame_slug(size);
    std::printf("SIZE %s\n", stage.slug);
    std::fflush(stdout);
    print_mem("before");
    CpuSnap mark = cpu_snap();
    int64_t started = esp_timer_get_time();
    const esp_err_t init = init_camera(size);
    stage.init_us = esp_timer_get_time() - started;
    print_cpu("init", mark);
    if (init != ESP_OK) {
        std::printf("FAIL %s init %s\n", stage.slug, esp_err_to_name(init));
        std::fflush(stdout);
        remember_stage(stage);
        return;
    }
    // The OV5640 image is inverted. Flip it in the sensor so depth and the weave see an upright frame.
    sensor_t *sensor = esp_camera_sensor_get();
    if (sensor != nullptr && sensor->set_vflip != nullptr) {
        sensor->set_vflip(sensor, 1);
    }
    mark = cpu_snap();
    started = esp_timer_get_time();
    camera_fb_t *warm = esp_camera_fb_get();
    stage.warm_us = esp_timer_get_time() - started;
    print_cpu("warm", mark);
    if (warm != nullptr) {
        esp_camera_fb_return(warm);
    }
    mark = cpu_snap();
    started = esp_timer_get_time();
    camera_fb_t *fb = esp_camera_fb_get();
    stage.capture_us = esp_timer_get_time() - started;
    print_cpu("capture", mark);
    if (fb == nullptr || fb->buf == nullptr || fb->len == 0 || fb->len > g_photo_cap) {
        std::printf("FAIL %s grab %u\n", stage.slug, fb == nullptr ? 0 : static_cast<unsigned>(fb->len));
        std::fflush(stdout);
        if (fb != nullptr) {
            esp_camera_fb_return(fb);
        }
        esp_camera_deinit();
        remember_stage(stage);
        return;
    }
    std::memcpy(g_photo, fb->buf, fb->len);
    stage.photo_bytes = fb->len;
    g_photo_len = fb->len;
    if (!send_images) {
        vTaskDelay(pdMS_TO_TICKS(50));
        blink_shutter();
    }
    stage.jpeg_w = static_cast<int>(fb->width);
    stage.jpeg_h = static_cast<int>(fb->height);
    print_mem("jpeg_held");

    int x0 = 0, y0 = 0, crop_w = 0, crop_h = 0;
    center_crop(stage.jpeg_w, stage.jpeg_h, x0, y0, crop_w, crop_h);
    stage.crop_w = crop_w;
    stage.crop_h = crop_h;
    const size_t crop_bytes = static_cast<size_t>(crop_w) * static_cast<size_t>(crop_h) * 3;
    uint8_t *crop = nullptr;
    if (heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM) > crop_bytes + 65536) {
        crop = static_cast<uint8_t *>(psram_alloc(crop_bytes));
    }
    uint32_t *sum = nullptr;
    uint16_t *count = nullptr;
    if (crop == nullptr) {
        sum = static_cast<uint32_t *>(psram_alloc(kInW * kInH * 3 * sizeof(uint32_t)));
        count = static_cast<uint16_t *>(psram_alloc(kInW * kInH * sizeof(uint16_t)));
        if (sum != nullptr && count != nullptr) {
            std::memset(sum, 0, kInW * kInH * 3 * sizeof(uint32_t));
            std::memset(count, 0, kInW * kInH * sizeof(uint16_t));
        }
    }
    DecodeJob job{crop, sum, count, g_photo, stage.photo_bytes, 0, x0, y0, crop_w, crop_h, 0};
    mark = cpu_snap();
    started = esp_timer_get_time();
    const esp_err_t decoded = (crop != nullptr || (sum != nullptr && count != nullptr)) ? decode_jpeg(job) : ESP_ERR_NO_MEM;
    if (decoded == ESP_OK && crop != nullptr) {
        resize_area(crop, crop_w, crop_h);
        stage.mode = "buffer";
        stage.decoded = true;
    } else if (decoded == ESP_OK && sum != nullptr) {
        normalize_bins(sum, count);
        stage.mode = "stream";
        stage.decoded = true;
    }
    stage.decode_us = esp_timer_get_time() - started;
    print_cpu("decode", mark);
    heap_caps_free(crop);
    heap_caps_free(sum);
    heap_caps_free(count);
    esp_camera_fb_return(fb);
    esp_camera_deinit();
    print_mem("decoded");
    if (!stage.decoded) {
        std::printf("FAIL %s decode %s\n", stage.slug, esp_err_to_name(decoded));
        std::fflush(stdout);
        send_blob("PHOTO", stage.slug, g_photo, stage.photo_bytes, nullptr);
        remember_stage(stage);
        return;
    }

    mark = cpu_snap();
    started = esp_timer_get_time();
    dl::TensorBase *model_input = model->get_inputs().begin()->second;
    int64_t step = esp_timer_get_time();
    if (!quantize_rgb(model_input)) {
        g_log.quantize_us = esp_timer_get_time() - step;
        stage.infer_us = esp_timer_get_time() - started;
        std::printf("FAIL %s quantize\n", stage.slug);
        std::fflush(stdout);
        send_blob("PHOTO", stage.slug, g_photo, stage.photo_bytes, nullptr);
        remember_stage(stage);
        return;
    }
    g_log.quantize_us = esp_timer_get_time() - step;
    step = esp_timer_get_time();
    model->run();
    g_log.predict_us = esp_timer_get_time() - step;
    dl::TensorBase *output = model->get_output("depth");
    if (output == nullptr) {
        output = model->get_output();
    }
    step = esp_timer_get_time();
    stage.inferred = output != nullptr && lift_depth(output);
    g_log.lift_us = esp_timer_get_time() - step;
    g_depth_ready = stage.inferred;
    stage.infer_us = esp_timer_get_time() - started;
    print_cpu("infer", mark);
    print_mem("inferred");
    if (!stage.inferred) {
        std::printf("FAIL %s infer\n", stage.slug);
        std::fflush(stdout);
        send_blob("PHOTO", stage.slug, g_photo, stage.photo_bytes, nullptr);
        remember_stage(stage);
        return;
    }
    depth_stats(stage);
    uint8_t *depth_u8 = static_cast<uint8_t *>(psram_alloc(kInW * kInH));
    if (depth_u8 != nullptr) {
        for (int index = 0; index < kInW * kInH; ++index) {
            int value = static_cast<int>(std::floor(g_depth[index] * 255.0f + 0.5f));
            if (value < 0) {
                value = 0;
            }
            if (value > 255) {
                value = 255;
            }
            depth_u8[index] = static_cast<uint8_t>(value);
        }
    }

    const int64_t shape_started = esp_timer_get_time();
    shape_disparity();
    g_log.shape_us = esp_timer_get_time() - shape_started;
    clear_caches();
    g_jpeg_len = 0;
    g_jpeg_overflow = false;
    g_yield_us = 0;
    mark = cpu_snap();
    started = esp_timer_get_time();
    const bool encoded = encode_holo();
    stage.wall_us = esp_timer_get_time() - started;
    stage.weave_us = stage.wall_us - g_yield_us;
    if (stage.weave_us < 0) {
        stage.weave_us = 0;
    }
    print_cpu("weave", mark);
    stage.woven = encoded && !g_jpeg_overflow && g_jpeg_len > 4 && g_jpeg_out[0] == 0xFF && g_jpeg_out[1] == 0xD8;
    stage.holo_bytes = stage.woven ? g_jpeg_len : 0;
    print_mem("woven");
    const auto info = model->get_memory_info();
    const auto variable = info.at("variable");
    std::printf(
        "MODELMEM psram %u internal %u arena %u\n",
        static_cast<unsigned>(info.at("total").psram),
        static_cast<unsigned>(info.at("total").internal),
        static_cast<unsigned>(variable.psram));
    std::printf(
        "RESULT %s %lld %lld %lld %lld %lld %lld %lld %u %d %d %u %.6f %.6f %.6f %d %d %s\n",
        stage.slug,
        static_cast<long long>(stage.init_us),
        static_cast<long long>(stage.warm_us),
        static_cast<long long>(stage.capture_us),
        static_cast<long long>(stage.decode_us),
        static_cast<long long>(stage.infer_us),
        static_cast<long long>(stage.weave_us),
        static_cast<long long>(stage.wall_us),
        static_cast<unsigned>(stage.photo_bytes),
        stage.jpeg_w,
        stage.jpeg_h,
        static_cast<unsigned>(stage.holo_bytes),
        stage.depth_min,
        stage.depth_max,
        stage.depth_mean,
        stage.crop_w,
        stage.crop_h,
        stage.mode);
    std::fflush(stdout);
    if (send_images) {
        send_blob("PHOTO", stage.slug, g_photo, stage.photo_bytes, nullptr);
        if (g_color != nullptr) {
            send_blob("COLOR", stage.slug, g_color, static_cast<size_t>(kInW) * static_cast<size_t>(kInH) * 3, "176 256");
        }
        if (depth_u8 != nullptr) {
            send_blob("DEPTH", stage.slug, depth_u8, kInW * kInH, "256 176");
        }
        if (stage.woven) {
            char extra[48];
            std::snprintf(extra, sizeof(extra), "%d %d %d", kScreenW, kScreenH, kJpegQuality);
            send_blob("HOLO", stage.slug, g_jpeg_out, g_jpeg_len, extra);
        }
    }
    heap_caps_free(depth_u8);
    if (!stage.woven) {
        std::printf("FAIL %s holo overflow %d bytes %u\n", stage.slug, g_jpeg_overflow ? 1 : 0, static_cast<unsigned>(g_jpeg_len));
        std::fflush(stdout);
    }
    remember_stage(stage);
    print_mem("released");
}


}  // namespace godepth
