#pragma once

#include <cstddef>
#include <cstdint>

#include "dl_model_base.hpp"
#include "dl_tensor_base.hpp"
#include "driver/gpio.h"
#include "esp_camera.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"

#if __has_include("wifi_config.h")
#include "wifi_config.h"
#endif

#ifndef GODEPTH_WIFI_SSID
#define GODEPTH_WIFI_SSID ""
#endif
#ifndef GODEPTH_WIFI_PASS
#define GODEPTH_WIFI_PASS ""
#endif
#ifndef GODEPTH_DISPLAY_HOST
#define GODEPTH_DISPLAY_HOST "192.0.2.10"
#endif

// Override these optical constants in wifi_config.h to match your lenticular panel calibration.
#ifndef GODEPTH_DISPLAY_SLOPE
#define GODEPTH_DISPLAY_SLOPE -6.5f
#endif
#ifndef GODEPTH_DISPLAY_PITCH
#define GODEPTH_DISPLAY_PITCH 80.0f
#endif
#ifndef GODEPTH_DISPLAY_DPI
#define GODEPTH_DISPLAY_DPI 491.0f
#endif
#ifndef GODEPTH_DISPLAY_CENTER
#define GODEPTH_DISPLAY_CENTER 0.0f
#endif

extern const uint8_t model_espdl[] asm("_binary_go_depth_espdl_start");

namespace godepth {

constexpr int kInW = 176;
constexpr int kInH = 256;
constexpr int kHeadW = 88;
constexpr int kHeadH = 128;
constexpr int kScreenW = 1440;
constexpr int kScreenH = 2560;
constexpr int kCanvas = 4092;
constexpr int kTileW = 372;
constexpr int kTileH = 682;
constexpr int kColumns = 11;
constexpr int kRows = 6;
constexpr int kViews = kColumns * kRows;
constexpr int kSrcW = 140;
constexpr int kMargin = (kInW - kSrcW) / 2;
constexpr int kSplatSlots = 512;
constexpr int kJpegQuality = 70;
constexpr int kGoPort = 9001;
constexpr int kHttpPort = 8765;
constexpr int kWifiOk = 1;
constexpr int kWifiFail = 2;
constexpr size_t kJpegCap = 2 * 1024 * 1024;
constexpr int kWeaveBands = kScreenH / 8;

constexpr float kAdjacent = 1.2f * (static_cast<float>(kInH) / static_cast<float>(kTileH));
constexpr float kBlurSigma = 6.0f * (static_cast<float>(kInH) / static_cast<float>(kTileH));
constexpr float kSlope = GODEPTH_DISPLAY_SLOPE;
constexpr float kPitchCal = GODEPTH_DISPLAY_PITCH;
constexpr float kDpi = GODEPTH_DISPLAY_DPI;
constexpr float kCenter = GODEPTH_DISPLAY_CENTER;

constexpr int kXclk = 15;
constexpr int kSda = 4;
constexpr int kScl = 5;
constexpr int kVsync = 6;
constexpr int kHref = 7;
constexpr int kPclk = 13;
constexpr int kData[8] = {11, 9, 8, 10, 12, 18, 17, 16};

struct Stage {
    const char *slug = "";
    int64_t init_us = 0;
    int64_t warm_us = 0;
    int64_t capture_us = 0;
    int64_t decode_us = 0;
    int64_t infer_us = 0;
    int64_t weave_us = 0;
    int64_t wall_us = 0;
    int jpeg_w = 0;
    int jpeg_h = 0;
    int crop_w = 0;
    int crop_h = 0;
    const char *mode = "fail";
    size_t photo_bytes = 0;
    size_t holo_bytes = 0;
    float depth_min = 0;
    float depth_max = 0;
    float depth_mean = 0;
    bool decoded = false;
    bool inferred = false;
    bool woven = false;
};

struct CpuSnap {
    uint32_t pipeline = 0;
    uint32_t idle0 = 0;
    uint32_t idle1 = 0;
};

struct ShotLog {
    const char *slug = "";
    int photo_w = 0;
    int photo_h = 0;
    int crop_w = 0;
    int crop_h = 0;
    const char *decode_mode = "fail";
    size_t photo_bytes = 0;
    size_t weave_bytes = 0;
    float depth_min = 0;
    float depth_max = 0;
    float depth_mean = 0;
    bool decoded = false;
    bool inferred = false;
    bool woven = false;
    int64_t boot_us = 0;
    int64_t buffers_us = 0;
    int64_t model_us = 0;
    int64_t camera_init_us = 0;
    int64_t warm_us = 0;
    int64_t photo_us = 0;
    int64_t decode_us = 0;
    int64_t quantize_us = 0;
    int64_t predict_us = 0;
    int64_t lift_us = 0;
    int64_t infer_us = 0;
    int64_t shape_us = 0;
    int64_t weave_us = 0;
    int64_t weave_wall_us = 0;
    int64_t render_us = 0;
    int64_t jpeg_us = 0;
    int64_t crc_us = 0;
    int64_t yield_us = 0;
    int64_t heatmap_us = 0;
    int64_t write_photo_us = 0;
    int64_t write_heatmap_us = 0;
    int64_t write_weave_us = 0;
    int64_t write_log_us = 0;
    int64_t sd_mount_us = 0;
    int64_t wifi_us = 0;
    int64_t ping_us = 0;
    int64_t http_us = 0;
    int64_t getm_us = 0;
    int64_t fetch_us = 0;
    int64_t restart_wait_us = 0;
    int64_t pshg_us = 0;
    int64_t push_us = 0;
    bool wifi_joined = false;
    bool ping_ok = false;
    bool push_ok = false;
    bool sd_photo = false;
    bool sd_heatmap = false;
    bool sd_weave = false;
    bool sd_log = false;
    uint32_t shot = 0;
    char ip[16] = {};
};

struct SplatSlot {
    uint32_t key;
    uint8_t rgb[kSrcW * 3];
};

// Shared PSRAM buffers and pipeline state (defined in main.cpp).
extern uint8_t *g_color;
extern float *g_depth;
extern float *g_disp;
extern uint8_t *g_order;
extern uint8_t *g_photo;
extern size_t g_photo_cap;
extern size_t g_photo_len;
extern bool g_depth_ready;
extern bool g_wifi_joined;
extern uint8_t *g_jpeg_out;
extern size_t g_jpeg_len;
extern bool g_jpeg_overflow;
extern int64_t g_band_weave_us[kWeaveBands];
extern int64_t g_band_jpeg_us[kWeaveBands];
extern int g_band_count;
extern int g_band_rows;
extern bool g_sd_ready;
extern ShotLog g_log;
extern SplatSlot *g_splats;
extern int16_t *g_splat_index;
extern int g_splat_clock;
extern int64_t g_paint_us;
extern int64_t g_splat_us;
extern int64_t g_render_us;
extern int64_t g_jpeg_us;
extern int64_t g_encode_wall;
extern int64_t g_encode_yield;
extern uint32_t g_frame_crc;
extern uint8_t g_row_crc_done[kScreenH];
extern int g_slot_y[3];
extern uint8_t *g_jpg_work;
extern int64_t g_yield_us;
extern float g_pitch;
extern float g_tilt;
extern float g_subp;
extern int64_t g_part_crc;

// Common helpers (main.cpp).
void *psram_alloc(size_t bytes);
void breathe();
void print_mem(const char *tag);
CpuSnap cpu_snap();
void print_cpu(const char *tag, const CpuSnap &before);
void send_blob(const char *tag, const char *slug, const uint8_t *data, size_t length, const char *extra);

// Status LEDs and deep sleep (led.cpp).
void led_release();
void led_show(bool plain, uint8_t red, uint8_t green, uint8_t blue);
void blink_shutter();
void blink_wifi_down();
void power_down();

// Disparity shaping and lenticular weave (weave.cpp).
void clear_caches();
void shape_disparity();
bool encode_holo();

// Camera capture, JPEG decode, and depth inference (capture.cpp).
extern const framesize_t kSizes[11];
bool prepare_buffers();
bool quantize_rgb(dl::TensorBase *model_input);
bool lift_depth(dl::TensorBase *output);
void depth_stats(Stage &stage);
void run_size(dl::Model *model, framesize_t size, bool send_images);

// UART host-window harness and ESP-DL stage profiler (profiler.cpp).
void run_host_windows(dl::Model *model);

// Wi-Fi, HTTP server, and display push (wifi_http.cpp).
bool publish_capture();

// NVS clock and SD card storage (sd_storage.cpp).
void clock_start();
void clock_save();
bool sd_read_identity(gpio_num_t clk, gpio_num_t cmd, gpio_num_t d0, char *name, uint64_t *bytes);
bool write_bin(const char *path, const uint8_t *data, size_t length);
void store_shot();
void store_log_again();

}  // namespace godepth
