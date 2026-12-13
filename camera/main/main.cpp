// On-device capture, GoDepthV2 INT8 depth estimation, and lenticular weave for ESP32-S3-CAM.

#include "pipeline.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "esp_attr.h"
#include "esp_crc.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"

namespace godepth {

uint8_t *g_color = nullptr;
float *g_depth = nullptr;
float *g_disp = nullptr;
uint8_t *g_order = nullptr;
uint8_t *g_photo = nullptr;
size_t g_photo_cap = 0;
size_t g_photo_len = 0;
bool g_depth_ready = false;
bool g_wifi_joined = false;
uint8_t *g_jpeg_out = nullptr;
size_t g_jpeg_len = 0;
bool g_jpeg_overflow = false;
EXT_RAM_BSS_ATTR int64_t g_band_weave_us[kWeaveBands];
EXT_RAM_BSS_ATTR int64_t g_band_jpeg_us[kWeaveBands];
int g_band_count = 0;
int g_band_rows = 0;
bool g_sd_ready = false;
ShotLog g_log;
SplatSlot *g_splats = nullptr;
int16_t *g_splat_index = nullptr;
int g_splat_clock = 0;
int64_t g_paint_us = 0;
int64_t g_splat_us = 0;
int64_t g_render_us = 0;
int64_t g_jpeg_us = 0;
int64_t g_encode_wall = 0;
int64_t g_encode_yield = 0;
uint32_t g_frame_crc = 0;
uint8_t g_row_crc_done[kScreenH];
int g_slot_y[3] = {-1, -1, -1};
uint8_t *g_jpg_work = nullptr;
int64_t g_yield_us = 0;
float g_pitch = 0;
float g_tilt = 0;
float g_subp = 0;

void *psram_alloc(size_t bytes) {
    return heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
}

void breathe() {
    const int64_t started = esp_timer_get_time();
    vTaskDelay(1);
    g_yield_us += esp_timer_get_time() - started;
}

void print_mem(const char *tag) {
    std::printf(
        "MEM %s psram_free %u psram_largest %u internal_free %u internal_largest %u\n",
        tag,
        static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_SPIRAM)),
        static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_SPIRAM)),
        static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
        static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL)));
    std::fflush(stdout);
}

CpuSnap cpu_snap() {
    TaskStatus_t tasks[24];
    uint32_t total = 0;
    const UBaseType_t count = uxTaskGetSystemState(tasks, 24, &total);
    CpuSnap snap;
    const TaskHandle_t self = xTaskGetCurrentTaskHandle();
    for (UBaseType_t index = 0; index < count; ++index) {
        if (tasks[index].xHandle == self) {
            snap.pipeline = tasks[index].ulRunTimeCounter;
        } else if (std::strcmp(tasks[index].pcTaskName, "IDLE0") == 0) {
            snap.idle0 = tasks[index].ulRunTimeCounter;
        } else if (std::strcmp(tasks[index].pcTaskName, "IDLE1") == 0) {
            snap.idle1 = tasks[index].ulRunTimeCounter;
        }
    }
    return snap;
}

void print_cpu(const char *tag, const CpuSnap &before) {
    const CpuSnap after = cpu_snap();
    std::printf(
        "CPU %s pipeline %u idle0 %u idle1 %u\n",
        tag,
        static_cast<unsigned>(after.pipeline - before.pipeline),
        static_cast<unsigned>(after.idle0 - before.idle0),
        static_cast<unsigned>(after.idle1 - before.idle1));
    std::fflush(stdout);
}


void send_blob(const char *tag, const char *slug, const uint8_t *data, size_t length, const char *extra) {
    std::printf("%s_BEGIN %s %u", tag, slug, static_cast<unsigned>(length));
    if (extra != nullptr && extra[0] != '\0') {
        std::printf(" %s", extra);
    }
    std::printf("\n");
    std::fflush(stdout);
    // Polling the UART FIFO does not yield. Past about 5 s the idle task misses
    // the watchdog, and that interrupt prints into this same stream. Yield
    // between chunks so a hologram-sized write stays intact.
    size_t sent = 0;
    while (sent < length && data != nullptr) {
        size_t chunk = length - sent;
        if (chunk > 4096) {
            chunk = 4096;
        }
        const size_t wrote = std::fwrite(data + sent, 1, chunk, stdout);
        std::fflush(stdout);
        if (wrote == 0) {
            std::printf("\nFAIL %s send %u\n", slug, static_cast<unsigned>(sent));
            std::fflush(stdout);
            return;
        }
        sent += wrote;
        vTaskDelay(1);
    }
    const uint32_t crc = data == nullptr ? 0 : esp_crc32_le(0, data, static_cast<uint32_t>(length));
    std::fputc('\n', stdout);
    std::printf("%s_END %s %08x\n", tag, slug, static_cast<unsigned>(crc));
    std::fflush(stdout);
}


}  // namespace godepth

using namespace godepth;

extern "C" void app_main(void) {
    const int64_t boot_started = esp_timer_get_time();
    led_release();
    led_show(false, 0, 0, 0);
    clock_start();
    std::printf("PIPELINE_START\n");
    std::printf("CPU_MHZ %d\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    g_pitch = ((kPitchCal * static_cast<float>(kScreenW)) / kDpi) * std::cos(std::atan(1.0f / kSlope));
    g_tilt = (static_cast<float>(kScreenH) / (static_cast<float>(kScreenW) * kSlope));
    g_subp = 1.0f / (static_cast<float>(kScreenW) * 3.0f);
    std::printf("GEOM pitch %.6f tilt %.6f subp %.8f adjacent %.6f blur %.6f\n", g_pitch, g_tilt, g_subp, kAdjacent, kBlurSigma);
    std::printf("HOLO jpeg %d subsample 444 screen %d %d\n", kJpegQuality, kScreenW, kScreenH);
    std::fflush(stdout);
    print_mem("boot");
    int64_t step = esp_timer_get_time();
    if (!prepare_buffers()) {
        std::printf("STOP buffers\n");
        std::fflush(stdout);
        return;
    }
    g_log.buffers_us = esp_timer_get_time() - step;
    print_mem("buffers");
    step = esp_timer_get_time();
    auto *model = new dl::Model(reinterpret_cast<const char *>(model_espdl), fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    g_log.model_us = esp_timer_get_time() - step;
    g_log.boot_us = esp_timer_get_time() - boot_started;
    if (!model->is_built() || model->get_inputs().empty()) {
        std::printf("STOP model\n");
        std::fflush(stdout);
        return;
    }
    print_mem("model");
    const auto info = model->get_memory_info();
    std::printf(
        "MODELMEM psram %u internal %u arena %u\n",
        static_cast<unsigned>(info.at("total").psram),
        static_cast<unsigned>(info.at("total").internal),
        static_cast<unsigned>(info.at("variable").psram));
    std::fflush(stdout);
    // Set this true to time host-supplied 176x256 windows. The camera sweep stays off.
    volatile bool kRunHostWindows = false;
    // One photograph, then the display fetches the woven JPEG from this board's DHCP address.
    volatile bool kRunGoPush = true;
    if (kRunHostWindows) {
        run_host_windows(model);
    } else if (kRunGoPush) {
        run_size(model, FRAMESIZE_UXGA, false);
        delete model;
        model = nullptr;
        store_shot();
        if (g_jpeg_len > 4 && g_jpeg_out != nullptr && g_jpeg_out[0] == 0xff && g_jpeg_out[1] == 0xd8) {
            publish_capture();
            if (!g_wifi_joined) {
                blink_wifi_down();
            }
        } else {
            std::printf("GO_PUSH skip bytes %u\n", static_cast<unsigned>(g_jpeg_len));
            std::fflush(stdout);
        }
        store_log_again();
        power_down();
    } else {
        for (framesize_t size : kSizes) {
            run_size(model, size, true);
        }
    }
    delete model;
    std::printf("PIPELINE_DONE\n");
    std::fflush(stdout);
}
