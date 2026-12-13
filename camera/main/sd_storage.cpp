// NVS clock persistence, SDMMC card storage, depth heatmap JPEG, and JSON shot logs.

#include "pipeline.h"

#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "driver/sdmmc_host.h"
#include "esp_heap_caps.h"
#include "esp_jpeg_common.h"
#include "esp_jpeg_enc.h"
#include "esp_timer.h"
#include "esp_vfs_fat.h"
#include "nvs_flash.h"
#include "sdmmc_cmd.h"

namespace godepth {

bool sd_read_identity(gpio_num_t clk, gpio_num_t cmd, gpio_num_t d0, char *name, uint64_t *bytes) {
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.flags = SDMMC_HOST_FLAG_1BIT;
    host.max_freq_khz = SDMMC_FREQ_DEFAULT;
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 1;
    slot.clk = clk;
    slot.cmd = cmd;
    slot.d0 = d0;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    if (sdmmc_host_init() != ESP_OK) {
        return false;
    }
    if (sdmmc_host_init_slot(SDMMC_HOST_SLOT_1, &slot) != ESP_OK) {
        sdmmc_host_deinit();
        return false;
    }
    sdmmc_card_t card = {};
    const esp_err_t err = sdmmc_card_init(&host, &card);
    if (err != ESP_OK) {
        sdmmc_host_deinit();
        return false;
    }
    std::memcpy(name, card.cid.name, 5);
    name[5] = '\0';
    *bytes = static_cast<uint64_t>(card.csd.capacity) * card.csd.sector_size;
    sdmmc_host_deinit();
    return true;
}

bool write_bin(const char *path, const uint8_t *data, size_t length) {
    FILE *file = std::fopen(path, "wb");
    if (file == nullptr) {
        std::printf("SD_WRITE open %s errno %d\n", path, errno);
        std::fflush(stdout);
        return false;
    }
    const size_t wrote = std::fwrite(data, 1, length, file);
    const int closed = std::fclose(file);
    if (wrote != length || closed != 0) {
        std::printf("SD_WRITE short %s %u of %u errno %d\n", path, static_cast<unsigned>(wrote), static_cast<unsigned>(length), errno);
        std::fflush(stdout);
        return false;
    }
    return true;
}


constexpr time_t kClockStart = 1796083200;  // 2026-12-01 00:00:00 UTC

void clock_start() {
    time_t saved = kClockStart;
    if (nvs_flash_init() == ESP_OK) {
        nvs_handle_t handle = 0;
        if (nvs_open("cam", NVS_READWRITE, &handle) == ESP_OK) {
            uint32_t stored = 0;
            if (nvs_get_u32(handle, "clock", &stored) == ESP_OK && stored > static_cast<uint32_t>(kClockStart)) {
                saved = static_cast<time_t>(stored);
            }
            nvs_close(handle);
        }
    }
    timeval now = {};
    gettimeofday(&now, nullptr);
    time_t use = saved;
    if (now.tv_sec > use) {
        use = now.tv_sec;
    }
    if (use < kClockStart) {
        use = kClockStart;
    }
    timeval set = {};
    set.tv_sec = use;
    settimeofday(&set, nullptr);
    std::printf("CLOCK %lld\n", static_cast<long long>(use));
    std::fflush(stdout);
}

void clock_save() {
    timeval now = {};
    gettimeofday(&now, nullptr);
    if (now.tv_sec < kClockStart || nvs_flash_init() != ESP_OK) {
        return;
    }
    nvs_handle_t handle = 0;
    if (nvs_open("cam", NVS_READWRITE, &handle) != ESP_OK) {
        return;
    }
    nvs_set_u32(handle, "clock", static_cast<uint32_t>(now.tv_sec));
    nvs_commit(handle);
    nvs_close(handle);
}

uint32_t next_shot() {
    esp_err_t nvs = nvs_flash_init();
    if (nvs == ESP_ERR_NVS_NO_FREE_PAGES || nvs == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        return 0;
    }
    if (nvs != ESP_OK) {
        return 0;
    }
    nvs_handle_t handle = 0;
    if (nvs_open("cam", NVS_READWRITE, &handle) != ESP_OK) {
        return 0;
    }
    uint32_t shot = 0;
    nvs_get_u32(handle, "shot", &shot);
    shot += 1;
    if (nvs_set_u32(handle, "shot", shot) != ESP_OK || nvs_commit(handle) != ESP_OK) {
        nvs_close(handle);
        return 0;
    }
    nvs_close(handle);
    return shot;
}

bool mount_sd(gpio_num_t clk, gpio_num_t cmd, gpio_num_t d0, sdmmc_card_t **card) {
    sdmmc_host_t host = SDMMC_HOST_DEFAULT();
    host.flags = SDMMC_HOST_FLAG_1BIT;
    host.max_freq_khz = SDMMC_FREQ_DEFAULT;
    sdmmc_slot_config_t slot = SDMMC_SLOT_CONFIG_DEFAULT();
    slot.width = 1;
    slot.clk = clk;
    slot.cmd = cmd;
    slot.d0 = d0;
    slot.flags |= SDMMC_SLOT_FLAG_INTERNAL_PULLUP;
    esp_vfs_fat_sdmmc_mount_config_t mount_config = {};
    mount_config.format_if_mount_failed = false;
    mount_config.max_files = 4;
    mount_config.allocation_unit_size = 16 * 1024;
    const esp_err_t err = esp_vfs_fat_sdmmc_mount("/sdcard", &host, &slot, &mount_config, card);
    std::printf("SD mount clk %d cmd %d %s\n", static_cast<int>(clk), static_cast<int>(cmd), esp_err_to_name(err));
    std::fflush(stdout);
    return err == ESP_OK;
}

bool encode_heatmap(uint8_t *out, size_t out_cap, size_t *out_len) {
    float low = g_depth[0];
    float high = g_depth[0];
    for (int index = 0; index < kInW * kInH; ++index) {
        const float value = g_depth[index];
        if (value < low) {
            low = value;
        }
        if (value > high) {
            high = value;
        }
    }
    const float span = high > low ? high - low : 1.0f;
    uint8_t *rgb = static_cast<uint8_t *>(psram_alloc(static_cast<size_t>(kInW * kInH * 3)));
    if (rgb == nullptr) {
        return false;
    }
    for (int index = 0; index < kInW * kInH; ++index) {
        int level = static_cast<int>((g_depth[index] - low) / span * 255.0f + 0.5f);
        if (level < 0) {
            level = 0;
        }
        if (level > 255) {
            level = 255;
        }
        uint8_t red = 0;
        uint8_t green = 0;
        uint8_t blue = 0;
        if (level < 128) {
            green = static_cast<uint8_t>(level * 2);
            blue = static_cast<uint8_t>(255 - level * 2);
        } else {
            red = static_cast<uint8_t>((level - 128) * 2);
            green = static_cast<uint8_t>(255 - (level - 128) * 2);
        }
        rgb[index * 3] = red;
        rgb[index * 3 + 1] = green;
        rgb[index * 3 + 2] = blue;
    }
    jpeg_enc_config_t cfg = DEFAULT_JPEG_ENC_CONFIG();
    cfg.width = kInW;
    cfg.height = kInH;
    cfg.src_type = JPEG_PIXEL_FORMAT_RGB888;
    cfg.subsampling = JPEG_SUBSAMPLE_420;
    cfg.quality = 70;
    cfg.task_enable = false;
    jpeg_enc_handle_t enc = nullptr;
    bool ok = false;
    if (jpeg_enc_open(&cfg, &enc) == JPEG_ERR_OK && enc != nullptr) {
        int wrote = 0;
        const jpeg_error_t ret = jpeg_enc_process(
            enc, rgb, kInW * kInH * 3, out, static_cast<int>(out_cap), &wrote);
        ok = ret >= JPEG_ERR_OK && wrote > 4 && out[0] == 0xff && out[1] == 0xd8;
        if (ok) {
            *out_len = static_cast<size_t>(wrote);
        }
        jpeg_enc_close(enc);
    }
    heap_caps_free(rgb);
    return ok;
}

bool append_json(char *buf, size_t cap, size_t *used, const char *fmt, ...) {
    if (*used >= cap) {
        return false;
    }
    va_list args;
    va_start(args, fmt);
    const int wrote = std::vsnprintf(buf + *used, cap - *used, fmt, args);
    va_end(args);
    if (wrote < 0 || static_cast<size_t>(wrote) >= cap - *used) {
        return false;
    }
    *used += static_cast<size_t>(wrote);
    return true;
}

void shot_name(char *path, size_t cap, uint32_t shot, const char *suffix) {
    // FatFS long names are off, so each file has to be an 8.3 name.
    // photo.jpg -> P0006.JPG, heatmap.jpg -> H0006.JPG, weave.jpg -> W0006.JPG, log.json -> L0006.TXT
    char kind = 'P';
    const char *ext = "JPG";
    if (std::strcmp(suffix, "heatmap.jpg") == 0) {
        kind = 'H';
    } else if (std::strcmp(suffix, "weave.jpg") == 0) {
        kind = 'W';
    } else if (std::strcmp(suffix, "log.json") == 0) {
        kind = 'L';
        ext = "TXT";
    }
    std::snprintf(path, cap, "/sdcard/shots/%c%04u.%s", kind, static_cast<unsigned>(shot == 0 ? 0 : shot), ext);
}

bool write_shot_log() {
    constexpr size_t cap = 48 * 1024;
    char *json = static_cast<char *>(psram_alloc(cap));
    if (json == nullptr) {
        return false;
    }
    size_t used = 0;
    bool ok = append_json(
        json,
        cap,
        &used,
        "{\n"
        "  \"shot\": %u,\n"
        "  \"resolution\": \"%s\",\n"
        "  \"photo_w\": %d,\n"
        "  \"photo_h\": %d,\n"
        "  \"crop_w\": %d,\n"
        "  \"crop_h\": %d,\n"
        "  \"depth_w\": %d,\n"
        "  \"depth_h\": %d,\n"
        "  \"weave_w\": %d,\n"
        "  \"weave_h\": %d,\n"
        "  \"jpeg_quality\": %d,\n"
        "  \"vflip\": true,\n"
        "  \"decode_mode\": \"%s\",\n"
        "  \"photo_bytes\": %u,\n"
        "  \"weave_bytes\": %u,\n"
        "  \"depth_min\": %.6f,\n"
        "  \"depth_max\": %.6f,\n"
        "  \"depth_mean\": %.6f,\n"
        "  \"decoded\": %s,\n"
        "  \"inferred\": %s,\n"
        "  \"woven\": %s,\n"
        "  \"ip\": \"%s\",\n"
        "  \"wifi_joined\": %s,\n"
        "  \"ping_ok\": %s,\n"
        "  \"push_ok\": %s,\n"
        "  \"sd_photo\": %s,\n"
        "  \"sd_heatmap\": %s,\n"
        "  \"sd_weave\": %s,\n"
        "  \"timings_us\": {\n"
        "    \"boot\": %lld,\n"
        "    \"buffers\": %lld,\n"
        "    \"model\": %lld,\n"
        "    \"camera_init\": %lld,\n"
        "    \"warm_frame\": %lld,\n"
        "    \"photo\": %lld,\n"
        "    \"decode\": %lld,\n"
        "    \"quantize\": %lld,\n"
        "    \"predict\": %lld,\n"
        "    \"lift\": %lld,\n"
        "    \"infer\": %lld,\n"
        "    \"shape\": %lld,\n"
        "    \"weave\": %lld,\n"
        "    \"weave_wall\": %lld,\n"
        "    \"weave_render\": %lld,\n"
        "    \"weave_jpeg\": %lld,\n"
        "    \"weave_crc\": %lld,\n"
        "    \"weave_yield\": %lld,\n"
        "    \"heatmap\": %lld,\n"
        "    \"sd_mount\": %lld,\n"
        "    \"write_photo\": %lld,\n"
        "    \"write_heatmap\": %lld,\n"
        "    \"write_weave\": %lld,\n"
        "    \"write_log\": %lld,\n"
        "    \"wifi\": %lld,\n"
        "    \"ping\": %lld,\n"
        "    \"http_listen\": %lld,\n"
        "    \"getm\": %lld,\n"
        "    \"go_fetch\": %lld,\n"
        "    \"player_restart_wait\": %lld,\n"
        "    \"pshg\": %lld,\n"
        "    \"push\": %lld\n"
        "  },\n"
        "  \"weave_pass_rows\": %d,\n"
        "  \"weave_passes\": [\n",
        static_cast<unsigned>(g_log.shot),
        g_log.slug,
        g_log.photo_w,
        g_log.photo_h,
        g_log.crop_w,
        g_log.crop_h,
        kInW,
        kInH,
        kScreenW,
        kScreenH,
        kJpegQuality,
        g_log.decode_mode,
        static_cast<unsigned>(g_log.photo_bytes),
        static_cast<unsigned>(g_log.weave_bytes),
        g_log.depth_min,
        g_log.depth_max,
        g_log.depth_mean,
        g_log.decoded ? "true" : "false",
        g_log.inferred ? "true" : "false",
        g_log.woven ? "true" : "false",
        g_log.ip,
        g_log.wifi_joined ? "true" : "false",
        g_log.ping_ok ? "true" : "false",
        g_log.push_ok ? "true" : "false",
        g_log.sd_photo ? "true" : "false",
        g_log.sd_heatmap ? "true" : "false",
        g_log.sd_weave ? "true" : "false",
        static_cast<long long>(g_log.boot_us),
        static_cast<long long>(g_log.buffers_us),
        static_cast<long long>(g_log.model_us),
        static_cast<long long>(g_log.camera_init_us),
        static_cast<long long>(g_log.warm_us),
        static_cast<long long>(g_log.photo_us),
        static_cast<long long>(g_log.decode_us),
        static_cast<long long>(g_log.quantize_us),
        static_cast<long long>(g_log.predict_us),
        static_cast<long long>(g_log.lift_us),
        static_cast<long long>(g_log.infer_us),
        static_cast<long long>(g_log.shape_us),
        static_cast<long long>(g_log.weave_us),
        static_cast<long long>(g_log.weave_wall_us),
        static_cast<long long>(g_log.render_us),
        static_cast<long long>(g_log.jpeg_us),
        static_cast<long long>(g_log.crc_us),
        static_cast<long long>(g_log.yield_us),
        static_cast<long long>(g_log.heatmap_us),
        static_cast<long long>(g_log.sd_mount_us),
        static_cast<long long>(g_log.write_photo_us),
        static_cast<long long>(g_log.write_heatmap_us),
        static_cast<long long>(g_log.write_weave_us),
        static_cast<long long>(g_log.write_log_us),
        static_cast<long long>(g_log.wifi_us),
        static_cast<long long>(g_log.ping_us),
        static_cast<long long>(g_log.http_us),
        static_cast<long long>(g_log.getm_us),
        static_cast<long long>(g_log.fetch_us),
        static_cast<long long>(g_log.restart_wait_us),
        static_cast<long long>(g_log.pshg_us),
        static_cast<long long>(g_log.push_us),
        g_band_rows);
    for (int band = 0; ok && band < g_band_count; ++band) {
        ok = append_json(
            json,
            cap,
            &used,
            "    {\"pass\": %d, \"weave_us\": %lld, \"jpeg_us\": %lld}%s\n",
            band,
            static_cast<long long>(g_band_weave_us[band]),
            static_cast<long long>(g_band_jpeg_us[band]),
            band + 1 < g_band_count ? "," : "");
    }
    ok = ok && append_json(json, cap, &used, "  ]\n}\n");
    char path[64];
    shot_name(path, sizeof(path), g_log.shot, "log.json");
    const int64_t started = esp_timer_get_time();
    const bool wrote = ok && write_bin(path, reinterpret_cast<const uint8_t *>(json), used);
    g_log.write_log_us = esp_timer_get_time() - started;
    heap_caps_free(json);
    g_log.sd_log = wrote;
    std::printf("SD_LOG %s %d bytes %u\n", path, wrote ? 1 : 0, static_cast<unsigned>(used));
    std::fflush(stdout);
    return wrote;
}

bool mount_shot_card(sdmmc_card_t **card) {
    const int64_t started = esp_timer_get_time();
    const bool mounted = mount_sd(GPIO_NUM_39, GPIO_NUM_38, GPIO_NUM_40, card) ||
        mount_sd(GPIO_NUM_38, GPIO_NUM_39, GPIO_NUM_40, card);
    g_log.sd_mount_us = esp_timer_get_time() - started;
    return mounted;
}

void store_shot() {
    sdmmc_card_t *card = nullptr;
    if (!mount_shot_card(&card)) {
        std::printf("SD_SKIP no fat mount, card left unchanged\n");
        std::fflush(stdout);
        return;
    }
    mkdir("/sdcard/shots", 0775);
    g_log.shot = next_shot();
    char path[64];
    shot_name(path, sizeof(path), g_log.shot, "photo.jpg");
    int64_t started = esp_timer_get_time();
    g_log.sd_photo = g_photo_len > 4 && write_bin(path, g_photo, g_photo_len);
    g_log.write_photo_us = esp_timer_get_time() - started;
    if (g_depth_ready && g_depth != nullptr) {
        constexpr size_t heat_cap = 64 * 1024;
        uint8_t *heat = static_cast<uint8_t *>(psram_alloc(heat_cap));
        size_t heat_len = 0;
        started = esp_timer_get_time();
        const bool encoded = heat != nullptr && encode_heatmap(heat, heat_cap, &heat_len);
        g_log.heatmap_us = esp_timer_get_time() - started;
        if (encoded) {
            shot_name(path, sizeof(path), g_log.shot, "heatmap.jpg");
            started = esp_timer_get_time();
            g_log.sd_heatmap = write_bin(path, heat, heat_len);
            g_log.write_heatmap_us = esp_timer_get_time() - started;
        }
        heap_caps_free(heat);
    }
    if (g_jpeg_len > 4 && g_jpeg_out != nullptr) {
        shot_name(path, sizeof(path), g_log.shot, "weave.jpg");
        started = esp_timer_get_time();
        g_log.sd_weave = write_bin(path, g_jpeg_out, g_jpeg_len);
        g_log.write_weave_us = esp_timer_get_time() - started;
    }
    write_shot_log();
    // Rewrite once so the log includes the time spent writing the log.
    write_shot_log();
    std::printf(
        "SD_SHOT %u photo %d heatmap %d weave %d log %d\n",
        static_cast<unsigned>(g_log.shot),
        g_log.sd_photo ? 1 : 0,
        g_log.sd_heatmap ? 1 : 0,
        g_log.sd_weave ? 1 : 0,
        g_log.sd_log ? 1 : 0);
    std::fflush(stdout);
    g_sd_ready = true;
    esp_vfs_fat_sdcard_unmount("/sdcard", card);
    clock_save();
}

void store_log_again() {
    sdmmc_card_t *card = nullptr;
    const int64_t first_mount_us = g_log.sd_mount_us;
    if (!g_sd_ready) {
        if (!mount_shot_card(&card)) {
            return;
        }
        mkdir("/sdcard/shots", 0775);
        if (g_log.shot == 0) {
            g_log.shot = next_shot();
        }
        g_sd_ready = true;
    } else if (!mount_shot_card(&card)) {
        return;
    } else {
        g_log.sd_mount_us = first_mount_us;
    }
    write_shot_log();
    write_shot_log();
    esp_vfs_fat_sdcard_unmount("/sdcard", card);
    clock_save();
}


}  // namespace godepth
