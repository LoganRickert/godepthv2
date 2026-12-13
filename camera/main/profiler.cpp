// UART host-window harness and per-stage ESP-DL latency profiler.

#include "pipeline.h"

#include <cmath>
#include <cstdio>
#include <cstring>

#include "dl_define.hpp"
#include "driver/uart.h"
#include "esp_crc.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"

namespace godepth {

bool uart_read_exact(uint8_t *dest, size_t count, int timeout_ms) {
    size_t got = 0;
    const int64_t deadline = esp_timer_get_time() + static_cast<int64_t>(timeout_ms) * 1000;
    while (got < count && esp_timer_get_time() < deadline) {
        const int n = uart_read_bytes(UART_NUM_0, dest + got, count - got, pdMS_TO_TICKS(40));
        if (n > 0) {
            got += static_cast<size_t>(n);
        }
    }
    return got == count;
}

bool uart_read_line(char *dest, size_t cap, int timeout_ms) {
    size_t n = 0;
    const int64_t deadline = esp_timer_get_time() + static_cast<int64_t>(timeout_ms) * 1000;
    while (esp_timer_get_time() < deadline) {
        uint8_t byte = 0;
        const int got = uart_read_bytes(UART_NUM_0, &byte, 1, pdMS_TO_TICKS(40));
        if (got != 1) {
            continue;
        }
        if (byte == '\r') {
            continue;
        }
        if (byte == '\n') {
            dest[n] = '\0';
            return true;
        }
        if (n + 1 < cap) {
            dest[n++] = static_cast<char>(byte);
        }
    }
    dest[n < cap ? n : cap - 1] = '\0';
    return false;
}

int64_t median_of_five(int64_t samples[5]) {
    for (int i = 1; i < 5; ++i) {
        const int64_t value = samples[i];
        int slot = i;
        while (slot > 0 && samples[slot - 1] > value) {
            samples[slot] = samples[slot - 1];
            --slot;
        }
        samples[slot] = value;
    }
    return samples[2];
}

void print_module_profile(dl::Model *model) {
    const auto info = model->get_module_info();
    for (const auto &item : info) {
        if (item.first == "total") {
            continue;
        }
        std::printf(
            "MODULE %u %s %s\n",
            static_cast<unsigned>(item.second.latency),
            item.second.type.c_str(),
            item.first.c_str());
    }
    const auto total = info.find("total");
    if (total != info.end()) {
        std::printf("MODULE_TOTAL %u\n", static_cast<unsigned>(total->second.latency));
    }
    std::fflush(stdout);
}

void profile_mode(dl::Model *model, dl::TensorBase *model_input, dl::runtime_mode_t mode, const char *label) {
    // The forward reuses the input buffer, so each pass has to be quantized again.
    // The timer stays on model->run() only.
    if (!quantize_rgb(model_input)) {
        std::printf("FAIL profile quantize %s\n", label);
        std::fflush(stdout);
        return;
    }
    model->run(mode);
    vTaskDelay(1);
    int64_t samples[5];
    for (int index = 0; index < 5; ++index) {
        if (!quantize_rgb(model_input)) {
            std::printf("FAIL profile quantize %s\n", label);
            std::fflush(stdout);
            return;
        }
        const int64_t started = esp_timer_get_time();
        model->run(mode);
        samples[index] = esp_timer_get_time() - started;
        vTaskDelay(1);
    }
    int64_t ordered[5];
    for (int index = 0; index < 5; ++index) {
        ordered[index] = samples[index];
    }
    const int64_t median_us = median_of_five(ordered);
    dl::TensorBase *output = model->get_output("depth");
    if (output == nullptr) {
        output = model->get_output();
    }
    const int64_t lift_started = esp_timer_get_time();
    const bool lifted = output != nullptr && lift_depth(output);
    const int64_t lift_us = esp_timer_get_time() - lift_started;
    Stage stage;
    if (lifted) {
        depth_stats(stage);
    }
    std::printf(
        "PROFILE_RUN %s median_us %lld lift_us %lld lifted %d depth_min %.6f depth_max %.6f depth_mean %.6f samples %lld %lld %lld %lld %lld\n",
        label,
        static_cast<long long>(median_us),
        static_cast<long long>(lift_us),
        lifted ? 1 : 0,
        stage.depth_min,
        stage.depth_max,
        stage.depth_mean,
        static_cast<long long>(samples[0]),
        static_cast<long long>(samples[1]),
        static_cast<long long>(samples[2]),
        static_cast<long long>(samples[3]),
        static_cast<long long>(samples[4]));
    std::fflush(stdout);
}

void run_profile(dl::Model *model) {
    dl::TensorBase *model_input = model->get_inputs().begin()->second;
    const int64_t quant_started = esp_timer_get_time();
    if (!quantize_rgb(model_input)) {
        std::printf("FAIL profile quantize\n");
        std::fflush(stdout);
        return;
    }
    const int64_t quant_us = esp_timer_get_time() - quant_started;
    std::printf("PROFILE_QUANT %lld\n", static_cast<long long>(quant_us));
    std::fflush(stdout);
    // Time both modes before the per-module walk. That walk reloads the
    // flatbuffer map, and a lift taken after it is not the map model->run() wrote.
    profile_mode(model, model_input, dl::RUNTIME_MODE_SINGLE_CORE, "single");
    profile_mode(model, model_input, dl::RUNTIME_MODE_MULTI_CORE, "multi");
    if (!quantize_rgb(model_input)) {
        std::printf("FAIL profile quantize modules\n");
        std::fflush(stdout);
        return;
    }
    print_module_profile(model);
    std::printf("PROFILE_DONE\n");
    std::fflush(stdout);
}

void run_host_windows(dl::Model *model) {
    if (!uart_is_driver_installed(UART_NUM_0)) {
        uart_driver_install(UART_NUM_0, 4096, 0, 0, nullptr, 0);
    }
    uart_flush_input(UART_NUM_0);
    std::printf("HOST_READY\n");
    std::fflush(stdout);
    print_mem("host_ready");
    const size_t color_n = static_cast<size_t>(kInW) * static_cast<size_t>(kInH) * 3;
    char line[96];
    while (true) {
        if (!uart_read_line(line, sizeof(line), 180000)) {
            std::printf("FAIL host line\n");
            std::fflush(stdout);
            continue;
        }
        if (std::strcmp(line, "DONE") == 0) {
            std::printf("HOST_DONE\n");
            std::fflush(stdout);
            return;
        }
        if (std::strcmp(line, "PROFILE") == 0) {
            run_profile(model);
            continue;
        }
        char slug[32] = {};
        unsigned length = 0;
        if (std::sscanf(line, "WINDOW %31s %u", slug, &length) != 2 || length != color_n) {
            std::printf("FAIL host command %s\n", line);
            std::fflush(stdout);
            continue;
        }
        const int64_t recv_started = esp_timer_get_time();
        if (!uart_read_exact(g_color, color_n, 90000)) {
            std::printf("FAIL %s recv\n", slug);
            std::fflush(stdout);
            continue;
        }
        const int64_t recv_us = esp_timer_get_time() - recv_started;
        const uint32_t color_crc = esp_crc32_le(0, g_color, static_cast<uint32_t>(color_n));
        std::printf("HOST_GOT %s bytes %u crc %08x recv_us %lld\n", slug, length, static_cast<unsigned>(color_crc), static_cast<long long>(recv_us));
        std::fflush(stdout);
        print_mem("before_infer");
        dl::TensorBase *model_input = model->get_inputs().begin()->second;
        const CpuSnap mark = cpu_snap();
        const int64_t started = esp_timer_get_time();
        const int64_t quant_started = started;
        if (!quantize_rgb(model_input)) {
            std::printf("FAIL %s quantize\n", slug);
            std::fflush(stdout);
            continue;
        }
        const int64_t quant_us = esp_timer_get_time() - quant_started;
        const int64_t run_started = esp_timer_get_time();
        model->run();
        const int64_t run_us = esp_timer_get_time() - run_started;
        dl::TensorBase *output = model->get_output("depth");
        if (output == nullptr) {
            output = model->get_output();
        }
        const int64_t lift_started = esp_timer_get_time();
        const bool lifted = output != nullptr && lift_depth(output);
        const int64_t lift_us = esp_timer_get_time() - lift_started;
        const int64_t infer_us = esp_timer_get_time() - started;
        print_cpu("infer", mark);
        print_mem("inferred");
        if (!lifted) {
            std::printf("FAIL %s infer\n", slug);
            std::fflush(stdout);
            continue;
        }
        Stage stage;
        stage.slug = slug;
        depth_stats(stage);
        std::printf(
            "HOST_RESULT %s quant_us %lld run_us %lld lift_us %lld infer_us %lld depth_min %.6f depth_max %.6f depth_mean %.6f\n",
            slug,
            static_cast<long long>(quant_us),
            static_cast<long long>(run_us),
            static_cast<long long>(lift_us),
            static_cast<long long>(infer_us),
            stage.depth_min,
            stage.depth_max,
            stage.depth_mean);
        std::fflush(stdout);
        uint8_t *depth_u8 = static_cast<uint8_t *>(psram_alloc(kInW * kInH));
        if (depth_u8 == nullptr) {
            std::printf("FAIL %s depth_alloc\n", slug);
            std::fflush(stdout);
            continue;
        }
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
        send_blob("DEPTH", slug, depth_u8, kInW * kInH, "256 176");
        heap_caps_free(depth_u8);
        print_mem("released");
    }
}


}  // namespace godepth
