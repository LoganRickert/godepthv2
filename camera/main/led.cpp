// Status LED control (plain GPIO and WS2812 over RMT) and deep-sleep shutdown.

#include "pipeline.h"

#include <cstdio>

#include "driver/gpio.h"
#include "driver/rmt_tx.h"
#include "esp_rom_sys.h"
#include "esp_sleep.h"
#include "soc/gpio_struct.h"

namespace godepth {

constexpr gpio_num_t kPlainLed = GPIO_NUM_2;
constexpr gpio_num_t kRgbLed = GPIO_NUM_48;
// WS2812 red at full scale is blinding. 4 is a dim done light.
constexpr uint8_t kDoneRed = 4;
constexpr uint8_t kBlinkLevel = 8;

rmt_channel_handle_t g_led_chan = nullptr;
rmt_encoder_handle_t g_led_encoder = nullptr;
bool g_led_rmt = false;

void led_prepare() {
    gpio_set_direction(kPlainLed, GPIO_MODE_OUTPUT);
    if (!g_led_rmt) {
        gpio_set_direction(kRgbLed, GPIO_MODE_OUTPUT);
        gpio_set_drive_capability(kRgbLed, GPIO_DRIVE_CAP_3);
    }
}

bool led_rmt_start() {
    if (g_led_rmt) {
        return true;
    }
    rmt_tx_channel_config_t tx = {};
    tx.clk_src = RMT_CLK_SRC_DEFAULT;
    tx.gpio_num = kRgbLed;
    tx.mem_block_symbols = 64;
    tx.resolution_hz = 10000000;
    tx.trans_queue_depth = 1;
    if (rmt_new_tx_channel(&tx, &g_led_chan) != ESP_OK) {
        return false;
    }
    rmt_bytes_encoder_config_t bytes = {};
    bytes.bit0.level0 = 1;
    bytes.bit0.duration0 = 3;
    bytes.bit0.level1 = 0;
    bytes.bit0.duration1 = 9;
    bytes.bit1.level0 = 1;
    bytes.bit1.duration0 = 9;
    bytes.bit1.level1 = 0;
    bytes.bit1.duration1 = 3;
    bytes.flags.msb_first = 1;
    if (rmt_new_bytes_encoder(&bytes, &g_led_encoder) != ESP_OK) {
        rmt_del_channel(g_led_chan);
        g_led_chan = nullptr;
        return false;
    }
    if (rmt_enable(g_led_chan) != ESP_OK) {
        rmt_del_encoder(g_led_encoder);
        rmt_del_channel(g_led_chan);
        g_led_encoder = nullptr;
        g_led_chan = nullptr;
        return false;
    }
    g_led_rmt = true;
    return true;
}

void led_rmt_stop() {
    if (!g_led_rmt) {
        return;
    }
    rmt_disable(g_led_chan);
    rmt_del_encoder(g_led_encoder);
    rmt_del_channel(g_led_chan);
    g_led_encoder = nullptr;
    g_led_chan = nullptr;
    g_led_rmt = false;
}

void ws2812(uint8_t red, uint8_t green, uint8_t blue) {
    const uint8_t grb[3] = {green, red, blue};
    if (led_rmt_start()) {
        rmt_transmit_config_t tx = {};
        if (rmt_transmit(g_led_chan, g_led_encoder, grb, sizeof(grb), &tx) == ESP_OK) {
            // timeout is milliseconds. The driver converts that to ticks.
            rmt_tx_wait_all_done(g_led_chan, 50);
        }
    }
    esp_rom_delay_us(80);
}

void led_release() {
    gpio_deep_sleep_hold_dis();
    gpio_hold_dis(kRgbLed);
    gpio_hold_dis(kPlainLed);
}

void led_show(bool plain, uint8_t red, uint8_t green, uint8_t blue) {
    led_release();
    led_prepare();
    gpio_set_level(kPlainLed, plain ? 1 : 0);
    ws2812(red, green, blue);
}

void blink_shutter() {
    for (int flash = 0; flash < 2; ++flash) {
        led_show(true, 0, 0, 0);
        vTaskDelay(pdMS_TO_TICKS(60));
        led_show(false, 0, 0, 0);
        vTaskDelay(pdMS_TO_TICKS(60));
    }
}

void blink_wifi_down() {
    for (int flash = 0; flash < 8; ++flash) {
        led_show(true, kBlinkLevel, 0, 0);
        vTaskDelay(pdMS_TO_TICKS(160));
        led_show(false, 0, 0, 0);
        vTaskDelay(pdMS_TO_TICKS(160));
    }
}


void power_down() {
    led_show(false, kDoneRed, 0, 0);
    led_rmt_stop();
    led_prepare();
    gpio_set_level(kRgbLed, 0);
    gpio_set_level(kPlainLed, 0);
    gpio_hold_en(kRgbLed);
    gpio_hold_en(kPlainLed);
    gpio_deep_sleep_hold_en();
    std::printf("SLEEP reset starts another photo\n");
    std::fflush(stdout);
    esp_deep_sleep_start();
}


}  // namespace godepth
