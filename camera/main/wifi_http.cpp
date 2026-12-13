// Wi-Fi STA connection, ICMP ping check, HTTP capture server, and display push.

#include "pipeline.h"

#include <cerrno>
#include <cstdio>
#include <cstring>

#include "esp_event.h"
#include "esp_heap_caps.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/event_groups.h"
#include "lwip/inet.h"
#include "lwip/ip4_addr.h"
#include "lwip/sockets.h"
#include "nvs_flash.h"
#include "ping/ping_sock.h"

namespace godepth {

namespace {

SemaphoreHandle_t g_ping_done = nullptr;
volatile uint32_t g_ping_replies = 0;

char g_sta_ip[16] = {};
EventGroupHandle_t g_wifi = nullptr;
int g_wifi_retries = 0;
int g_listen_sock = -1;
volatile int g_http_hits = 0;
int g_command_rid = 0;

constexpr char kCaptureName[] = "capture.jpg";

void on_wifi(void *, esp_event_base_t base, int32_t id, void *data) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
        return;
    }
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        const auto *event = static_cast<wifi_event_sta_disconnected_t *>(data);
        std::printf("WIFI disconnect reason %d\n", event->reason);
        std::fflush(stdout);
        if (g_wifi_retries < 8) {
            g_wifi_retries += 1;
            esp_wifi_connect();
        } else {
            xEventGroupSetBits(g_wifi, kWifiFail);
        }
        return;
    }
    if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        const auto *event = static_cast<ip_event_got_ip_t *>(data);
        std::snprintf(g_sta_ip, sizeof(g_sta_ip), IPSTR, IP2STR(&event->ip_info.ip));
        std::printf("WIFI ip %s\n", g_sta_ip);
        std::fflush(stdout);
        xEventGroupSetBits(g_wifi, kWifiOk);
    }
}

bool is_capture_path(const char *path) {
    const char *name = path;
    const char *slash = std::strrchr(path, '/');
    if (slash != nullptr) {
        name = slash + 1;
    }
    return std::strcmp(name, kCaptureName) == 0;
}

bool send_all(int sock, const void *data, size_t length) {
    const auto *bytes = static_cast<const uint8_t *>(data);
    size_t sent = 0;
    while (sent < length) {
        const int wrote = send(sock, bytes + sent, length - sent, 0);
        if (wrote <= 0) {
            return false;
        }
        sent += static_cast<size_t>(wrote);
    }
    return true;
}

void serve_client(int client) {
    timeval budget = {};
    budget.tv_sec = 8;
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &budget, sizeof(budget));
    budget.tv_sec = 20;
    setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &budget, sizeof(budget));
    char request[1024];
    size_t got = 0;
    while (got + 1 < sizeof(request)) {
        const int read = recv(client, request + got, sizeof(request) - 1 - got, 0);
        if (read <= 0) {
            break;
        }
        got += static_cast<size_t>(read);
        request[got] = '\0';
        if (std::strstr(request, "\r\n\r\n") != nullptr) {
            break;
        }
    }
    char method[8] = {};
    char path[96] = {};
    if (std::sscanf(request, "%7s %95s", method, path) != 2 || std::strcmp(method, "GET") != 0) {
        const char *missing = "HTTP/1.0 400 Bad Request\r\nConnection: close\r\n\r\n";
        send_all(client, missing, std::strlen(missing));
        return;
    }
    if (!is_capture_path(path)) {
        const char *missing = "HTTP/1.0 404 Not Found\r\nConnection: close\r\n\r\n";
        send_all(client, missing, std::strlen(missing));
        std::printf("HTTP_MISS %s\n", path);
        std::fflush(stdout);
        return;
    }
    const uint8_t *body = g_jpeg_out;
    const size_t length = g_jpeg_len;
    char header[160];
    const int header_len = std::snprintf(
        header,
        sizeof(header),
        "HTTP/1.0 200 OK\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\nConnection: close\r\n\r\n",
        static_cast<unsigned>(length));
    if (header_len <= 0 || body == nullptr || !send_all(client, header, static_cast<size_t>(header_len)) ||
        (length > 0 && !send_all(client, body, length))) {
        std::printf("HTTP_FAIL %s\n", kCaptureName);
        std::fflush(stdout);
        return;
    }
    g_http_hits += 1;
    std::printf("HTTP_SERVE %s %u\n", kCaptureName, static_cast<unsigned>(length));
    std::fflush(stdout);
}

void http_task(void *) {
    for (;;) {
        sockaddr_in from = {};
        socklen_t from_len = sizeof(from);
        const int client = accept(g_listen_sock, reinterpret_cast<sockaddr *>(&from), &from_len);
        if (client < 0) {
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        serve_client(client);
        close(client);
    }
}

bool go_transact(const char *cmd, char *reply, size_t reply_cap) {
    g_command_rid += 1;
    char frame[192];
    const int wrote = std::snprintf(frame, sizeof(frame), "\x07{\"cmd\":\"%s\",\"rid\":%d}\r", cmd, g_command_rid);
    if (wrote <= 0 || wrote >= static_cast<int>(sizeof(frame))) {
        return false;
    }
    const int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock < 0) {
        std::printf("TCP_FAIL socket errno %d\n", errno);
        std::fflush(stdout);
        return false;
    }
    timeval budget = {};
    budget.tv_sec = 8;
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &budget, sizeof(budget));
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &budget, sizeof(budget));
    sockaddr_in dest = {};
    dest.sin_family = AF_INET;
    dest.sin_port = htons(kGoPort);
    inet_pton(AF_INET, GODEPTH_DISPLAY_HOST, &dest.sin_addr);
    if (connect(sock, reinterpret_cast<sockaddr *>(&dest), sizeof(dest)) != 0) {
        std::printf("TCP_FAIL connect errno %d\n", errno);
        std::fflush(stdout);
        close(sock);
        return false;
    }
    if (!send_all(sock, frame, static_cast<size_t>(wrote))) {
        close(sock);
        return false;
    }
    size_t got = 0;
    while (reply_cap > 0 && got + 1 < reply_cap) {
        char byte = 0;
        const int read = recv(sock, &byte, 1, 0);
        if (read <= 0) {
            break;
        }
        if (byte == '\r' || byte == '\n') {
            break;
        }
        if (byte == 0x07) {
            continue;
        }
        reply[got++] = byte;
    }
    if (reply_cap > 0) {
        reply[got] = '\0';
    }
    close(sock);
    return got > 0;
}

bool wait_hit(int previous, int timeout_ms) {
    const int64_t deadline = esp_timer_get_time() + static_cast<int64_t>(timeout_ms) * 1000;
    while (esp_timer_get_time() < deadline) {
        if (g_http_hits != previous) {
            return true;
        }
        vTaskDelay(pdMS_TO_TICKS(50));
    }
    return false;
}

bool wait_pshg(int timeout_ms) {
    const int64_t deadline = esp_timer_get_time() + static_cast<int64_t>(timeout_ms) * 1000;
    while (esp_timer_get_time() < deadline) {
        char reply[256] = {};
        if (go_transact("PSHG", reply, sizeof(reply)) && std::strstr(reply, "\"ack\":0") != nullptr) {
            std::printf("PSHG %s\n", reply);
            std::fflush(stdout);
            return true;
        }
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
    return false;
}

bool join_wifi() {
    esp_err_t nvs = nvs_flash_init();
    if (nvs == ESP_ERR_NVS_NO_FREE_PAGES || nvs == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        if (nvs_flash_erase() != ESP_OK) {
            std::printf("WIFI_FAIL nvs erase\n");
            std::fflush(stdout);
            return false;
        }
        nvs = nvs_flash_init();
    }
    if (nvs != ESP_OK) {
        std::printf("WIFI_FAIL nvs %s\n", esp_err_to_name(nvs));
        std::fflush(stdout);
        return false;
    }
    g_wifi = xEventGroupCreate();
    if (g_wifi == nullptr || esp_netif_init() != ESP_OK || esp_event_loop_create_default() != ESP_OK) {
        std::printf("WIFI_FAIL netif\n");
        std::fflush(stdout);
        return false;
    }
    esp_netif_create_default_wifi_sta();
    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    const esp_err_t wifi_init = esp_wifi_init(&init);
    if (wifi_init != ESP_OK) {
        std::printf(
            "WIFI_FAIL init %s internal_free %u internal_largest %u\n",
            esp_err_to_name(wifi_init),
            static_cast<unsigned>(heap_caps_get_free_size(MALLOC_CAP_INTERNAL)),
            static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL)));
        std::fflush(stdout);
        return false;
    }
    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &on_wifi, nullptr);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &on_wifi, nullptr);
    wifi_config_t config = {};
    std::snprintf(reinterpret_cast<char *>(config.sta.ssid), sizeof(config.sta.ssid), "%s", GODEPTH_WIFI_SSID);
    std::snprintf(reinterpret_cast<char *>(config.sta.password), sizeof(config.sta.password), "%s", GODEPTH_WIFI_PASS);
    config.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    config.sta.sae_pwe_h2e = WPA3_SAE_PWE_BOTH;
    if (esp_wifi_set_mode(WIFI_MODE_STA) != ESP_OK || esp_wifi_set_config(WIFI_IF_STA, &config) != ESP_OK ||
        esp_wifi_start() != ESP_OK) {
        std::printf("WIFI_FAIL start\n");
        std::fflush(stdout);
        return false;
    }
    esp_wifi_set_ps(WIFI_PS_NONE);
    const EventBits_t bits = xEventGroupWaitBits(g_wifi, kWifiOk | kWifiFail, pdFALSE, pdFALSE, pdMS_TO_TICKS(25000));
    if ((bits & kWifiOk) == 0 || g_sta_ip[0] == '\0') {
        std::printf("WIFI_FAIL\n");
        std::fflush(stdout);
        return false;
    }
    std::printf("WIFI_OK %s\n", g_sta_ip);
    std::fflush(stdout);
    g_wifi_joined = true;
    return true;
}

bool open_http() {
    g_listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (g_listen_sock < 0) {
        std::printf("HTTP_FAIL socket errno %d\n", errno);
        std::fflush(stdout);
        return false;
    }
    const int reuse = 1;
    setsockopt(g_listen_sock, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in local = {};
    local.sin_family = AF_INET;
    local.sin_port = htons(kHttpPort);
    local.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(g_listen_sock, reinterpret_cast<sockaddr *>(&local), sizeof(local)) != 0 || listen(g_listen_sock, 2) != 0) {
        std::printf("HTTP_FAIL listen errno %d\n", errno);
        std::fflush(stdout);
        close(g_listen_sock);
        g_listen_sock = -1;
        return false;
    }
    if (xTaskCreatePinnedToCore(http_task, "http", 10240, nullptr, 5, nullptr, 0) != pdPASS) {
        std::printf("HTTP_FAIL task\n");
        std::fflush(stdout);
        return false;
    }
    std::printf("HTTP_LISTEN %d\n", kHttpPort);
    std::fflush(stdout);
    return true;
}

void on_ping_success(esp_ping_handle_t handle, void *) {
    uint32_t elapsed = 0;
    esp_ping_get_profile(handle, ESP_PING_PROF_TIMEGAP, &elapsed, sizeof(elapsed));
    g_ping_replies += 1;
    std::printf("PING reply time %u ms\n", static_cast<unsigned>(elapsed));
    std::fflush(stdout);
}

void on_ping_timeout(esp_ping_handle_t, void *) {
    std::printf("PING timeout\n");
    std::fflush(stdout);
}

void on_ping_end(esp_ping_handle_t, void *) {
    if (g_ping_done != nullptr) {
        xSemaphoreGive(g_ping_done);
    }
}

bool ping_once() {
    ip4_addr_t addr = {};
    if (!ip4addr_aton(GODEPTH_DISPLAY_HOST, &addr)) {
        std::printf("PING_FAIL address %s\n", GODEPTH_DISPLAY_HOST);
        std::fflush(stdout);
        return false;
    }
    g_ping_replies = 0;
    g_ping_done = xSemaphoreCreateBinary();
    if (g_ping_done == nullptr) {
        std::printf("PING_FAIL semaphore\n");
        std::fflush(stdout);
        return false;
    }
    esp_ping_config_t config = {};
    config.count = 3;
    config.interval_ms = 400;
    config.timeout_ms = 1000;
    config.data_size = 32;
    config.ttl = 64;
    config.task_stack_size = 4096;
    config.task_prio = 2;
    ip_addr_copy_from_ip4(config.target_addr, addr);
    esp_ping_callbacks_t callbacks = {};
    callbacks.on_ping_success = on_ping_success;
    callbacks.on_ping_timeout = on_ping_timeout;
    callbacks.on_ping_end = on_ping_end;
    esp_ping_handle_t handle = nullptr;
    if (esp_ping_new_session(&config, &callbacks, &handle) != ESP_OK || esp_ping_start(handle) != ESP_OK) {
        std::printf("PING_FAIL start\n");
        std::fflush(stdout);
        vSemaphoreDelete(g_ping_done);
        g_ping_done = nullptr;
        return false;
    }
    const bool finished = xSemaphoreTake(g_ping_done, pdMS_TO_TICKS(6000)) == pdTRUE;
    esp_ping_stop(handle);
    esp_ping_delete_session(handle);
    vSemaphoreDelete(g_ping_done);
    g_ping_done = nullptr;
    if (!finished) {
        std::printf("PING_FAIL wait\n");
        std::fflush(stdout);
        return false;
    }
    return g_ping_replies > 0;
}

bool ping_go() {
    std::printf("PING_START %s\n", GODEPTH_DISPLAY_HOST);
    std::fflush(stdout);
    for (int attempt = 0; attempt < 3; ++attempt) {
        if (ping_once()) {
            std::printf("PING_OK %s replies %u\n", GODEPTH_DISPLAY_HOST, static_cast<unsigned>(g_ping_replies));
            std::fflush(stdout);
            return true;
        }
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
    std::printf("PING_FAIL %s is not answering\n", GODEPTH_DISPLAY_HOST);
    std::fflush(stdout);
    return false;
}


}  // namespace

bool publish_capture() {
    const int64_t push_started = esp_timer_get_time();
    print_mem("before_wifi");
    int64_t step = esp_timer_get_time();
    const bool joined = join_wifi();
    g_log.wifi_us = esp_timer_get_time() - step;
    g_log.wifi_joined = joined;
    std::snprintf(g_log.ip, sizeof(g_log.ip), "%s", g_sta_ip);
    if (!joined) {
        g_log.push_us = esp_timer_get_time() - push_started;
        return false;
    }
    step = esp_timer_get_time();
    g_log.ping_ok = ping_go();
    g_log.ping_us = esp_timer_get_time() - step;
    if (!g_log.ping_ok) {
        g_log.push_us = esp_timer_get_time() - push_started;
        return false;
    }
    step = esp_timer_get_time();
    const bool listening = open_http();
    g_log.http_us = esp_timer_get_time() - step;
    if (!listening) {
        g_log.push_us = esp_timer_get_time() - push_started;
        return false;
    }
    const int before = g_http_hits;
    char url[80];
    char cmd[128];
    char reply[256] = {};
    std::snprintf(url, sizeof(url), "http://%s:%d/%s", g_sta_ip, kHttpPort, kCaptureName);
    std::snprintf(cmd, sizeof(cmd), "GETM%s", url);
    std::printf("GETM_URL %s\n", url);
    std::fflush(stdout);
    step = esp_timer_get_time();
    const bool accepted = go_transact(cmd, reply, sizeof(reply)) && std::strstr(reply, "\"ack\":0") != nullptr;
    g_log.getm_us = esp_timer_get_time() - step;
    if (!accepted) {
        std::printf("GETM_FAIL %s %s\n", kCaptureName, reply);
        std::fflush(stdout);
        g_log.push_us = esp_timer_get_time() - push_started;
        return false;
    }
    std::printf("GETM_ACK %s %s\n", kCaptureName, reply);
    std::fflush(stdout);
    step = esp_timer_get_time();
    const bool fetched = wait_hit(before, 120000);
    g_log.fetch_us = esp_timer_get_time() - step;
    if (!fetched) {
        std::printf("HTTP_TIMEOUT %s\n", kCaptureName);
        std::fflush(stdout);
        g_log.push_us = esp_timer_get_time() - push_started;
        return false;
    }
    step = esp_timer_get_time();
    vTaskDelay(pdMS_TO_TICKS(15000));
    g_log.restart_wait_us = esp_timer_get_time() - step;
    step = esp_timer_get_time();
    const bool ready = wait_pshg(90000);
    g_log.pshg_us = esp_timer_get_time() - step;
    if (!ready) {
        std::printf("GO_NOT_READY %s\n", kCaptureName);
        std::fflush(stdout);
        g_log.push_us = esp_timer_get_time() - push_started;
        return false;
    }
    std::printf("GO_PUSH_DONE\n");
    std::fflush(stdout);
    g_log.push_ok = true;
    g_log.push_us = esp_timer_get_time() - push_started;
    return true;
}


}  // namespace godepth
