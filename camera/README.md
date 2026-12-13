# GoDepthV2 Camera Firmware

This ESP-IDF project runs `weights/godepth-v2.espdl` (GoDepthV2 INT8, 1.77 MB) on an ESP32-S3-CAM board with 8 MB of octal PSRAM and 16 MB of flash.

## Configuration

1. Copy `main/wifi_config.h.example` to `main/wifi_config.h` and enter your local Wi-Fi SSID, passphrase, and receiver host address. `main/wifi_config.h` is listed in `.gitignore` and must stay untracked.
2. Ensure ESP-IDF v5.x is active in your shell (`idf.py --version`). Component dependencies (`espressif/esp-dl >= 3.3.11` and `espressif/esp32-camera 2.0.15`) are fetched automatically at configure time via `main/idf_component.yml`.

## Build

```bash
idf.py set-target esp32s3
idf.py build
```

The firmware embeds `../weights/godepth-v2.espdl` directly from the repository weights directory during the CMake build.
