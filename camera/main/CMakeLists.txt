idf_build_get_property(component_targets __COMPONENT_TARGETS)
if ("___idf_espressif__esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
    idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
endif()
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)

idf_component_register(
    SRCS
        "main.cpp"
        "capture.cpp"
        "weave.cpp"
        "led.cpp"
        "profiler.cpp"
        "wifi_http.cpp"
        "sd_storage.cpp"
        "paint_fast.S"
    REQUIRES esp-dl esp32-camera esp_timer esp_psram heap freertos fatfs sdmmc vfs espressif__esp_new_jpeg esp_wifi esp_netif esp_event nvs_flash lwip esp_driver_gpio esp_driver_rmt esp_hw_support
)

target_add_aligned_binary_data(
    ${COMPONENT_LIB}
    "${CMAKE_CURRENT_LIST_DIR}/../../weights/godepth-v2.espdl"
    BINARY
    RENAME_TO go_depth_espdl
)
