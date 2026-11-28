/*
 * WiFi CSI 鎺ユ敹绔浐浠讹紙V2锛歊X 鍋?AP锛? * ------------------------------------------------------------
 * 鏋舵瀯鍙樻洿鍘熷洜锛? *    V1 璁?TX 鍋?AP銆丷X 鍋?STA锛屽疄娴嬪彂鐜?RX 铏界劧鑳借繛涓?AP 骞舵嬁鍒?IP锛? *    浣嗗嚑涔庢敹涓嶅埌 TX 鍙戠殑 UDP 骞挎挱鍖咃紙25 绉掑彧鏈?2 甯э級銆? *    ESP32 鐨?SoftAP 瀵?鑷繁鍗忚鏍堝彂鍑虹殑骞挎挱鍖?杞彂涓嶅彲闈犮€? *
 *    V2 鏀规垚锛歊X 鍋?AP锛孴X 鍋?STA 鐩存帴鍗曟挱鍒扮綉鍏?192.168.4.1銆? *    鍗曟挱蹇呭畾閫佽揪锛屼粠鏍逛笂缁曞紑骞挎挱闂銆? *
 * 杈撳嚭锛圲ART0, 921600锛夛細
 *   BOOT,csi_rx_v2
 *   AP_READY,192.168.4.1,ch=6
 *   CSI_ON
 *   CSI,<rssi>,<len>,<hex>
 *   STAT,<count>,<rate>,<rssi>,<len>,<sta_num>
 *
 * 閫傞厤锛欵SP-IDF v5.5.x    鐩爣锛欵SP32-S3
 */

#include <string.h>
#include <stdio.h>
#include <stdarg.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esp_wifi.h"
#include "esp_wifi_types.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_netif_ip_addr.h"
#include "esp_idf_version.h"
#include "nvs_flash.h"

#include "driver/uart.h"

/* ==================== 鍙皟鍙傛暟 ==================== */
#define AP_SSID        "CSI_AP"
#define AP_PASSWORD    "12345678"
#define AP_CHANNEL     6
#define AP_MAX_CONN    4

#define UART_PORT      UART_NUM_0
#define UART_BAUD      921600

#define CSI_LINE_MAX   1200
#define STAT_PERIOD_MS 10000

/* 娴嬮€熷紑鍏筹細1 = 姝ｅ父杈撳嚭鍗佸叚杩涘埗甯э紱0 = 鍙鏁颁笉杈撳嚭锛堢敤鏉ユ祴鐪熷疄鎹曡幏涓婇檺锛? * 鑻ヨ涓?0 鍚?STAT 閲岀殑閫熺巼鏄庢樉涓婂崌锛岃鏄庣摱棰堝湪涓插彛杈撳嚭锛? * 鑻ヤ粛鏄?~54 Hz锛岃鏄庣摱棰堝湪 WiFi 椹卞姩/CSI 涓婃姤鐜妭銆?*/
#define CSI_UART_OUTPUT  1
/* ================================================== */

static volatile uint32_t s_csi_count = 0;
static volatile int      s_last_rssi = 0;
static volatile int      s_last_len  = 0;

/* ---------------- 涓插彛鐩村啓 ---------------- */
static void uart_line(const char *s)
{
    uart_write_bytes(UART_PORT, s, strlen(s));
    uart_write_bytes(UART_PORT, "\n", 1);
}

static void uart_linef(const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    uart_line(buf);
}

/* ---------------- CSI 鍥炶皟 ---------------- */
static void csi_rx_cb(void *ctx, wifi_csi_info_t *info)
{
    if (info == NULL || info->buf == NULL || info->len <= 0) {
        return;
    }

    /* v5.x 涓?rx_ctrl 鏄粨鏋勪綋锛屼笉鏄寚閽?*/
    int rssi = info->rx_ctrl.rssi;

    int n = info->len;
    if (n > 128) n = 128;   /* 只输出前 64 个子载波，串口压力降 3 倍 */

    s_csi_count++;
    s_last_rssi = rssi;
    s_last_len  = n;

#if CSI_UART_OUTPUT
    static char line[CSI_LINE_MAX];
    static const char hex[] = "0123456789abcdef";

    int p = 0;
    p += snprintf(line + p, sizeof(line) - p, "CSI,%d,%d,", rssi, n);

    for (int i = 0; i < n && p < (int)sizeof(line) - 3; i++) {
        uint8_t b = (uint8_t)info->buf[i];
        line[p++] = hex[b >> 4];
        line[p++] = hex[b & 0x0F];
    }
    line[p++] = '\n';

    uart_write_bytes(UART_PORT, line, p);
#endif
}

/* ---------------- WiFi 浜嬩欢 ---------------- */
static void wifi_evt_handler(void *arg, esp_event_base_t base,
                             int32_t id, void *data)
{
    if (base == WIFI_EVENT) {
        if (id == WIFI_EVENT_AP_START) {
            uart_line("AP_START");
        } else if (id == WIFI_EVENT_AP_STACONNECTED) {
            uart_line("STA_JOIN");
        } else if (id == WIFI_EVENT_AP_STADISCONNECTED) {
            uart_line("STA_LEAVE");
        }
    }
}

/* ---------------- 鐘舵€佷换鍔?---------------- */
static void stat_task(void *arg)
{
    uint32_t prev = 0;

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(STAT_PERIOD_MS));

        uint32_t now   = s_csi_count;
        uint32_t delta = now - prev;
        prev = now;

        wifi_sta_list_t sl = {0};
        esp_wifi_ap_get_sta_list(&sl);

        uart_linef("STAT,%u,%.1f,%d,%d,%d",
                   (unsigned)now,
                   (float)delta * 1000.0f / (float)STAT_PERIOD_MS,
                   s_last_rssi, s_last_len, (int)sl.num);
    }
}

/* ---------------- 涓诲嚱鏁?---------------- */
void app_main(void)
{
    /* 1. 涓插彛 */
    uart_config_t ucfg = {
        .baud_rate  = UART_BAUD,
        .data_bits  = UART_DATA_8_BITS,
        .parity     = UART_PARITY_DISABLE,
        .stop_bits  = UART_STOP_BITS_1,
        .flow_ctrl  = UART_HW_FLOWCTRL_DISABLE,
        .source_clk = UART_SCLK_DEFAULT,
    };
    ESP_ERROR_CHECK(uart_driver_install(UART_PORT, 16384, 16384, 0, NULL, 0));
    ESP_ERROR_CHECK(uart_param_config(UART_PORT, &ucfg));
    ESP_ERROR_CHECK(uart_set_pin(UART_PORT,
                                 UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE,
                                 UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));

    /* 2. 鍏虫棩蹇楋紝閬垮厤鎶覆鍙?*/
    esp_log_level_set("*", ESP_LOG_NONE);

    uart_line("BOOT,csi_rx_v2");

    /* 3. NVS */
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    /* 4. 缃戠粶鏍堬紙AP 妯″紡锛?*/
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_ap();

    /* 5. WiFi 鍒濆鍖?*/
    wifi_init_config_t icfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&icfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_evt_handler, NULL, NULL));

    /* 6. SoftAP 閰嶇疆 */
    wifi_config_t ap_cfg = {0};
    memcpy(ap_cfg.ap.ssid, AP_SSID, strlen(AP_SSID));
    ap_cfg.ap.ssid_len       = strlen(AP_SSID);
    memcpy(ap_cfg.ap.password, AP_PASSWORD, strlen(AP_PASSWORD));
    ap_cfg.ap.channel        = AP_CHANNEL;
    ap_cfg.ap.max_connection = AP_MAX_CONN;
    ap_cfg.ap.authmode       = WIFI_AUTH_WPA2_PSK;
    ap_cfg.ap.pmf_cfg.required = false;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

    /* 7. 鍚姩 AP */
    ESP_ERROR_CHECK(esp_wifi_start());
    uart_linef("AP_READY,192.168.4.1,ch=%d", AP_CHANNEL);

    /* 8. CSI锛氬繀椤?start() 涔嬪悗閰嶇疆 */
    esp_err_t err;
    bool ok = true;

    err = esp_wifi_set_csi_rx_cb(csi_rx_cb, NULL);
    if (err != ESP_OK) { uart_linef("ERROR,csi_cb_0x%x", (unsigned)err); ok = false; }

    wifi_csi_config_t csi_cfg = {
        .lltf_en           = true,
        .htltf_en          = true,
        .stbc_htltf2_en    = false,
        .ltf_merge_en      = true,
        .channel_filter_en = false,
        .manu_scale        = false,
        .shift             = 0,
    };
    err = esp_wifi_set_csi_config(&csi_cfg);
    if (err != ESP_OK) { uart_linef("ERROR,csi_config_0x%x", (unsigned)err); ok = false; }

    err = esp_wifi_set_csi(true);
    if (err != ESP_OK) { uart_linef("ERROR,csi_enable_0x%x", (unsigned)err); ok = false; }

    uart_line(ok ? "CSI_ON" : "CSI_FAILED");

    /* 9. 鐘舵€佷换鍔?*/
    xTaskCreate(stat_task, "stat", 4096, NULL, 3, NULL);

    while (1) {
        vTaskDelay(pdMS_TO_TICKS(60000));
    }
}



