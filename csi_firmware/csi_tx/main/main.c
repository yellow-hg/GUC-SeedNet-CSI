/*
 * WiFi CSI 鍙戝皠绔浐浠讹紙V2锛歍X 鍋?STA锛? * ------------------------------------------------------------
 * 鏋舵瀯鍙樻洿鍘熷洜锛? *    V1 璁?TX 鍋?AP 骞挎挱鍒?192.168.4.255锛屽疄娴?RX 杩炰笂鍚庡嚑涔庢敹涓嶅埌鍖呫€? *    ESP32 SoftAP 杞彂鑷韩鍗忚鏍堝箍鎾寘涓嶅彲闈犮€? *
 *    V2 鏀规垚锛歊X 鍋?AP锛孴X 鍋?STA 杩炰笂鍘伙紝鐒跺悗銆愬崟鎾€戝埌缃戝叧 192.168.4.1銆? *    缃戝叧灏辨槸 RX 鏈韩锛屽崟鎾繀瀹氶€佽揪銆? *
 * 閫傞厤锛欵SP-IDF v5.5.x    鐩爣锛欵SP32-S3
 */

#include <string.h>
#include <errno.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"

#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_netif_ip_addr.h"
#include "nvs_flash.h"

#include "lwip/sockets.h"
#include "lwip/inet.h"

/* ==================== 鍙皟鍙傛暟 ==================== */
#define AP_SSID      "CSI_AP"
#define AP_PASSWORD  "12345678"

#define DEST_IP      "192.168.4.1"   /* RX 鍋?AP 鏃剁殑缃戝叧鍦板潃 */
#define DEST_PORT    12345
#define TX_HZ        200

#define TX_TASK_STACK  4096
#define TX_TASK_PRIO   5
/* ================================================== */

static const char *TAG = "CSI_TX";

static EventGroupHandle_t s_evt;
#define IP_BIT  BIT0

static volatile uint32_t s_pkt_count = 0;

/* ---------------- 鍙戝寘浠诲姟 ---------------- */
static void tx_task(void *arg)
{
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (sock < 0) {
        ESP_LOGE(TAG, "socket() failed: errno=%d", errno);
        vTaskDelete(NULL);
        return;
    }

    struct sockaddr_in dest = {0};
    dest.sin_family      = AF_INET;
    dest.sin_port        = htons(DEST_PORT);
    dest.sin_addr.s_addr = inet_addr(DEST_IP);

    static const char payload[64] = "CSI_TX_PACKET_0123456789ABCDEF";

    const TickType_t period = pdMS_TO_TICKS(1000 / TX_HZ);
    TickType_t last = xTaskGetTickCount();

    ESP_LOGI(TAG, "TX task started: %d Hz -> %s:%d", TX_HZ, DEST_IP, DEST_PORT);

    while (1) {
        int sent = sendto(sock, payload, sizeof(payload), 0,
                          (struct sockaddr *)&dest, sizeof(dest));
        if (sent > 0) {
            s_pkt_count++;
        } else {
            ESP_LOGW(TAG, "sendto failed: %d", errno);
        }

        if (s_pkt_count > 0 && (s_pkt_count % (TX_HZ * 5)) == 0) {
            ESP_LOGI(TAG, "sent %u packets", (unsigned)s_pkt_count);
            vTaskDelay(pdMS_TO_TICKS(2));
        }

        vTaskDelayUntil(&last, period);
    }
}

/* ---------------- WiFi 浜嬩欢 ---------------- */
static void wifi_evt_handler(void *arg, esp_event_base_t base,
                             int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        ESP_LOGI(TAG, "STA start, connecting to %s ...", AP_SSID);
        esp_wifi_connect();

    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_CONNECTED) {
        ESP_LOGI(TAG, "WiFi connected, waiting for IP");

    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        ESP_LOGW(TAG, "WiFi disconnected, reconnecting ...");
        xEventGroupClearBits(s_evt, IP_BIT);
        esp_wifi_connect();   /* 涓嶅湪浜嬩欢澶勭悊閲?delay锛岄伩鍏嶉樆濉炰簨浠朵换鍔?*/

    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = (ip_event_got_ip_t *)data;
        ESP_LOGI(TAG, "got ip: " IPSTR, IP2STR(&e->ip_info.ip));
        xEventGroupSetBits(s_evt, IP_BIT);
    }
}

/* ---------------- 涓诲嚱鏁?---------------- */
void app_main(void)
{
    esp_err_t ret = nvs_flash_init();
    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }
    ESP_ERROR_CHECK(ret);

    ESP_ERROR_CHECK(esp_netif_init());
    s_evt = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_evt_handler, NULL, NULL));
    ESP_ERROR_CHECK(esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, wifi_evt_handler, NULL, NULL));

    wifi_config_t sta_cfg = {0};
    memcpy(sta_cfg.sta.ssid, AP_SSID, strlen(AP_SSID));
    memcpy(sta_cfg.sta.password, AP_PASSWORD, strlen(AP_PASSWORD));
    sta_cfg.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    sta_cfg.sta.pmf_cfg.capable    = true;
    sta_cfg.sta.pmf_cfg.required   = false;

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
    ESP_ERROR_CHECK(esp_wifi_start());

    /* ---------------------------------------------------------------
       降低发射功率，改善 CSI 幅度分辨率
       ---------------------------------------------------------------
       信号太强（RSSI -43）时，接收端 AGC 会自动压低增益，
       采样出来的 I/Q 很小（±6 左右），挥手带来的微小变化被
       量化损失吃掉，幅度几乎不动 → 检测不到人。

       把发射功率降到 8 dBm，RSSI 会掉到 -55 左右，
       接收端提高增益，同样的物理变化在数字域就放大了。

       单位是 0.25 dBm： 32 = 8 dBm | 44 = 11 dBm | 60 = 15 dBm
       --------------------------------------------------------------- */
    ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(32));
    {
        int8_t pw = 0;
        if (esp_wifi_get_max_tx_power(&pw) == ESP_OK) {
            ESP_LOGI(TAG, "max tx power = %d (%.2f dBm)", pw, pw / 4.0);
        }
    }

    ESP_LOGI(TAG, "===============================================");
    ESP_LOGI(TAG, "  CSI TX (STA mode)");
    ESP_LOGI(TAG, "  Target AP : %s", AP_SSID);
    ESP_LOGI(TAG, "  Dest      : %s:%d @ %d Hz", DEST_IP, DEST_PORT, TX_HZ);
    ESP_LOGI(TAG, "===============================================");

    /* 绛夋嬁鍒?IP 鍐嶅彂鍖?*/
    ESP_LOGI(TAG, "waiting for IP ...");
    xEventGroupWaitBits(s_evt, IP_BIT, pdFALSE, pdTRUE, portMAX_DELAY);
    ESP_LOGI(TAG, "IP ready, starting TX task");

    xTaskCreate(tx_task, "csi_tx", TX_TASK_STACK, NULL, TX_TASK_PRIO, NULL);
}


