/*
  Bark counter - ESP32-S3 + INMP441 microphone
  Streams 16 kHz, 16-bit mono audio over Wi-Fi to the barkcounter container.
  All detection happens on the server; this board only listens and sends.

  Board: Seeed XIAO ESP32-S3. Labels below are the ones printed on the XIAO.
  All six wires go to ONE side of the board - the side with 5V/GND/3V3 -
  skipping only the 5V pin at the top. (USB port at the top.)

    Mic pin   XIAO label   Position on that side (from the USB end)
    GND   ->  GND          2nd
    VDD   ->  3V3          3rd
    SD    ->  D10          4th   (GPIO 9)
    SCK   ->  D9           5th   (GPIO 8)
    WS    ->  D8           6th   (GPIO 7)
    L/R   ->  D7           7th   (GPIO 44, held low by the code = left channel)
  Never use the 5V pin for the mic.

  Arduino IDE: board "ESP32S3 Dev Module", esp32 core 3.x.
  Serial monitor at 115200 shows Wi-Fi/server status and the mic level.

  Wi-Fi name, password and the OTA password live in secrets.h (same folder).
  After the first USB flash, updates can be uploaded over Wi-Fi: in Arduino IDE
  pick Tools > Port > "barkcounter-mic" under Network ports, then Upload.
*/

#include <WiFi.h>
#include <ArduinoOTA.h>
#include <driver/i2s_std.h>
#include <freertos/stream_buffer.h>
#include <math.h>

#include "secrets.h"   // WIFI_SSID, WIFI_PASS, OTA_PASSWORD

// ------------------------------------------------------------ settings
const char *SERVER_IP = "192.168.50.97";
const uint16_t SERVER_PORT = 5055;

// GPIO numbers (what the code uses) for the XIAO labels in the table above
const int PIN_SD = 9;    // XIAO D10
const int PIN_SCK = 8;   // XIAO D9
const int PIN_WS = 7;    // XIAO D8
const int PIN_LR = 44;   // XIAO D7 - driven low, stands in for a second GND pin

// Fixed digital gain applied before sending (4 = +12 dB). Leave this alone:
// adjust "Mic gain" on the web page's Settings panel instead.
const float GAIN = 4.0f;

// ------------------------------------------------------------ internals
const uint32_t SAMPLE_RATE = 16000;
const size_t CHUNK = 512;                       // samples per read/send (32 ms)
const size_t RING_BYTES = SAMPLE_RATE * 2 * 2;  // 2 s of audio between mic and Wi-Fi

i2s_chan_handle_t rx_chan;
StreamBufferHandle_t ring;
WiFiClient client;

// mic level stats for the serial monitor (written by mic task, read by loop)
volatile float stat_sum_sq = 0;
volatile uint32_t stat_n = 0;
volatile float stat_peak = 0;
volatile uint32_t dropped_chunks = 0;
volatile uint32_t stat_zero = 0;      // raw samples that were exactly 0 (no data on the SD wire)
volatile uint32_t stat_raw_n = 0;

void setupMic() {
  i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  chan_cfg.dma_desc_num = 8;
  chan_cfg.dma_frame_num = 512;  // 8 x 512 frames = 256 ms of hardware buffering
  ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, NULL, &rx_chan));

  i2s_std_config_t std_cfg = {
    .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
    .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
    .gpio_cfg = {
      .mclk = I2S_GPIO_UNUSED,
      .bclk = (gpio_num_t)PIN_SCK,
      .ws = (gpio_num_t)PIN_WS,
      .dout = I2S_GPIO_UNUSED,
      .din = (gpio_num_t)PIN_SD,
      .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
    },
  };
  std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;  // L/R pin tied to GND
  ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx_chan, &std_cfg));
  ESP_ERROR_CHECK(i2s_channel_enable(rx_chan));
}

// Runs forever: read mic -> remove DC -> gain -> 16-bit -> ring buffer
void micTask(void *) {
  static int32_t raw[CHUNK];
  static int16_t out[CHUNK];
  float prev_in = 0, prev_out = 0;
  const float scale = GAIN / 256.0f;  // 24-bit -> 16-bit, then gain

  for (;;) {
    size_t bytes = 0;
    if (i2s_channel_read(rx_chan, raw, sizeof(raw), &bytes, portMAX_DELAY) != ESP_OK) continue;
    size_t n = bytes / sizeof(int32_t);
    float sum_sq = 0, peak = stat_peak;
    uint32_t zeros = 0;

    for (size_t i = 0; i < n; i++) {
      if (raw[i] == 0) zeros++;
      float x = (float)(raw[i] >> 8);           // 24-bit sample
      float y = x - prev_in + 0.995f * prev_out;  // DC blocker (~13 Hz high-pass)
      prev_in = x;
      prev_out = y;
      float s = y * scale;
      if (s > 32767.0f) s = 32767.0f;
      if (s < -32768.0f) s = -32768.0f;
      out[i] = (int16_t)s;
      float a = fabsf(s);
      sum_sq += s * s;
      if (a > peak) peak = a;
    }
    stat_zero = stat_zero + zeros;
    stat_raw_n = stat_raw_n + n;
    stat_sum_sq = stat_sum_sq + sum_sq;
    stat_n = stat_n + n;
    stat_peak = peak;

    size_t want = n * sizeof(int16_t);
    if (xStreamBufferSpacesAvailable(ring) >= want) {
      xStreamBufferSend(ring, out, want, 0);
    } else {
      dropped_chunks = dropped_chunks + 1;   // Wi-Fi fell behind; drop rather than block the mic
    }
  }
}

const char *authName(wifi_auth_mode_t a) {
  switch (a) {
    case WIFI_AUTH_OPEN: return "open";
    case WIFI_AUTH_WEP: return "WEP";
    case WIFI_AUTH_WPA_PSK: return "WPA";
    case WIFI_AUTH_WPA2_PSK: return "WPA2";
    case WIFI_AUTH_WPA_WPA2_PSK: return "WPA/WPA2";
    case WIFI_AUTH_WPA2_ENTERPRISE: return "WPA2-Enterprise";
    case WIFI_AUTH_WPA3_PSK: return "WPA3";
    case WIFI_AUTH_WPA2_WPA3_PSK: return "WPA2/WPA3";
    default: return "other";
  }
}

// List every network the board can hear, so we know whether it sees yours
void scanNetworks() {
  Serial.println("Wi-Fi: scanning...");
  int n = WiFi.scanNetworks();
  if (n <= 0) {
    Serial.println("Wi-Fi: no networks found at all (antenna or board problem)");
    return;
  }
  bool found = false;
  for (int i = 0; i < n; i++) {
    bool mine = WiFi.SSID(i) == WIFI_SSID;
    if (mine) found = true;
    Serial.printf("  %s %-32s  ch %2ld  %4ld dBm  %s\n", mine ? ">>" : "  ",
                  WiFi.SSID(i).c_str(), (long)WiFi.channel(i), (long)WiFi.RSSI(i),
                  authName(WiFi.encryptionType(i)));
  }
  if (!found) {
    Serial.printf("Wi-Fi: \"%s\" is NOT in the list - name typo, hidden, or not on 2.4 GHz\n", WIFI_SSID);
  }
  WiFi.scanDelete();
}

// Print the reason every time a connection attempt fails
void onWiFiEvent(WiFiEvent_t event, WiFiEventInfo_t info) {
  if (event == ARDUINO_EVENT_WIFI_STA_DISCONNECTED) {
    uint8_t r = info.wifi_sta_disconnected.reason;
    Serial.printf("Wi-Fi: disconnected, reason %u (%s)\n", r,
                  WiFi.disconnectReasonName((wifi_err_reason_t)r));
  }
}

void connectWiFi() {
  static uint32_t attempt = 0;
  static bool low_power = false;
  if (WiFi.status() == WL_CONNECTED) return;

  attempt++;
  // every other attempt, try reduced transmit power: some ESP32 boards
  // can't complete the connection at full power
  if (attempt > 1) low_power = !low_power;

  WiFi.disconnect();
  delay(200);
  Serial.printf("Wi-Fi: attempt %lu, connecting to %s (%s transmit power)\n",
                (unsigned long)attempt, WIFI_SSID, low_power ? "reduced" : "normal");
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  if (low_power) WiFi.setTxPower(WIFI_POWER_8_5dBm);

  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 20000) delay(250);

  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("Wi-Fi: connected, IP %s, signal %d dBm%s\n",
                  WiFi.localIP().toString().c_str(), WiFi.RSSI(),
                  low_power ? " (needed REDUCED transmit power)" : "");
  } else {
    Serial.println("Wi-Fi: failed, will retry");
  }
}

void connectServer() {
  if (client.connected()) return;
  Serial.printf("Server: connecting to %s:%u ... ", SERVER_IP, SERVER_PORT);
  if (client.connect(SERVER_IP, SERVER_PORT, 3000)) {
    Serial.println("connected");
    xStreamBufferReset(ring);  // start fresh, don't send stale audio
  } else {
    Serial.println("failed, will retry");
  }
}

void printStatus() {
  uint32_t n = stat_n;
  float rms = n ? sqrtf(stat_sum_sq / n) : 0;
  float peak = stat_peak;
  uint32_t zero_pct = stat_raw_n ? (uint32_t)(100ULL * stat_zero / stat_raw_n) : 0;
  stat_sum_sq = 0;
  stat_n = 0;
  stat_peak = 0;
  stat_zero = 0;
  stat_raw_n = 0;
  float rms_db = 20.0f * log10f(rms / 32768.0f + 1e-9f);
  float peak_db = 20.0f * log10f(peak / 32768.0f + 1e-9f);
  // Mic check: a working INMP441 never sends long runs of exact zeros, and its
  // peak moves when you tap or talk near it.
  const char *mic_state = zero_pct > 90 ? "NO DATA - check SD/SCK/WS wires"
                        : (peak_db - rms_db < 6 ? "flat - check wiring/solder" : "ok");
  Serial.printf("mic: avg %.0f dBFS, peak %.0f dBFS, zeros %lu%% (%s) | wifi %s | server %s | dropped %lu\n",
                rms_db, peak_db, (unsigned long)zero_pct, mic_state,
                WiFi.status() == WL_CONNECTED ? "ok" : "DOWN",
                client.connected() ? "ok" : "DOWN",
                (unsigned long)dropped_chunks);
}

// Over-the-air updates: started once Wi-Fi is up, password-protected
bool ota_ready = false;
void startOTA() {
  if (ota_ready) return;
  ota_ready = true;
  if (strlen(OTA_PASSWORD) < 8 || strcmp(OTA_PASSWORD, "CHOOSE_AN_OTA_PASSWORD") == 0) {
    Serial.println("OTA: disabled - set OTA_PASSWORD in secrets.h (8+ characters)");
    return;
  }
  ArduinoOTA.setHostname("barkcounter-mic");
  ArduinoOTA.setPassword(OTA_PASSWORD);
  ArduinoOTA.onStart([]() {
    Serial.println("OTA: update starting - streaming paused");
    client.stop();
  });
  ArduinoOTA.onEnd([]() { Serial.println("OTA: update received, restarting"); });
  ArduinoOTA.onError([](ota_error_t e) { Serial.printf("OTA: update failed (error %u)\n", e); });
  ArduinoOTA.begin();
  Serial.printf("OTA: ready - upload to \"barkcounter-mic\" at %s\n", WiFi.localIP().toString().c_str());
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\nBark counter mic starting");
  Serial.println("Wiring (XIAO labels): GND-GND, VDD-3V3, SD-D10, SCK-D9, WS-D8, L/R-D7");

  pinMode(PIN_LR, OUTPUT);
  digitalWrite(PIN_LR, LOW);   // mic L/R low = left channel
  delay(50);

  ring = xStreamBufferCreate(RING_BYTES, 1);
  setupMic();
  xTaskCreatePinnedToCore(micTask, "mic", 8192, NULL, 5, NULL, 1);

  WiFi.onEvent(onWiFiEvent);
  WiFi.mode(WIFI_STA);
  WiFi.setHostname("barkcounter-mic");
  WiFi.setSleep(false);          // steady streaming, no power-save stalls
  WiFi.setAutoReconnect(false);  // reconnects are handled in loop()
  scanNetworks();
  connectWiFi();
}

void loop() {
  static uint32_t last_status = 0;
  static uint32_t last_ok = millis();
  static uint8_t buf[CHUNK * 2];

  if (WiFi.status() == WL_CONNECTED) {
    startOTA();
    ArduinoOTA.handle();
  }

  if (millis() - last_status >= 5000) {
    last_status = millis();
    printStatus();
  }

  if (WiFi.status() != WL_CONNECTED) {
    client.stop();
    connectWiFi();
  } else if (!client.connected()) {
    connectServer();
    if (!client.connected()) delay(2000);
  } else {
    size_t got = xStreamBufferReceive(ring, buf, sizeof(buf), pdMS_TO_TICKS(100));
    if (got > 0) {
      if (client.write(buf, got) != got) {
        Serial.println("Server: send failed, reconnecting");
        client.stop();
      } else {
        last_ok = millis();
      }
    }
  }

  // Self-heal: if nothing has reached the server for 5 minutes, reboot.
  if (millis() - last_ok > 5UL * 60UL * 1000UL) {
    Serial.println("No successful send in 5 min - restarting");
    delay(200);
    ESP.restart();
  }
}
