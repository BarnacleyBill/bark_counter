# Bark Counter

Counts how many times the dog barks each day.

A microphone on an ESP32 streams audio to a small server. The server picks out barks, counts them, and shows the results on a web page. It can also publish a read-only copy of the page to the internet.

## How it works

1. **The mic.** A XIAO ESP32-S3 with an INMP441 microphone streams raw audio (16 kHz, 16-bit, mono) over Wi-Fi to the server on TCP port 5055.
2. **Spotting barks.** The server runs YAMNet, a pretrained sound classifier, on every half second of audio. Sounds that score high for barking become bark events. Sounds that come close are logged as near misses.
3. **Counting barks.** Inside each bark event, a loudness detector counts the separate barks. It only listens between 400 and 3000 Hz, so low rumble from the washer and dryer doesn't hide them.
4. **Labels.** Every event and near miss can be marked Bark or Not a bark on the web page. Labels correct the counts.
5. **Personal model.** Once there are enough labels, a small model trained on them can take over deciding what is a bark.
6. **Howls** are counted separately, one per howl.
7. **Smoke alarms.** The same audio is checked for the standard smoke alarm rhythm (three half-second beeps, then a pause) and the carbon monoxide one (four quick beeps, then a longer pause), on a steady tone near 3 kHz. Two rounds in a row are logged as an alarm. A single round is kept as a "possible alarm". It uses fixed pitch and timing rules, not YAMNet. This is a log, not a safety device.

## The web pages

- **Internal page** (`app/web/index.html`), served by the container on port 8080. It opens on a Stats tab (today against a typical day, all-time numbers, records, charts, heat maps, top tens and a record log). Other tabs have past days, labels, audio clips, the personal model and a settings panel. **Pause recording** in the header stops counting and saving barks until you press Resume, even across restarts. Paused time counts as the mic being off, and days paused for more than an hour are left out of the averages. A Smoke Alarm tab lists each alarm with its length, a clip and a cause (cooking, test, real or unknown). Pausing doesn't stop the smoke alarm log, and clips of alarms aren't auto-deleted. It has no login, so keep it on your own network, behind a reverse proxy.
- **Public page** (`app/web/public.html`). A read-only copy that the server uploads to a Cloudflare R2 bucket together with a small `data.json`. Nothing at home is reachable from outside. It shows:
  - today's count, the HI-SCORES board (most in a minute, hour and day, and the longest quiet stretch) and the last 30 days
  - an Achievements section: Halo-style medals for bark chains and sprees (counted today and all time) and one-time badges (difficulty tiers, quiet, night, records and lifetime), with an "Achievement unlocked" popup and a live medal feed under the barking banner
  - a History section with a log of every record that fell, monthly totals, a calendar of every day, his usual day by hour, streaks and spell records

## Files

| Path | What it is |
| --- | --- |
| `app/barkcounter.py` | The server: audio input, detection, counting, storage, web pages, public upload |
| `app/smoke.py` | Smoke and carbon monoxide alarm detector and log |
| `app/web/index.html` | Internal page |
| `app/web/public.html` | Public page |
| `app/web/how.html` | "How it works" page for the public site, uploaded as `how-it-works` and linked from the public page footer |
| `app/send_wav.py` | Test tool: streams WAV files to the server as if they came from the mic |
| `firmware/barkcounter_s3/barkcounter_s3.ino` | Mic firmware for the XIAO ESP32-S3 (wiring is in the comment at the top) |
| `firmware/barkcounter_s3/secrets.h.example` | Template for the firmware's Wi-Fi and update passwords |
| `Dockerfile`, `compose.yaml` | Container setup |

## Setup

1. **Get the sound model.** Download YAMNet's TensorFlow Lite version (Kaggle Models, `google/yamnet`, TFLite variant) and save it as `app/yamnet.tflite`. It isn't stored in this repo.
2. **Optional: the public page.** Create a file named `r2.secret` next to `compose.yaml` with these four lines, then `sudo chown root:root r2.secret && sudo chmod 600 r2.secret`:
   ```
   PUBLIC_R2_ENDPOINT=https://<account-id>.r2.cloudflarestorage.com
   PUBLIC_R2_BUCKET=<bucket-name>
   PUBLIC_R2_ACCESS_KEY_ID=<key-id>
   PUBLIC_R2_SECRET_ACCESS_KEY=<secret>
   ```
   Without this file, the counter still works and the public page is simply off. Docker Compose does need the file to exist, so create an empty one if you don't want the public page.
3. **Network.** `compose.yaml` expects an existing Docker network named `proxy_net`, which the reverse proxy uses to reach the web page on port 8080. Create it with `docker network create proxy_net`, or remove it from the compose file.
4. **Start it.**
   ```
   docker compose up -d --build
   docker logs -f barkcounter
   ```
5. **Flash the mic.** Copy `firmware/barkcounter_s3/secrets.h.example` to `secrets.h` in the same folder and fill it in. Set `SERVER_IP` near the top of `barkcounter_s3.ino` to your server's address. In Arduino IDE (esp32 core 3.x), pick the board "ESP32S3 Dev Module" and upload over USB. After that, updates can go over Wi-Fi: Tools > Port > "barkcounter-mic".
6. **Test without the mic.**
   ```
   python app/send_wav.py some_barks.wav --host <server-ip>
   ```

## Home Assistant (optional)

`/api/status` has a `smoke` section for REST sensors. To hear about alarms the moment they start and stop, put a Home Assistant webhook address in `data/ha_webhook.txt`. The same `smoke` section is posted there.

## Previews

Add one of these to the end of the public page's address to see a feature without waiting for real barks. Only your screen is affected.

| Ending | Shows |
| --- | --- |
| `#barking` | The barking banner and medal feed, with made-up numbers |
| `#triple` | The triple-record animation |
| `#triple-barking` | The triple-record animation with the barking banner |
| `#triple-banner` | The banner that follows the triple-record animation |
| `#unlock` | The "Achievement unlocked" popup |

## Tuning

Starting values for detection live in `compose.yaml` (bark threshold, near-miss floor, mic gain and so on). Anything changed on the internal page's Settings panel is saved in `data/settings.json` and overrides them until you click Reset to defaults.

## What's kept out of this repo

- `data/`: counts, events, labels, audio clips, settings and the trained personal model
- `r2.secret`: the Cloudflare keys
- `app/yamnet.tflite`: the sound model, which you download
- `firmware/**/secrets.h`: Wi-Fi and update passwords for the ESP32 firmware
