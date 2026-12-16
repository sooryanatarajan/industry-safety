# ERGOSENSE sensor pod (ESP32)

Reports temperature, humidity and light to the dashboard over USB. It only
reports: it is not connected to any machine and is **not a fire alarm**.

## Parts

ESP32 dev board, DHT22 or DHT11 (3-pin module: +, -, OUT; white case = DHT22, blue = DHT11), LDR board (3 pins: VCC, GND, DO),
USB **data** cable.
Optional: a push button (Discomfort) and an IR obstacle sensor (wave to press
Discomfort). Without them, leave `ENABLE_IR` false and the button unplugged.

## Wiring

Power everything from the ESP32's **3V3** pin. Pin labels on cheap modules vary;
match by function (`+`/VCC, `-`/GND, `S`/OUT/DATA/AO).

| Part | Module pin | ESP32 pin |
|---|---|---|
| DHT22 / DHT11 | VCC | 3V3 |
| | GND | GND |
| | DATA (S / OUT) | GPIO 4 |
| LDR board | VCC | 3V3 |
| | GND | GND |
| | DO (digital out) | GPIO 18 (D18) |
| Button (optional) | one leg | GPIO 14 |
| | other leg | GND |
| IR obstacle sensor (optional) | VCC | 3V3 |
| | GND | GND |
| | OUT | GPIO 27 |

The LDR board is digital: it only says "bright enough" or "too dark". Turn the blue
dial until the board's LED flips at the lowest light level you accept (about 300 lux
for a warehouse, 500 for sewing). If the dashboard says "too dark" in a bright room,
set `DARK_IS_HIGH` to `false` in the firmware.

## Load the firmware

1. Install the Arduino IDE, then add ESP32 support (Boards Manager: "esp32" by Espressif).
2. Library Manager: install **DHT sensor library** (Adafruit) and **Adafruit Unified Sensor**.
3. Open `firmware/ergosense_pod/ergosense_pod.ino`, choose board **ESP32 Dev Module**
   and your COM port, then Upload (hold the BOOT button if it says "connecting...").
4. Serial Monitor at 115200 baud should show a line about once a second. Warm the
   DHT with your hand and cover the LDR: `dk` should change from 0 to 1.
5. **Close the Serial Monitor** before using the dashboard: only one program can
   hold the COM port.

## Use it in the dashboard

Sidebar: Sensor source > Real pod, pick the COM port, Connect.
