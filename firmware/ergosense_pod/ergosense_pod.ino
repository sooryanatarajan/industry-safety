// ERGOSENSE sensor pod: ESP32 + DHT22/DHT11 + LDR module (+ optional button and IR obstacle sensor).
//
// Prints one JSON line a second over USB serial (115200 baud), for the dashboard:
//   {"v":1,"t":27,"h":55,"dk":0,"btn":3,"wv":0}
//   t,h = temperature (C) and humidity (%) from the DHT, null if a read failed
//   dk  = 1 when the LDR board says "too dark", 0 when bright enough. The blue dial
//         on the board sets the brightness where it flips.
//   btn = Discomfort button presses since power-up,  wv = IR hand waves since power-up
//
// The pod only reports. It is not wired to any machine and is not a fire alarm.
//
// Libraries (Arduino IDE > Library Manager): "DHT sensor library" by Adafruit,
// and "Adafruit Unified Sensor". Board: "ESP32 Dev Module".

#include <DHT.h>

// ---- Pins (see firmware/README.md for the wiring) ----
#define DHT_PIN     4     // DHT data (OUT)
#define LDR_PIN     18    // LDR module digital out (DO), board label D18
#define BUTTON_PIN  14    // push button between this pin and GND
#define IR_PIN      27    // IR obstacle sensor OUT

// Some LDR boards drive DO high when dark, others low. If the dashboard shows
// "too dark" in a bright room, flip this.
#define DARK_IS_HIGH   true

// Blue case = DHT11, white case = DHT22 (AM2302). Wrong choice gives readings like
// t=1, h=5 that never change. Use DHT11 or DHT22.
#define DHT_TYPE       DHT22

// ---- Which optional parts are connected ----
#define ENABLE_BUTTON  true
#define ENABLE_IR      false   // set true once the IR obstacle sensor is wired
#define IR_ACTIVE_LOW  true    // most modules pull OUT low when something is in front

#define SEND_EVERY_MS     1000
#define DHT_EVERY_MS      2000   // DHT sensors cannot be read faster than about once a second
#define DEBOUNCE_MS       30
#define WAVE_HOLD_MS      500    // hand must stay in front this long, to ignore sun and lamps

DHT dht(DHT_PIN, DHT_TYPE);

unsigned long pressCount = 0, waveCount = 0;
unsigned long lastSend = 0, lastDht = 0;
float temp = NAN, hum = NAN;

bool buttonDown = false;
unsigned long buttonChanged = 0;
unsigned long irSince = 0;
bool irCounted = false;

int tooDark() {                       // majority of a few samples, so it cannot flicker
  int votes = 0;
  for (int i = 0; i < 9; i++) { votes += (digitalRead(LDR_PIN) == HIGH) == DARK_IS_HIGH; delay(1); }
  return votes > 4 ? 1 : 0;
}

void sendLine() {
  String line = "{\"v\":1,\"t\":";
  line += isnan(temp) ? String("null") : String(temp, 0);
  line += ",\"h\":";
  line += isnan(hum) ? String("null") : String(hum, 0);
  line += ",\"dk\":" + String(tooDark());
  line += ",\"btn\":" + String(pressCount);
  line += ",\"wv\":" + String(waveCount) + "}";
  Serial.println(line);
  lastSend = millis();
}

void setup() {
  Serial.begin(115200);
  pinMode(LDR_PIN, INPUT);
  dht.begin();
  if (ENABLE_BUTTON) pinMode(BUTTON_PIN, INPUT_PULLUP);
  if (ENABLE_IR) pinMode(IR_PIN, INPUT);
}

void loop() {
  unsigned long now = millis();

  if (now - lastDht >= DHT_EVERY_MS) {            // keep the last good value if a read fails
    float t = dht.readTemperature(), h = dht.readHumidity();
    temp = isnan(t) ? NAN : t;
    hum = isnan(h) ? NAN : h;
    lastDht = now;
  }

  if (ENABLE_BUTTON) {                            // count each press once, after debouncing
    bool down = digitalRead(BUTTON_PIN) == LOW;
    if (down != buttonDown && now - buttonChanged > DEBOUNCE_MS) {
      buttonDown = down;
      buttonChanged = now;
      if (down) { pressCount++; sendLine(); }     // report a press straight away
    }
  }

  if (ENABLE_IR) {                                // a wave = held in front for WAVE_HOLD_MS
    bool seen = (digitalRead(IR_PIN) == LOW) == IR_ACTIVE_LOW;
    if (!seen) { irSince = 0; irCounted = false; }
    else if (irSince == 0) irSince = now;
    else if (!irCounted && now - irSince >= WAVE_HOLD_MS) {
      irCounted = true; waveCount++; sendLine();
    }
  }

  if (now - lastSend >= SEND_EVERY_MS) sendLine();
  delay(5);
}


