// Stream the six envelope-mode sEMG channels at 75 frames per second.
// Output format: device_time_us,emg_1,emg_2,emg_3,emg_4,emg_5,emg_6

constexpr uint8_t EMG_PINS[] = {A0, A1, A2, A3, A4, A5};
constexpr uint32_t SAMPLE_RATE_HZ = 75;
constexpr uint32_t SAMPLE_PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;

uint32_t next_sample_us = 0;

void setup() {
  Serial.begin(115200);
  next_sample_us = micros();
}

void loop() {
  const uint32_t now_us = micros();
  if (static_cast<int32_t>(now_us - next_sample_us) < 0) {
    return;
  }
  next_sample_us += SAMPLE_PERIOD_US;

  Serial.print(now_us);
  for (uint8_t index = 0; index < 6; ++index) {
    Serial.print(',');
    Serial.print(analogRead(EMG_PINS[index]));
  }
  Serial.println();
}
