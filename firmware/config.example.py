# Copy to config.py and fill in. config.py is gitignored.
WIFI_SSID = "your-hotspot"
WIFI_PASSWORD = "your-password"
SERVER_URL = "http://<VM-EXTERNAL-IP>:8000"
DEVICE_ID = "racket-01"

MODE = "collect"          # "collect" = send raw windows for training, "coach" = on-device inference

# Pins (Feather ESP32 V2)
I2C_SDA = 22
I2C_SCL = 20
PIEZO_PIN = 34            # A2, on ADC1 so it works while Wi-Fi is on
LED_PIN = 13
BUTTON_PIN = 38           # Feather V2 user button

# Impact detection
IMPACT_ACCEL_G = 6.0      # accel magnitude that counts as a hit (tune on the court)
REFRACTORY_MS = 600       # ignore re-triggers right after a hit
