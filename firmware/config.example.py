# Copy to config.py and fill in. config.py is gitignored.
WIFI_SSID = "your-hotspot"
WIFI_PASSWORD = "your-password"
SERVER_URL = "http://<VM-EXTERNAL-IP>:8000"
DEVICE_ID = "racket-01"

MODE = "collect"          # "collect" = also send raw windows + labels for training
                          # "coach"   = on-device inference only (smaller uploads)

# Collect-mode labels: set before each block of shots (edit + re-copy config.py)
PLAYER = "kim"            # who is hitting: kim / gigi / yuhui
LABEL_STROKE = "forehand" # forehand / backhand / serve / volley / none (tap tests)
LABEL_CONTACT = "unknown" # sweet / mishit for tap tests, unknown for real hitting

# Pins (Adafruit Feather ESP32 V2)
I2C_SDA = 22
I2C_SCL = 20
I2C_POWER_PIN = 2         # powers the STEMMA QT port; must be driven HIGH
PIEZO_PIN = 34            # A2, on ADC1 so it works while Wi-Fi is on
LED_PIN = 13              # red LED next to USB
BUTTON_PIN = 38           # user button; input-only pin, board has its own pull-up

# Shot detection (tune on the court)
PIEZO_TRIGGER = 400       # ADC counts (0-4095 scale) away from rest that start a capture
REQUIRE_SWING = True      # also need a real swing in the gyro; set False for tap tests
SWING_START_DPS = 300     # gyro speed that counts as "swinging"
REFRACTORY_MS = 600       # ignore re-triggers right after a hit

UPLOAD_BATCH = 10         # shots per HTTP request
