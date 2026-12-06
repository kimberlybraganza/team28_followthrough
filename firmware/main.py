"""Main loop.

Tight loop reads the piezo every pass (~fast) and the IMU every 10 ms.
A piezo spike = possible impact -> capture 128 ms of vibration immediately,
check the gyro history for a real swing, compute features, classify, log.
Button: press to start a session, press again to stop and upload.
"""
import time
import json
from machine import I2C, Pin

import config
from imu import open_imu
from piezo import Piezo
import features
import models
import logger
import net

# ZONE: impact-zone detection (ml/zone). Everything below marked ZONE is optional:
# if zone_model.py is not on the board the racket behaves exactly as before.
try:
    import zone_features
    import zone_model
    import zone_capture
    HAVE_ZONE = getattr(config, "ZONE_MODEL", True)
except ImportError:
    HAVE_ZONE = False
ZONE_IMU = HAVE_ZONE and getattr(config, "ZONE_IMU", False)

IMU_EVERY_MS = 10          # ~100 Hz IMU
HIST_N = 80                # ~0.8 s of IMU history before impact
STATE_FILE = "state.json"

# --- hardware ---
Pin(config.I2C_POWER_PIN, Pin.OUT, value=1)     # turn on STEMMA QT power
time.sleep_ms(50)
led = Pin(config.LED_PIN, Pin.OUT, value=0)
button = Pin(config.BUTTON_PIN, Pin.IN)         # GPIO38: no internal pull, board has one
i2c = I2C(0, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL), freq=400000)
imu = open_imu(i2c)                            # BMI270 or ICM-20948, auto-detected
piezo = Piezo(config.PIEZO_PIN)                 # calibrates: keep racket still at boot


def load_session():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)["session_id"]
    except (OSError, ValueError, KeyError):
        return 0


def save_session(n):
    with open(STATE_FILE, "w") as f:
        json.dump({"session_id": n}, f)


def blink(n, ms=80):
    for _ in range(n):
        led.value(1); time.sleep_ms(ms); led.value(0); time.sleep_ms(ms)


def handle_shot(first, hist, session_id):
    a, g = imu.read()                           # IMU read AT the impact (~0.3 ms) for the accel peak
    g_post = None
    if ZONE_IMU:                                # ZONE: 4 gyro reads inside the capture
        vib, g_post = zone_capture.capture_with_imu(piezo, imu, first)
    else:
        vib = piezo.capture(first)              # then 128 ms of vibration
    accel_peak = max([features_mag(a)] + [h[4] for h in hist[-5:]])
    s = features.swing_features(hist, accel_peak, config.SWING_START_DPS)
    if config.REQUIRE_SWING and s["swing_speed_dps"] < config.SWING_START_DPS:
        return False                            # bump or tap, not a shot
    f = features.piezo_features(vib)
    allf = dict(f)
    allf.update(s)
    stroke, sc = models.classify_stroke(allf)
    contact, cc = models.classify_contact(allf)
    zone, zc, zf = "unknown", 0.0, None
    if HAVE_ZONE:                               # ZONE: where on the racket did it land?
        zf = zone_features.piezo_zone_features(vib)
        contact, cc = zone_model.classify_contact_v2(zf)
        if g_post:
            zf.update(zone_features.imu_zone_features(
                g, g_post, accel_peak,
                getattr(config, "ROLL_AXIS", 1), getattr(config, "PITCH_AXIS", 0), getattr(config, "YAW_AXIS", 2),
                getattr(config, "ROLL_SIGN", 1), getattr(config, "PITCH_SIGN", 1)))
            zone, zc = zone_model.classify_zone(zf)
        else:
            zone, zc = zone_model.classify_zone_piezo(zf)
    shot = {
        "session_id": session_id, "device_id": config.DEVICE_ID, "t_ms": time.ticks_ms(),
        "stroke": stroke, "stroke_conf": sc,
        "swing_speed_dps": round(s["swing_speed_dps"], 1),
        "peak_accel_g": round(s["peak_accel_g"], 2),
        "swing_ms": s["swing_ms"], "contact": contact, "contact_conf": cc,
        "features": {k: round(v, 4) for k, v in
                     list(f.items()) + [("gx_n", s["gx_n"]), ("gy_n", s["gy_n"]), ("gz_n", s["gz_n"])]},
    }
    if HAVE_ZONE:                               # ZONE: stored inside features, so the server needs no change
        shot["features"]["zone"] = zone
        shot["features"]["zone_conf"] = zc
    if config.MODE == "collect":
        shot["raw"] = {
            "player": config.PLAYER,
            "label_stroke": config.LABEL_STROKE,
            "label_contact": config.LABEL_CONTACT,
            "imu": [[h[0] - hist[0][0], round(h[1]), round(h[2]), round(h[3]), round(h[4], 2)]
                    for h in hist] if hist else [],
            "piezo": vib,
            "label_zone": getattr(config, "LABEL_ZONE", "unknown"),   # ZONE: hand label for training
            "gyro_pre": [round(v, 1) for v in g],
            "gyro_post": [[round(v, 1) for v in gg] for gg in g_post] if g_post else None,
        }
    logger.append(shot)
    led.value(1); time.sleep_ms(60); led.value(0)
    print(stroke, contact, zone, shot["swing_speed_dps"], "dps")
    if zf and "d_roll_8ms" in zf:               # ZONE: for setting ROLL_SIGN / PITCH_SIGN (docs/zone_detection.md)
        print("  d_roll_8ms %.0f  d_pitch_8ms %.0f dps" % (zf["d_roll_8ms"], zf["d_pitch_8ms"]))
    return True


def features_mag(a):
    return (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) ** 0.5


def sync():
    lines = logger.read_lines()
    if not lines:
        print("nothing to upload")
        return
    led.value(1)
    if not net.connect(config.WIFI_SSID, config.WIFI_PASSWORD):
        led.value(0)
        print("no wifi; shots stay on flash")
        blink(5, 50)
        return
    failed = net.upload_lines(config.SERVER_URL, lines, config.UPLOAD_BATCH)
    logger.rewrite(failed)
    net.disconnect()
    led.value(0)
    print("uploaded", len(lines) - len(failed), "failed", len(failed))
    blink(2 if not failed else 5)


def wait_release():
    while button.value() == 0:
        time.sleep_ms(10)
    time.sleep_ms(50)                           # debounce


def loop():
    session_id = load_session()
    recording = False
    hist = []
    last_imu = time.ticks_ms()
    last_hit = time.ticks_add(time.ticks_ms(), -10000)
    print("ready, %d shots waiting. Press button to start." % logger.count())
    while True:
        if button.value() == 0:
            wait_release()
            recording = not recording
            if recording:
                session_id += 1
                save_session(session_id)
                hist = []
                print("session", session_id, "started")
                blink(1, 300)
            else:
                print("session", session_id, "stopped")
                sync()
        if not recording:
            time.sleep_ms(20)
            continue

        now = time.ticks_ms()
        if time.ticks_diff(now, last_imu) >= IMU_EVERY_MS:
            last_imu = now
            a, g = imu.read()
            hist.append((now, g[0], g[1], g[2], features_mag(a)))
            if len(hist) > HIST_N:
                hist.pop(0)

        p = piezo.read()
        if abs(p) > config.PIEZO_TRIGGER and time.ticks_diff(now, last_hit) > config.REFRACTORY_MS:
            if handle_shot(p, list(hist), session_id):
                last_hit = time.ticks_ms()
                hist = []


loop()
