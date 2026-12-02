"""Main loop: sample IMU -> detect impact -> piezo FFT -> classify -> log -> upload."""
import time
from machine import I2C, Pin

import config
from imu import ICM20948
from piezo import Piezo
from impact import ImpactDetector, mag
import features
import models
import logger
import net

GYRO_HISTORY = 50          # ~0.5 s of gyro before impact at ~100 Hz

led = Pin(config.LED_PIN, Pin.OUT)
button = Pin(config.BUTTON_PIN, Pin.IN, Pin.PULL_UP)
i2c = I2C(0, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL), freq=400000)
imu = ICM20948(i2c)
piezo = Piezo(config.PIEZO_PIN)
detector = ImpactDetector(config.IMPACT_ACCEL_G, config.REFRACTORY_MS)

session_id = 0
recording = False


def handle_shot(gyro_hist, accel):
    vib = piezo.window()                       # grab vibration right after impact
    f = features.piezo_features(vib)
    s = features.swing_features(gyro_hist, mag(accel), len(gyro_hist) * 10)
    allf = dict(f)
    allf.update(s)
    stroke, sc = models.classify_stroke(allf)
    contact, cc = models.classify_contact(allf)
    shot = {
        "session_id": session_id, "device_id": config.DEVICE_ID, "t_ms": time.ticks_ms(),
        "stroke": stroke, "stroke_conf": sc,
        "swing_speed_dps": s["swing_speed_dps"], "peak_accel_g": s["peak_accel_g"],
        "swing_ms": s["swing_ms"], "contact": contact, "contact_conf": cc, "features": f,
    }
    if config.MODE == "collect":
        shot["raw"] = {"gyro": gyro_hist, "piezo": vib}
    logger.append(shot)
    led.value(1); time.sleep_ms(80); led.value(0)


def sync():
    if net.connect(config.WIFI_SSID, config.WIFI_PASSWORD):
        if net.upload(config.SERVER_URL, logger.read_all()):
            logger.clear()
            print("uploaded")


def loop():
    global session_id, recording
    gyro_hist = []
    while True:
        if button.value() == 0:                # press = start/stop session
            recording = not recording
            if recording:
                session_id += 1
            else:
                sync()                         # upload when the session ends
            time.sleep_ms(400)
        if not recording:
            time.sleep_ms(50)
            continue
        a, g = imu.read()
        gyro_hist.append(g)
        if len(gyro_hist) > GYRO_HISTORY:
            gyro_hist.pop(0)
        if detector.check(a):
            handle_shot(list(gyro_hist), a)
            gyro_hist = []
        time.sleep_ms(10)


loop()
