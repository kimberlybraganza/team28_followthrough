"""One button-armed, time-bounded attempt, including attempts without a piezo trigger.
Run on the original Feather with its existing config.py, imu.py and piezo.py.
"""
import gc
import json
import time
from machine import I2C, Pin
import config
from imu import open_imu
from piezo import Piezo

with open('trial_plan.json') as f:
    plan = json.load(f)
sid = plan['session']
path = 'trials_' + sid + '.jsonl'
led = Pin(config.LED_PIN, Pin.OUT, value=0)
button = Pin(config.BUTTON_PIN, Pin.IN)
Pin(config.I2C_POWER_PIN, Pin.OUT, value=1)
time.sleep_ms(50)
imu = open_imu(I2C(0, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL), freq=400000))
piezo = Piezo(config.PIEZO_PIN)
seen = set()
try:
    existing = open(path)
except OSError as err:
    if err.args[0] != 2:
        raise
else:
    with existing:
        for line in existing:
            old = json.loads(line)
            if old['plan_id'] != plan['plan_id']:
                raise ValueError('Session name reused with another plan')
            seen.add(old['trial'])
print('Rest ADC:', piezo.offset, 'trigger:', config.PIEZO_TRIGGER, 'resume after', len(seen))

def wait_press_release():
    while button.value():
        time.sleep_ms(10)
    while not button.value():
        time.sleep_ms(10)
    time.sleep_ms(750)  # allow the button press vibration to settle

def capture():
    gc.collect()
    led.value(1)
    start = time.ticks_ms()
    last_imu = time.ticks_add(start, -10)
    gyro2 = 0
    vibration = None
    dt = None
    while time.ticks_diff(time.ticks_ms(), start) < 2500:
        now = time.ticks_ms()
        if time.ticks_diff(now, last_imu) >= 10:
            last_imu = now
            _, g = imu.read()
            gyro2 = max(gyro2, sum(v*v for v in g))
        if vibration is None:
            sample = piezo.read()
            if abs(sample) > config.PIEZO_TRIGGER:
                dt = time.ticks_diff(now, start)
                vibration = piezo.capture(sample)
    led.value(0)
    return {'piezo': vibration, 'trigger_ms': dt, 'peak_gyro_dps': round(gyro2**0.5, 2),
            'rest_adc': piezo.offset, 'trigger_adc': config.PIEZO_TRIGGER,
            'swing_gate_dps': config.SWING_START_DPS}

for trial in plan['trials']:
    if trial['trial'] in seen:
        continue
    print('Next', trial['trial'], trial['target'], 'press and release, then act once while LED is on')
    wait_press_release()
    row = capture()
    row.update({'trial': trial['trial'], 'plan_id': plan['plan_id'], 'session': sid})
    with open(path, 'a') as log:
        log.write(json.dumps(row) + '\n')
    print('Logged', trial['trial'], 'impact' if row['piezo'] is not None else 'no trigger')
print('Finished', path)
