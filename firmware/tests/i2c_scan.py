"""Step 1 test: is the IMU wired and powered?
Expect ['0x68'] for the SparkFun BMI270 (0x69 if its ADR jumper is closed),
or ['0x69'] for an ICM-20948."""
from machine import I2C, Pin
import time
Pin(2, Pin.OUT, value=1)          # STEMMA QT power on the Feather ESP32 V2
time.sleep_ms(50)
i2c = I2C(0, sda=Pin(22), scl=Pin(20), freq=400000)
print([hex(a) for a in i2c.scan()])
