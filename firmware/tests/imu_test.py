"""Step 2 test: print accel (g) and gyro (deg/s). Flat on a table: az ~ 1.0, gyro ~ 0."""
from machine import I2C, Pin
import time
from imu import ICM20948
Pin(2, Pin.OUT, value=1)
time.sleep_ms(50)
imu = ICM20948(I2C(0, sda=Pin(22), scl=Pin(20), freq=400000))
while True:
    a, g = imu.read()
    print("a=(%.2f %.2f %.2f) g=(%.0f %.0f %.0f)" % (a + g))
    time.sleep_ms(200)
