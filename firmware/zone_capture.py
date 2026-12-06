"""Piezo capture with 4 gyro reads slotted in at 4, 8, 16 and 32 ms (zone-detection patch).

An off-centre hit twists the racket about the handle; the twist shows up in the gyro within
a few ms, its sign says left or right. The normal capture() spends all 128 ms on the piezo, so
the IMU never sees the moment after impact. Here 4 of the 256 piezo slots are used for an IMU
read instead (each read takes ~0.4 ms over I2C) and those 4 piezo samples are filled in from
their neighbours, which changes the FFT features by a negligible amount.

Optional, for better timing: raise the BMI270 output rate from 200 Hz to 800 Hz in imu.py
(ACC_CONF 0xA9 -> 0xAB, GYR_CONF 0xE9 -> 0xEB; check the ODR table in the BMI270 datasheet).
"""
import time

N = 256
PERIOD_US = 500
IMU_AT = (8, 16, 32, 64)        # sample indices = 4, 8, 16, 32 ms after the trigger


def capture_with_imu(piezo, imu, first=None):
    """Returns (256 piezo samples, [gyro_4ms, gyro_8ms, gyro_16ms, gyro_32ms])."""
    buf = [0] * N
    gyro = []
    i = 0
    if first is not None:
        buf[0] = first
        i = 1
    t = time.ticks_us()
    while i < N:
        t = time.ticks_add(t, PERIOD_US)
        while time.ticks_diff(t, time.ticks_us()) > 0:
            pass
        if i in IMU_AT:
            a, g = imu.read()
            gyro.append(g)
        else:
            buf[i] = piezo.read()
        i += 1
    for k in IMU_AT:
        buf[k] = (buf[k - 1] + buf[k + 1]) // 2
    return buf, gyro
