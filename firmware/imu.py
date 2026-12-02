"""ICM-20948 minimal driver (accel + gyro only) over I2C at 0x69.

Ranges: accel +/-16 g, gyro +/-2000 dps. Magnetometer is not used.
"""
import struct
import time

ADDR = 0x69
REG_BANK_SEL = 0x7F
WHO_AM_I = 0x00          # bank 0, should read 0xEA
PWR_MGMT_1 = 0x06
ACCEL_XOUT_H = 0x2D      # bank 0, 12 bytes accel+gyro
GYRO_CONFIG_1 = 0x01     # bank 2
ACCEL_CONFIG = 0x14      # bank 2

ACCEL_LSB_PER_G = 2048.0     # +/-16 g
GYRO_LSB_PER_DPS = 16.4      # +/-2000 dps


class ICM20948:
    def __init__(self, i2c, addr=ADDR):
        self.i2c = i2c
        self.addr = addr
        self._bank(0)
        who = self._r(WHO_AM_I, 1)[0]
        if who != 0xEA:
            raise OSError("ICM-20948 not found (WHO_AM_I=0x%02X)" % who)
        self._w(PWR_MGMT_1, 0x80)        # reset
        time.sleep_ms(50)
        self._w(PWR_MGMT_1, 0x01)        # wake, auto clock
        time.sleep_ms(20)
        self._bank(2)
        self._w(GYRO_CONFIG_1, (3 << 1) | 1)   # 2000 dps, DLPF on
        self._w(ACCEL_CONFIG, (3 << 1) | 1)    # 16 g, DLPF on
        self._bank(0)

    def _bank(self, b):
        self._w(REG_BANK_SEL, b << 4)

    def _w(self, reg, val):
        self.i2c.writeto_mem(self.addr, reg, bytes([val]))

    def _r(self, reg, n):
        return self.i2c.readfrom_mem(self.addr, reg, n)

    def read(self):
        """Returns (ax, ay, az) in g and (gx, gy, gz) in deg/s."""
        ax, ay, az, gx, gy, gz = struct.unpack(">hhhhhh", self._r(ACCEL_XOUT_H, 12))
        a = (ax / ACCEL_LSB_PER_G, ay / ACCEL_LSB_PER_G, az / ACCEL_LSB_PER_G)
        g = (gx / GYRO_LSB_PER_DPS, gy / GYRO_LSB_PER_DPS, gz / GYRO_LSB_PER_DPS)
        return a, g
