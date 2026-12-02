"""IMU drivers: Bosch BMI270 (SparkFun Micro 6DoF, Qwiic) and TDK ICM-20948.

Both are set to +/-16 g and +/-2000 deg/s and give the same read():
    a, g = imu.read()   ->  (ax, ay, az) in g, (gx, gy, gz) in deg/s

Use open_imu(i2c): it scans the bus and picks whichever chip is connected.
"""
import struct
import time

ACCEL_LSB_PER_G = 2048.0     # +/-16 g on both chips
GYRO_LSB_PER_DPS = 16.4      # +/-2000 dps on both chips


class BMI270:
    """Bosch BMI270. Needs bmi270_config.bin (8 KB, from Bosch's BMI270_SensorAPI,
    BSD-3 licence in BMI270_CONFIG_LICENSE.txt) copied to the board."""
    CHIP_ID = 0x00            # reads 0x24
    DATA = 0x0C               # acc x,y,z then gyr x,y,z, 12 bytes little-endian
    INTERNAL_STATUS = 0x21
    ACC_CONF, ACC_RANGE, GYR_CONF, GYR_RANGE = 0x40, 0x41, 0x42, 0x43
    INIT_CTRL, INIT_ADDR_0, INIT_ADDR_1, INIT_DATA = 0x59, 0x5B, 0x5C, 0x5E
    PWR_CONF, PWR_CTRL, CMD = 0x7C, 0x7D, 0x7E

    def __init__(self, i2c, addr=0x68, config_path="bmi270_config.bin"):
        self.i2c = i2c
        self.addr = addr
        cid = self._r(self.CHIP_ID, 1)[0]
        if cid != 0x24:
            raise OSError("BMI270 not found at 0x%02X (chip id 0x%02X)" % (addr, cid))
        self._w(self.CMD, 0xB6)               # soft reset
        time.sleep_ms(5)
        self._w(self.PWR_CONF, 0x00)          # advanced power save off (needed to load config)
        time.sleep_ms(1)
        self._w(self.INIT_CTRL, 0x00)         # start config load
        self._load_config(config_path)
        self._w(self.INIT_CTRL, 0x01)         # finish config load
        time.sleep_ms(30)
        status = self._r(self.INTERNAL_STATUS, 1)[0] & 0x0F
        if status != 0x01:
            raise OSError("BMI270 config load failed (status 0x%02X). Is bmi270_config.bin on the board?" % status)
        self._w(self.PWR_CTRL, 0x0E)          # accel + gyro + temp on
        self._w(self.ACC_CONF, 0xA9)          # 200 Hz, performance mode
        self._w(self.ACC_RANGE, 0x03)         # +/-16 g
        self._w(self.GYR_CONF, 0xE9)          # 200 Hz, performance mode
        self._w(self.GYR_RANGE, 0x00)         # +/-2000 dps
        self._w(self.PWR_CONF, 0x02)          # keep advanced power save off
        time.sleep_ms(50)

    def _load_config(self, path, chunk=32):
        with open(path, "rb") as f:
            data = f.read()
        if len(data) != 8192:
            raise OSError("bmi270_config.bin should be 8192 bytes, got %d" % len(data))
        for i in range(0, len(data), chunk):
            word = i // 2                       # address is in 16-bit words
            self._w(self.INIT_ADDR_0, word & 0x0F)
            self._w(self.INIT_ADDR_1, (word >> 4) & 0xFF)
            self.i2c.writeto_mem(self.addr, self.INIT_DATA, data[i:i + chunk])

    def _w(self, reg, val):
        self.i2c.writeto_mem(self.addr, reg, bytes([val]))

    def _r(self, reg, n):
        return self.i2c.readfrom_mem(self.addr, reg, n)

    def read(self):
        ax, ay, az, gx, gy, gz = struct.unpack("<hhhhhh", self._r(self.DATA, 12))
        return ((ax / ACCEL_LSB_PER_G, ay / ACCEL_LSB_PER_G, az / ACCEL_LSB_PER_G),
                (gx / GYRO_LSB_PER_DPS, gy / GYRO_LSB_PER_DPS, gz / GYRO_LSB_PER_DPS))


class ICM20948:
    """TDK ICM-20948 (Adafruit #4554 / SparkFun 9DoF), accel + gyro only."""
    REG_BANK_SEL = 0x7F
    WHO_AM_I = 0x00           # reads 0xEA
    PWR_MGMT_1 = 0x06
    ACCEL_XOUT_H = 0x2D
    GYRO_CONFIG_1 = 0x01      # bank 2
    ACCEL_CONFIG = 0x14       # bank 2

    def __init__(self, i2c, addr=0x69):
        self.i2c = i2c
        self.addr = addr
        self._bank(0)
        who = self._r(self.WHO_AM_I, 1)[0]
        if who != 0xEA:
            raise OSError("ICM-20948 not found (WHO_AM_I=0x%02X)" % who)
        self._w(self.PWR_MGMT_1, 0x80)
        time.sleep_ms(50)
        self._w(self.PWR_MGMT_1, 0x01)
        time.sleep_ms(20)
        self._bank(2)
        self._w(self.GYRO_CONFIG_1, (3 << 1) | 1)
        self._w(self.ACCEL_CONFIG, (3 << 1) | 1)
        self._bank(0)

    def _bank(self, b):
        self._w(self.REG_BANK_SEL, b << 4)

    def _w(self, reg, val):
        self.i2c.writeto_mem(self.addr, reg, bytes([val]))

    def _r(self, reg, n):
        return self.i2c.readfrom_mem(self.addr, reg, n)

    def read(self):
        ax, ay, az, gx, gy, gz = struct.unpack(">hhhhhh", self._r(self.ACCEL_XOUT_H, 12))
        return ((ax / ACCEL_LSB_PER_G, ay / ACCEL_LSB_PER_G, az / ACCEL_LSB_PER_G),
                (gx / GYRO_LSB_PER_DPS, gy / GYRO_LSB_PER_DPS, gz / GYRO_LSB_PER_DPS))


def open_imu(i2c):
    """Find the IMU on the bus. BMI270 is 0x68 (0x69 with the ADR jumper);
    ICM-20948 is 0x69 (0x68 with its jumper). Check chip IDs to tell them apart."""
    found = i2c.scan()
    for addr in (0x68, 0x69):
        if addr not in found:
            continue
        cid = i2c.readfrom_mem(addr, 0x00, 1)[0]
        if cid == 0x24:
            print("IMU: BMI270 at 0x%02X" % addr)
            return BMI270(i2c, addr)
        if cid == 0xEA:
            print("IMU: ICM-20948 at 0x%02X" % addr)
            return ICM20948(i2c, addr)
    raise OSError("No IMU found. I2C scan: %s" % [hex(a) for a in found])
