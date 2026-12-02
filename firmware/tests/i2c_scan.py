from machine import I2C, Pin
i2c = I2C(0, sda=Pin(22), scl=Pin(20), freq=400000)
print([hex(a) for a in i2c.scan()])   # expect '0x69' for the ICM-20948
