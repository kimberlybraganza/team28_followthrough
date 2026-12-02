"""Piezo disc on the frame, biased to ~1.65 V, read on A2 (GPIO34, ADC1)."""
from machine import ADC, Pin
import time


class Piezo:
    def __init__(self, pin):
        self.adc = ADC(Pin(pin))
        self.adc.atten(ADC.ATTN_11DB)     # full 0-3.3 V range
        self.adc.width(ADC.WIDTH_12BIT)
        self.offset = self.calibrate()

    def calibrate(self, n=200):
        """Average the resting level so samples are centered on 0."""
        s = 0
        for _ in range(n):
            s += self.adc.read()
        return s // n

    def window(self, n=256, period_us=500):
        """Grab n samples at ~2 kHz (500 us). Returns a list centered on 0."""
        buf = [0] * n
        t = time.ticks_us()
        for i in range(n):
            buf[i] = self.adc.read() - self.offset
            t = time.ticks_add(t, period_us)
            while time.ticks_diff(t, time.ticks_us()) > 0:
                pass
        return buf
