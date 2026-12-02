"""Piezo disc on the frame, biased to ~1.65 V, read on A2 (GPIO34, ADC1).

Values are on a 0-4095 scale and centered on 0 (the resting level is subtracted).
"""
from machine import ADC, Pin
import time

N = 256            # samples per capture (power of 2 for the FFT)
PERIOD_US = 500    # 2 kHz sample rate -> 128 ms window


class Piezo:
    def __init__(self, pin):
        self.adc = ADC(Pin(pin))
        self.adc.atten(ADC.ATTN_11DB)          # full 0-3.3 V range
        self.offset = 0
        self.offset = self.calibrate()

    def raw(self):
        return self.adc.read_u16() >> 4        # 0-4095

    def read(self):
        return self.raw() - self.offset

    def calibrate(self, n=200):
        """Average the resting level. Keep the racket still while this runs."""
        s = 0
        for _ in range(n):
            s += self.raw()
            time.sleep_us(200)
        return s // n

    def capture(self, first=None):
        """Grab N samples at 2 kHz, starting immediately. `first` = the trigger sample."""
        buf = [0] * N
        i = 0
        if first is not None:
            buf[0] = first
            i = 1
        t = time.ticks_us()
        while i < N:
            t = time.ticks_add(t, PERIOD_US)
            while time.ticks_diff(t, time.ticks_us()) > 0:
                pass
            buf[i] = self.read()
            i += 1
        return buf
