"""Step 3 test: resting value and live readings. Rest should be ~2048 (1.65 V);
tapping the frame should swing well above/below it."""
import time
from piezo import Piezo
p = Piezo(34)
print("rest level:", p.offset, "(expect ~1900-2200)")
peak = 0
t0 = time.ticks_ms()
while True:
    v = abs(p.read())
    peak = max(peak, v)
    if time.ticks_diff(time.ticks_ms(), t0) > 500:
        print("peak in last 0.5 s:", peak)
        peak = 0
        t0 = time.ticks_ms()
