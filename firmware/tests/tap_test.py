"""Tap the frame near the piezo: prints band energies so you can see sweet vs frame taps."""
import time
from piezo import Piezo
import features

p = Piezo(34)
print("offset", p.offset)
while True:
    w = p.window()
    if max(abs(v) for v in w) > 200:
        print(features.piezo_features(w))
        time.sleep_ms(500)
