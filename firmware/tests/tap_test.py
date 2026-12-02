"""Step 4 test: tap the strings center vs the frame. Prints band energies and FFT time."""
import time
from piezo import Piezo
import features

p = Piezo(34)
print("rest", p.offset, "ulab" if features.HAVE_ULAB else "pure-Python FFT")
while True:
    v = p.read()
    if abs(v) > 400:
        w = p.capture(v)
        t = time.ticks_ms()
        f = features.piezo_features(w)
        print(f, "fft ms:", time.ticks_diff(time.ticks_ms(), t))
        time.sleep_ms(500)
