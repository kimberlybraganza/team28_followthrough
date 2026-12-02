"""Shot detection: a hit is an accel-magnitude spike above a threshold,
with a refractory period so one shot isn't counted twice."""
import math
import time


def mag(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


class ImpactDetector:
    def __init__(self, threshold_g, refractory_ms):
        self.threshold = threshold_g
        self.refractory = refractory_ms
        self.last_hit = -100000

    def check(self, accel):
        now = time.ticks_ms()
        if time.ticks_diff(now, self.last_hit) < self.refractory:
            return False
        if mag(accel) >= self.threshold:
            self.last_hit = now
            return True
        return False
