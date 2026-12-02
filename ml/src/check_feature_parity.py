"""Run the training features on a recorded piezo window and print them.
Compare with the numbers the ESP32 prints for the same window (firmware/tests/tap_test.py).
They should match to ~3 decimal places."""
import json
import sys
from features import piezo_features

shot = json.loads(open(sys.argv[1]).readline())   # a collect-mode shot with raw.piezo
print("laptop:", piezo_features(shot["raw"]["piezo"]))
print("racket:", shot.get("features"))
