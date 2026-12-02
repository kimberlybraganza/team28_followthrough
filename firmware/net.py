"""Wi-Fi + upload. Owner: CE/EE #2."""
import network
import time
import json

try:
    import urequests as requests
except ImportError:
    import requests


def connect(ssid, password, timeout_s=15):
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    if not wlan.isconnected():
        wlan.connect(ssid, password)
        t0 = time.time()
        while not wlan.isconnected():
            if time.time() - t0 > timeout_s:
                return False
            time.sleep(0.2)
    return True


def upload(server_url, shots):
    """POST a list of shots in one request. Returns True on success."""
    if not shots:
        return True
    try:
        r = requests.post(server_url + "/api/shots", data=json.dumps(shots),
                          headers={"Content-Type": "application/json"})
        ok = r.status_code == 200
        r.close()
        return ok
    except Exception as e:
        print("upload failed:", e)
        return False
