"""Wi-Fi + upload. Owner: CE/EE #2."""
import network
import time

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
    print("wifi ok", wlan.ifconfig()[0])
    return True


def disconnect():
    wlan = network.WLAN(network.STA_IF)
    wlan.disconnect()
    wlan.active(False)          # saves battery during play


def upload_lines(server_url, lines, batch=10):
    """POST shots (already JSON strings) in batches. Returns the lines that failed."""
    failed = []
    for i in range(0, len(lines), batch):
        chunk = lines[i:i + batch]
        body = "[" + ",".join(chunk) + "]"
        try:
            r = requests.post(server_url + "/api/shots", data=body,
                              headers={"Content-Type": "application/json"})
            ok = r.status_code == 200
            r.close()
        except Exception as e:
            print("upload error:", e)
            ok = False
        if not ok:
            failed.extend(chunk)
    return failed
