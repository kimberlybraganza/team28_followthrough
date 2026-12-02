# Firmware: build and test steps

Board: Adafruit Feather ESP32 V2 · IMU: SparkFun Micro 6DoF BMI270 (I2C 0x68, Qwiic) — an ICM-20948 also works, `imu.py` detects which one is connected · piezo on the frame · LiPo.

## 1. Wiring

| From | To | Notes |
|---|---|---|
| BMI270 Qwiic / header pins | Feather STEMMA QT port | STEMMA QT = Qwiic. Using header pins: black GND, red 3V, blue SDA, yellow SCL. Port power is switched by GPIO 2 (the code turns it on). |
| Piezo red (+) | 10 kΩ (R3) → A2 / GPIO34 | Series resistor limits current into the pin |
| Piezo black (−) | GND | |
| 1 MΩ (R1) | 3V → A2 node | Bias divider: holds A2 at ~1.65 V |
| 1 MΩ (R2) | A2 node → GND | |
| Schottky D1 | anode A2, cathode 3V | Clamps spikes above 3.3 V (band on 3V side) |
| Schottky D2 | anode GND, cathode A2 | Clamps spikes below 0 V (band on A2 side) |
| LiPo | Feather JST battery jack | Check polarity (red = +) before plugging in. Charges over USB-C. |

Status LED (GPIO13) and the user button (GPIO38) are on the board already.

## 2. Flash and copy files

1. MicroPython should already be on the board from the labs. Check in the REPL:
   `import ulab` — if it works you get the fast FFT; if not, the code falls back to a
   pure-Python FFT (slower but fine). Only reflash if you want ulab.
2. `cp config.example.py config.py`, then set Wi-Fi, `SERVER_URL`, `PLAYER`.
3. Copy everything: `mpremote cp *.py :`, `mpremote cp tests/*.py :` and
   **`mpremote cp bmi270_config.bin :`** (the BMI270 won't start without it)
   (or use Thonny's upload).

## 3. Bench tests (in order, before touching main.py)

Stop `main.py` with Ctrl-C if it's running, then in the REPL:

| Test | Run | Pass when |
|---|---|---|
| I2C | `import i2c_scan` | prints `['0x68']` (BMI270) or `['0x69']` (ICM-20948) |
| IMU | `import imu_test` | prints which chip it found; flat on table: one accel axis ≈ ±1.0, gyro ≈ 0; rotating the board changes gyro |
| Piezo | `import piezo_test` | rest level ~1900–2200; tapping the frame gives peaks of several hundred |
| FFT | `import tap_test` | taps print band energies; string-center taps vs frame taps look different |

## 4. Full loop

Reset the board (keep the racket still for 1 s while the piezo calibrates).
Press the button → 1 long blink = session started. Swing; each detected shot blinks
once and prints `stroke contact speed`. Press again → uploads (2 blinks = OK,
5 fast blinks = Wi-Fi/upload failed, shots stay on flash and retry next time).

## 5. Tuning on court (Dec 2)

- **Missed shots:** lower `PIEZO_TRIGGER`. **Extra shots from bumps:** raise it.
- **Real shots rejected:** lower `SWING_START_DPS` (the gyro must pass this before impact).
- **Tap tests** (sweet vs mishit, no swing): set `REQUIRE_SWING = False`,
  `LABEL_STROKE = "none"`, `LABEL_CONTACT = "sweet"` or `"mishit"`.
- **Hitting blocks:** `REQUIRE_SWING = True`, `LABEL_STROKE` = the stroke you're hitting,
  `LABEL_CONTACT = "unknown"`. One session per stroke type per player.
- Gyro reads above 2000 °/s and accel above 16 g clip — note it in the report.

## 6. Mounting

IMU and Feather held rigidly in the box (hot glue or screws); piezo taped directly to the
frame with electrical tape, outside the box; LiPo cushioned with foam.

## After training

`ml/src/export.py` overwrites `models.py`. Copy the new `models.py` to the board and set
`MODE = "coach"` for the demo.
