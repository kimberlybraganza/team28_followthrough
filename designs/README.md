# Designs

| File | What it shows |
|---|---|
| `system_architecture.png` | End-to-end architecture: racket sensors → ESP32 (on-device FFT + two decision trees) → HTTP → Flask/SQLite on a Google Cloud VM → phone website and LLM coach |
| `piezo_circuit.png` | Piezo bias and input-protection circuit (R1/R2 1 MΩ divider, R3 10 kΩ series, D1/D2 Schottky clamps) into ADC pin A2 / GPIO34 |
| `sensor_layout.png` | Labelled photo of where each part sits on the racket throat |
| `prototype_photo.jpg` | The complete prototype on the racket |
| `protoboard_photo.jpg` | The protoboard with the bias/protection circuit |
| `poster_overview.png` | Project poster: current prototype, concept enclosure (render, not built) and mobile website (illustrative mockup) |
| `video_slides/` | The 10 slides used in the demo video, in video order |

Full wiring table: `firmware/README.md`, section 1.
