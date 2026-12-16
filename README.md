# ERGOSENSE — Worker-First Ergonomic Safety System (EL Phase-II)

Fix workstations and share hard tasks fairly. Never blame or rank workers.

## Run

```powershell
pip install -r requirements.txt
```
```powershell
streamlit run app.py
```

The dashboard listens on `localhost` only. Choose **Demo replay** to try it without a camera.

## Real sensors (ESP32 pod)

An ESP32 with a DHT22 or DHT11 (temperature, humidity) and an LDR board (light) can replace
the sidebar sliders. Wiring and flashing steps are in `firmware/README.md`.

- Sidebar: **Sensor source > Real pod**, pick the COM port, **Connect**.
- The LDR board is digital: it only says "bright enough" or "too dark". Turn its
  blue dial until it flips at the lowest light you accept; below that the tower
  goes AMBER. (An analog LDR or a BH1750 would give real lux; the dashboard keeps
  an analog calibration for boards that report a raw value.)
- A push button on the pod, or a hand wave at an optional IR obstacle sensor,
  counts as the Discomfort button and is logged the same way.
- If the pod stops talking, the tower shows "Sensor reading unavailable" (AMBER)
  instead of trusting old values.
- **Supervisor: raise RED** sets the tower RED by hand for a hazard no sensor can
  see. It is logged, and is an indication only.
- Limits: the DHT22 is good to about ±0.5 °C and ±2–5% humidity (a DHT11 is rougher: ±2 °C, ±5%), readings are shown as whole numbers, light is pass/fail only, and there is no real flame sensor: the flame input stays
  a simulated, experimental toggle. None of this replaces a fire alarm.

## Show it off

- **Guided demo:** click **▶ Guided demo** in the sidebar. A two-minute scripted
  shift on the replay data walks through normal work, an amber alert, heat, a
  discomfort report, an approved rotation, a red alert and the flame input.
  It uses its own log, so your real records are untouched. Click
  **Leave demo** to go back.
- **Skeleton colours:** green is fine, amber means watch, red means fix, grey
  means the camera cannot see that part.
- **What to fix** and the **risk timeline** update live beside the video.
- **Body part in the red zone:** a part that stays red for the hold time turns the
  tower AMBER even if the overall score is only Medium (REBA rates a deep bend with
  hanging arms and no load low). The hold is **10 s for now, for quick testing;
  the intended site value is 30 s**. Change it under Site limits ("Body part in
  red zone, hold") or the `red_part_hold_s` default in `src/shift_engine.py`.
  The guided demo switches this rule off so its story stays as scripted.
- **Shift report** tab: station-by-station summary and where to start, as a
  page you can download and print to PDF. It names no workers.

## Getting good webcam readings

1. Start monitoring, click **Calibrate**, step back and stand straight for a few
   seconds. Redo it if the camera moves.
2. Keep head and hips in view. Hidden body parts are not scored; without hips
   there is no REBA score (seated RULA assumes an upright back).
3. Alert timers ignore dips shorter than 1.5 s (a site limit you can change).

## Rebuild the models

```powershell
python -m src.train --epochs 30
```
```powershell
python -m src.ppo_rotation
```
```powershell
python -m pytest
```

## Layout

| File | What it does |
|---|---|
| `src/skeleton.py` | 15-joint canonical graph, CP3D and MediaPipe mapping, normalisation |
| `src/reba_rules.py` | Bilateral REBA (1–15) and RULA (1–7) from the published tables |
| `src/cp3d_loader.py` | Subjects 1–4 train, 5–6 validation, 30-frame windows |
| `src/model.py`, `src/pinn_loss.py` | ST-GCN + Transformer, physics-informed loss, L5/S1 torque |
| `src/train.py` | Training; writes `checkpoints/` and `logs/` |
| `src/shift_engine.py` | Presets, 8-hour strain, LED rules, approval flow, audit log |
| `src/ppo_rotation.py` | Masked PPO rotation and baselines |
| `src/pose_extractor.py`, `src/inference.py`, `app.py` | Webcam/video pose and dashboard |
| `src/calibration.py`, `src/smoothing.py` | Standing calibration and jitter filter |
| `src/sensor_pod.py`, `firmware/` | ESP32 sensor pod: USB reader, light calibration, firmware and wiring |
| `src/advice.py`, `src/report.py`, `src/demo.py` | Body-part colours and fix advice, shift report, guided demo |
| `src/live_stream.py` | Full-frame-rate camera stream to the browser (this machine only) |

## CP3D joint mapping

CP3D gives 21 joints in camera coordinates (mm) with the camera tilted about 18°.
The mapping was inferred from the data, as the files carry no joint names:
midpoints (joint 1 is exactly between shoulders 2 and 5; joint 14 between hips 8
and 11), stable bone lengths, and left/right from the direction the knees bend.
Canonical order uses CP3D joints `[0,1,2,3,4,5,6,7,14,8,9,10,11,12,13]`.

## Results

### Posture model (trained on Subjects 1–4, measured on unseen Subjects 5–6)

| Metric | ST-GCN + Transformer | Naive baseline |
|---|---|---|
| REBA score MAE | **0.63** | 1.77 (always predict the mean) |
| Risk-tier accuracy | **78.1%** | 44.7% (always predict majority) |
| Balanced tier accuracy | 75.1% | — |
| Recall Low / Medium / High | 97% / 62% / 67% | — |
| L5/S1 torque MAE (vs. static formula) | 5.7 Nm | — |
| Next-frame joint error, clean input | 0.0108 | **0.0090** (repeat last frame) |
| Next-frame joint error, noisy input | 0.0258 | 0.0275 (repeat last frame) |

The next-frame head is **weak**: it does not beat repeating the last frame on
clean data and is only about 6% better with noise. Do not rely on it for
forecasting. The best epoch (27 of 30) was picked using Subjects 5–6, so these
figures are slightly optimistic; there is no third held-out set.

### Job rotation (simulated peak shift strain on any one worker)

| Use case | Unrotated | Greedy | Masked PPO | PPO vs. unrotated |
|---|---|---|---|---|
| A Warehouse | 691 | 400 | 400 | −42.1% |
| B Auto line | 691 | 392 | **384** | −44.4% |
| C Sewing/bangle | 691 | 405 | **400** | −42.1% |

Most of the gain comes from rotating at all. PPO adds 1–2% over a simple greedy
rule on B and C, and ties it on A, where alternating is already optimal.

## Limits — read before using on a real floor

- **Model labels come from the REBA rules**, not from ergonomists. The network
  learns to reproduce the rules; its accuracy is agreement with them, not proof
  of injury-risk prediction. The dashboard's alerts use the rules directly.
- **CP3D training data has no "Very High" examples** (no load, grip or duration
  information), so the network cannot be trusted for that tier.
- **Wrist bend is only approximate**, estimated from rough hand points on the
  webcam (not in demo replay), and cannot tell flexion from sideways bend or
  twist. Check Use Case C wrist risk by eye.
- **Not observable at all:** raised shoulders, arm support, load and grip.
- **Rotation strain numbers are a simulation.** Station rates were chosen so the
  unrotated shift peaks near 691; the reduction shows the scheduler works under
  that model, not a measured health benefit.
- **L5/S1 torque is a static estimate** assuming 70 kg body mass and 0.5 m torso.
- **Sensors are simulated** in the dashboard; ESP32 firmware is not included.
- The LED tower only informs people. It never controls machinery and is not a
  fire alarm. The IR flame input is experimental.
- Webcam use works best with the whole body in view and after calibration.

## Privacy

Video is processed in memory and never written or uploaded. The audit log holds
events with anonymous worker IDs, no images.
