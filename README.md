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
- **Not observable from 15 joints:** wrist bend/twist, raised shoulders, arm
  support, load and grip. Wrists default to neutral, so Use Case C (sewing,
  bangle work) **under-scores wrist risk** unless an assessor adds it.
- **Rotation strain numbers are a simulation.** Station rates were chosen so the
  unrotated shift peaks near 691; the reduction shows the scheduler works under
  that model, not a measured health benefit.
- **L5/S1 torque is a static estimate** assuming 70 kg body mass and 0.5 m torso.
- **Sensors are simulated** in the dashboard; ESP32 firmware is not included.
- The LED tower only informs people. It never controls machinery and is not a
  fire alarm. The IR flame input is experimental.
- Webcam use assumes a roughly level camera with the whole body in view.

## Privacy

Video is processed in memory and never written or uploaded. The audit log holds
events with anonymous worker IDs, no images.
