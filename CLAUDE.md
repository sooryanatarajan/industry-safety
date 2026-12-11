# ERGOSENSE — Worker-First Ergonomic Safety System (EL Phase-II Implementation)

## Core Philosophy & Privacy Rules (From Presentation)
- **Worker-First, Zero Surveillance**: Fix workstations and share hard tasks fairly; never blame or rank individual workers.
- **100% Edge Privacy**: Process all webcam video locally on-device; never save or upload raw worker video.
- **Strict Safety Boundaries**:
  - The LED tower NEVER stops or controls machinery and NEVER replaces fire alarms or emergency procedures.
  - Every alert, response, supervisor approval/rejection, and worker refusal is logged for the safety committee.
  - Workers have a "Discomfort" / "Not confident at this station" button and the right to refuse a rotation move.

## CP3D Dataset (`data/CP3D/`)
- Files present: `Subject {i}_CVRE_subject{i}_joint_3d.json` and `Subject {i}_CVRE_subject{i}_data.json` for `i = 1..6`.
- **Subject-Disjoint Split**: Train on Subjects 1–4; Validate/Test on Subjects 5–6.
- **CRITICAL**: Inspect ONLY top-level keys and first 2 entries via a 10-line Python snippet before building `cp3d_loader.py`. NEVER print or `cat` full JSON files.

## Technical Architecture
1. **15-Joint Canonical Graph (`src/pose_extractor.py` & `src/cp3d_loader.py`)**:
   - Map MediaPipe `pose_world_landmarks` (33 joints) and CP3D 3D joints to 15 shared anatomical nodes:
     `0: Nose, 1: Mid_Shoulder (Neck), 2: R_Shoulder, 3: R_Elbow, 4: R_Wrist, 5: L_Shoulder, 6: L_Elbow, 7: L_Wrist, 8: Mid_Hip (Root), 9: R_Hip, 10: R_Knee, 11: R_Ankle, 12: L_Hip, 13: L_Knee, 14: L_Ankle`.
   - Root-normalize at `Mid_Hip (0,0,0)` and scale by torso length (`||Neck - Mid_Hip||`).
   - Sliding windows of `T = 30` frames -> `[B, C=3, T=30, V=15]`.

2. **Bilateral REBA & RULA Scorer (`src/reba_rules.py`)**:
   - Implement exact 1–15 REBA lookup tables (Hignett & McAtamney, 2000) taking worst-case bilateral (left/right) joint angles + load/force and coupling modifiers.
   - Include a RULA upper-limb scoring mode for seated sewing/bangle tasks (Use Case C).

3. **Physics-Informed ST-GCN + Transformer Model (`src/model.py` & `src/pinn_loss.py`)**:
   - **ST-GCN**: Spatial graph convolutions over the 15-joint bone adjacency matrix + temporal 1D convolutions.
   - **Transformer Encoder**: 2-layer temporal Transformer modeling posture hold duration and repetition frequency across `T=30`.
   - **Dual Heads**: (A) Continuous REBA score (1–15) & risk tier (`Low: 1-3, Medium: 4-7, High: 8-10, Very High: 11-15`); (B) Next-frame 3D joint positions `[B, 3, T, V]` + L5/S1 spinal torque estimate.
   - **PINN Loss**: `L_REBA + lambda1 * L_bone_length + lambda2 * L_spinal_torque + lambda3 * L_kinematic_smoothness`.

4. **Shift Strain, Sensor Pod & LED Rules (`src/shift_engine.py`)**:
   - Accumulate per-station strain across an 8-hour shift (`4 workers x 4 stations`).
   - **ESP32 Sensor Pod**: Sensirion SHT40 (Temp °C, RH %), ROHM BH1750 (Lux), experimental IR Flame sensor, and Worker Discomfort button.
   - **LED Tower States**:
     - `GREEN`: System monitoring (all readings inside site-set limits; explicitly labeled "Monitoring — NOT 'workplace is safe'").
     - `AMBER`: High REBA held for set duration, Temp/RH or Lux outside site limit, or worker presses "Discomfort" -> notifies supervisor screen + station LED.
     - `RED`: Very high REBA held, critical heat limit exceeded, or experimental IR flame input -> notifies supervisor + safety officer immediately.

5. **Masked PPO Job Rotation (`src/ppo_rotation.py`)**:
   - `MaskablePPO` (`sb3-contrib`) for 4 workers × 4 stations over an 8-hour shift (target: ~42% reduction in peak shift strain vs. unrotated baseline ~691 -> ~400).
   - **Invalid Action Mask**: Strictly blocks stations where `trained[w, s] == 0` OR worker flagged discomfort/refusal.
   - **Exact Preset Use Cases**:
     - **Use Case A (Warehouse Pick & Sort)**: S1 Floor Picking (deep bends), S2 Top-Shelf Put-Away (overhead reach), S3 Sort Conveyor (standing/twisting), S4 Scan & Pack Bench (waist height; lighter, not zero-risk). Allowed swaps: `S1 <-> S4`, `S2 <-> S3` (for trained workers).
     - **Use Case B (Auto-Component Line)**: S1 Wheel & Tyre Fit, S2 Underbody Fastening, S3 Sub-Assembly Bench, S4 Visual Inspection. Exact training matrix:
       `W1: [1, 1, 1, 0]`, `W2: [1, 0, 1, 1]`, `W3: [0, 1, 1, 1]`, `W4: [1, 1, 0, 1]`.
     - **Use Case C (Garment Sewing & Bangle Workshop)**: Seated neck/wrist RULA + lux/heat monitoring.
   - Every PPO rotation suggestion requires explicit **Supervisor Approval** (`[Approve]` / `[Reject]`) before executing.

## Autonomous Execution Rules
- Self-verify every module (`pytest` or `python -c` checks) before moving to the next step.
