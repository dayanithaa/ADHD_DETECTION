# Task-Based ADHD Research Recording System (Phase 1)

A reproducible, paper-aligned task presentation, continuous webcam recording, and synchronized event-logging system for ADHD screening research.

> **Phase 1 Scope Restriction:** This application handles **only** task presentation, pre-task calibration capture, continuous full-frame webcam recording, monotonic event logging, and structured session storage. It intentionally contains **no** MediaPipe feature extraction, OpenFace gaze analysis, EmoNet emotion inference, fixation/saccade detection, feature fusion, or ADHD classification (all deferred to Phase 2).

---

## 1. Research References

- **Paper 1 — Yoo et al. (2024):** *Development of an innovative approach using portable eye tracking to assist ADHD screening: a machine learning study.* Frontiers in Psychiatry, 15:1337595. DOI: `10.3389/fpsyt.2024.1337595` (Tasks 1–5).
- **Paper 2 — Azevedo et al. (2026):** *Neurobiosensory and Visual Patterns of Attentional and Emotional Functioning in Children Using Machine Learning: Cross-Sectional Study.* JMIR Pediatrics and Parenting, 2026 (Tasks 6–7).

---

## 2. Installation & Run Commands

### Prerequisites
- Python **3.10+** (tested on Python 3.13.3)
- Modern Chromium-based browser (Chrome / Edge recommended for `MediaRecorder` H.264 MP4 + `requestVideoFrameCallback`)
- Webcam positioned approximately at participant eye level

### Install Dependencies
```powershell
python -m pip install -r requirements.txt
```
*(Includes `imageio-ffmpeg`, which bundles a static FFmpeg binary so WebM-to-MP4 normalization and MP4 verification work without separate system FFmpeg installation.)*

### Generate / Verify Documented Stimulus Assets (Optional — also auto-runs on startup)
```powershell
python scripts/generate_stimuli.py
```

### Start the Recording Application
```powershell
python run.py
```
Then open **http://127.0.0.1:8000** in your browser.

To bind a different host/port:
```powershell
python run.py --host 127.0.0.1 --port 8080
```

### Run Automated Verification Tests
```powershell
python -m pytest -v tests/test_phase1_system.py
```

### Run End-to-End Test Session (`TEST_P001`)
```powershell
python scripts/run_test_session.py
```

---

## 3. Data Storage Structure

Every participant session creates an isolated, self-contained directory:

```text
data/
  <participant_id>/
    <session_id>/
      videos/
        calibration.mp4
        prosaccade.mp4
        antisaccade.mp4
        memory_guided_saccade.mp4
        change_detection.mp4
        stroop.mp4
        rapid_naming.mp4
        emotion_naming.mp4
      task_logs/
        stimulus_events.csv
        response_events.csv
        trial_metadata.csv
        frame_timestamps.csv
      metadata/
        participant_session.json
        recording_metadata.json
        calibration_metadata.json
        task_configuration.json
```

### Timestamp Synchronization Architecture
- **Common Monotonic Clock:** Both stimulus presentation (`requestAnimationFrame`) and webcam frame logging (`HTMLVideoElement.requestVideoFrameCallback`) use the browser's single monotonic high-resolution clock (`performance.now()`), anchored to `performance.timeOrigin`, UTC wall-clock ISO timestamps, and backend `time.perf_counter_ns()` via `/clock-sync` handshakes before and after every task.
- **Actual Presentation Timing:** Stimulus onset/offset timestamps are captured via double-`requestAnimationFrame` (`Clock.waitForActualPaint()`) after the browser commits the rendered frame, rather than when JavaScript schedules a timer.
- **Continuous Full-Frame MP4 Video:** Each task (and calibration) is recorded continuously into its own `.mp4` video without cropping the face or eye region. Native browser `video/mp4` is fast-remuxed with `+faststart`; browser `video/webm` fallback is automatically transcoded to H.264 `.mp4` (`CRF 18`, `yuv420p`) while preserving exact per-frame timestamps in `task_logs/frame_timestamps.csv` and video diagnostics (`width`, `height`, `reported_fps`, `measured_fps`, `presented_frames`, `estimated_dropped_frames`, `mp4_probe`) in `metadata/recording_metadata.json`.
- **Incomplete / Failed Sessions:** Stopping early or interrupting a task flushes all partial trial logs and saves the partial video flagged with `is_incomplete_recording: true` — failed or incomplete trials are never discarded.

---

## 4. Source-Mapping Tables for All Seven Tasks

### Task 1: Pro-Saccade Task (`prosaccade.mp4`)

| Field | Details |
|---|---|
| **Research Paper** | Yoo et al. (2024), *Frontiers in Psychiatry* 15:1337595 (Fig. 1, Supp. Fig. 1) |
| **Original Task Protocol** | Central fixation point (FP) held 1000 ms, followed by either a **Gap** condition (FP disappears → 200 ms blank → eccentric animal-face target on left/right) or an **Overlap** condition (FP remains illuminated while peripheral target is displayed for 1000 ms). Randomized left/right target locations. Practice stimuli provided before task. |
| **Implemented Task Protocol** | Full-screen dark stage with central fixation cross (+), randomized left/right animal-face SVG targets (`bear`, `cat`, `dog`, `fox`, `rabbit`, `panda`), mixed Gap (15) & Overlap (15) trials randomized, preceded by 4 practice trials (configurable). Logs fixation onset/offset, target onset/offset, screen coordinates, target location, and nearest webcam frame timestamp. |
| **Trial Count** | **30** experimental trials (+ 4 configurable practice trials) |
| **Stimulus Timing** | Initial FP: **1000 ms**; Gap blank: **200 ms**; Target / Overlap hold: **1000 ms**; ITI: **1000 ms** (editable) |
| **Missing / Ambiguous Info** | Exact gap vs. overlap split within the 30 trials, practice trial count, ITI duration, and exact visual-angle eccentricity are depicted in Supplementary Fig. 1 rather than enumerated numerically in main text. All are exposed as editable fields in `task_configuration.json`. |

---

### Task 2: Anti-Saccade Task (`antisaccade.mp4`)

| Field | Details |
|---|---|
| **Research Paper** | Yoo et al. (2024), *Frontiers in Psychiatry* 15:1337595 (Fig. 1, Supp. Fig. 2) |
| **Original Task Protocol** | Mirrors Pro-Saccade stimulus presentation; participant maintains central fixation and upon peripheral left/right target onset must suppress looking at it and look in the opposite direction across the vertical meridian. 48 trials spaced 5 seconds apart. Practice stimuli provided. |
| **Implemented Task Protocol** | Central fixation cross (+), randomized left/right peripheral animal-face target (24 left, 24 right; mixed Gap/Overlap), strict **5000 ms** inter-trial interval. Correct opposite direction (`left`/`right`) is logged silently and **never displayed** during the trial. Preceded by 4 configurable practice trials. |
| **Trial Count** | **48** experimental trials (+ 4 configurable practice trials) |
| **Stimulus Timing** | Initial FP: **1000 ms**; Gap: **200 ms**; Target: **1000 ms**; Trial-to-trial ITI: **5000 ms** |
| **Missing / Ambiguous Info** | Exact gap/overlap ratio within the 48 trials and practice count are not enumerated numerically in main text; exposed as editable fields in `task_configuration.json`. |

---

### Task 3: Memory-Guided Saccade Task (`memory_guided_saccade.mp4`)

| Field | Details |
|---|---|
| **Research Paper** | Yoo et al. (2024), *Frontiers in Psychiatry* 15:1337595 (Fig. 1, Supp. Fig. 3) |
| **Original Task Protocol** | Central FP displayed for 1000 ms → peripheral target presented for 500 ms while FP remains on → peripheral target disappears while central FP remains illuminated for an additional 1000 ms (memory delay) → central FP disappears (go signal) → participant looks toward remembered target location. Randomized locations across 36 trials. |
| **Implemented Task Protocol** | Exact sequential reproduction: 1000 ms central FP → 500 ms peripheral blue target flash (FP stays on) → target off + 1000 ms FP memory delay → FP off → blank memory-guided response window (default 1500 ms, editable) → 1000 ms ITI. Randomized across 4 balanced horizontal locations (9 each = 36). Logs FP onset/offset, target onset/offset, and response-period onset/offset. |
| **Trial Count** | **36** experimental trials (+ 4 configurable practice trials) |
| **Stimulus Timing** | Initial FP: **1000 ms**; Target flash: **500 ms**; Post-target FP delay: **1000 ms**; Response window: **1500 ms** (editable); ITI: **1000 ms** (editable) |
| **Missing / Ambiguous Info** | Exact duration of the post-FP-offset response window, ITI, and exact peripheral spatial coordinates are not printed numerically in main text; exposed as editable fields in `task_configuration.json`. |

---

### Task 4: Change Detection Task (`change_detection.mp4`)

| Field | Details |
|---|---|
| **Research Paper** | Yoo et al. (2024), *Frontiers in Psychiatry* 15:1337595 (Fig. 1, Supp. Fig. 4) |
| **Original Task Protocol** | 15 image pairs with subtle differences in **colour**, **location**, or **presence/absence** (center & periphery). Flicker sequence: Image 1 (**240 ms**) → black screen (**80 ms**) → Image 2 (**240 ms**) → black screen (**80 ms**), cycling. **Verified progression rule:** touching the screen displays a circle showing the chosen spot; if correct, immediately advances to next image pair; if incorrect or unfound, automatically advances after **20 seconds**. |
| **Implemented Task Protocol** | Preloads all PNG pairs to avoid network jitter. Runs exact 240 ms / 80 ms / 240 ms / 80 ms flicker loop. Clicking/touching displays a yellow selection circle (`show_selection_circle: true`) and logs coordinates & latency. Correct selection advances immediately; incorrect/no selection continues until the **20,000 ms** timeout then advances automatically without revealing the answer. |
| **Trial Count** | **15** experimental image pairs (5 colour, 5 location, 5 presence/absence) + 2 practice pairs |
| **Stimulus Timing** | Image 1: **240 ms**; Black screen: **80 ms**; Image 2: **240 ms**; Timeout on incorrect/unfound: **20,000 ms** |
| **Missing / Ambiguous Info** | Original proprietary scene photographs are not published. Bundled with a fixed, documented set of 15 multi-object visual scenes (`stimuli/change_detection/generated/`) replaceable via `stimuli/change_detection/manifest.json`. |

---

### Task 5: Stroop Task (`stroop.mp4`)

| Field | Details |
|---|---|
| **Research Paper** | Yoo et al. (2024), *Frontiers in Psychiatry* 15:1337595 (Fig. 1, Supp. Fig. 5) |
| **Original Task Protocol** | 4 colour names in black text (`Malgun Gothic`, size 144) displayed inside a coloured rectangle; congruent & incongruent combinations. Participant presses the button at the bottom corresponding to the **rectangle's colour** (ignoring the written word). Stimulus shown up to **5000 ms**, followed by **2000 ms** central FP signaling trial change. |
| **Implemented Task Protocol** | 4 English colour words (`RED`, `BLUE`, `GREEN`, `YELLOW`) rendered in bold black text inside a coloured rectangle with 4 bottom response buttons (and keys `1–4`). Up to 5000 ms response window followed by 2000 ms central FP. No accuracy feedback displayed during trials. |
| **Trial Count** | **Editable** in UI & `task_configuration.json` — presets for **`100` (50 congruent + 50 incongruent)** and **`40` (20 congruent + 20 incongruent)** plus custom counts (+ 4 configurable practice trials) |
| **Stimulus Timing** | Max stimulus duration: **5000 ms**; Inter-trial FP: **2000 ms** |
| **Missing / Ambiguous Info** | **Documented source discrepancy:** Yoo et al. (2024) text states *"a total of 40 trials, including 50 congruent and 50 incongruent trials"* (40 vs. 100). Per research protocol requirements, the trial count is **not silently fixed** and remains editable in both the setup UI and `task_configuration.json`. Language adapted from Korean colour words to English. |

---

### Task 6: Rapid Naming of Shapes and Colours (`rapid_naming.mp4`)

| Field | Details |
|---|---|
| **Research Paper** | Azevedo et al. (2026), *JMIR Pediatrics and Parenting* (adapted from CNAB Rapid Naming of Shapes and Colours, ages 7–15) |
| **Original Task Protocol** | Predefined visual grid containing **triangles, circles, and squares** in **yellow, green, and blue** (CNAB format: 5 sequences × 10 elements = 50 items). Participant names each shape and its colour aloud line by line as quickly and accurately as possible. |
| **Implemented Task Protocol** | Short optional 5-item warm-up strip followed by a fixed, deterministic, documented **5-row × 10-column (50-item)** balanced grid. Upon actual display paint, logs exact screen pixel coordinates `(x, y, w, h)`, row, col, shape, and colour of all 50 items plus task start/end timestamps. Experimenter can optionally tap `Space` (or click items) to record item-by-item response sequence timestamps and press `Enter` / Complete when finished. |
| **Trial Count** | **1 full grid** (5 rows × 10 columns = **50 shapes**) + optional 5-item practice strip |
| **Stimulus Timing** | Self-paced rapid naming (exact start and completion timestamps logged to millisecond precision) |
| **Missing / Ambiguous Info** | The copyrighted CNAB sheet's verbatim item sequence is not printed in the paper; a fixed, deterministic, documented balanced 5×10 layout (`seed=20260810`) is stored in `task_configuration.json` and logged in `stimulus_events.csv`. |

---

### Task 7: Emotion Naming Task (`emotion_naming.mp4`)

| Field | Details |
|---|---|
| **Research Paper** | Azevedo et al. (2026), *JMIR Pediatrics and Parenting* |
| **Original Task Protocol** | Simultaneously presents **4 facial-expression images**, each depicting a **different** emotion drawn from the 5 fundamental Ekman emotions (**Happiness, Sadness, Anger, Fear, Surprise**). Examiner/prompt asks the participant to identify a specified target emotion. |
| **Implemented Task Protocol** | Displays 4 distinct facial expression images simultaneously in a 2×2 grid (`top_left`, `top_right`, `bottom_left`, `bottom_right`) with target emotion prompt above. Upon paint, logs `image_id`, `stimulus_emotion`, and exact pixel coordinates `(x, y, w, h)` of all 4 faces. Participant clicks/touches the chosen face (or keys `1–4`). **Strict separation:** `stimulus_emotion` is logged per face while `participant_facial_expression` is explicitly stored as `null` (`deferred_to_phase2_emonet`). |
| **Trial Count** | **10** balanced trials default (2 per target emotion, **editable** in UI & config) + 2 practice trials |
| **Stimulus Timing** | Self-paced response window (optional configurable timeout) + **1000 ms** ITI (editable) |
| **Missing / Ambiguous Info** | Azevedo et al. (2026) does not enumerate a single fixed trial-count integer, exposure cutoff, or publish raw face photographs. Bundled with a fixed documented 4-identity × 5-emotion Ekman card set (`stimuli/emotion_naming/generated/`), with automatic drop-in replacement for licensed photographic datasets (e.g., KDEF, NimStim, AffectNet) via `stimuli/emotion_naming/manifest.json`. |

---

## 5. Documented Deviations & Custom Stimulus Replacement

1. **Change Detection & Emotion Naming Visual Assets:** Because neither paper publishes raw image files, fixed documented PNG stimulus sets are bundled and logged by ID. Drop-in `manifest.json` loaders in `stimuli/change_detection/` and `stimuli/emotion_naming/` allow swapping in clinical/licensed photographic sets without modifying application code.
2. **Stroop Language & Trial Count:** Words are rendered in English (`RED`, `BLUE`, `GREEN`, `YELLOW`) using `'Malgun Gothic', 'Segoe UI', sans-serif`, and both reported trial-count interpretations (`100` vs. `40`) are selectable before each session.
3. **Webcam Verification Mode:** A clearly labeled opt-in *Synthetic Test Camera* checkbox is available strictly for headless/no-webcam software testing and is explicitly recorded as `"camera_mode": "virtual_test"` in `recording_metadata.json`. Real participant sessions default to `"camera_mode": "webcam"`.

---

# Phase 2: Eye-Tracking and Facial Emotion Feature Extraction Pipeline

Phase 2 converts Phase 1 participant recordings into clean, reproducible, participant-level feature datasets following `ADHD_ML_Research_Brief_Expanded_Methodology.docx` (Sections 8–16). **No multimodal fusion, model training, or ADHD classification is implemented in Phase 2.**

## 6. Phase 2 Installation, Model Setup & Run Commands

```powershell
# 1. Install Phase 1 + Phase 2 dependencies (MediaPipe, OpenCV, PyTorch, SciPy, Pandas)
python -m pip install -r requirements.txt

# 2. Download official MediaPipe Face Landmarker & Toisoul et al. (2021) EmoNet (emonet_8.pth)
python scripts/setup_phase2_models.py

# 3. Download official OpenFace 2.2.0 (Win x64) + CEN patch-expert models into tools/openface/
python scripts/setup_openface.py

# 4. Run Phase 2 on any participant session (auto-discovers tools/openface/FeatureExtraction.exe)
python scripts/run_phase2.py --participant P001
# Optional custom OpenFace binary override:
python scripts/run_phase2.py --participant P001 --openface-bin "C:\path\to\OpenFace\FeatureExtraction.exe"

# 5. Run Phase 2 formula & model unit tests
python -m pytest -v tests/test_phase2_features.py

# 6. Run live OpenFace + MediaPipe + EmoNet end-to-end verification on real human face videos
python scripts/run_live_openface_session.py
```

## 7. Phase 2 Model Inspection & Output Schema

| Component | Exact Version / Checkpoint | Verified Output Schema & Role |
|---|---|---|
| **MediaPipe Face Landmarker** | `mediapipe` Tasks API + `models/face_landmarker.task` (float16) | 478 3D face + iris landmarks, 52 blendshapes, 4×4 facial transformation matrix (pitch/yaw/roll), EAR blink check, face bounding box. **Used strictly for face geometry, cropping, and QC—NEVER treated as calibrated screen gaze.** |
| **OpenFace 2.x** | Configurable CLI (`--openface-bin` / `OPENFACE_BIN`) or `openface/<task_id>.csv` | `gaze_0_x/y/z`, `gaze_1_x/y/z`, `gaze_angle_x/y`, head pose (`pose_T*/R*`), `confidence`, `success`, `AU*_r/c`. Invalid frames (`success == 0` or `confidence < 0.70`) remain `NaN`. Calibrated to screen px & visual-angle degrees via Leave-One-Target-Out (LOTO) validated regression. |
| **EmoNet** | Toisoul et al. (2021) `face-analysis/emonet` (`models/emonet/emonet_8.pth`) | 256×256 RGB `[0, 1]` face crops → raw unnormalized **logits** (length 8) converted via `torch.softmax(logits, dim=1)` into `{neutral, happiness, sadness, surprise, fear, disgust, anger, contempt}` + continuous `valence` & `arousal` clamped to `[-1, 1]`. Model substitution for Azevedo et al. (2026) HSE-AffectNet. |

## 8. Phase 2 Output Files

Written per session into `data/<participant_id>/<session_id>/phase2_features/`:

- `frame_level_features.csv`: Per-frame synchronized MediaPipe geometry, OpenFace raw + calibrated gaze, EmoNet probabilities/label/valence/arousal, and validity flags.
- `fixation_events.csv`: Detector-separated fixation events (`yoo_spatial_clustering_inspired`, `azevedo_ivt`, or `wiebe_nystrom_holmqvist`) with start/end timestamps, duration, mean gaze position, AOI, and explicit parameters.
- `saccade_events.csv`: Detector-separated saccade events with start/end timestamps, duration, angular displacement (`θ = arccos(u_start · u_end) × 180/π`), and peak angular velocity where supported.
- `trial_level_features.csv`: Task-mapped trial-level features keeping Tasks 1–5 (Yoo) and Tasks 6–7 (Azevedo) cleanly separated.
- `participant_level_features.csv`: Trial-level means & SDs per task/condition/AOI/emotion + missing-data indicators + feature provenance.
- `feature_extraction_report.csv`: Complete mathematical formula, source paper, detector, input model, evidence status, missing parameters, replication status, and deviations for every included and excluded feature.
- `quality_control_report.json`: Full audit across all 12 Section 10 data-quality checks.

