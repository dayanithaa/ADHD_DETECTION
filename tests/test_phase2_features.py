"""Unit & integration tests with manually verifiable examples for ALL Phase 2 formulas."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from phase2.aoi_analysis import assign_fixations_to_aois, compute_aoi_fixation_metrics
from phase2.config import Phase2Config
from phase2.emotion_features import compute_emotion_duration_features
from phase2.emotion_inference import EmoNetExtractor
from phase2.eye_tracking_features import (
    compute_azevedo_gaze_features,
    compute_wiebe_features,
    compute_yoo_features,
)
from phase2.fixation_detection import (
    detect_azevedo_ivt_events,
    detect_wiebe_nh_events,
    detect_yoo_spatial_fixations,
)
from phase2.gaze_preprocessing import (
    apply_calibration_to_frames,
    fit_openface_calibration,
    preprocess_wiebe_binocular_gaze,
)
from phase2.mediapipe_extractor import MediaPipeFaceExtractor
from phase2.openface_extractor import OpenFaceExtractor
from phase2.participant_aggregation import aggregate_participant_features, build_feature_extraction_report
from phase2.saccade_detection import angular_displacement_deg, extract_yoo_saccades


def test_yoo_spatial_clustering_and_saccade_formulas_exact():
    cfg = Phase2Config(yoo_min_fixation_duration_ms=70.0, yoo_spatial_threshold_px=40.0)
    # Cluster 1: t=0..180 ms (dur=180 ms > 70 -> KEEP) at (200, 500), unit vector pointing straight ahead (0, 0, -1)
    # Cluster X (too short): t=210..260 ms (dur=50 ms <= 70 -> REJECT) at (600, 500)
    # Cluster 2: t=240..480 ms (dur=240 ms > 70 -> KEEP) at (1200, 500), unit vector rotated 30 deg in X
    rad30 = math.radians(30.0)
    u1 = (0.0, 0.0, -1.0)
    u2 = (math.sin(rad30), 0.0, -math.cos(rad30))

    rows = []
    # Cluster 1: 0, 30, 60, 90, 120, 150, 180 ms (duration = 180 ms)
    for t in range(0, 181, 30):
        rows.append({"frame_timestamp_ms": float(t), "cal_gaze_valid": True, "cal_gaze_x_px": 200.0, "cal_gaze_y_px": 500.0, "cal_gaze_x_deg": -10.0, "cal_gaze_y_deg": 0.0, "of_gaze_unit_x": u1[0], "of_gaze_unit_y": u1[1], "of_gaze_unit_z": u1[2]})
    # Short cluster: 200, 220 ms (duration = 20 ms <= 70 -> must be rejected)
    for t in (200, 220):
        rows.append({"frame_timestamp_ms": float(t), "cal_gaze_valid": True, "cal_gaze_x_px": 700.0, "cal_gaze_y_px": 500.0, "cal_gaze_x_deg": 0.0, "cal_gaze_y_deg": 0.0, "of_gaze_unit_x": u1[0], "of_gaze_unit_y": u1[1], "of_gaze_unit_z": u1[2]})
    # Cluster 2: 240..480 ms (duration = 240 ms)
    for t in range(240, 481, 30):
        rows.append({"frame_timestamp_ms": float(t), "cal_gaze_valid": True, "cal_gaze_x_px": 1200.0, "cal_gaze_y_px": 500.0, "cal_gaze_x_deg": 20.0, "cal_gaze_y_deg": 0.0, "of_gaze_unit_x": u2[0], "of_gaze_unit_y": u2[1], "of_gaze_unit_z": u2[2]})

    df = pd.DataFrame(rows)
    fix = detect_yoo_spatial_fixations(df, cfg, "P1", "prosaccade", "PS_01")
    assert len(fix) == 2
    assert fix[0]["duration_ms"] == pytest.approx(180.0, abs=1e-3)
    assert fix[1]["duration_ms"] == pytest.approx(240.0, abs=1e-3)

    sac = extract_yoo_saccades(fix, cfg)
    assert len(sac) == 1
    # Saccade starts at end of fix1 (180) and ends at start of fix2 (240) -> 60 ms
    assert sac[0]["duration_ms"] == pytest.approx(60.0, abs=1e-3)
    # Exact 30.0 degree angular displacement: arccos(u1 . u2) * 180/pi = 30.0
    assert sac[0]["angular_displacement_deg"] == pytest.approx(30.0, abs=1e-3)
    assert angular_displacement_deg(u1, u2) == pytest.approx(30.0, abs=1e-4)

    feats = compute_yoo_features(df, fix, sac, {"trial_onset_ms": 0.0, "trial_offset_ms": 500.0}, None, cfg)
    assert feats["yoo_fixation_count"] == 2
    assert feats["yoo_fixation_total_duration_ms"] == pytest.approx(420.0, abs=1e-3)
    assert feats["yoo_fixation_mean_duration_ms"] == pytest.approx(210.0, abs=1e-3)
    assert feats["yoo_fixation_max_duration_ms"] == pytest.approx(240.0, abs=1e-3)
    assert feats["yoo_saccade_count"] == 1
    assert feats["yoo_saccade_degree_mean"] == pytest.approx(30.0, abs=1e-3)
    assert feats["yoo_saccade_degree_total"] == pytest.approx(30.0, abs=1e-3)
    assert feats["yoo_elapsed_time_ms"] == pytest.approx(500.0, abs=1e-3)


def test_wiebe_nystrom_holmqvist_preprocessing_and_cv_formulas():
    cfg = Phase2Config(wiebe_max_interp_gap_ms=50.0, wiebe_savgol_window_ms=25.0)
    # Create synthetic 120 Hz binocular signal (dt = 8.333 ms, 240 samples = 2.0 s)
    # Fixation 1 (0..600 ms at 0 deg) -> Saccade 1 (600..650 ms to 15 deg, ~300 deg/s)
    # Fixation 2 (650..1300 ms at 15 deg) -> Saccade 2 (1300..1360 ms to -5 deg, ~333 deg/s)
    # Fixation 3 (1360..2000 ms at -5 deg)
    dt = 1000.0 / 120.0
    ts = np.arange(0, 240, dtype=float) * dt
    x = np.zeros_like(ts)
    for i, t in enumerate(ts):
        if t < 600.0:
            x[i] = 0.0
        elif t <= 650.0:
            x[i] = 15.0 * (t - 600.0) / 50.0
        elif t < 1300.0:
            x[i] = 15.0
        elif t <= 1360.0:
            x[i] = 15.0 - 20.0 * (t - 1300.0) / 60.0
        else:
            x[i] = -5.0
    y = np.zeros_like(ts)
    valid = np.ones_like(ts, dtype=bool)
    # Inject one short 25 ms gap (3 samples) inside Fixation 1 -> MUST be interpolated
    valid[20:23] = False
    # Inject one long 150 ms gap (18 samples) inside Fixation 3 -> MUST NOT be interpolated
    valid[195:213] = False

    prep = preprocess_wiebe_binocular_gaze(ts, x, y, valid, x, y, valid, cfg)
    assert prep["sampling_hz"] == pytest.approx(120.0, abs=0.5)
    assert bool(prep["valid"][21]) is True  # Short gap interpolated
    assert bool(prep["valid"][200]) is False  # Long gap NOT bridged

    res = detect_wiebe_nh_events(ts, x, y, valid, x, y, valid, cfg, "P1", "vr_ndp", "T1")
    assert len(res["saccades"]) == 2
    assert len(res["fixations"]) >= 3

    # Manually verifiable CV formula test:
    mock_fix_ndp = [{"duration_ms": 100.0}, {"duration_ms": 200.0}, {"duration_ms": 300.0}]  # mean=200, sd(ddof=1)=100 -> CV=0.5
    mock_fix_dp = [{"duration_ms": 200.0}, {"duration_ms": 400.0}]  # mean=300, sd=141.421356 -> CV=0.47140
    mock_sac_ndp = [
        {"duration_ms": 40.0, "peak_angular_velocity_deg_s": 200.0},
        {"duration_ms": 60.0, "peak_angular_velocity_deg_s": 400.0},
    ]  # mean_dur=50, peak mean=300, peak sd=141.421356 -> CV=0.47140
    wf = compute_wiebe_features(mock_fix_ndp, mock_sac_ndp, mock_fix_dp, strict_replication_eligible=True)
    assert wf["wiebe_mean_saccade_duration_ndp_ms"] == pytest.approx(50.0, abs=1e-3)
    assert wf["wiebe_fixation_duration_cv_ndp"] == pytest.approx(0.5, abs=1e-4)
    assert wf["wiebe_fixation_duration_cv_dp"] == pytest.approx(math.sqrt(2) / 3.0, abs=1e-4)
    assert wf["wiebe_saccade_peak_velocity_cv_ndp"] == pytest.approx(math.sqrt(2) / 3.0, abs=1e-4)

    # Verify strict unavailable gating returns NaN (never fabricates)
    wf_unavail = compute_wiebe_features(mock_fix_ndp, mock_sac_ndp, mock_fix_dp, strict_replication_eligible=False, ineligible_reason="30fps webcam")
    assert wf_unavail["wiebe_strict_replication_available"] is False
    assert math.isnan(wf_unavail["wiebe_saccade_peak_velocity_cv_ndp"])


def test_azevedo_ivt_path_length_interfixation_and_aoi_ratio_exact():
    cfg = Phase2Config(azevedo_min_fixation_duration_ms=100.0, azevedo_ivt_velocity_threshold_deg_s=30.0, max_frame_gap_ms=120.0)
    # Build gaze path with 2 contiguous valid segments separated by an INVALID gap:
    # Segment 1: (0,0) -> (3,4) -> dist = 5.0 px
    # INVALID frame at t=60
    # Segment 2: (100,100) -> (106,108) -> dist = 10.0 px
    # Total path length MUST be 15.0 px (NOT bridging across the invalid frame!)
    df_path = pd.DataFrame([
        {"frame_timestamp_ms": 0.0, "cal_gaze_valid": True, "cal_gaze_x_px": 0.0, "cal_gaze_y_px": 0.0, "cal_gaze_x_deg": 0.0, "cal_gaze_y_deg": 0.0},
        {"frame_timestamp_ms": 30.0, "cal_gaze_valid": True, "cal_gaze_x_px": 3.0, "cal_gaze_y_px": 4.0, "cal_gaze_x_deg": 0.1, "cal_gaze_y_deg": 0.1},
        {"frame_timestamp_ms": 60.0, "cal_gaze_valid": False, "cal_gaze_x_px": np.nan, "cal_gaze_y_px": np.nan, "cal_gaze_x_deg": np.nan, "cal_gaze_y_deg": np.nan},
        {"frame_timestamp_ms": 90.0, "cal_gaze_valid": True, "cal_gaze_x_px": 100.0, "cal_gaze_y_px": 100.0, "cal_gaze_x_deg": 5.0, "cal_gaze_y_deg": 5.0},
        {"frame_timestamp_ms": 120.0, "cal_gaze_valid": True, "cal_gaze_x_px": 106.0, "cal_gaze_y_px": 108.0, "cal_gaze_x_deg": 5.2, "cal_gaze_y_deg": 5.2},
    ])
    mock_fix = [
        {"start_timestamp_ms": 0.0, "end_timestamp_ms": 150.0, "duration_ms": 150.0, "mean_x_px": 100.0, "mean_y_px": 100.0},
        {"start_timestamp_ms": 190.0, "end_timestamp_ms": 440.0, "duration_ms": 250.0, "mean_x_px": 500.0, "mean_y_px": 100.0},
        {"start_timestamp_ms": 520.0, "end_timestamp_ms": 720.0, "duration_ms": 200.0, "mean_x_px": 500.0, "mean_y_px": 500.0},
    ]
    # Interfixation intervals: [190-150=40, 520-440=80] -> sample SD = sqrt(((40-60)^2 + (80-60)^2)/1) = sqrt(800) = 28.28427
    az = compute_azevedo_gaze_features(df_path, mock_fix, cfg)
    assert az["azevedo_gaze_path_length_px"] == pytest.approx(15.0, abs=1e-3)
    assert az["azevedo_ivt_fixation_count"] == 3
    assert az["azevedo_ivt_fixation_mean_duration_ms"] == pytest.approx(200.0, abs=1e-3)
    assert az["azevedo_ivt_fixation_duration_cv"] == pytest.approx(50.0 / 200.0, abs=1e-4)
    assert az["azevedo_interfixation_interval_sd_ms"] == pytest.approx(math.sqrt(800.0), abs=1e-2)

    # I-VT 100 ms threshold check: 80 ms stationary segment rejected, 160 ms stationary segment retained
    rows_ivt = []
    # 80 ms stationary (0..80) -> REJECT (<100 ms)
    for t in (0.0, 40.0, 80.0):
        rows_ivt.append({"frame_timestamp_ms": t, "cal_gaze_valid": True, "cal_gaze_x_px": 100.0, "cal_gaze_y_px": 100.0, "cal_gaze_x_deg": 0.0, "cal_gaze_y_deg": 0.0})
    # Fast saccade jump at t=110 (10 deg in 0.03s = 333 deg/s > 30 deg/s)
    rows_ivt.append({"frame_timestamp_ms": 110.0, "cal_gaze_valid": True, "cal_gaze_x_px": 800.0, "cal_gaze_y_px": 100.0, "cal_gaze_x_deg": 10.0, "cal_gaze_y_deg": 0.0})
    # 160 ms stationary (140..300) -> KEEP (>=100 ms)
    for t in (140.0, 180.0, 220.0, 260.0, 300.0):
        rows_ivt.append({"frame_timestamp_ms": t, "cal_gaze_valid": True, "cal_gaze_x_px": 800.0, "cal_gaze_y_px": 100.0, "cal_gaze_x_deg": 10.0, "cal_gaze_y_deg": 0.0})
    ivt_fix, ivt_sac = detect_azevedo_ivt_events(pd.DataFrame(rows_ivt), cfg, "P1", "rapid_naming", "RN_1")
    assert len(ivt_fix) == 1
    assert ivt_fix[0]["duration_ms"] >= 100.0
    assert len(ivt_sac) >= 1

    # AOI assignment + Emotion allocation + Negative/Positive Ratio + Zero-denominator check
    aois = [
        {"aoi_id": "face_happiness", "aoi_type": "emotion_face", "stimulus_emotion": "happiness", "x": 100, "y": 100, "w": 200, "h": 200},
        {"aoi_id": "face_anger", "aoi_type": "emotion_face", "stimulus_emotion": "anger", "x": 400, "y": 100, "w": 200, "h": 200},
        {"aoi_id": "face_sadness", "aoi_type": "emotion_face", "stimulus_emotion": "sadness", "x": 100, "y": 400, "w": 200, "h": 200},
        {"aoi_id": "face_fear", "aoi_type": "emotion_face", "stimulus_emotion": "fear", "x": 400, "y": 400, "w": 200, "h": 200},
    ]
    fix_list = [
        {"duration_ms": 200.0, "mean_x_px": 150.0, "mean_y_px": 150.0},  # happy
        {"duration_ms": 220.0, "mean_x_px": 180.0, "mean_y_px": 180.0},  # happy
        {"duration_ms": 180.0, "mean_x_px": 450.0, "mean_y_px": 150.0},  # anger
        {"duration_ms": 190.0, "mean_x_px": 460.0, "mean_y_px": 160.0},  # anger
        {"duration_ms": 210.0, "mean_x_px": 150.0, "mean_y_px": 450.0},  # sadness
        {"duration_ms": 250.0, "mean_x_px": 450.0, "mean_y_px": 450.0},  # fear
    ]
    assign_fixations_to_aois(fix_list, aois, margin_px=0.0)
    aoi_m = compute_aoi_fixation_metrics(fix_list, aois)
    assert aoi_m["emotion_aoi_eligible_face_fixations"] == 6
    assert aoi_m["aoi_gaze_proportion_face_happiness"] == pytest.approx(2 / 6, abs=1e-4)
    assert aoi_m["negative_to_positive_fixation_ratio"] == pytest.approx(4 / 2, abs=1e-4)
    assert aoi_m["negative_to_positive_zero_denominator"] is False
    assert math.isnan(aoi_m["aoi_fixation_count_face_surprise"])  # 5th emotion not shown -> NaN

    # Zero denominator case (no happy face fixations)
    fix_zero_pos = [f for f in fix_list if f["aoi"] != "face_happiness"]
    aoi_zero = compute_aoi_fixation_metrics(fix_zero_pos, aois)
    assert math.isnan(aoi_zero["negative_to_positive_fixation_ratio"])
    assert aoi_zero["negative_to_positive_zero_denominator"] is True


def test_emotion_duration_actual_timestamps_and_missing_face_exclusion():
    cfg = Phase2Config(max_frame_gap_ms=120.0)
    # Irregular timestamps:
    # t=0 (happiness, dt to next=40 ms)
    # t=40 (happiness, dt to next=50 ms) -> happiness = 90 ms
    # t=90 (INVALID FACE, emonet_valid=False) -> EXCLUDED (never treated as neutral!)
    # t=140 (anger, dt to next=60 ms) -> anger = 60 ms
    # t=200 (neutral, trailing frame -> fallback median dt=50 ms) -> neutral = 50 ms
    # Total valid observation time = 90 + 60 + 50 = 200 ms
    df = pd.DataFrame([
        {"frame_timestamp_ms": 0.0, "emonet_valid": True, "emonet_predicted_emotion": "happiness", "emonet_valence": 0.7, "emonet_arousal": 0.3},
        {"frame_timestamp_ms": 40.0, "emonet_valid": True, "emonet_predicted_emotion": "happiness", "emonet_valence": 0.8, "emonet_arousal": 0.4},
        {"frame_timestamp_ms": 90.0, "emonet_valid": False, "emonet_predicted_emotion": "", "emonet_valence": np.nan, "emonet_arousal": np.nan},
        {"frame_timestamp_ms": 140.0, "emonet_valid": True, "emonet_predicted_emotion": "anger", "emonet_valence": -0.6, "emonet_arousal": 0.6},
        {"frame_timestamp_ms": 200.0, "emonet_valid": True, "emonet_predicted_emotion": "neutral", "emonet_valence": 0.0, "emonet_arousal": 0.0},
    ])
    em = compute_emotion_duration_features(df, cfg)
    assert em["emotion_valid_face_frames"] == 4
    assert em["emotion_valid_observation_time_ms"] == pytest.approx(200.0, abs=1e-2)
    assert em["emonet_duration_ms_happiness"] == pytest.approx(90.0, abs=1e-2)
    assert em["emonet_duration_ms_anger"] == pytest.approx(60.0, abs=1e-2)
    assert em["emonet_duration_ms_neutral"] == pytest.approx(50.0, abs=1e-2)
    assert em["emonet_fraction_happiness"] == pytest.approx(90.0 / 200.0, abs=1e-4)
    assert em["emonet_fraction_anger"] == pytest.approx(60.0 / 200.0, abs=1e-4)
    assert em["emonet_fraction_neutral"] == pytest.approx(50.0 / 200.0, abs=1e-4)
    # Excluded under-specified metrics must NOT exist
    for forbidden in ("emotion_intensity", "emotion_transition_rate", "valence_balance", "AII", "OCI", "ERI", "VEI", "SEI"):
        assert forbidden not in em


def test_openface_csv_parsing_and_calibration_loto_validation(tmp_path: Path):
    cfg = Phase2Config()
    # Create 5-point OpenFace calibration CSV with exact linear gaze relationship + 1 invalid frame
    targets = [
        {"point_index": 1, "point_id": "C", "screen_x": 960.0, "screen_y": 540.0, "onset_monotonic_ms": 0.0, "offset_monotonic_ms": 1000.0},
        {"point_index": 2, "point_id": "TL", "screen_x": 288.0, "screen_y": 162.0, "onset_monotonic_ms": 1100.0, "offset_monotonic_ms": 2100.0},
        {"point_index": 3, "point_id": "TR", "screen_x": 1632.0, "screen_y": 162.0, "onset_monotonic_ms": 2200.0, "offset_monotonic_ms": 3200.0},
        {"point_index": 4, "point_id": "BL", "screen_x": 288.0, "screen_y": 918.0, "onset_monotonic_ms": 3300.0, "offset_monotonic_ms": 4300.0},
        {"point_index": 5, "point_id": "BR", "screen_x": 1632.0, "screen_y": 918.0, "onset_monotonic_ms": 4400.0, "offset_monotonic_ms": 5400.0},
    ]
    of_rows = []
    ts_list = []
    frame_no = 1
    for tg in targets:
        gx = (tg["screen_x"] - 960.0) / 2000.0
        gy = (tg["screen_y"] - 540.0) / 2000.0
        for k in range(10):
            t_ms = tg["onset_monotonic_ms"] + 250.0 + k * 50.0
            ts_list.append(t_ms)
            # Mark first frame of TL invalid (success=0) to confirm invalid preservation
            is_bad = (tg["point_id"] == "TL" and k == 0)
            of_rows.append({
                "frame": frame_no, "face_id": 0, "timestamp": t_ms / 1000.0,
                "confidence": 0.10 if is_bad else 0.96, "success": 0 if is_bad else 1,
                "gaze_0_x": gx, "gaze_0_y": gy, "gaze_0_z": -1.0,
                "gaze_1_x": gx, "gaze_1_y": gy, "gaze_1_z": -1.0,
                "gaze_angle_x": gx, "gaze_angle_y": gy,
                "pose_Tx": 0.0, "pose_Ty": 0.0, "pose_Tz": 600.0,
                "pose_Rx": 0.0, "pose_Ry": 0.0, "pose_Rz": 0.0,
            })
            frame_no += 1

    csv_path = tmp_path / "calibration.csv"
    pd.DataFrame(of_rows).to_csv(csv_path, index=False)

    extractor = OpenFaceExtractor(min_confidence=0.70)
    parsed, meta = extractor.parse_openface_csv(csv_path, expected_n_frames=len(of_rows))
    assert meta["openface_available"] is True
    assert meta["valid_frames"] == len(of_rows) - 1
    assert parsed[10]["of_gaze_valid"] is False
    assert math.isnan(parsed[10]["of_gaze_angle_x"])

    cal_df = pd.DataFrame(parsed)
    cal_df["frame_timestamp_ms"] = ts_list
    cal_model = fit_openface_calibration(cal_df, {"screen_width": 1920, "screen_height": 1080, "targets": targets}, cfg)
    assert cal_model.is_valid is True
    assert cal_model.loto_cv_rmse_px < 10.0

    mapped = apply_calibration_to_frames(cal_df, cal_model, cfg)
    assert bool(mapped.loc[10, "cal_gaze_valid"]) is False
    assert mapped.loc[0, "cal_gaze_x_px"] == pytest.approx(960.0, abs=10.0)


def test_mediapipe_and_emonet_real_checkpoints_and_feature_report():
    cfg = Phase2Config()
    mp_ext = MediaPipeFaceExtractor(cfg.mediapipe_model_path)
    assert mp_ext.available is True, mp_ext.unavailable_reason

    # Blank frame -> mp_face_valid must be False cleanly
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    mp_out = mp_ext.process_video_frames([blank], np.array([0.0]))
    assert mp_out[0]["mp_face_valid"] is False

    em_ext = EmoNetExtractor(cfg.emonet_checkpoint_path, device="cpu")
    assert em_ext.available is True, em_ext.unavailable_reason
    assert em_ext.schema_info["raw_output_type"] == "logits"
    assert em_ext.schema_info["supports_valence_arousal"] is True

    # Run real EmoNet forward pass on one of our bundled 256x256 facial cards to verify softmax & valence/arousal bounds
    from PIL import Image

    sample_face = Path("stimuli/emotion_naming/generated/ID01_happiness.png")
    crop = np.asarray(Image.open(sample_face).convert("RGB").resize((256, 256)), dtype=np.uint8)
    preds = em_ext.predict_crops([crop])
    assert preds[0]["emonet_valid"] is True
    prob_sum = sum(preds[0][f"emonet_prob_{c}"] for c in em_ext.schema_info["classes"].values())
    assert prob_sum == pytest.approx(1.0, abs=1e-3)
    assert -1.0 <= preds[0]["emonet_valence"] <= 1.0
    assert -1.0 <= preds[0]["emonet_arousal"] <= 1.0

    # Verify feature extraction report explicitly includes excluded under-specified metrics
    rep = build_feature_extraction_report(cfg)
    assert "emotion_intensity" in set(rep["feature_name"])
    assert "composite_indices_AII_OCI_ERI_VEI_SEI" in set(rep["feature_name"])
    assert len(rep) >= 15
