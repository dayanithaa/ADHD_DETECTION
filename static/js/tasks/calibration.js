/**
 * Pre-Task Gaze Calibration Screen (Phase 1: preserves targets, timestamps, and calibration.mp4).
 * Performs NO gaze calculation or feature extraction in Phase 1.
 */

import { Clock } from '../clock.js';

export async function runCalibrationTask(ctx) {
  const { stageEl, config, logger, recorder, updateProgress, abortSignal, checkPause } = ctx;
  const calCfg = config.calibration;
  const gridType = calCfg.grid_type || '5-point';
  const points = (calCfg.points && calCfg.points[gridType]) || calCfg.points['5-point'];
  const targetDur = calCfg.target_duration_ms || 2000;
  const transDelay = calCfg.transition_delay_ms || 300;

  const calStartMs = Clock.nowMs();
  const targets = [];

  for (let i = 0; i < points.length; i += 1) {
    if (abortSignal.aborted) break;
    await checkPause();
    if (abortSignal.aborted) break;

    const pt = points[i];
    updateProgress(`Calibration Point ${i + 1} / ${points.length}`);

    stageEl.innerHTML = '';
    const rect = stageEl.getBoundingClientRect();
    const screenX = Number((rect.left + pt.norm_x * rect.width).toFixed(2));
    const screenY = Number((rect.top + pt.norm_y * rect.height).toFixed(2));

    const el = document.createElement('div');
    el.className = 'calib-target';
    el.style.left = `${pt.norm_x * 100}%`;
    el.style.top = `${pt.norm_y * 100}%`;
    el.innerHTML = '<div class="calib-target-inner"></div>';
    stageEl.appendChild(el);

    const onsetMs = await Clock.waitForActualPaint();
    const onsetUtc = Clock.utcIso();
    const onsetFrameTs = recorder.getLatestFrameTimestamp();

    await Clock.waitMs(targetDur, abortSignal);
    stageEl.innerHTML = '';
    const offsetMs = await Clock.waitForActualPaint();
    const offsetUtc = Clock.utcIso();

    const completed = !abortSignal.aborted;
    targets.push({
      point_index: i + 1,
      point_id: pt.point_id,
      norm_x: pt.norm_x,
      norm_y: pt.norm_y,
      screen_x: screenX,
      screen_y: screenY,
      onset_monotonic_ms: onsetMs,
      offset_monotonic_ms: offsetMs,
      frame_timestamp_ms: onsetFrameTs,
      utc_onset: onsetUtc,
      utc_offset: offsetUtc,
    });

    logger.addStimulusEvent({
      task_id: 'calibration',
      trial_id: `CAL_${i + 1}_${pt.point_id}`,
      is_practice: false,
      event_type: 'calibration_target',
      stimulus_id: pt.point_id,
      stimulus_onset_ms: onsetMs,
      stimulus_offset_ms: offsetMs,
      frame_timestamp_ms: onsetFrameTs,
      utc_timestamp: onsetUtc,
      stimulus_x: screenX,
      stimulus_y: screenY,
      stimulus_w: 48,
      stimulus_h: 48,
      screen_w: window.innerWidth,
      screen_h: window.innerHeight,
      target_location: pt.point_id,
      trial_completion_status: completed ? 'completed' : 'incomplete',
      metadata: { grid_type: gridType, norm_x: pt.norm_x, norm_y: pt.norm_y },
    });

    await logger.flush();

    if (!abortSignal.aborted && i < points.length - 1) {
      await Clock.waitMs(transDelay, abortSignal);
    }
  }

  const calEndMs = Clock.nowMs();
  return {
    calibrationPayload: {
      grid_type: gridType,
      screen_width: window.innerWidth,
      screen_height: window.innerHeight,
      device_pixel_ratio: window.devicePixelRatio || 1.0,
      calibration_start_ms: calStartMs,
      calibration_end_ms: calEndMs,
      video_filename: 'calibration.mp4',
      completed: !abortSignal.aborted && targets.length === points.length,
      targets,
      notes: 'Phase 1 calibration capture only; gaze calculations deferred to Phase 2.',
    },
  };
}
