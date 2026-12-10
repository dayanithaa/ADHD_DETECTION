/**
 * Task 3: Memory-Guided Saccade Task (Yoo et al., 2024 — Frontiers in Psychiatry 15:1337595)
 *
 * 36 trials (+ practice):
 * 1. Central fixation point for 1000 ms
 * 2. Peripheral target for 500 ms (while central FP stays visible)
 * 3. Remove peripheral target; central FP remains for 1000 ms (memory delay)
 * 4. Remove central FP (go signal) -> memory-guided response period
 */

import { Clock } from '../clock.js';

function shuffle(arr) {
  const copy = arr.slice();
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function buildMemorySchedule(taskCfg, count, isPractice) {
  const locs = taskCfg.target_locations || [
    { id: 'left_far', norm_x: 0.14, norm_y: 0.50 },
    { id: 'left_near', norm_x: 0.30, norm_y: 0.50 },
    { id: 'right_near', norm_x: 0.70, norm_y: 0.50 },
    { id: 'right_far', norm_x: 0.86, norm_y: 0.50 },
  ];
  const pool = [];
  for (let i = 0; i < count; i += 1) {
    pool.push(locs[i % locs.length]);
  }
  const ordered = taskCfg.randomize_locations !== false ? shuffle(pool) : pool;
  return ordered.map((loc, idx) => ({
    trialIndex: idx + 1,
    trialId: isPractice ? `MGS_PRAC_${String(idx + 1).padStart(2, '0')}` : `MGS_${String(idx + 1).padStart(2, '0')}`,
    isPractice,
    location: loc,
  }));
}

export async function runMemoryGuidedSaccadeTask(ctx) {
  const { stageEl, config, logger, recorder, updateProgress, setPracticeBanner, abortSignal, checkPause, includePractice } = ctx;
  const taskCfg = config.tasks.memory_guided_saccade;

  const initFpMs = taskCfg.initial_fixation_ms ?? 1000;
  const flashMs = taskCfg.target_flash_ms ?? 500;
  const delayMs = taskCfg.memory_delay_ms ?? 1000;
  const respMs = taskCfg.response_period_ms ?? 1500;
  const itiMs = taskCfg.inter_trial_interval_ms ?? 1000;

  const practiceList = includePractice && (taskCfg.practice_trials || 0) > 0
    ? buildMemorySchedule(taskCfg, taskCfg.practice_trials, true)
    : [];
  const mainList = buildMemorySchedule(taskCfg, taskCfg.trial_count ?? 36, false);
  const schedule = [...practiceList, ...mainList];

  let completedMain = 0;

  for (const trial of schedule) {
    if (abortSignal.aborted) break;
    await checkPause();
    if (abortSignal.aborted) break;

    setPracticeBanner(trial.isPractice);
    updateProgress(
      trial.isPractice
        ? `Practice ${trial.trialIndex} / ${practiceList.length}`
        : `Trial ${trial.trialIndex} / ${mainList.length}`
    );

    const trialOnsetMs = Clock.nowMs();

    // Step 1: Central FP for 1000 ms
    stageEl.innerHTML = '<div class="fixation-cross"></div>';
    const fpOnsetMs = await Clock.waitForActualPaint();
    const fpFrameTs = recorder.getLatestFrameTimestamp();
    const fpRect = stageEl.querySelector('.fixation-cross')?.getBoundingClientRect();

    await Clock.waitMs(initFpMs, abortSignal);
    if (abortSignal.aborted) {
      await _logIncomplete(logger, trial, trialOnsetMs, fpOnsetMs, null, null, null, null, null);
      break;
    }

    // Step 2: Peripheral target flashes for 500 ms while central FP stays on
    stageEl.innerHTML = `
      <div class="fixation-cross"></div>
      <div class="peripheral-target" style="left:${trial.location.norm_x * 100}%; top:${trial.location.norm_y * 100}%;">
        <div class="memory-dot"></div>
      </div>
    `;
    const targetOnsetMs = await Clock.waitForActualPaint();
    const targetFrameTs = recorder.getLatestFrameTimestamp();
    const tEl = stageEl.querySelector('.peripheral-target');
    const tRect = tEl ? tEl.getBoundingClientRect() : { left: 0, top: 0, width: 54, height: 54 };

    await Clock.waitMs(flashMs, abortSignal);
    if (abortSignal.aborted) {
      await _logIncomplete(logger, trial, trialOnsetMs, fpOnsetMs, null, targetOnsetMs, Clock.nowMs(), null, null);
      break;
    }

    // Step 3: Remove peripheral target; keep central FP for memory delay (1000 ms)
    stageEl.innerHTML = '<div class="fixation-cross"></div>';
    const targetOffsetMs = await Clock.waitForActualPaint();

    await Clock.waitMs(delayMs, abortSignal);
    if (abortSignal.aborted) {
      await _logIncomplete(logger, trial, trialOnsetMs, fpOnsetMs, Clock.nowMs(), targetOnsetMs, targetOffsetMs, null, null);
      break;
    }

    // Step 4 & 5: Remove central FP (Go signal) -> Memory-guided response period
    stageEl.innerHTML = '';
    const fpOffsetMs = await Clock.waitForActualPaint();
    const respOnsetMs = fpOffsetMs;
    const respFrameTs = recorder.getLatestFrameTimestamp();

    await Clock.waitMs(respMs, abortSignal);
    const respOffsetMs = Clock.nowMs();
    const trialOffsetMs = respOffsetMs;
    const status = abortSignal.aborted ? 'incomplete' : 'completed';

    // Log fixation point
    logger.addStimulusEvent({
      task_id: 'memory_guided_saccade',
      trial_id: trial.trialId,
      is_practice: trial.isPractice,
      event_type: 'fixation_point',
      stimulus_id: 'central_fp',
      stimulus_onset_ms: fpOnsetMs,
      stimulus_offset_ms: fpOffsetMs,
      frame_timestamp_ms: fpFrameTs,
      stimulus_x: fpRect ? Number(fpRect.left.toFixed(2)) : null,
      stimulus_y: fpRect ? Number(fpRect.top.toFixed(2)) : null,
      stimulus_w: fpRect ? Number(fpRect.width.toFixed(2)) : 44,
      stimulus_h: fpRect ? Number(fpRect.height.toFixed(2)) : 44,
      screen_w: window.innerWidth,
      screen_h: window.innerHeight,
      target_location: 'center',
      trial_completion_status: status,
      metadata: { initial_fixation_ms: initFpMs, memory_delay_ms: delayMs },
    });

    // Log peripheral target flash
    logger.addStimulusEvent({
      task_id: 'memory_guided_saccade',
      trial_id: trial.trialId,
      is_practice: trial.isPractice,
      event_type: 'peripheral_target_flash',
      stimulus_id: `mgs_target_${trial.location.id}`,
      stimulus_onset_ms: targetOnsetMs,
      stimulus_offset_ms: targetOffsetMs,
      frame_timestamp_ms: targetFrameTs,
      stimulus_x: Number(tRect.left.toFixed(2)),
      stimulus_y: Number(tRect.top.toFixed(2)),
      stimulus_w: Number(tRect.width.toFixed(2)),
      stimulus_h: Number(tRect.height.toFixed(2)),
      screen_w: window.innerWidth,
      screen_h: window.innerHeight,
      target_location: trial.location.id,
      correct_response: trial.location.id,
      trial_completion_status: status,
      metadata: { norm_x: trial.location.norm_x, norm_y: trial.location.norm_y },
    });

    // Log memory-guided response period
    logger.addStimulusEvent({
      task_id: 'memory_guided_saccade',
      trial_id: trial.trialId,
      is_practice: trial.isPractice,
      event_type: 'memory_guided_response_period',
      stimulus_id: `mgs_response_${trial.location.id}`,
      stimulus_onset_ms: respOnsetMs,
      stimulus_offset_ms: respOffsetMs,
      frame_timestamp_ms: respFrameTs,
      stimulus_x: Number(tRect.left.toFixed(2)),
      stimulus_y: Number(tRect.top.toFixed(2)),
      stimulus_w: Number(tRect.width.toFixed(2)),
      stimulus_h: Number(tRect.height.toFixed(2)),
      screen_w: window.innerWidth,
      screen_h: window.innerHeight,
      target_location: trial.location.id,
      correct_response: trial.location.id,
      trial_completion_status: status,
      metadata: { remembered_norm_x: trial.location.norm_x, remembered_norm_y: trial.location.norm_y },
    });

    logger.addTrialMetadata({
      task_id: 'memory_guided_saccade',
      trial_id: trial.trialId,
      trial_index: trial.trialIndex,
      is_practice: trial.isPractice,
      stimulus_id: `mgs_target_${trial.location.id}`,
      condition: 'memory_guided',
      target_location: trial.location.id,
      trial_onset_ms: trialOnsetMs,
      trial_offset_ms: trialOffsetMs,
      stimulus_onset_ms: targetOnsetMs,
      stimulus_offset_ms: targetOffsetMs,
      fixation_onset_ms: fpOnsetMs,
      fixation_offset_ms: fpOffsetMs,
      correct_response: trial.location.id,
      trial_completion_status: status,
      metadata: {
        memory_response_onset_ms: respOnsetMs,
        memory_response_offset_ms: respOffsetMs,
        norm_x: trial.location.norm_x,
        norm_y: trial.location.norm_y,
      },
    });

    await logger.flush();

    if (!trial.isPractice && status === 'completed') {
      completedMain += 1;
    }

    if (!abortSignal.aborted) {
      await Clock.waitMs(itiMs, abortSignal);
    }
  }

  setPracticeBanner(false);
  return { completedTrials: completedMain, expectedTrials: mainList.length };
}

async function _logIncomplete(logger, trial, trialOnsetMs, fpOnsetMs, fpOffsetMs, targetOnsetMs, targetOffsetMs, respOnsetMs, respOffsetMs) {
  logger.addTrialMetadata({
    task_id: 'memory_guided_saccade',
    trial_id: trial.trialId,
    trial_index: trial.trialIndex,
    is_practice: trial.isPractice,
    stimulus_id: `mgs_target_${trial.location.id}`,
    condition: 'memory_guided',
    target_location: trial.location.id,
    trial_onset_ms: trialOnsetMs,
    trial_offset_ms: Clock.nowMs(),
    stimulus_onset_ms: targetOnsetMs,
    stimulus_offset_ms: targetOffsetMs,
    fixation_onset_ms: fpOnsetMs,
    fixation_offset_ms: fpOffsetMs,
    correct_response: trial.location.id,
    trial_completion_status: 'incomplete',
    metadata: { aborted: true, memory_response_onset_ms: respOnsetMs, memory_response_offset_ms: respOffsetMs },
  });
  await logger.flush();
}
