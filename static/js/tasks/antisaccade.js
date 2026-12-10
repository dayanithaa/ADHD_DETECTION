/**
 * Task 2: Anti-Saccade Task (Yoo et al., 2024 — Frontiers in Psychiatry 15:1337595)
 *
 * 48 trials (+ practice), 5-second inter-trial interval.
 * Peripheral target randomly left or right; participant instructed to look in the
 * opposite direction. Correct opposite direction is logged silently, NEVER displayed.
 */

import { Clock } from '../clock.js';
import { renderAnimalFaceSvg } from '../stimuli.js';

function shuffle(arr) {
  const copy = arr.slice();
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function buildAntiSaccadeSchedule(taskCfg, count, isPractice) {
  const animals = taskCfg.animal_stimuli || ['bear', 'cat', 'dog', 'fox', 'rabbit', 'panda'];
  const mode = taskCfg.paradigm_mode || 'mixed_gap_overlap';

  const sides = [];
  for (let i = 0; i < count; i += 1) {
    sides.push(i % 2 === 0 ? 'left' : 'right');
  }
  const shuffledSides = taskCfg.randomize_locations !== false ? shuffle(sides) : sides;

  let conditions = [];
  if (mode === 'gap_only') {
    conditions = Array(count).fill('gap');
  } else if (mode === 'overlap_only') {
    conditions = Array(count).fill('overlap');
  } else {
    const gapN = isPractice ? Math.floor(count / 2) : Math.min(count, taskCfg.gap_trials ?? Math.floor(count / 2));
    for (let i = 0; i < count; i += 1) {
      conditions.push(i < gapN ? 'gap' : 'overlap');
    }
    conditions = shuffle(conditions);
  }

  return shuffledSides.map((side, idx) => ({
    trialIndex: idx + 1,
    trialId: isPractice ? `AS_PRAC_${String(idx + 1).padStart(2, '0')}` : `AS_${String(idx + 1).padStart(2, '0')}`,
    isPractice,
    targetSide: side,
    correctOppositeDirection: side === 'left' ? 'right' : 'left',
    condition: conditions[idx],
    animal: animals[idx % animals.length],
  }));
}

export async function runAntiSaccadeTask(ctx) {
  const { stageEl, config, logger, recorder, updateProgress, setPracticeBanner, abortSignal, checkPause, includePractice } = ctx;
  const taskCfg = config.tasks.antisaccade;
  const ecc = taskCfg.target_eccentricity_norm ?? 0.35;
  const fpMs = taskCfg.fixation_duration_ms ?? 1000;
  const gapMs = taskCfg.gap_duration_ms ?? 200;
  const targetMs = taskCfg.target_duration_ms ?? 1000;
  const overlapMs = taskCfg.overlap_duration_ms ?? targetMs;
  const itiMs = taskCfg.inter_trial_interval_ms ?? 5000;

  const practiceList = includePractice && (taskCfg.practice_trials || 0) > 0
    ? buildAntiSaccadeSchedule(taskCfg, taskCfg.practice_trials, true)
    : [];
  const mainList = buildAntiSaccadeSchedule(taskCfg, taskCfg.trial_count ?? 48, false);
  const schedule = [...practiceList, ...mainList];

  let completedMain = 0;

  for (let i = 0; i < schedule.length; i += 1) {
    const trial = schedule[i];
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
    stageEl.innerHTML = '<div class="fixation-cross"></div>';
    const fpOnsetMs = await Clock.waitForActualPaint();
    const fpFrameTs = recorder.getLatestFrameTimestamp();
    const fpRect = stageEl.querySelector('.fixation-cross')?.getBoundingClientRect();

    await Clock.waitMs(fpMs, abortSignal);
    if (abortSignal.aborted) {
      await _logIncomplete(logger, trial, trialOnsetMs, fpOnsetMs, null, null, null, fpFrameTs);
      break;
    }

    let fpOffsetMs = null;
    if (trial.condition === 'gap') {
      stageEl.innerHTML = '';
      fpOffsetMs = await Clock.waitForActualPaint();
      await Clock.waitMs(gapMs, abortSignal);
      if (abortSignal.aborted) {
        await _logIncomplete(logger, trial, trialOnsetMs, fpOnsetMs, fpOffsetMs, null, null, fpFrameTs);
        break;
      }
    }

    // Peripheral target ONLY — never show correct opposite answer!
    const normX = trial.targetSide === 'left' ? 0.5 - ecc : 0.5 + ecc;
    const normY = 0.5;
    stageEl.innerHTML = `
      ${trial.condition === 'overlap' ? '<div class="fixation-cross"></div>' : ''}
      <div class="peripheral-target" style="left:${normX * 100}%; top:${normY * 100}%;">
        ${renderAnimalFaceSvg(trial.animal)}
      </div>
    `;
    const targetOnsetMs = await Clock.waitForActualPaint();
    const targetFrameTs = recorder.getLatestFrameTimestamp();
    const targetEl = stageEl.querySelector('.peripheral-target');
    const tRect = targetEl ? targetEl.getBoundingClientRect() : { left: 0, top: 0, width: 112, height: 112 };

    const holdDur = trial.condition === 'overlap' ? overlapMs : targetMs;
    await Clock.waitMs(holdDur, abortSignal);

    stageEl.innerHTML = '';
    const targetOffsetMs = await Clock.waitForActualPaint();
    if (trial.condition === 'overlap') {
      fpOffsetMs = targetOffsetMs;
    }
    const trialOffsetMs = targetOffsetMs;
    const status = abortSignal.aborted ? 'incomplete' : 'completed';

    logger.addStimulusEvent({
      task_id: 'antisaccade',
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
      metadata: { condition: trial.condition },
    });

    logger.addStimulusEvent({
      task_id: 'antisaccade',
      trial_id: trial.trialId,
      is_practice: trial.isPractice,
      event_type: 'peripheral_target',
      stimulus_id: `animal_${trial.animal}`,
      stimulus_onset_ms: targetOnsetMs,
      stimulus_offset_ms: targetOffsetMs,
      frame_timestamp_ms: targetFrameTs,
      stimulus_x: Number(tRect.left.toFixed(2)),
      stimulus_y: Number(tRect.top.toFixed(2)),
      stimulus_w: Number(tRect.width.toFixed(2)),
      stimulus_h: Number(tRect.height.toFixed(2)),
      screen_w: window.innerWidth,
      screen_h: window.innerHeight,
      target_location: trial.targetSide,
      correct_response: trial.correctOppositeDirection,
      trial_completion_status: status,
      metadata: {
        condition: trial.condition,
        animal: trial.animal,
        norm_x: normX,
        norm_y: normY,
        correct_opposite_direction: trial.correctOppositeDirection,
      },
    });

    logger.addTrialMetadata({
      task_id: 'antisaccade',
      trial_id: trial.trialId,
      trial_index: trial.trialIndex,
      is_practice: trial.isPractice,
      stimulus_id: `animal_${trial.animal}`,
      condition: trial.condition,
      target_location: trial.targetSide,
      trial_onset_ms: trialOnsetMs,
      trial_offset_ms: trialOffsetMs,
      stimulus_onset_ms: targetOnsetMs,
      stimulus_offset_ms: targetOffsetMs,
      fixation_onset_ms: fpOnsetMs,
      fixation_offset_ms: fpOffsetMs,
      correct_response: trial.correctOppositeDirection,
      trial_completion_status: status,
      metadata: {
        animal: trial.animal,
        target_position: trial.targetSide,
        correct_opposite_direction: trial.correctOppositeDirection,
        configured_iti_ms: itiMs,
      },
    });

    await logger.flush();

    if (!trial.isPractice && status === 'completed') {
      completedMain += 1;
    }

    // Enforce the reported 5-second inter-trial interval from trial start to next trial start
    if (!abortSignal.aborted && i < schedule.length - 1) {
      const elapsed = Clock.nowMs() - trialOnsetMs;
      const remaining = Math.max(0, itiMs - elapsed);
      if (remaining > 0) {
        await Clock.waitMs(remaining, abortSignal);
      }
    }
  }

  setPracticeBanner(false);
  return { completedTrials: completedMain, expectedTrials: mainList.length };
}

async function _logIncomplete(logger, trial, trialOnsetMs, fpOnsetMs, fpOffsetMs, targetOnsetMs, targetOffsetMs, frameTs) {
  logger.addTrialMetadata({
    task_id: 'antisaccade',
    trial_id: trial.trialId,
    trial_index: trial.trialIndex,
    is_practice: trial.isPractice,
    stimulus_id: `animal_${trial.animal}`,
    condition: trial.condition,
    target_location: trial.targetSide,
    trial_onset_ms: trialOnsetMs,
    trial_offset_ms: Clock.nowMs(),
    stimulus_onset_ms: targetOnsetMs,
    stimulus_offset_ms: targetOffsetMs,
    fixation_onset_ms: fpOnsetMs,
    fixation_offset_ms: fpOffsetMs,
    correct_response: trial.correctOppositeDirection,
    trial_completion_status: 'incomplete',
    metadata: { aborted: true, frame_timestamp_ms: frameTs },
  });
  await logger.flush();
}
