/**
 * Task 4: Change Detection Task (Yoo et al., 2024 — Frontiers in Psychiatry 15:1337595)
 *
 * 15 image pairs (+ practice) with differences in colour, location, or presence/absence.
 * Sequence: Image 1 (240 ms) -> Black screen (80 ms) -> Image 2 (240 ms) -> Black screen (80 ms) ...
 *
 * Verified progression rule from Yoo et al. (2024):
 * - Touching/clicking the image displays a selection circle showing what the participant chose.
 * - If the participant answers correctly, immediately advance to the next image pair.
 * - If incorrect or not found, automatically advance after 20 seconds (20,000 ms).
 */

import { Clock } from '../clock.js';

function preloadImage(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(img);
    img.src = url;
  });
}

function isPointInTarget(normX, normY, targetRegions, fallbackRadius) {
  for (const reg of targetRegions || []) {
    const dx = normX - reg.norm_x;
    const dy = normY - reg.norm_y;
    const r = reg.radius_norm || fallbackRadius || 0.085;
    if (Math.hypot(dx, dy) <= r) {
      return true;
    }
  }
  return false;
}

export async function runChangeDetectionTask(ctx) {
  const { stageEl, config, stimuli, logger, recorder, updateProgress, setPracticeBanner, abortSignal, checkPause, includePractice } = ctx;
  const taskCfg = config.tasks.change_detection;
  const manifest = stimuli.change_detection;

  const img1Ms = taskCfg.image1_duration_ms ?? 240;
  const blankMs = taskCfg.blank_duration_ms ?? 80;
  const img2Ms = taskCfg.image2_duration_ms ?? 240;
  const timeoutMs = taskCfg.incorrect_timeout_ms ?? 20000;
  const itiMs = taskCfg.inter_trial_interval_ms ?? 800;
  const showCircle = taskCfg.show_selection_circle !== false;
  const hitRadius = taskCfg.hit_radius_norm ?? 0.085;

  const practicePairs = includePractice ? (manifest.practice_pairs || []).slice(0, taskCfg.practice_trials ?? 2) : [];
  const mainPairs = (manifest.trial_pairs || []).slice(0, taskCfg.trial_count ?? 15);
  const allPairs = [
    ...practicePairs.map((p, i) => ({ ...p, isPractice: true, idx: i + 1 })),
    ...mainPairs.map((p, i) => ({ ...p, isPractice: false, idx: i + 1 })),
  ];

  // Preload all images up front so 240ms/80ms flicker never stalls on network I/O
  await Promise.all(allPairs.flatMap((p) => [preloadImage(p.image_a_url), preloadImage(p.image_b_url)]));

  let completedMain = 0;

  for (const pair of allPairs) {
    if (abortSignal.aborted) break;
    await checkPause();
    if (abortSignal.aborted) break;

    setPracticeBanner(pair.isPractice);
    updateProgress(
      pair.isPractice
        ? `Practice Pair ${pair.idx} / ${practicePairs.length}`
        : `Image Pair ${pair.idx} / ${mainPairs.length}`
    );

    stageEl.innerHTML = `
      <div class="cd-frame" id="cd-frame">
        <img id="cd-img" alt="Change detection stimulus" />
      </div>
    `;
    const frameEl = stageEl.querySelector('#cd-frame');
    const imgEl = stageEl.querySelector('#cd-img');
    const frameRect = frameEl.getBoundingClientRect();

    const trialAbort = new AbortController();
    const onGlobalAbort = () => trialAbort.abort();
    abortSignal.addEventListener('abort', onGlobalAbort, { once: true });

    let solved = false;
    let firstClick = null;
    let lastClick = null;
    let clickCount = 0;
    let trialOnsetMs = null;
    let firstImg1OnsetMs = null;
    let firstBlankOnsetMs = null;
    let firstImg2OnsetMs = null;
    let cycleCount = 0;

    const onFrameClick = (ev) => {
      if (trialAbort.signal.aborted || solved) return;
      const rect = frameEl.getBoundingClientRect();
      const clickTs = Clock.nowMs();
      const frameTs = recorder.getLatestFrameTimestamp();
      const relX = (ev.clientX - rect.left) / rect.width;
      const relY = (ev.clientY - rect.top) / rect.height;
      const clampedX = Math.max(0, Math.min(1, Number(relX.toFixed(4))));
      const clampedY = Math.max(0, Math.min(1, Number(relY.toFixed(4))));

      // Per Yoo et al. (2024): display a selection circle where the participant touched/clicked
      if (showCircle) {
        const existing = frameEl.querySelector('.cd-selection-circle');
        if (existing) existing.remove();
        const circle = document.createElement('div');
        circle.className = 'cd-selection-circle';
        circle.style.left = `${clampedX * 100}%`;
        circle.style.top = `${clampedY * 100}%`;
        frameEl.appendChild(circle);
      }

      const correct = isPointInTarget(clampedX, clampedY, pair.target_regions, hitRadius);
      clickCount += 1;
      const clickInfo = {
        norm_x: clampedX,
        norm_y: clampedY,
        screen_x: Number(ev.clientX.toFixed(2)),
        screen_y: Number(ev.clientY.toFixed(2)),
        timestamp_ms: clickTs,
        latency_ms: trialOnsetMs != null ? Number((clickTs - trialOnsetMs).toFixed(3)) : null,
        is_correct: correct,
      };
      if (!firstClick) firstClick = clickInfo;
      lastClick = clickInfo;

      logger.addResponseEvent({
        task_id: 'change_detection',
        trial_id: pair.pair_id,
        is_practice: pair.isPractice,
        stimulus_id: pair.pair_id,
        target_location: pair.region,
        correct_response: pair.correct_answer,
        participant_response: `click(${clampedX},${clampedY})`,
        is_correct: correct,
        stimulus_onset_ms: trialOnsetMs,
        response_timestamp_ms: clickTs,
        response_latency_ms: clickInfo.latency_ms,
        frame_timestamp_ms: frameTs,
        click_x: clickInfo.screen_x,
        click_y: clickInfo.screen_y,
        trial_completion_status: correct ? 'completed_correct' : 'incorrect_waiting_timeout',
        metadata: {
          click_number: clickCount,
          difference_category: pair.difference_category,
          norm_x: clampedX,
          norm_y: clampedY,
        },
      });

      // Verified Yoo et al. (2024) rule: correct -> immediately advance; incorrect -> wait until 20s timeout
      if (correct) {
        solved = true;
        trialAbort.abort();
      }
    };

    frameEl.addEventListener('pointerdown', onFrameClick);

    // 20-second maximum trial timer (verified from Yoo et al., 2024)
    const timeoutId = setTimeout(() => {
      trialAbort.abort();
    }, timeoutMs);

    // Flicker loop: Image 1 (240 ms) -> Black (80 ms) -> Image 2 (240 ms) -> Black (80 ms)
    while (!trialAbort.signal.aborted && !abortSignal.aborted) {
      cycleCount += 1;

      // Image 1 (240 ms)
      imgEl.style.visibility = 'visible';
      imgEl.src = pair.image_a_url;
      const img1Onset = await Clock.waitForActualPaint();
      if (trialOnsetMs === null) {
        trialOnsetMs = img1Onset;
        firstImg1OnsetMs = img1Onset;
      }
      const img1FrameTs = recorder.getLatestFrameTimestamp();
      await Clock.waitMs(img1Ms, trialAbort.signal);
      const img1Offset = Clock.nowMs();

      if (cycleCount === 1) {
        logger.addStimulusEvent({
          task_id: 'change_detection',
          trial_id: pair.pair_id,
          is_practice: pair.isPractice,
          event_type: 'image_1_presentation',
          stimulus_id: `${pair.pair_id}_A`,
          stimulus_onset_ms: img1Onset,
          stimulus_offset_ms: img1Offset,
          frame_timestamp_ms: img1FrameTs,
          stimulus_x: Number(frameRect.left.toFixed(2)),
          stimulus_y: Number(frameRect.top.toFixed(2)),
          stimulus_w: Number(frameRect.width.toFixed(2)),
          stimulus_h: Number(frameRect.height.toFixed(2)),
          screen_w: window.innerWidth,
          screen_h: window.innerHeight,
          target_location: pair.region,
          correct_response: pair.correct_answer,
          metadata: { difference_category: pair.difference_category, cycle: 1 },
        });
      }
      if (trialAbort.signal.aborted || abortSignal.aborted) break;

      // Black screen (80 ms)
      imgEl.style.visibility = 'hidden';
      const blankOnset = await Clock.waitForActualPaint();
      if (firstBlankOnsetMs === null) firstBlankOnsetMs = blankOnset;
      await Clock.waitMs(blankMs, trialAbort.signal);
      if (trialAbort.signal.aborted || abortSignal.aborted) break;

      // Image 2 (240 ms)
      imgEl.style.visibility = 'visible';
      imgEl.src = pair.image_b_url;
      const img2Onset = await Clock.waitForActualPaint();
      if (firstImg2OnsetMs === null) firstImg2OnsetMs = img2Onset;
      const img2FrameTs = recorder.getLatestFrameTimestamp();
      await Clock.waitMs(img2Ms, trialAbort.signal);
      const img2Offset = Clock.nowMs();

      if (cycleCount === 1) {
        logger.addStimulusEvent({
          task_id: 'change_detection',
          trial_id: pair.pair_id,
          is_practice: pair.isPractice,
          event_type: 'image_2_presentation',
          stimulus_id: `${pair.pair_id}_B`,
          stimulus_onset_ms: img2Onset,
          stimulus_offset_ms: img2Offset,
          frame_timestamp_ms: img2FrameTs,
          stimulus_x: Number(frameRect.left.toFixed(2)),
          stimulus_y: Number(frameRect.top.toFixed(2)),
          stimulus_w: Number(frameRect.width.toFixed(2)),
          stimulus_h: Number(frameRect.height.toFixed(2)),
          screen_w: window.innerWidth,
          screen_h: window.innerHeight,
          target_location: pair.region,
          correct_response: pair.correct_answer,
          metadata: { difference_category: pair.difference_category, cycle: 1 },
        });
      }
      if (trialAbort.signal.aborted || abortSignal.aborted) break;

      // Black screen before next cycle (80 ms)
      imgEl.style.visibility = 'hidden';
      await Clock.waitForActualPaint();
      await Clock.waitMs(blankMs, trialAbort.signal);
    }

    clearTimeout(timeoutId);
    frameEl.removeEventListener('pointerdown', onFrameClick);
    abortSignal.removeEventListener('abort', onGlobalAbort);

    const trialOffsetMs = Clock.nowMs();
    stageEl.innerHTML = '';

    let completionStatus = 'timeout_no_response';
    if (abortSignal.aborted) {
      completionStatus = 'incomplete';
    } else if (solved) {
      completionStatus = 'completed_correct';
    } else if (clickCount > 0) {
      completionStatus = 'timeout_after_incorrect';
    }

    logger.addTrialMetadata({
      task_id: 'change_detection',
      trial_id: pair.pair_id,
      trial_index: pair.idx,
      is_practice: pair.isPractice,
      stimulus_id: pair.pair_id,
      condition: pair.difference_category,
      target_location: pair.region,
      trial_onset_ms: trialOnsetMs,
      trial_offset_ms: trialOffsetMs,
      stimulus_onset_ms: firstImg1OnsetMs,
      stimulus_offset_ms: trialOffsetMs,
      correct_response: pair.correct_answer,
      participant_response: lastClick ? `click(${lastClick.norm_x},${lastClick.norm_y})` : 'no_response',
      response_timestamp_ms: lastClick ? lastClick.timestamp_ms : null,
      response_latency_ms: lastClick ? lastClick.latency_ms : null,
      trial_completion_status: completionStatus,
      metadata: {
        difference_category: pair.difference_category,
        first_image1_onset_ms: firstImg1OnsetMs,
        first_blank_onset_ms: firstBlankOnsetMs,
        first_image2_onset_ms: firstImg2OnsetMs,
        flicker_cycles: cycleCount,
        total_clicks: clickCount,
        first_click: firstClick,
        solved,
        timeout_ms: timeoutMs,
      },
    });

    await logger.flush();

    if (!pair.isPractice && !abortSignal.aborted) {
      completedMain += 1;
    }

    if (!abortSignal.aborted) {
      await Clock.waitMs(itiMs, abortSignal);
    }
  }

  setPracticeBanner(false);
  return { completedTrials: completedMain, expectedTrials: mainPairs.length };
}
