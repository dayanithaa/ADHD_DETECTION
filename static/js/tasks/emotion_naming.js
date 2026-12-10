/**
 * Task 7: Emotion Naming Task (Azevedo et al., 2026 — JMIR Pediatrics & Parenting)
 *
 * Displays four facial-expression images simultaneously (2x2 grid), each depicting a
 * DIFFERENT emotion drawn from the 5 Ekman categories:
 * Happiness, Sadness, Anger, Fear, Surprise.
 *
 * IMPORTANT: Strictly separates stimulus emotions (`stimulus_emotion`) from
 * participant facial expressions (`participant_facial_expression: null`, deferred to Phase 2 EmoNet).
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

export async function runEmotionNamingTask(ctx) {
  const { stageEl, config, stimuli, logger, recorder, updateProgress, setPracticeBanner, abortSignal, checkPause, includePractice } = ctx;
  const taskCfg = config.tasks.emotion_naming;
  const manifest = stimuli.emotion_naming;
  const itiMs = taskCfg.inter_trial_interval_ms ?? 1000;
  const maxDurMs = taskCfg.max_trial_duration_ms ?? null;

  const practiceList = includePractice ? (manifest.practice_trials || []).slice(0, taskCfg.practice_trials ?? 2) : [];
  const mainList = (manifest.trials || []).slice(0, taskCfg.trial_count ?? 10);
  const allTrials = [
    ...practiceList.map((t, i) => ({ ...t, idx: i + 1 })),
    ...mainList.map((t, i) => ({ ...t, idx: i + 1 })),
  ];

  // Preload face images
  const urls = new Set();
  for (const t of allTrials) {
    for (const f of t.faces) urls.add(f.image_url);
  }
  await Promise.all(Array.from(urls).map(preloadImage));

  let completedMain = 0;

  for (const trial of allTrials) {
    if (abortSignal.aborted) break;
    await checkPause();
    if (abortSignal.aborted) break;

    setPracticeBanner(trial.is_practice);
    updateProgress(
      trial.is_practice
        ? `Practice ${trial.idx} / ${practiceList.length}`
        : `Trial ${trial.idx} / ${mainList.length}`
    );

    stageEl.innerHTML = `
      <div class="em-stage">
        <div class="em-prompt">${trial.prompt_text}</div>
        <div class="em-grid">
          ${trial.faces
            .map(
              (f, idx) => `
            <div class="em-card" data-quadrant="${f.quadrant}" data-image-id="${f.image_id}" data-stimulus-emotion="${f.stimulus_emotion}" data-idx="${idx}">
              <img src="${f.image_url}" alt="Facial expression stimulus ${idx + 1}" />
            </div>`
            )
            .join('')}
        </div>
      </div>
    `;

    const trialOnsetMs = await Clock.waitForActualPaint();
    const onsetFrameTs = recorder.getLatestFrameTimestamp();

    // Measure exact screen pixel coordinates of all 4 simultaneous faces
    const cards = Array.from(stageEl.querySelectorAll('.em-card'));
    const faceCoordinates = cards.map((card, idx) => {
      const r = card.getBoundingClientRect();
      const f = trial.faces[idx];
      return {
        image_id: f.image_id,
        identity_id: f.identity_id,
        stimulus_emotion: f.stimulus_emotion,
        quadrant: f.quadrant,
        screen_x: Number(r.left.toFixed(2)),
        screen_y: Number(r.top.toFixed(2)),
        screen_w: Number(r.width.toFixed(2)),
        screen_h: Number(r.height.toFixed(2)),
      };
    });

    const resp = await new Promise((resolve) => {
      let done = false;
      let timer = null;

      const cleanup = () => {
        cards.forEach((c) => c.removeEventListener('click', onCardClick));
        window.removeEventListener('keydown', onKey);
        abortSignal.removeEventListener('abort', onAbort);
        if (timer) clearTimeout(timer);
      };

      const finish = (result) => {
        if (done) return;
        done = true;
        cleanup();
        resolve(result);
      };

      const pickFace = (idx, method, clickX = null, clickY = null) => {
        const chosen = faceCoordinates[idx];
        const ts = Clock.nowMs();
        finish({
          status: 'responded',
          chosen,
          timestampMs: ts,
          frameTs: recorder.getLatestFrameTimestamp(),
          inputMethod: method,
          clickX,
          clickY,
        });
      };

      const onCardClick = (ev) => {
        const idx = Number(ev.currentTarget.getAttribute('data-idx'));
        pickFace(idx, 'pointer', Number(ev.clientX.toFixed(2)), Number(ev.clientY.toFixed(2)));
      };

      const onKey = (ev) => {
        const idx = Number(ev.key) - 1;
        if (idx >= 0 && idx < faceCoordinates.length) {
          pickFace(idx, 'keyboard');
        }
      };

      const onAbort = () => {
        finish({ status: 'incomplete', chosen: null, timestampMs: null, frameTs: recorder.getLatestFrameTimestamp() });
      };

      if (maxDurMs && maxDurMs > 0) {
        timer = setTimeout(() => {
          finish({ status: 'timeout', chosen: null, timestampMs: null, frameTs: recorder.getLatestFrameTimestamp() });
        }, maxDurMs);
      }

      cards.forEach((c) => c.addEventListener('click', onCardClick));
      window.addEventListener('keydown', onKey);
      abortSignal.addEventListener('abort', onAbort, { once: true });
    });

    const trialOffsetMs = Clock.nowMs();
    stageEl.innerHTML = '';

    const isCorrect = resp.status === 'responded' ? resp.chosen.stimulus_emotion === trial.target_emotion : false;
    const latencyMs = resp.timestampMs != null ? Number((resp.timestampMs - trialOnsetMs).toFixed(3)) : null;
    const completionStatus =
      resp.status === 'incomplete' ? 'incomplete' : resp.status === 'timeout' ? 'timeout' : 'completed';

    // Log each of the 4 simultaneously displayed stimulus faces with exact screen coordinates
    for (const fc of faceCoordinates) {
      logger.addStimulusEvent({
        task_id: 'emotion_naming',
        trial_id: trial.trial_id,
        is_practice: trial.is_practice,
        event_type: 'emotion_face_stimulus',
        stimulus_id: fc.image_id,
        stimulus_onset_ms: trialOnsetMs,
        stimulus_offset_ms: trialOffsetMs,
        frame_timestamp_ms: onsetFrameTs,
        stimulus_x: fc.screen_x,
        stimulus_y: fc.screen_y,
        stimulus_w: fc.screen_w,
        stimulus_h: fc.screen_h,
        screen_w: window.innerWidth,
        screen_h: window.innerHeight,
        target_location: fc.quadrant,
        correct_response: `${trial.correct_quadrant}:${trial.correct_image_id}:${trial.target_emotion}`,
        participant_response: resp.chosen
          ? `${resp.chosen.quadrant}:${resp.chosen.image_id}:${resp.chosen.stimulus_emotion}`
          : resp.status,
        response_timestamp_ms: resp.timestampMs,
        trial_completion_status: completionStatus,
        metadata: {
          stimulus_emotion: fc.stimulus_emotion,
          target_stimulus_emotion: trial.target_emotion,
          is_target_face: fc.stimulus_emotion === trial.target_emotion,
          participant_facial_expression: null,
          participant_facial_expression_note: 'deferred_to_phase2_emonet',
        },
      });
    }

    if (resp.status === 'responded') {
      logger.addResponseEvent({
        task_id: 'emotion_naming',
        trial_id: trial.trial_id,
        is_practice: trial.is_practice,
        stimulus_id: resp.chosen.image_id,
        target_location: trial.correct_quadrant,
        correct_response: `${trial.correct_quadrant}:${trial.correct_image_id}:${trial.target_emotion}`,
        participant_response: `${resp.chosen.quadrant}:${resp.chosen.image_id}:${resp.chosen.stimulus_emotion}`,
        is_correct: isCorrect,
        stimulus_onset_ms: trialOnsetMs,
        response_timestamp_ms: resp.timestampMs,
        response_latency_ms: latencyMs,
        frame_timestamp_ms: resp.frameTs,
        click_x: resp.clickX,
        click_y: resp.clickY,
        trial_completion_status: completionStatus,
        metadata: {
          target_stimulus_emotion: trial.target_emotion,
          selected_stimulus_emotion: resp.chosen.stimulus_emotion,
          selected_image_id: resp.chosen.image_id,
          input_method: resp.inputMethod,
          participant_facial_expression: null,
        },
      });
    }

    logger.addTrialMetadata({
      task_id: 'emotion_naming',
      trial_id: trial.trial_id,
      trial_index: trial.idx,
      is_practice: trial.is_practice,
      stimulus_id: trial.faces.map((f) => f.image_id).join('|'),
      condition: `target_${trial.target_emotion}`,
      target_location: trial.correct_quadrant,
      trial_onset_ms: trialOnsetMs,
      trial_offset_ms: trialOffsetMs,
      stimulus_onset_ms: trialOnsetMs,
      stimulus_offset_ms: trialOffsetMs,
      correct_response: `${trial.correct_quadrant}:${trial.correct_image_id}:${trial.target_emotion}`,
      participant_response: resp.chosen
        ? `${resp.chosen.quadrant}:${resp.chosen.image_id}:${resp.chosen.stimulus_emotion}`
        : resp.status,
      response_timestamp_ms: resp.timestampMs,
      response_latency_ms: latencyMs,
      trial_completion_status: completionStatus,
      metadata: {
        target_stimulus_emotion: trial.target_emotion,
        displayed_faces: faceCoordinates,
        is_correct: isCorrect,
        participant_facial_expression: null,
        participant_facial_expression_note: 'deferred_to_phase2_emonet',
      },
    });

    await logger.flush();

    if (!trial.is_practice && completionStatus !== 'incomplete') {
      completedMain += 1;
    }

    if (!abortSignal.aborted) {
      await Clock.waitMs(itiMs, abortSignal);
    }
  }

  setPracticeBanner(false);
  return { completedTrials: completedMain, expectedTrials: mainList.length };
}
