/**
 * Task 5: Stroop Task (Yoo et al., 2024 — Frontiers in Psychiatry 15:1337595, Supp. Fig. 5)
 *
 * Colour names displayed in black text inside coloured rectangles.
 * Participant identifies the RECTANGLE'S colour via bottom response buttons.
 * Stimulus up to 5000 ms, followed by 2000 ms central fixation point.
 *
 * Trial count is explicitly editable (100 [50+50] vs 40 [20+20] vs custom) due to
 * the documented discrepancy in Yoo et al. (2024).
 */

import { Clock } from '../clock.js';
import { STROOP_COLOR_HEX } from '../stimuli.js';

function shuffle(arr) {
  const copy = arr.slice();
  for (let i = copy.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function buildStroopSchedule(colors, congruentCount, incongruentCount, isPractice) {
  const trials = [];
  for (let i = 0; i < congruentCount; i += 1) {
    const col = colors[i % colors.length];
    trials.push({
      word: col,
      rectangleColor: col,
      congruency: 'congruent',
      correctResponse: col,
    });
  }
  for (let i = 0; i < incongruentCount; i += 1) {
    const rectCol = colors[i % colors.length];
    const others = colors.filter((c) => c !== rectCol);
    const word = others[i % others.length];
    trials.push({
      word,
      rectangleColor: rectCol,
      congruency: 'incongruent',
      correctResponse: rectCol,
    });
  }
  const shuffled = shuffle(trials);
  return shuffled.map((t, idx) => ({
    ...t,
    trialIndex: idx + 1,
    trialId: isPractice ? `ST_PRAC_${String(idx + 1).padStart(2, '0')}` : `ST_${String(idx + 1).padStart(3, '0')}`,
    isPractice,
  }));
}

export async function runStroopTask(ctx) {
  const { stageEl, config, logger, recorder, updateProgress, setPracticeBanner, abortSignal, checkPause, includePractice } = ctx;
  const taskCfg = config.tasks.stroop;
  const colors = taskCfg.colors || ['red', 'blue', 'green', 'yellow'];
  const maxStimMs = taskCfg.max_stimulus_duration_ms ?? 5000;
  const fpIntervalMs = taskCfg.fixation_interval_ms ?? 2000;
  const fontFamily = taskCfg.font_family || "'Malgun Gothic', 'Segoe UI', sans-serif";

  const pracCount = includePractice ? (taskCfg.practice_trials ?? 4) : 0;
  const pracCong = Math.floor(pracCount / 2);
  const pracIncong = pracCount - pracCong;

  const mainCong = Number(taskCfg.congruent_trials ?? 50);
  const mainIncong = Number(taskCfg.incongruent_trials ?? 50);

  const practiceList = pracCount > 0 ? buildStroopSchedule(colors, pracCong, pracIncong, true) : [];
  const mainList = buildStroopSchedule(colors, mainCong, mainIncong, false);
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

    const rectHex = STROOP_COLOR_HEX[trial.rectangleColor] || '#2563EB';
    stageEl.innerHTML = `
      <div class="stroop-container">
        <div></div>
        <div class="stroop-box" id="stroop-box" style="background:${rectHex};">
          <div class="stroop-word" style="font-family:${fontFamily};">${trial.word.toUpperCase()}</div>
        </div>
        <div class="stroop-buttons" id="stroop-buttons">
          ${colors
            .map(
              (c, idx) =>
                `<button class="stroop-btn" data-color="${c}" type="button">${c.toUpperCase()} <span style="opacity:0.5;font-size:13px;">[${idx + 1}]</span></button>`
            )
            .join('')}
        </div>
      </div>
    `;

    const boxEl = stageEl.querySelector('#stroop-box');
    const boxRect = boxEl.getBoundingClientRect();
    const stimOnsetMs = await Clock.waitForActualPaint();
    const stimFrameTs = recorder.getLatestFrameTimestamp();

    const responseResult = await new Promise((resolve) => {
      let done = false;
      const cleanup = () => {
        stageEl.querySelectorAll('.stroop-btn').forEach((b) => b.removeEventListener('click', onBtnClick));
        window.removeEventListener('keydown', onKey);
        abortSignal.removeEventListener('abort', onAbort);
        clearTimeout(timer);
      };

      const finish = (res) => {
        if (done) return;
        done = true;
        cleanup();
        resolve(res);
      };

      const onBtnClick = (ev) => {
        const chosen = ev.currentTarget.getAttribute('data-color');
        const ts = Clock.nowMs();
        finish({
          response: chosen,
          timestampMs: ts,
          frameTs: recorder.getLatestFrameTimestamp(),
          status: 'responded',
          inputMethod: 'button',
        });
      };

      const onKey = (ev) => {
        const idx = Number(ev.key) - 1;
        if (idx >= 0 && idx < colors.length) {
          const ts = Clock.nowMs();
          finish({
            response: colors[idx],
            timestampMs: ts,
            frameTs: recorder.getLatestFrameTimestamp(),
            status: 'responded',
            inputMethod: 'keyboard',
          });
        }
      };

      const onAbort = () => {
        finish({ response: '', timestampMs: null, frameTs: recorder.getLatestFrameTimestamp(), status: 'incomplete' });
      };

      const timer = setTimeout(() => {
        finish({ response: 'timeout', timestampMs: null, frameTs: recorder.getLatestFrameTimestamp(), status: 'timeout' });
      }, maxStimMs);

      stageEl.querySelectorAll('.stroop-btn').forEach((b) => b.addEventListener('click', onBtnClick));
      window.addEventListener('keydown', onKey);
      abortSignal.addEventListener('abort', onAbort, { once: true });
    });

    const stimOffsetMs = Clock.nowMs();
    const isCorrect = responseResult.status === 'responded' ? responseResult.response === trial.correctResponse : false;
    const latencyMs =
      responseResult.timestampMs != null ? Number((responseResult.timestampMs - stimOnsetMs).toFixed(3)) : null;

    // 2000 ms Fixation Point signaling trial change (per Yoo et al. 2024)
    let fpOnsetMs = null;
    let fpOffsetMs = null;
    if (!abortSignal.aborted) {
      stageEl.innerHTML = '<div class="fixation-cross"></div>';
      fpOnsetMs = await Clock.waitForActualPaint();
      const fpFrameTs = recorder.getLatestFrameTimestamp();
      await Clock.waitMs(fpIntervalMs, abortSignal);
      fpOffsetMs = Clock.nowMs();

      logger.addStimulusEvent({
        task_id: 'stroop',
        trial_id: trial.trialId,
        is_practice: trial.isPractice,
        event_type: 'inter_trial_fixation',
        stimulus_id: 'central_fp',
        stimulus_onset_ms: fpOnsetMs,
        stimulus_offset_ms: fpOffsetMs,
        frame_timestamp_ms: fpFrameTs,
        screen_w: window.innerWidth,
        screen_h: window.innerHeight,
        target_location: 'center',
        trial_completion_status: abortSignal.aborted ? 'incomplete' : 'completed',
      });
    }

    const stimId = `stroop_word-${trial.word}_rect-${trial.rectangleColor}`;
    const completionStatus =
      responseResult.status === 'incomplete'
        ? 'incomplete'
        : responseResult.status === 'timeout'
          ? 'timeout'
          : 'completed';

    logger.addStimulusEvent({
      task_id: 'stroop',
      trial_id: trial.trialId,
      is_practice: trial.isPractice,
      event_type: 'stroop_stimulus',
      stimulus_id: stimId,
      stimulus_onset_ms: stimOnsetMs,
      stimulus_offset_ms: stimOffsetMs,
      frame_timestamp_ms: stimFrameTs,
      stimulus_x: Number(boxRect.left.toFixed(2)),
      stimulus_y: Number(boxRect.top.toFixed(2)),
      stimulus_w: Number(boxRect.width.toFixed(2)),
      stimulus_h: Number(boxRect.height.toFixed(2)),
      screen_w: window.innerWidth,
      screen_h: window.innerHeight,
      target_location: 'center',
      correct_response: trial.correctResponse,
      participant_response: responseResult.response,
      response_timestamp_ms: responseResult.timestampMs,
      trial_completion_status: completionStatus,
      metadata: {
        displayed_word: trial.word,
        rectangle_color: trial.rectangleColor,
        congruency: trial.congruency,
      },
    });

    if (responseResult.status === 'responded') {
      logger.addResponseEvent({
        task_id: 'stroop',
        trial_id: trial.trialId,
        is_practice: trial.isPractice,
        stimulus_id: stimId,
        target_location: 'center',
        correct_response: trial.correctResponse,
        participant_response: responseResult.response,
        is_correct: isCorrect,
        stimulus_onset_ms: stimOnsetMs,
        response_timestamp_ms: responseResult.timestampMs,
        response_latency_ms: latencyMs,
        frame_timestamp_ms: responseResult.frameTs,
        trial_completion_status: completionStatus,
        metadata: {
          displayed_word: trial.word,
          rectangle_color: trial.rectangleColor,
          congruency: trial.congruency,
          input_method: responseResult.inputMethod,
        },
      });
    }

    logger.addTrialMetadata({
      task_id: 'stroop',
      trial_id: trial.trialId,
      trial_index: trial.trialIndex,
      is_practice: trial.isPractice,
      stimulus_id: stimId,
      condition: trial.congruency,
      target_location: 'center',
      trial_onset_ms: stimOnsetMs,
      trial_offset_ms: fpOffsetMs || stimOffsetMs,
      stimulus_onset_ms: stimOnsetMs,
      stimulus_offset_ms: stimOffsetMs,
      fixation_onset_ms: fpOnsetMs,
      fixation_offset_ms: fpOffsetMs,
      correct_response: trial.correctResponse,
      participant_response: responseResult.response,
      response_timestamp_ms: responseResult.timestampMs,
      response_latency_ms: latencyMs,
      trial_completion_status: completionStatus,
      metadata: {
        displayed_word: trial.word,
        rectangle_color: trial.rectangleColor,
        congruency: trial.congruency,
        is_correct: isCorrect,
      },
    });

    await logger.flush();

    if (!trial.isPractice && completionStatus !== 'incomplete') {
      completedMain += 1;
    }
  }

  setPracticeBanner(false);
  return { completedTrials: completedMain, expectedTrials: mainList.length };
}
