/**
 * Task 6: Rapid Naming of Shapes and Colours (Azevedo et al., 2026 — JMIR Pediatrics & Parenting / CNAB)
 *
 * Predefined 5-row x 10-column grid (50 items) of triangles, circles, and squares
 * in yellow, green, and blue. Participant names shape + colour line by line aloud
 * as quickly and accurately as possible.
 *
 * Logs full grid layout, shape identity, colour, exact screen pixel coordinates of
 * every shape, task start/end timestamps, and optional experimenter-marked sequence.
 */

import { Clock } from '../clock.js';
import { renderRapidNamingShapeSvg } from '../stimuli.js';

async function runSingleGrid({ stageEl, items, rows, cols, isPractice, logger, recorder, updateProgress, setPracticeBanner, abortSignal }) {
  setPracticeBanner(isPractice);
  updateProgress(isPractice ? `Practice Strip (${items.length} items)` : `Rapid Naming Grid (${rows}x${cols} = ${items.length} items)`);

  stageEl.innerHTML = `
    <div class="rn-stage">
      <div class="rn-grid" id="rn-grid" style="grid-template-columns: repeat(${cols}, minmax(44px, 1fr));">
        ${items
          .map(
            (item, idx) => `
          <div class="rn-cell" data-idx="${idx}" data-item-id="${item.item_id}" title="${item.color} ${item.shape}">
            ${renderRapidNamingShapeSvg(item.shape, item.color)}
          </div>`
          )
          .join('')}
      </div>
      <div class="rn-controls">
        <button class="btn btn-secondary btn-sm" id="rn-mark-next" type="button">Mark Next Item Named [Space] (<span id="rn-marked-count">0</span> / ${items.length})</button>
        <button class="btn btn-success" id="rn-finish-btn" type="button">${isPractice ? 'Finish Practice & Start Main Grid [Enter]' : 'Complete Rapid Naming Task [Enter]'}</button>
      </div>
    </div>
  `;

  const gridOnsetMs = await Clock.waitForActualPaint();
  const gridFrameTs = recorder.getLatestFrameTimestamp();
  const trialId = isPractice ? 'RN_PRACTICE' : 'RN_MAIN_GRID';

  // Measure and log exact screen coordinates of EVERY shape in the grid
  const cells = Array.from(stageEl.querySelectorAll('.rn-cell'));
  const layoutWithCoords = cells.map((cell, idx) => {
    const r = cell.getBoundingClientRect();
    const item = items[idx];
    return {
      ...item,
      screen_x: Number(r.left.toFixed(2)),
      screen_y: Number(r.top.toFixed(2)),
      screen_w: Number(r.width.toFixed(2)),
      screen_h: Number(r.height.toFixed(2)),
    };
  });

  // Log individual stimulus coordinates for every item in the grid
  for (const item of layoutWithCoords) {
    logger.addStimulusEvent({
      task_id: 'rapid_naming',
      trial_id: trialId,
      is_practice: isPractice,
      event_type: 'grid_shape_item',
      stimulus_id: item.item_id,
      stimulus_onset_ms: gridOnsetMs,
      stimulus_offset_ms: null,
      frame_timestamp_ms: gridFrameTs,
      stimulus_x: item.screen_x,
      stimulus_y: item.screen_y,
      stimulus_w: item.screen_w,
      stimulus_h: item.screen_h,
      screen_w: window.innerWidth,
      screen_h: window.innerHeight,
      target_location: `row_${item.row + 1}_col_${item.col + 1}`,
      correct_response: item.expected_verbal_response,
      trial_completion_status: 'presented',
      metadata: {
        row: item.row,
        col: item.col,
        shape: item.shape,
        color: item.color,
        grid_rows: rows,
        grid_cols: cols,
      },
    });
  }
  await logger.flush();

  const responseSequence = [];
  let nextMarkIdx = 0;

  const markItem = (idx) => {
    if (idx < 0 || idx >= layoutWithCoords.length) return;
    const item = layoutWithCoords[idx];
    const ts = Clock.nowMs();
    const frameTs = recorder.getLatestFrameTimestamp();
    cells[idx].classList.add('rn-marked');
    responseSequence.push({
      item_id: item.item_id,
      index: idx,
      row: item.row,
      col: item.col,
      shape: item.shape,
      color: item.color,
      timestamp_ms: ts,
      elapsed_from_start_ms: Number((ts - gridOnsetMs).toFixed(3)),
    });
    const counterEl = stageEl.querySelector('#rn-marked-count');
    if (counterEl) counterEl.textContent = String(responseSequence.length);

    logger.addResponseEvent({
      task_id: 'rapid_naming',
      trial_id: trialId,
      is_practice: isPractice,
      stimulus_id: item.item_id,
      target_location: `row_${item.row + 1}_col_${item.col + 1}`,
      correct_response: item.expected_verbal_response,
      participant_response: `named_${item.color}_${item.shape}`,
      is_correct: null,
      stimulus_onset_ms: gridOnsetMs,
      response_timestamp_ms: ts,
      response_latency_ms: Number((ts - gridOnsetMs).toFixed(3)),
      frame_timestamp_ms: frameTs,
      trial_completion_status: 'item_marked',
      metadata: { row: item.row, col: item.col, shape: item.shape, color: item.color },
    });
  };

  const completed = await new Promise((resolve) => {
    let done = false;
    const markBtn = stageEl.querySelector('#rn-mark-next');
    const finishBtn = stageEl.querySelector('#rn-finish-btn');

    const cleanup = () => {
      markBtn?.removeEventListener('click', onMarkNext);
      finishBtn?.removeEventListener('click', onFinish);
      cells.forEach((c) => c.removeEventListener('click', onCellClick));
      window.removeEventListener('keydown', onKey);
      abortSignal.removeEventListener('abort', onAbort);
    };

    const end = (wasCompleted) => {
      if (done) return;
      done = true;
      cleanup();
      resolve(wasCompleted);
    };

    const onMarkNext = () => {
      if (nextMarkIdx < layoutWithCoords.length) {
        markItem(nextMarkIdx);
        nextMarkIdx += 1;
      }
    };

    const onCellClick = (ev) => {
      const idx = Number(ev.currentTarget.getAttribute('data-idx'));
      markItem(idx);
      nextMarkIdx = Math.max(nextMarkIdx, idx + 1);
    };

    const onFinish = () => end(true);
    const onAbort = () => end(false);

    const onKey = (ev) => {
      if (ev.code === 'Space') {
        ev.preventDefault();
        onMarkNext();
      } else if (ev.code === 'Enter') {
        ev.preventDefault();
        onFinish();
      }
    };

    markBtn?.addEventListener('click', onMarkNext);
    finishBtn?.addEventListener('click', onFinish);
    cells.forEach((c) => c.addEventListener('click', onCellClick));
    window.addEventListener('keydown', onKey);
    abortSignal.addEventListener('abort', onAbort, { once: true });
  });

  const gridOffsetMs = Clock.nowMs();
  const gridRect = stageEl.querySelector('#rn-grid')?.getBoundingClientRect();
  stageEl.innerHTML = '';

  const status = completed && !abortSignal.aborted ? 'completed' : 'incomplete';

  logger.addStimulusEvent({
    task_id: 'rapid_naming',
    trial_id: trialId,
    is_practice: isPractice,
    event_type: 'rapid_naming_grid_summary',
    stimulus_id: isPractice ? 'rn_practice_grid' : 'rn_5x10_grid',
    stimulus_onset_ms: gridOnsetMs,
    stimulus_offset_ms: gridOffsetMs,
    frame_timestamp_ms: gridFrameTs,
    stimulus_x: gridRect ? Number(gridRect.left.toFixed(2)) : null,
    stimulus_y: gridRect ? Number(gridRect.top.toFixed(2)) : null,
    stimulus_w: gridRect ? Number(gridRect.width.toFixed(2)) : null,
    stimulus_h: gridRect ? Number(gridRect.height.toFixed(2)) : null,
    screen_w: window.innerWidth,
    screen_h: window.innerHeight,
    target_location: 'full_grid',
    trial_completion_status: status,
    metadata: {
      rows,
      cols,
      total_items: items.length,
      marked_sequence_count: responseSequence.length,
    },
  });

  logger.addTrialMetadata({
    task_id: 'rapid_naming',
    trial_id: trialId,
    trial_index: 1,
    is_practice: isPractice,
    stimulus_id: isPractice ? 'rn_practice_grid' : 'rn_5x10_grid',
    condition: `${rows}x${cols}_shapes_and_colours`,
    target_location: 'full_grid',
    trial_onset_ms: gridOnsetMs,
    trial_offset_ms: gridOffsetMs,
    stimulus_onset_ms: gridOnsetMs,
    stimulus_offset_ms: gridOffsetMs,
    participant_response: `marked_${responseSequence.length}_of_${items.length}`,
    response_timestamp_ms: gridOffsetMs,
    response_latency_ms: Number((gridOffsetMs - gridOnsetMs).toFixed(3)),
    trial_completion_status: status,
    metadata: {
      rows,
      cols,
      total_items: items.length,
      response_sequence: responseSequence,
    },
  });

  await logger.flush();
  return completed;
}

export async function runRapidNamingTask(ctx) {
  const { stageEl, config, stimuli, logger, recorder, updateProgress, setPracticeBanner, abortSignal, includePractice } = ctx;
  const taskCfg = config.tasks.rapid_naming;
  const rnData = stimuli.rapid_naming;

  if (includePractice && taskCfg.practice_enabled !== false && rnData.practice_items?.length) {
    const ok = await runSingleGrid({
      stageEl,
      items: rnData.practice_items,
      rows: 1,
      cols: rnData.practice_items.length,
      isPractice: true,
      logger,
      recorder,
      updateProgress,
      setPracticeBanner,
      abortSignal,
    });
    if (!ok || abortSignal.aborted) {
      setPracticeBanner(false);
      return { completedTrials: 0, expectedTrials: 1 };
    }
    await Clock.waitMs(500, abortSignal);
  }

  if (abortSignal.aborted) {
    setPracticeBanner(false);
    return { completedTrials: 0, expectedTrials: 1 };
  }

  const okMain = await runSingleGrid({
    stageEl,
    items: rnData.items,
    rows: rnData.rows,
    cols: rnData.cols,
    isPractice: false,
    logger,
    recorder,
    updateProgress,
    setPracticeBanner,
    abortSignal,
  });

  setPracticeBanner(false);
  return { completedTrials: okMain ? 1 : 0, expectedTrials: 1 };
}
