/**
 * Main Phase 1 Session Controller & Experimenter Workflow State Machine.
 */

import { Api } from './api.js';
import { Clock } from './clock.js';
import { CameraRecorder } from './recorder.js';
import { runCalibrationTask } from './tasks/calibration.js';
import { runProSaccadeTask } from './tasks/prosaccade.js';
import { runAntiSaccadeTask } from './tasks/antisaccade.js';
import { runMemoryGuidedSaccadeTask } from './tasks/memory_guided.js';
import { runChangeDetectionTask } from './tasks/change_detection.js';
import { runStroopTask } from './tasks/stroop.js';
import { runRapidNamingTask } from './tasks/rapid_naming.js';
import { runEmotionNamingTask } from './tasks/emotion_naming.js';

const STEP_SEQUENCE = [
  'calibration',
  'prosaccade',
  'antisaccade',
  'memory_guided_saccade',
  'change_detection',
  'stroop',
  'rapid_naming',
  'emotion_naming',
];

const TASK_RUNNERS = {
  calibration: runCalibrationTask,
  prosaccade: runProSaccadeTask,
  antisaccade: runAntiSaccadeTask,
  memory_guided_saccade: runMemoryGuidedSaccadeTask,
  change_detection: runChangeDetectionTask,
  stroop: runStroopTask,
  rapid_naming: runRapidNamingTask,
  emotion_naming: runEmotionNamingTask,
};

const TASK_INSTRUCTIONS = {
  calibration: {
    title: 'Pre-Task Gaze Calibration',
    reference: 'Pre-Task Calibration Capture (Phase 1)',
    summary: 'Preserves known fixation target screen positions and synchronized face video for Phase 2 calibration.',
    steps: [
      'Ask the participant to sit comfortably facing the screen with their head steady.',
      'A blue target with a red center dot will appear one by one at known screen positions.',
      'Instruct the participant to look steadily at the red dot whenever it appears until it moves.',
    ],
  },
  prosaccade: {
    title: 'Task 1: Pro-Saccade Task',
    reference: 'Yoo et al. (2024), Frontiers in Psychiatry 15:1337595',
    summary: 'Measures visually guided reflexive eye movements toward peripheral animal-face targets.',
    steps: [
      'Look at the white cross (+) in the center of the screen.',
      'An animal face will appear on either the left or right side of the screen.',
      'Look directly toward the animal face as soon as it appears, then return to the center cross.',
    ],
  },
  antisaccade: {
    title: 'Task 2: Anti-Saccade Task',
    reference: 'Yoo et al. (2024), Frontiers in Psychiatry 15:1337595',
    summary: 'Measures response inhibition across 48 trials spaced 5 seconds apart.',
    steps: [
      'Keep your eyes fixed on the white cross (+) in the center of the screen.',
      'An animal face will appear on either the left or right side.',
      'DO NOT look at the animal face — instead, look in the OPPOSITE direction on the other side of the screen.',
    ],
  },
  memory_guided_saccade: {
    title: 'Task 3: Memory-Guided Saccade Task',
    reference: 'Yoo et al. (2024), Frontiers in Psychiatry 15:1337595',
    summary: 'Measures visuospatial working memory across 36 randomized trials.',
    steps: [
      'Keep looking at the white cross (+) in the center of the screen.',
      'A blue circle will briefly flash on the left or right — DO NOT look at it yet; keep staring at the center cross.',
      'Wait until the center cross disappears, then look toward the exact spot where the circle had appeared.',
    ],
  },
  change_detection: {
    title: 'Task 4: Change Detection Task',
    reference: 'Yoo et al. (2024), Frontiers in Psychiatry 15:1337595',
    summary: 'Measures visuospatial working memory and attention across 15 flickering image pairs (240 ms / 80 ms / 240 ms).',
    steps: [
      'Two similar scenes will alternate rapidly with a brief black screen between them.',
      'Look carefully for one object that changes colour, moves location, or appears/disappears.',
      'Click or touch the changed object on the screen. A yellow circle shows your chosen spot. If correct, the next pair starts right away; otherwise the next pair starts after 20 seconds.',
    ],
  },
  stroop: {
    title: 'Task 5: Stroop Task',
    reference: 'Yoo et al. (2024), Frontiers in Psychiatry 15:1337595 (Supp. Fig. 5)',
    summary: 'Measures response inhibition and selective attention using colour names inside coloured rectangles.',
    steps: [
      'A colour word in black text will appear inside a coloured rectangle.',
      'Ignore the written word — choose the COLOUR OF THE RECTANGLE using the buttons at the bottom (or keys 1-4).',
      'Respond as quickly and accurately as possible. A center cross appears between trials.',
    ],
  },
  rapid_naming: {
    title: 'Task 6: Rapid Naming of Shapes and Colours',
    reference: 'Azevedo et al. (2026), JMIR Pediatrics and Parenting / CNAB',
    summary: 'Measures visual scanning and rapid automatized naming across a 5×10 grid of coloured geometric shapes.',
    steps: [
      'A grid of triangles, circles, and squares in yellow, green, and blue will appear on screen.',
      'Instruct the participant to name each shape and its colour aloud, going line by line from left to right, top to bottom.',
      'Ask them to go as quickly and accurately as possible. Experimenter may tap Space to mark items and press Enter / Complete when finished.',
    ],
  },
  emotion_naming: {
    title: 'Task 7: Emotion Naming Task',
    reference: 'Azevedo et al. (2026), JMIR Pediatrics and Parenting',
    summary: 'Displays four distinct facial expressions simultaneously drawn from Happiness, Sadness, Anger, Fear, and Surprise.',
    steps: [
      'Four faces showing four different emotions will appear on screen at the same time.',
      'Read the target emotion prompt at the top (e.g., "Select the face showing SADNESS").',
      'Ask the participant to point to or click the face matching the requested emotion (or keys 1-4).',
    ],
  },
};

class SessionLogger {
  constructor(participantId, sessionId) {
    this.participantId = participantId;
    this.sessionId = sessionId;
    this.stimulusQueue = [];
    this.responseQueue = [];
    this.trialQueue = [];
    this.frameQueue = [];
    this.totalSent = { stimulus_events: 0, response_events: 0, trial_metadata: 0, frame_timestamps: 0 };
  }

  addStimulusEvent(rec) {
    this.stimulusQueue.push({ utc_timestamp: Clock.utcIso(), ...rec });
  }

  addResponseEvent(rec) {
    this.responseQueue.push({ utc_timestamp: Clock.utcIso(), ...rec });
  }

  addTrialMetadata(rec) {
    this.trialQueue.push(rec);
  }

  addFrameTimestamps(frames) {
    this.frameQueue.push(...frames);
  }

  async flush() {
    if (
      this.stimulusQueue.length === 0 &&
      this.responseQueue.length === 0 &&
      this.trialQueue.length === 0 &&
      this.frameQueue.length === 0
    ) {
      return;
    }

    const batch = {
      stimulus_events: this.stimulusQueue.splice(0),
      response_events: this.responseQueue.splice(0),
      trial_metadata: this.trialQueue.splice(0),
      frame_timestamps: this.frameQueue.splice(0),
    };

    // Split large frame timestamp batches to avoid oversized JSON payloads
    const frames = batch.frame_timestamps;
    batch.frame_timestamps = [];
    if (batch.stimulus_events.length || batch.response_events.length || batch.trial_metadata.length) {
      const res = await Api.appendLogs(this.participantId, this.sessionId, batch);
      for (const k of Object.keys(res.written || {})) {
        this.totalSent[k] = (this.totalSent[k] || 0) + res.written[k];
      }
    }

    const CHUNK = 500;
    for (let i = 0; i < frames.length; i += CHUNK) {
      const slice = frames.slice(i, i + CHUNK);
      const res = await Api.appendLogs(this.participantId, this.sessionId, { frame_timestamps: slice });
      this.totalSent.frame_timestamps += res.written?.frame_timestamps || 0;
    }
  }
}

const state = {
  recorder: new CameraRecorder(),
  cameraReady: false,
  participantId: null,
  sessionId: null,
  sessionDir: '',
  config: null,
  stimuli: null,
  includePractice: true,
  stepStatuses: {}, // taskId -> 'pending' | 'completed' | 'incomplete'
  recordings: {}, // taskId -> server recording entry
  activeTaskId: null,
  abortController: null,
  pauseRequested: false,
  pauseResolver: null,
};

// DOM references
const views = {
  setup: document.getElementById('view-setup'),
  hub: document.getElementById('view-hub'),
  instructions: document.getElementById('view-instructions'),
  stage: document.getElementById('view-stage'),
  taskComplete: document.getElementById('view-task-complete'),
  sessionComplete: document.getElementById('view-session-complete'),
};

function showView(name) {
  for (const [key, el] of Object.entries(views)) {
    el.classList.toggle('hidden', key !== name);
  }
  document.getElementById('topbar').classList.toggle('hidden', name === 'stage');
}

function formatDuration(ms) {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const mm = String(Math.floor(sec / 60)).padStart(2, '0');
  const ss = String(sec % 60).padStart(2, '0');
  return `${mm}:${ss}`;
}

function validateSetupReady() {
  const pid = document.getElementById('input-participant-id').value.trim();
  const validPid = /^[A-Za-z0-9_\-]+$/.test(pid);
  const useVirtual = document.getElementById('chk-virtual-camera').checked;
  const checksOk = useVirtual || Array.from(document.querySelectorAll('.cam-check')).every((c) => c.checked);
  const ready = validPid && state.cameraReady && checksOk;

  document.getElementById('btn-create-session').disabled = !ready;

  const msgEl = document.getElementById('setup-status-msg');
  if (!validPid) {
    msgEl.textContent = 'Enter a valid anonymized Participant ID (letters, numbers, _, -).';
  } else if (!state.cameraReady) {
    msgEl.textContent = 'Start camera preview to verify framing.';
  } else if (!checksOk) {
    msgEl.textContent = 'Confirm all 3 camera visibility checklist items.';
  } else {
    msgEl.textContent = 'Ready to begin session.';
  }
}

async function initCameraPreview() {
  const btn = document.getElementById('btn-start-camera');
  const statusEl = document.getElementById('stat-cam-status');
  const resEl = document.getElementById('stat-cam-res');
  const fpsEl = document.getElementById('stat-cam-fps');
  const useVirtual = document.getElementById('chk-virtual-camera').checked;
  const deviceId = document.getElementById('select-camera').value;

  btn.disabled = true;
  statusEl.textContent = 'Camera: Connecting...';
  try {
    const info = await state.recorder.startPreview(document.getElementById('preview-video'), {
      deviceId,
      width: 1280,
      height: 720,
      fps: 30,
      useVirtualTest: useVirtual,
    });
    state.cameraReady = true;
    statusEl.textContent = info.cameraMode === 'virtual_test' ? 'Camera: Virtual Test Mode' : `Camera: ${info.deviceLabel}`;
    resEl.textContent = `Resolution: ${info.settings.width}x${info.settings.height}`;
    fpsEl.textContent = `FPS: ${info.settings.frameRate}`;

    // Refresh device dropdown after permission grant
    if (!useVirtual) {
      const devices = await state.recorder.listVideoDevices();
      const sel = document.getElementById('select-camera');
      const prev = sel.value;
      sel.innerHTML = '<option value="">Default Webcam</option>';
      for (const d of devices) {
        const opt = document.createElement('option');
        opt.value = d.deviceId;
        opt.textContent = d.label || `Camera ${sel.options.length}`;
        sel.appendChild(opt);
      }
      if (prev) sel.value = prev;
    }
  } catch (err) {
    state.cameraReady = false;
    statusEl.textContent = `Camera error: ${err.message}`;
  } finally {
    btn.disabled = false;
    validateSetupReady();
  }
}

function buildOverridesFromSetup() {
  const calibGrid = document.getElementById('input-calib-grid').value;
  const stroopPreset = document.getElementById('input-stroop-preset').value;
  const stroopCong = Math.max(1, Number(document.getElementById('input-stroop-cong').value) || 50);
  const stroopIncong = Math.max(1, Number(document.getElementById('input-stroop-incong').value) || 50);
  const emotionTrials = Math.max(5, Number(document.getElementById('input-emotion-trials').value) || 10);

  return {
    calibration: { grid_type: calibGrid },
    tasks: {
      stroop: {
        preset: stroopPreset,
        congruent_trials: stroopCong,
        incongruent_trials: stroopIncong,
        total_trials: stroopCong + stroopIncong,
      },
      emotion_naming: {
        trial_count: emotionTrials,
      },
    },
  };
}

async function createSession() {
  const btn = document.getElementById('btn-create-session');
  btn.disabled = true;
  const participantId = document.getElementById('input-participant-id').value.trim();
  const notes = document.getElementById('input-notes').value.trim();
  state.includePractice = document.getElementById('input-include-practice').value === 'true';

  const checklist = {
    eye_level: document.getElementById('chk-eye-level').checked,
    face_and_eyes_visible: document.getElementById('chk-face-visible').checked,
    consistent_lighting: document.getElementById('chk-lighting').checked,
    camera_mode: state.recorder.cameraMode,
    camera_device_label: state.recorder.deviceLabel,
  };

  try {
    const res = await Api.createSession({
      participant_id: participantId,
      experimenter_notes: notes,
      screen_width: window.innerWidth,
      screen_height: window.innerHeight,
      device_pixel_ratio: window.devicePixelRatio || 1.0,
      browser_user_agent: navigator.userAgent,
      client_time_origin_epoch_ms: Clock.timeOriginMs(),
      client_monotonic_now_ms: Clock.nowMs(),
      task_config_overrides: buildOverridesFromSetup(),
      camera_checklist: checklist,
    });

    state.participantId = res.participant_id;
    state.sessionId = res.session_id;
    state.sessionDir = res.session_dir;
    state.config = res.task_configuration;
    state.stimuli = res.stimuli;
    state.recordings = {};
    state.stepStatuses = {};
    for (const step of STEP_SEQUENCE) {
      state.stepStatuses[step] = 'pending';
    }

    await Api.clockSync(state.participantId, state.sessionId, Clock.nowMs(), Clock.timeOriginMs());

    document.getElementById('hdr-participant').textContent = `PID: ${state.participantId}`;
    document.getElementById('hdr-participant').classList.remove('hidden');
    document.getElementById('hdr-session').textContent = `Session: ${state.sessionId}`;
    document.getElementById('hdr-session').classList.remove('hidden');

    renderHub();
    showView('hub');
  } catch (err) {
    alert(`Failed to create session: ${err.message}`);
    btn.disabled = false;
  }
}

function getStepSummary(taskId) {
  if (taskId === 'calibration') {
    const g = state.config.calibration.grid_type;
    return `${g} fixation targets • calibration.mp4`;
  }
  const tc = state.config.tasks[taskId];
  if (taskId === 'prosaccade') return `${tc.trial_count} trials • Gap/Overlap • ${tc.video_filename}`;
  if (taskId === 'antisaccade') return `${tc.trial_count} trials • ${tc.inter_trial_interval_ms} ms ITI • ${tc.video_filename}`;
  if (taskId === 'memory_guided_saccade') return `${tc.trial_count} trials • 1000/500/1000 ms • ${tc.video_filename}`;
  if (taskId === 'change_detection') return `${tc.trial_count} pairs • 240/80/240 ms flicker • 20s timeout • ${tc.video_filename}`;
  if (taskId === 'stroop') return `${tc.total_trials} trials (${tc.congruent_trials}C + ${tc.incongruent_trials}I) • ${tc.video_filename}`;
  if (taskId === 'rapid_naming') return `${tc.rows}×${tc.cols} grid (${tc.total_items} shapes) • ${tc.video_filename}`;
  if (taskId === 'emotion_naming') return `${tc.trial_count} trials • 4 faces/trial (5 Ekman emotions) • ${tc.video_filename}`;
  return tc.video_filename;
}

function renderHub() {
  const listEl = document.getElementById('hub-task-list');
  listEl.innerHTML = '';

  let nextPending = null;
  for (const taskId of STEP_SEQUENCE) {
    const status = state.stepStatuses[taskId] || 'pending';
    if (!nextPending && status !== 'completed') nextPending = taskId;

    const meta = TASK_INSTRUCTIONS[taskId];
    const rec = state.recordings[taskId];
    const row = document.createElement('div');
    row.className = 'task-row';
    row.innerHTML = `
      <div class="task-row-info">
        <h4>${meta.title}</h4>
        <p>${getStepSummary(taskId)}${rec ? ` • Saved (${(rec.mp4_probe?.file_size_bytes / 1024).toFixed(1)} KB, ${rec.total_frames_logged} frames)` : ''}</p>
      </div>
      <div style="display:flex; align-items:center; gap:10px;">
        <span class="status-badge status-${status}">${status}</span>
        <button class="btn ${status === 'completed' ? 'btn-secondary' : 'btn-primary'} btn-sm" data-run-task="${taskId}" type="button">
          ${status === 'completed' ? 'Re-Run' : 'Launch'}
        </button>
      </div>
    `;
    listEl.appendChild(row);
  }

  listEl.querySelectorAll('[data-run-task]').forEach((btn) => {
    btn.addEventListener('click', () => openInstructions(btn.getAttribute('data-run-task')));
  });

  const nextBtn = document.getElementById('btn-run-next-step');
  if (nextPending) {
    nextBtn.textContent = `Start Next: ${TASK_INSTRUCTIONS[nextPending].title}`;
    nextBtn.onclick = () => openInstructions(nextPending);
    nextBtn.disabled = false;
  } else {
    nextBtn.textContent = 'All Tasks Recorded — View Summary';
    nextBtn.onclick = () => finalizeSession(true);
    nextBtn.disabled = false;
  }
}

function openInstructions(taskId) {
  state.activeTaskId = taskId;
  const info = TASK_INSTRUCTIONS[taskId];
  document.getElementById('inst-paper-badge').textContent = info.reference;
  document.getElementById('inst-title').textContent = info.title;
  document.getElementById('inst-summary').textContent = info.summary;
  document.getElementById('inst-protocol-box').textContent = `Protocol Configuration: ${getStepSummary(taskId)} | Practice: ${state.includePractice ? 'Enabled' : 'Disabled'}`;

  const stepsEl = document.getElementById('inst-steps');
  stepsEl.innerHTML = info.steps.map((s) => `<li>${s}</li>`).join('');
  showView('instructions');
}

async function runActiveTask() {
  const taskId = state.activeTaskId;
  const runner = TASK_RUNNERS[taskId];
  if (!runner) return;

  const videoFilename = taskId === 'calibration' ? 'calibration.mp4' : state.config.tasks[taskId].video_filename;
  const stageEl = document.getElementById('stage-canvas');
  const progressEl = document.getElementById('stage-trial-progress');
  const practiceEl = document.getElementById('stage-practice-banner');
  const stageRecText = document.getElementById('stage-rec-text');
  const hdrRec = document.getElementById('hdr-rec');

  document.getElementById('stage-task-name').textContent = TASK_INSTRUCTIONS[taskId].title;
  progressEl.textContent = 'Starting camera recording...';
  practiceEl.classList.add('hidden');
  document.getElementById('pause-overlay').classList.add('hidden');
  stageEl.innerHTML = '';

  state.abortController = new AbortController();
  state.pauseRequested = false;
  state.pauseResolver = null;
  document.getElementById('btn-stage-pause').textContent = 'Pause After Trial';

  showView('stage');
  hdrRec.classList.remove('hidden');

  const logger = new SessionLogger(state.participantId, state.sessionId);

  // Sync monotonic clock with backend right before recording begins
  await Api.clockSync(state.participantId, state.sessionId, Clock.nowMs(), Clock.timeOriginMs()).catch(() => {});

  const recStart = state.recorder.startRecording(taskId, videoFilename, {
    videoBitsPerSecond: state.config.camera?.video_bits_per_second || 4_000_000,
    onFrameUpdate: ({ frames, elapsedMs }) => {
      stageRecText.textContent = `REC ${formatDuration(elapsedMs)} | ${frames}f`;
    },
  });

  // Log task_start event on shared monotonic timeline
  logger.addStimulusEvent({
    task_id: taskId,
    trial_id: `${taskId.toUpperCase()}_START`,
    is_practice: false,
    event_type: 'task_start',
    stimulus_id: taskId,
    stimulus_onset_ms: recStart.recordingStartMs,
    frame_timestamp_ms: state.recorder.getLatestFrameTimestamp(),
    screen_w: window.innerWidth,
    screen_h: window.innerHeight,
    trial_completion_status: 'started',
    metadata: { video_filename: videoFilename, mime_type: recStart.mimeType },
  });
  await logger.flush();

  const checkPause = async () => {
    if (!state.pauseRequested || state.abortController.signal.aborted) return;
    document.getElementById('pause-overlay').classList.remove('hidden');
    logger.addStimulusEvent({
      task_id: taskId,
      trial_id: `${taskId.toUpperCase()}_PAUSE`,
      is_practice: false,
      event_type: 'experimenter_pause',
      stimulus_id: 'pause',
      stimulus_onset_ms: Clock.nowMs(),
      frame_timestamp_ms: state.recorder.getLatestFrameTimestamp(),
      trial_completion_status: 'paused',
    });
    await logger.flush();

    await new Promise((resolve) => {
      state.pauseResolver = resolve;
    });
    document.getElementById('pause-overlay').classList.add('hidden');
    document.getElementById('btn-stage-pause').textContent = 'Pause After Trial';
    logger.addStimulusEvent({
      task_id: taskId,
      trial_id: `${taskId.toUpperCase()}_RESUME`,
      is_practice: false,
      event_type: 'experimenter_resume',
      stimulus_id: 'resume',
      stimulus_onset_ms: Clock.nowMs(),
      frame_timestamp_ms: state.recorder.getLatestFrameTimestamp(),
      trial_completion_status: 'resumed',
    });
    await logger.flush();
  };

  let taskResult = {};
  let taskError = null;
  try {
    taskResult = await runner({
      stageEl,
      config: state.config,
      stimuli: state.stimuli,
      logger,
      recorder: state.recorder,
      includePractice: state.includePractice,
      abortSignal: state.abortController.signal,
      checkPause,
      updateProgress: (text) => {
        progressEl.textContent = text;
      },
      setPracticeBanner: (visible) => {
        practiceEl.classList.toggle('hidden', !visible);
      },
    });
  } catch (err) {
    taskError = err;
  }

  const wasAborted = state.abortController.signal.aborted || Boolean(taskError);
  progressEl.textContent = 'Saving video and synchronized event logs...';

  // Log task_end event before stopping camera recording
  logger.addStimulusEvent({
    task_id: taskId,
    trial_id: `${taskId.toUpperCase()}_END`,
    is_practice: false,
    event_type: 'task_end',
    stimulus_id: taskId,
    stimulus_onset_ms: Clock.nowMs(),
    frame_timestamp_ms: state.recorder.getLatestFrameTimestamp(),
    screen_w: window.innerWidth,
    screen_h: window.innerHeight,
    trial_completion_status: wasAborted ? 'incomplete' : 'completed',
    metadata: { aborted: wasAborted, error: taskError ? String(taskError) : null },
  });

  const recOut = await state.recorder.stopRecording({ isIncomplete: wasAborted });
  hdrRec.classList.add('hidden');

  if (recOut) {
    logger.addFrameTimestamps(recOut.frameLogs);
  }
  await logger.flush();

  if (taskId === 'calibration' && taskResult?.calibrationPayload) {
    await Api.saveCalibration(state.participantId, state.sessionId, taskResult.calibrationPayload);
  }

  let savedRec = null;
  if (recOut && recOut.blob && recOut.blob.size > 0) {
    const uploadRes = await Api.uploadTaskVideo(
      state.participantId,
      state.sessionId,
      taskId,
      recOut.blob,
      recOut.metadata
    );
    savedRec = uploadRes.recording;
    state.recordings[taskId] = savedRec;
  }

  await Api.clockSync(state.participantId, state.sessionId, Clock.nowMs(), Clock.timeOriginMs()).catch(() => {});

  state.stepStatuses[taskId] = wasAborted ? 'incomplete' : 'completed';
  const completedList = STEP_SEQUENCE.filter((k) => state.stepStatuses[k] === 'completed');
  await Api.updateSession(state.participantId, state.sessionId, {
    status: wasAborted ? 'incomplete' : 'active',
    completed_tasks: completedList,
    incomplete_reason: wasAborted ? `Task ${taskId} stopped early or interrupted.` : '',
  });

  // Show Task Completion Screen (strictly NO clinical scores or performance analytics)
  document.getElementById('tc-title').textContent = wasAborted
    ? `${TASK_INSTRUCTIONS[taskId].title} — Saved (Incomplete)`
    : `${TASK_INSTRUCTIONS[taskId].title} — Completed`;
  document.getElementById('tc-subtitle').textContent = wasAborted
    ? 'Recording stopped early. All captured video frames and partial task logs were preserved.'
    : 'Thank you! The task recording and synchronized event logs have been saved.';

  const sizeKb = savedRec?.mp4_probe?.file_size_bytes
    ? `${(savedRec.mp4_probe.file_size_bytes / 1024).toFixed(1)} KB`
    : 'N/A';
  document.getElementById('tc-save-summary').innerHTML = `
    <strong>Video saved:</strong> <code>videos/${videoFilename}</code> (${sizeKb}, ${savedRec?.actual_width || '?'}×${savedRec?.actual_height || '?'}, ${savedRec?.total_frames_logged || 0} timestamped frames)<br/>
    <strong>Logged rows:</strong> ${logger.totalSent.stimulus_events} stimulus events, ${logger.totalSent.response_events} response events, ${logger.totalSent.trial_metadata} trial records.
  `;

  const idx = STEP_SEQUENCE.indexOf(taskId);
  const nextTaskId = idx >= 0 && idx + 1 < STEP_SEQUENCE.length ? STEP_SEQUENCE[idx + 1] : null;
  const nextBtn = document.getElementById('btn-tc-next');
  if (nextTaskId) {
    nextBtn.textContent = `Continue to ${TASK_INSTRUCTIONS[nextTaskId].title}`;
    nextBtn.onclick = () => openInstructions(nextTaskId);
  } else {
    nextBtn.textContent = 'Finish Session & View Saved Files';
    nextBtn.onclick = () => finalizeSession(false);
  }

  renderHub();
  showView('taskComplete');
}

async function finalizeSession(fromHub = false) {
  const allMainDone = STEP_SEQUENCE.filter((k) => k !== 'calibration').every(
    (k) => state.stepStatuses[k] === 'completed'
  );
  await Api.updateSession(state.participantId, state.sessionId, {
    status: allMainDone ? 'completed' : 'incomplete',
    completed_tasks: STEP_SEQUENCE.filter((k) => state.stepStatuses[k] === 'completed'),
    incomplete_reason: allMainDone ? '' : 'Session closed before all seven tasks were completed.',
  });

  document.getElementById('sc-path-box').innerHTML = `
    <strong>Participant ID:</strong> <code>${state.participantId}</code> &nbsp;|&nbsp;
    <strong>Session ID:</strong> <code>${state.sessionId}</code> &nbsp;|&nbsp;
    <strong>Status:</strong> <code>${allMainDone ? 'completed' : 'incomplete'}</code><br/>
    <strong>Storage Folder:</strong> <code>${state.sessionDir}</code>
  `;

  const tbody = document.getElementById('sc-table-body');
  tbody.innerHTML = STEP_SEQUENCE.map((taskId) => {
    const rec = state.recordings[taskId];
    const st = state.stepStatuses[taskId] || 'pending';
    const fname = taskId === 'calibration' ? 'calibration.mp4' : state.config.tasks[taskId].video_filename;
    const details = rec
      ? `${rec.actual_width || '?'}×${rec.actual_height || '?'} • ${rec.measured_fps || '?'} fps • ${rec.total_frames_logged || 0}f`
      : 'Not recorded';
    return `
      <tr>
        <td>${TASK_INSTRUCTIONS[taskId].title}</td>
        <td><code>videos/${fname}</code></td>
        <td><span class="status-badge status-${st}">${st}</span></td>
        <td>${details}</td>
      </tr>
    `;
  }).join('');

  showView('sessionComplete');
}

// Event bindings
document.getElementById('btn-start-camera').addEventListener('click', initCameraPreview);
document.getElementById('input-participant-id').addEventListener('input', validateSetupReady);
document.querySelectorAll('.cam-check').forEach((c) => c.addEventListener('change', validateSetupReady));
document.getElementById('chk-virtual-camera').addEventListener('change', () => {
  state.cameraReady = false;
  validateSetupReady();
});

document.getElementById('input-stroop-preset').addEventListener('change', (ev) => {
  const val = ev.target.value;
  if (val === '100_trials_50c_50i') {
    document.getElementById('input-stroop-cong').value = 50;
    document.getElementById('input-stroop-incong').value = 50;
  } else if (val === '40_trials_20c_20i') {
    document.getElementById('input-stroop-cong').value = 20;
    document.getElementById('input-stroop-incong').value = 20;
  }
});

['input-stroop-cong', 'input-stroop-incong'].forEach((id) => {
  document.getElementById(id).addEventListener('input', () => {
    const c = Number(document.getElementById('input-stroop-cong').value);
    const i = Number(document.getElementById('input-stroop-incong').value);
    const sel = document.getElementById('input-stroop-preset');
    if (c === 50 && i === 50) sel.value = '100_trials_50c_50i';
    else if (c === 20 && i === 20) sel.value = '40_trials_20c_20i';
    else sel.value = 'custom';
  });
});

document.getElementById('btn-create-session').addEventListener('click', createSession);
document.getElementById('btn-inst-back').addEventListener('click', () => {
  renderHub();
  showView('hub');
});
document.getElementById('btn-inst-begin').addEventListener('click', runActiveTask);

document.getElementById('btn-stage-pause').addEventListener('click', () => {
  state.pauseRequested = true;
  document.getElementById('btn-stage-pause').textContent = 'Pausing after current trial...';
});

document.getElementById('btn-stage-resume').addEventListener('click', () => {
  state.pauseRequested = false;
  if (state.pauseResolver) {
    const fn = state.pauseResolver;
    state.pauseResolver = null;
    fn();
  }
});

const stopCurrentTask = () => {
  state.pauseRequested = false;
  if (state.pauseResolver) {
    const fn = state.pauseResolver;
    state.pauseResolver = null;
    fn();
  }
  if (state.abortController) {
    state.abortController.abort();
  }
};

document.getElementById('btn-stage-stop').addEventListener('click', stopCurrentTask);
document.getElementById('btn-pause-abort').addEventListener('click', stopCurrentTask);

document.getElementById('btn-tc-hub').addEventListener('click', () => {
  renderHub();
  showView('hub');
});
document.getElementById('btn-end-session').addEventListener('click', () => finalizeSession(true));
document.getElementById('btn-sc-back-hub').addEventListener('click', () => {
  renderHub();
  showView('hub');
});
document.getElementById('btn-sc-new-session').addEventListener('click', () => {
  document.getElementById('input-participant-id').value = '';
  document.getElementById('hdr-participant').classList.add('hidden');
  document.getElementById('hdr-session').classList.add('hidden');
  validateSetupReady();
  showView('setup');
});

// Initial check
validateSetupReady();
