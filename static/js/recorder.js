/**
 * Continuous full-frame webcam preview & per-task MediaRecorder with
 * requestVideoFrameCallback monotonic timestamp tracking.
 */

import { Clock } from './clock.js';

export class CameraRecorder {
  constructor() {
    this.stream = null;
    this.cameraMode = 'webcam'; // 'webcam' | 'virtual_test'
    this.deviceLabel = '';
    this.settings = { width: 0, height: 0, frameRate: 0 };

    // Hidden video element dedicated to frame-timestamp monitoring during recording
    this.monitorVideo = document.createElement('video');
    this.monitorVideo.muted = true;
    this.monitorVideo.playsInline = true;
    this.monitorVideo.style.display = 'none';
    document.body.appendChild(this.monitorVideo);

    // Virtual test camera resources (only when explicitly enabled for automated/no-webcam tests)
    this._virtualCanvas = null;
    this._virtualTimer = null;

    // Active recording state
    this.mediaRecorder = null;
    this.chunks = [];
    this.isRecording = false;
    this.activeTaskId = null;
    this.activeVideoFilename = null;
    this.recordingStartMs = null;
    this.recordingStartUtc = '';
    this.frameLogs = [];
    this.latestFrameTimestampMs = null;
    this._vfcHandle = null;
    this._vfcFallbackTimer = null;
    this._firstPresentedFrames = null;
    this._lastPresentedFrames = 0;
    this._estimatedDroppedFrames = 0;
    this._prevFrameTs = null;
    this._onFrameUpdate = null;
  }

  async listVideoDevices() {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === 'videoinput');
  }

  async startPreview(previewVideoEl, { deviceId = '', width = 1280, height = 720, fps = 30, useVirtualTest = false } = {}) {
    this.stopCamera();

    if (useVirtualTest) {
      this._startVirtualCamera(width, height, fps);
    } else {
      const videoConstraints = {
        width: { ideal: width },
        height: { ideal: height },
        frameRate: { ideal: fps },
      };
      if (deviceId) {
        videoConstraints.deviceId = { exact: deviceId };
      }
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
      this.cameraMode = 'webcam';
      const track = this.stream.getVideoTracks()[0];
      const st = track.getSettings ? track.getSettings() : {};
      this.deviceLabel = track.label || 'Default Webcam';
      this.settings = {
        width: st.width || width,
        height: st.height || height,
        frameRate: st.frameRate ? Number(st.frameRate.toFixed(2)) : fps,
      };
    }

    if (previewVideoEl) {
      previewVideoEl.srcObject = this.stream;
      await previewVideoEl.play().catch(() => {});
    }
    this.monitorVideo.srcObject = this.stream;
    await this.monitorVideo.play().catch(() => {});

    return {
      cameraMode: this.cameraMode,
      deviceLabel: this.deviceLabel,
      settings: this.settings,
    };
  }

  _startVirtualCamera(width = 640, height = 480, fps = 30) {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    let frameNum = 0;

    const drawFrame = () => {
      frameNum += 1;
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, width, height);

      // Draw synthetic neutral face silhouette + monotonic clock stamp for verification
      const cx = width / 2;
      const cy = height / 2;
      ctx.fillStyle = '#334155';
      ctx.beginPath();
      ctx.ellipse(cx, cy, width * 0.16, height * 0.30, 0, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#f8fafc';
      ctx.beginPath();
      ctx.arc(cx - width * 0.055, cy - height * 0.06, 12, 0, Math.PI * 2);
      ctx.arc(cx + width * 0.055, cy - height * 0.06, 12, 0, Math.PI * 2);
      ctx.fill();

      const gazeShift = Math.sin(frameNum / 15) * 4;
      ctx.fillStyle = '#020617';
      ctx.beginPath();
      ctx.arc(cx - width * 0.055 + gazeShift, cy - height * 0.06, 5, 0, Math.PI * 2);
      ctx.arc(cx + width * 0.055 + gazeShift, cy - height * 0.06, 5, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#38bdf8';
      ctx.font = 'bold 16px monospace';
      ctx.fillText(`VIRTUAL TEST CAM | FRAME ${frameNum} | T=${Clock.nowMs().toFixed(1)} ms`, 16, 28);
    };

    drawFrame();
    this._virtualCanvas = canvas;
    this._virtualTimer = setInterval(drawFrame, Math.round(1000 / fps));
    this.stream = canvas.captureStream(fps);
    this.cameraMode = 'virtual_test';
    this.deviceLabel = 'Virtual Synthetic Test Camera (No Physical Webcam)';
    this.settings = { width, height, frameRate: fps };
  }

  stopCamera() {
    if (this._virtualTimer) {
      clearInterval(this._virtualTimer);
      this._virtualTimer = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.monitorVideo.srcObject = null;
  }

  _selectMimeType() {
    const candidates = [
      'video/mp4;codecs=avc1.42E01E',
      'video/mp4;codecs=avc1',
      'video/mp4',
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
    ];
    for (const mime of candidates) {
      if (typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(mime)) {
        return mime;
      }
    }
    return '';
  }

  getLatestFrameTimestamp() {
    return this.latestFrameTimestampMs ?? Clock.nowMs();
  }

  startRecording(taskId, videoFilename, { videoBitsPerSecond = 4_000_000, onFrameUpdate = null } = {}) {
    if (!this.stream) {
      throw new Error('Camera stream is not initialized. Start camera preview first.');
    }
    if (this.isRecording) {
      throw new Error('Recorder is already active.');
    }

    const mimeType = this._selectMimeType();
    const options = { videoBitsPerSecond };
    if (mimeType) options.mimeType = mimeType;

    this.chunks = [];
    this.frameLogs = [];
    this.activeTaskId = taskId;
    this.activeVideoFilename = videoFilename;
    this._firstPresentedFrames = null;
    this._lastPresentedFrames = 0;
    this._estimatedDroppedFrames = 0;
    this._prevFrameTs = null;
    this._onFrameUpdate = onFrameUpdate;

    this.mediaRecorder = new MediaRecorder(this.stream, options);
    this.mediaRecorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    };

    this.recordingStartMs = Clock.nowMs();
    this.recordingStartUtc = Clock.utcIso();
    this.latestFrameTimestampMs = this.recordingStartMs;
    this.isRecording = true;

    // Emit chunks every 1000 ms for crash resilience
    this.mediaRecorder.start(1000);
    this._startFrameTracking();

    return {
      recordingStartMs: this.recordingStartMs,
      recordingStartUtc: this.recordingStartUtc,
      mimeType: this.mediaRecorder.mimeType || mimeType,
    };
  }

  _startFrameTracking() {
    const expectedIntervalMs = 1000 / Math.max(1, this.settings.frameRate || 30);

    if (typeof this.monitorVideo.requestVideoFrameCallback === 'function') {
      const onFrame = (now, meta) => {
        if (!this.isRecording) return;
        const ts = Number(now.toFixed(3));
        this.latestFrameTimestampMs = ts;

        if (this._firstPresentedFrames === null) {
          this._firstPresentedFrames = meta.presentedFrames ?? 0;
        }
        const relPresented = Math.max(0, (meta.presentedFrames ?? 0) - this._firstPresentedFrames);
        this._lastPresentedFrames = relPresented;

        if (this._prevFrameTs !== null) {
          const delta = ts - this._prevFrameTs;
          if (delta > expectedIntervalMs * 1.75) {
            this._estimatedDroppedFrames += Math.max(1, Math.round(delta / expectedIntervalMs) - 1);
          }
        }
        this._prevFrameTs = ts;

        const frameIdx = this.frameLogs.length;
        this.frameLogs.push({
          task_id: this.activeTaskId,
          video_filename: this.activeVideoFilename,
          frame_index: frameIdx,
          frame_timestamp_ms: ts,
          media_time_ms: meta.mediaTime != null ? Number((meta.mediaTime * 1000).toFixed(3)) : null,
          expected_display_time_ms: meta.expectedDisplayTime != null ? Number(meta.expectedDisplayTime.toFixed(3)) : null,
          presented_frames: relPresented,
          estimated_dropped_frames: this._estimatedDroppedFrames,
          width: meta.width || this.settings.width,
          height: meta.height || this.settings.height,
        });

        if (this._onFrameUpdate) {
          this._onFrameUpdate({
            frames: this.frameLogs.length,
            elapsedMs: ts - this.recordingStartMs,
            dropped: this._estimatedDroppedFrames,
          });
        }

        this._vfcHandle = this.monitorVideo.requestVideoFrameCallback(onFrame);
      };
      this._vfcHandle = this.monitorVideo.requestVideoFrameCallback(onFrame);
    } else {
      // Fallback for older browsers without requestVideoFrameCallback
      this._vfcFallbackTimer = setInterval(() => {
        if (!this.isRecording) return;
        const ts = Clock.nowMs();
        this.latestFrameTimestampMs = ts;
        const frameIdx = this.frameLogs.length;
        this.frameLogs.push({
          task_id: this.activeTaskId,
          video_filename: this.activeVideoFilename,
          frame_index: frameIdx,
          frame_timestamp_ms: ts,
          media_time_ms: Number((ts - this.recordingStartMs).toFixed(3)),
          expected_display_time_ms: ts,
          presented_frames: frameIdx + 1,
          estimated_dropped_frames: 0,
          width: this.settings.width,
          height: this.settings.height,
        });
        if (this._onFrameUpdate) {
          this._onFrameUpdate({
            frames: this.frameLogs.length,
            elapsedMs: ts - this.recordingStartMs,
            dropped: 0,
          });
        }
      }, Math.round(expectedIntervalMs));
    }
  }

  _stopFrameTracking() {
    if (this._vfcHandle !== null && typeof this.monitorVideo.cancelVideoFrameCallback === 'function') {
      this.monitorVideo.cancelVideoFrameCallback(this._vfcHandle);
      this._vfcHandle = null;
    }
    if (this._vfcFallbackTimer !== null) {
      clearInterval(this._vfcFallbackTimer);
      this._vfcFallbackTimer = null;
    }
  }

  stopRecording({ isIncomplete = false } = {}) {
    return new Promise((resolve, reject) => {
      if (!this.isRecording || !this.mediaRecorder) {
        resolve(null);
        return;
      }

      const mr = this.mediaRecorder;
      const mimeType = mr.mimeType || 'video/webm';

      mr.onstop = () => {
        this.isRecording = false;
        this._stopFrameTracking();
        const endMs = Clock.nowMs();
        const endUtc = Clock.utcIso();
        const durationMs = Number((endMs - this.recordingStartMs).toFixed(3));
        const measuredFps = durationMs > 0 ? Number(((this.frameLogs.length / durationMs) * 1000).toFixed(2)) : 0;

        const blob = new Blob(this.chunks, { type: mimeType });
        const frameLogs = this.frameLogs.slice();

        const metadata = {
          task_id: this.activeTaskId,
          video_filename: this.activeVideoFilename,
          mime_type: mimeType,
          recording_start_monotonic_ms: this.recordingStartMs,
          recording_end_monotonic_ms: endMs,
          recording_start_utc: this.recordingStartUtc,
          recording_end_utc: endUtc,
          duration_ms: durationMs,
          reported_fps: this.settings.frameRate,
          measured_fps: measuredFps,
          requested_width: this.settings.width,
          requested_height: this.settings.height,
          actual_width: this.settings.width,
          actual_height: this.settings.height,
          total_frames_logged: frameLogs.length,
          presented_frames: this._lastPresentedFrames || frameLogs.length,
          estimated_dropped_frames: this._estimatedDroppedFrames,
          camera_mode: this.cameraMode,
          camera_device_label: this.deviceLabel,
          is_incomplete_recording: isIncomplete,
        };

        this.mediaRecorder = null;
        this.chunks = [];
        this.frameLogs = [];
        resolve({ blob, metadata, frameLogs });
      };

      mr.onerror = (err) => {
        this.isRecording = false;
        this._stopFrameTracking();
        reject(err);
      };

      try {
        mr.stop();
      } catch (err) {
        this.isRecording = false;
        this._stopFrameTracking();
        reject(err);
      }
    });
  }
}
