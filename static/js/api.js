/**
 * Backend REST API client for sessions, monotonic clock sync, logs, calibration, and MP4 uploads.
 */

export const Api = {
  async _json(url, options = {}) {
    const resp = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(`API ${options.method || 'GET'} ${url} failed (${resp.status}): ${text}`);
    }
    return resp.json();
  },

  getHealth() {
    return this._json('/api/health');
  },

  getDefaultConfig() {
    return this._json('/api/config/default');
  },

  listSessions() {
    return this._json('/api/sessions');
  },

  createSession(payload) {
    return this._json('/api/sessions', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  getSession(participantId, sessionId) {
    return this._json(`/api/sessions/${encodeURIComponent(participantId)}/${encodeURIComponent(sessionId)}`);
  },

  updateSession(participantId, sessionId, payload) {
    return this._json(`/api/sessions/${encodeURIComponent(participantId)}/${encodeURIComponent(sessionId)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
  },

  clockSync(participantId, sessionId, clientSendMonotonicMs, clientTimeOriginEpochMs) {
    return this._json(`/api/sessions/${encodeURIComponent(participantId)}/${encodeURIComponent(sessionId)}/clock-sync`, {
      method: 'POST',
      body: JSON.stringify({
        client_send_monotonic_ms: clientSendMonotonicMs,
        client_time_origin_epoch_ms: clientTimeOriginEpochMs,
      }),
    });
  },

  appendLogs(participantId, sessionId, batch) {
    return this._json(`/api/sessions/${encodeURIComponent(participantId)}/${encodeURIComponent(sessionId)}/logs`, {
      method: 'POST',
      body: JSON.stringify(batch),
    });
  },

  saveCalibration(participantId, sessionId, payload) {
    return this._json(`/api/sessions/${encodeURIComponent(participantId)}/${encodeURIComponent(sessionId)}/calibration`, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async uploadTaskVideo(participantId, sessionId, taskId, blob, metadata) {
    const form = new FormData();
    const ext = (metadata.mime_type || '').includes('mp4') ? 'mp4' : 'webm';
    form.append('video', blob, `${taskId}.${ext}`);
    form.append('metadata_json', JSON.stringify(metadata));

    const url = `/api/sessions/${encodeURIComponent(participantId)}/${encodeURIComponent(sessionId)}/videos/${encodeURIComponent(taskId)}`;
    const resp = await fetch(url, { method: 'POST', body: form });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(`Video upload failed (${resp.status}): ${text}`);
    }
    return resp.json();
  },
};
