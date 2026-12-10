/**
 * Shared monotonic clock and actual display-paint timing utilities.
 *
 * Uses `performance.now()` as the single common monotonic reference shared by
 * both stimulus presentation (`requestAnimationFrame`) and webcam recording
 * (`HTMLVideoElement.requestVideoFrameCallback`).
 */

export const Clock = {
  /** Monotonic timestamp in milliseconds (high-resolution, never jumps backwards). */
  nowMs() {
    return Number(performance.now().toFixed(3));
  },

  /** Epoch origin of performance.now() in milliseconds. */
  timeOriginMs() {
    return performance.timeOrigin;
  },

  /** UTC ISO string corresponding to current wall clock. */
  utcIso() {
    return new Date().toISOString();
  },

  /**
   * Wait until the browser has actually committed and painted the latest DOM changes.
   * Double-rAF guarantees the first callback runs before paint and the second runs
   * right after paint commit, returning the actual presented frame timestamp.
   */
  waitForActualPaint() {
    return new Promise((resolve) => {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          resolve(Number(performance.now().toFixed(3)));
        });
      });
    });
  },

  /**
   * High-precision display-aligned wait. Uses setTimeout for coarse sleep and
   * requestAnimationFrame for the final ~20 ms so offsets align with real screen frames.
   * Returns actual end monotonic timestamp (or resolves immediately if aborted).
   */
  waitMs(durationMs, abortSignal = null) {
    const start = performance.now();
    const target = start + Math.max(0, durationMs);
    return new Promise((resolve) => {
      if (abortSignal?.aborted) {
        resolve(Number(performance.now().toFixed(3)));
        return;
      }

      let finished = false;
      let timerId = null;
      let rafId = null;

      const finish = () => {
        if (finished) return;
        finished = true;
        if (timerId !== null) clearTimeout(timerId);
        if (rafId !== null) cancelAnimationFrame(rafId);
        if (abortSignal) abortSignal.removeEventListener('abort', onAbort);
        resolve(Number(performance.now().toFixed(3)));
      };

      const onAbort = () => finish();
      if (abortSignal) abortSignal.addEventListener('abort', onAbort, { once: true });

      const pollRaf = () => {
        if (finished) return;
        if (performance.now() >= target - 1.5) {
          finish();
        } else {
          rafId = requestAnimationFrame(pollRaf);
        }
      };

      const coarse = durationMs - 24;
      if (coarse > 10) {
        timerId = setTimeout(() => {
          rafId = requestAnimationFrame(pollRaf);
        }, coarse);
      } else {
        rafId = requestAnimationFrame(pollRaf);
      }
    });
  },
};
