/* Continuous wheel zoom, adapted from Leaflet.SmoothWheelZoom.
 * Copyright (c) 2018 mutsuyuki, MIT; see vendor/smooth-wheel-LICENSE.txt.
 * Atlas changes: coalesced input, cancellable gestures, elapsed-time easing,
 * extra wheel surfaces and explicit completion at the requested zoom.
 */
(function () {
  'use strict';
  window.AtlasSmoothZoom = {
    install(map, options = {}) {
      const container = map.getContainer();
      const wheelTargets = [...new Set([container, ...(options.wheelTargets || [])].filter(Boolean))];
      const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
      const now = () => performance.now();
      const quietMs = 100;
      const catchUpMs = 420;
      const scrollPixelsPerLevel = 160;
      const epsilon = 0.00001;
      let active = false, moved = false, destroyed = false, target = 0;
      let anchor, anchorPoint, pendingEvent = null, pendingSince = 0;
      let raf = null, lastFrame = null, startedAt = 0, lastInput = 0, finishTimer = null;
      const counts = {
        wheelEvents: 0, coalescedWheelEvents: 0, frames: 0, rafRequests: 0,
        anchorReads: 0, moveCalls: 0, completedGestures: 0, cancelledGestures: 0
      };
      // Bounded diagnostic samples measure JS dispatch, not rendered FPS.
      const samples = { inputToFrameMs: [], frameHandlerMs: [], moveDispatchMs: [], finishDispatchMs: [] };
      function sample(name, value) {
        const list = samples[name];
        list.push(Math.max(0, value));
        if (list.length > 120) list.shift();
      }
      function readAnchor() {
        if (!pendingEvent) return;
        anchorPoint = map.mouseEventToContainerPoint(pendingEvent);
        anchor = map.containerPointToLatLng(anchorPoint);
        counts.anchorReads++;
        sample('inputToFrameMs', now() - pendingSince);
        pendingEvent = null;
      }
      function applyZoom(next) {
        if (Math.abs(next - map.getZoom()) <= epsilon) return;
        const delta = anchorPoint.subtract(map.getSize().divideBy(2));
        const center = map.unproject(map.project(anchor, next).subtract(delta), next);
        if (!moved) { moved = true; map._moveStart(true, false); }
        const begin = now();
        map._move(center, next, {pinch: true, round: false});
        sample('moveDispatchMs', now() - begin);
        counts.moveCalls++;
      }
      function finish(commitTarget) {
        if (!active) return;
        if (raf !== null) cancelAnimationFrame(raf);
        if (finishTimer !== null) clearTimeout(finishTimer);
        raf = finishTimer = null;
        // An idle timeout must not discard unapplied wheel input when the
        // browser delivers very few animation frames. User cancellation,
        // in contrast, stops at the current view without a final jump.
        if (commitTarget) { readAnchor(); applyZoom(target); }
        active = false;
        pendingEvent = null;
        const didMove = moved;
        moved = false;
        counts[commitTarget ? 'completedGestures' : 'cancelledGestures']++;
        if (didMove) {
          const begin = now();
          map._moveEnd(true);
          sample('finishDispatchMs', now() - begin);
        }
      }
      function cancel() { finish(false); }
      function checkIdle() {
        finishTimer = null;
        if (!active) return;
        const idle = now() - lastInput;
        if (idle >= quietMs && (idle >= catchUpMs || Math.abs(target - map.getZoom()) < 0.004)) {
          finish(true);
          return;
        }
        // One timer per gesture, not a newly allocated timer per wheel event.
        finishTimer = setTimeout(checkIdle, Math.max(16, (idle < quietMs ? quietMs : catchUpMs) - idle));
      }
      function requestFrame() {
        if (!active || raf !== null) return;
        counts.rafRequests++;
        raf = requestAnimationFrame(update);
      }
      function update(t) {
        raf = null;
        if (!active) return;
        const begin = now();
        counts.frames++;
        readAnchor();
        const previous = map.getZoom();
        // Use actual elapsed time. Capping dt at 40 ms made the easing fall
        // further behind precisely when the browser was already busy.
        const dt = Math.max(lastFrame === null ? 8 : 0, t - (lastFrame === null ? startedAt : lastFrame));
        lastFrame = t;
        const amount = reduce ? 1 : 1 - Math.exp(-dt / 40);
        let next = previous + (target - previous) * amount;
        if (Math.abs(target - next) < 0.002) next = target;
        applyZoom(next);
        const idle = now() - lastInput;
        if (idle >= catchUpMs || (idle >= quietMs && Math.abs(target - map.getZoom()) < 0.004)) {
          finish(true);
        } else if (Math.abs(target - map.getZoom()) > epsilon) {
          requestFrame();
        }
        // Once settled, leave completion to the idle timer. New wheel input
        // restarts this single frame loop without cancelling a pending frame.
        sample('frameHandlerMs', now() - begin);
      }
      function wheel(event) {
        if (destroyed || !map._loaded || event.shiftKey || event.buttons || map.dragging?.moving()) return;
        L.DomEvent.preventDefault(event);
        L.DomEvent.stopPropagation(event);
        if (map._animatingZoom) return;
        // Pixel wheel deltas already express CSS-pixel movement. Leaflet's
        // legacy normalization divides these by devicePixelRatio (and by
        // three again on macOS), making a trackpad gesture far too weak.
        // Chromium reports a pinch as ctrl+wheel with scale=exp(-deltaY/100).
        // A Leaflet zoom level doubles scale, so preserve that relationship.
        // Normal trackpad packets remain proportional to movement. Limit a
        // single oversized scroll packet so a coarse wheel cannot jump from
        // the overview straight to street level; pinch retains its scale.
        const pixelInput = event.deltaMode === 0 && Number.isFinite(event.deltaY);
        const delta = pixelInput
          ? event.ctrlKey ? -event.deltaY / (100 * Math.LN2)
            : Math.max(-1.5, Math.min(1.5, -event.deltaY / scrollPixelsPerLevel))
          : Math.max(-180, Math.min(180, L.DomEvent.getWheelDelta(event))) * 0.003;
        if (!Number.isFinite(delta) || !delta) return;
        counts.wheelEvents++;
        if (!active) {
          if (options.beforeStart) options.beforeStart(); else map.stop();
          active = true;
          moved = false;
          target = map.getZoom();
          lastFrame = null;
          startedAt = now();
          finishTimer = setTimeout(checkIdle, quietMs);
        }
        const time = now();
        if (pendingEvent) counts.coalescedWheelEvents++;
        else pendingSince = time;
        pendingEvent = event;
        target = Math.max(map.getMinZoom(), Math.min(map.getMaxZoom(), target + delta));
        lastInput = time;
        requestFrame();
      }
      function stats() {
        const result = {...counts, active, targetZoom: target, currentZoom: map.getZoom()};
        for (const [name, values] of Object.entries(samples)) {
          const sorted = values.slice().sort((a, b) => a - b);
          const rounded = value => Math.round(value * 100) / 100;
          result[name] = sorted.length ? {
            count: sorted.length, last: rounded(values[values.length - 1]),
            p50: rounded(sorted[Math.floor((sorted.length - 1) * 0.5)]),
            p95: rounded(sorted[Math.floor((sorted.length - 1) * 0.95)]),
            max: rounded(sorted[sorted.length - 1])
          } : {count: 0};
        }
        return result;
      }
      function destroy() {
        if (destroyed) return;
        cancel();
        destroyed = true;
        for (const element of wheelTargets) element.removeEventListener('wheel', wheel);
        container.removeEventListener('pointerdown', cancel);
        map.off('unload', destroy);
      }
      for (const element of wheelTargets) element.addEventListener('wheel', wheel, {passive: false});
      container.addEventListener('pointerdown', cancel, {passive: true});
      map.on('unload', destroy);
      return {cancel, stats, destroy};
    }
  };
}());
