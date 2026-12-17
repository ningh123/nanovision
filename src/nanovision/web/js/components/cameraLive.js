// Camera workspace — Live mode view: annotated MJPEG stream with overlay
// toggle, snapshot, fullscreen, PTZ pad (only when camHasPtz), and
// offline/disabled/error/starting masks with retry.

import { t } from '../i18n.js';
import { el, icon, toast } from '../ui.js';
import { mediaUrl } from '../api.js';
import { createPtzPad, camHasPtz } from './tile.js';

const RETRY_MS = 4000;

/**
 * @param {object} ctx { cameraId, camera, openSettings() }
 * @returns {{ root: HTMLElement, setCamera(cam): void, destroy(): void }}
 */
export function createLiveView(ctx) {
  const cameraId = ctx.cameraId;
  let cam = ctx.camera || { id: cameraId, name: cameraId };
  let destroyed = false;
  let overlay = true; // annotated stream by default
  let hasFrame = false;
  let retryTimer = null;
  let ptzPop = null;
  let ptzDocHandler = null;

  const img = el('img', { class: 'cam-stream', alt: liveAlt() });
  img.style.visibility = 'hidden'; // avoid broken-image alt text before the first frame
  const mask = el('div', { class: 'cam-mask', hidden: true });
  const root = el('div', { class: 'cam-live' });

  /* ---- controls ---- */

  const overlayBtn = toolButton(
    overlay ? 'eye' : 'eye-off',
    overlay ? t('camera.live.hideOverlay') : t('camera.live.showOverlay'),
    toggleOverlay,
  );
  overlayBtn.classList.toggle('active', overlay);
  overlayBtn.setAttribute('aria-pressed', String(overlay));

  const snapBtn = toolButton('camera', t('camera.live.snapshot'), openSnapshot);
  const ptzBtn = toolButton('move', t('camera.live.ptz'), togglePtzPad);
  ptzBtn.hidden = !camHasPtz(cam);
  const fullBtn = toolButton('fullscreen', t('camera.live.fullscreen'), requestFullscreen);

  const toolbar = el('div', { class: 'cam-video-tools' }, [overlayBtn, snapBtn, ptzBtn, fullBtn]);
  const stage = el('div', { class: 'cam-video-stage', tabindex: '0' }, [img, mask, toolbar]);
  root.append(stage);

  function toolButton(name, title, onClick) {
    const b = el('button', {
      class: 'tbtn cam-tool',
      type: 'button',
      title,
      'aria-label': title,
    }, [icon(name, 15)]);
    b.addEventListener('click', (e) => {
      e.stopPropagation();
      onClick();
    });
    return b;
  }

  function liveAlt() {
    return t('camera.live.alt', { name: (cam && (cam.name || cam.id)) || cameraId });
  }

  /* ---- stream / mask ---- */

  function streamSrc() {
    return mediaUrl(`/cameras/${cameraId}/stream.mjpeg`, {
      overlay: overlay ? '1' : '0',
      retry: String(Date.now()),
    });
  }

  function currentState() {
    if (!cam) return 'offline';
    if (cam.enabled === false) return 'disabled';
    return (cam.status && cam.status.state) || 'offline';
  }

  function setMaskHidden(hide) {
    mask.hidden = hide;
    mask.style.display = hide ? 'none' : '';
  }

  function setImgVisible(show) {
    img.style.visibility = show ? 'visible' : 'hidden';
  }

  function showMask(iconName, title, sub, opts = {}) {
    setImgVisible(false);
    mask.classList.toggle('cam-mask-nosignal', Boolean(opts.nosignal));
    mask.replaceChildren();
    if (opts.nosignal) {
      // Video-style no-signal overlay: plain large centered label, no icon
      // card/pill; the reconnect action is revealed on hover only.
      const retryBtn = el('button', {
        class: 'cam-nosignal-retry',
        type: 'button',
      }, [t('camera.live.reconnect')]);
      retryBtn.addEventListener('click', () => retryStream(true));
      mask.append(
        el('div', { class: 'cam-nosignal-text' }, [title]),
        sub ? el('div', { class: 'cam-mask-sub' }, [sub]) : '',
        retryBtn,
      );
      setMaskHidden(false);
      return;
    }
    const children = [
      el('span', { class: 'cam-mask-icon' }, [icon(iconName, 28)]),
      el('div', { class: 'cam-mask-title' }, [title]),
    ];
    if (sub) children.push(el('div', { class: 'cam-mask-sub' }, [sub]));
    const actions = [];
    if (opts.settings) {
      const btn = el('button', { class: 'btn btn-sm', type: 'button' }, [t('camera.common.openSettings')]);
      btn.addEventListener('click', () => {
        if (typeof ctx.openSettings === 'function') ctx.openSettings();
      });
      actions.push(btn);
    }
    if (actions.length) children.push(el('div', { class: 'cam-mask-actions' }, actions));
    mask.append(...children);
    setMaskHidden(false);
  }

  function showStarting() {
    setImgVisible(false);
    mask.classList.remove('cam-mask-nosignal');
    mask.replaceChildren(
      el('span', { class: 'cam-mask-icon' }, [el('span', { class: 'spinner' })]),
      el('div', { class: 'cam-mask-title' }, [t('camera.live.starting')]),
      el('div', { class: 'cam-mask-sub' }, [t('camera.live.startingSub')]),
    );
    setMaskHidden(false);
  }

  function syncMask() {
    if (destroyed) return;
    const st = currentState();
    if (st === 'disabled') {
      stopRetry();
      clearStream();
      showMask('eye-off', t('camera.live.disabledTitle'), t('camera.live.disabledText'), { settings: true });
      return;
    }
    if (!cam) {
      stopRetry();
      clearStream();
      showMask('warning', t('camera.live.noSignalTitle'), t('camera.live.autoReconnecting'), { nosignal: true });
      return;
    }
    if (st === 'offline' || st === 'error') {
      stopRetry();
      clearStream();
      showMask(
        'warning',
        st === 'error' ? t('camera.live.errorTitle') : t('camera.live.noSignalTitle'),
        t('camera.live.autoReconnecting'),
        { nosignal: true },
      );
      return;
    }
    // online / connecting
    if (hasFrame) {
      setMaskHidden(true);
      stopRetry();
      return;
    }
    showStarting();
    if (!img.getAttribute('src')) openStream();
    if (retryTimer === null) {
      retryTimer = setInterval(() => {
        if (destroyed) return;
        const s = currentState();
        if (s === 'online' || s === 'connecting') {
          if (!hasFrame) openStream();
        }
      }, RETRY_MS);
    }
  }

  function openStream() {
    if (destroyed) return;
    const st = currentState();
    if (st === 'disabled' || st === 'offline' || st === 'error' || !cam) return;
    img.src = streamSrc();
  }

  function retryStream(force) {
    if (destroyed) return;
    stopRetry();
    hasFrame = false;
    if (force) {
      const st = currentState();
      if (st === 'disabled') {
        syncMask();
        return;
      }
      showStarting();
      img.src = streamSrc();
    } else {
      syncMask();
    }
  }

  function clearStream() {
    hasFrame = false;
    setImgVisible(false);
    img.removeAttribute('src');
  }

  function stopRetry() {
    if (retryTimer !== null) {
      clearInterval(retryTimer);
      retryTimer = null;
    }
  }

  img.addEventListener('load', () => {
    if (destroyed) return;
    hasFrame = true;
    stopRetry();
    setImgVisible(true);
    setMaskHidden(true);
  });

  img.addEventListener('error', () => {
    if (destroyed) return;
    hasFrame = false;
    setImgVisible(false);
    syncMask();
  });

  /* ---- toolbar actions ---- */

  function toggleOverlay() {
    overlay = !overlay;
    overlayBtn.replaceChildren(icon(overlay ? 'eye' : 'eye-off', 15));
    const label = overlay ? t('camera.live.hideOverlay') : t('camera.live.showOverlay');
    overlayBtn.title = label;
    overlayBtn.setAttribute('aria-label', label);
    overlayBtn.classList.toggle('active', overlay);
    overlayBtn.setAttribute('aria-pressed', String(overlay));
    if (!destroyed) retryStream(true);
  }

  function openSnapshot() {
    window.open(
      mediaUrl(`/cameras/${cameraId}/snapshot.jpg`, { overlay: overlay ? '1' : '0' }),
      '_blank',
      'noopener',
    );
  }

  function requestFullscreen() {
    if (destroyed) return;
    if (document.fullscreenElement === stage) {
      document.exitFullscreen().catch(() => {});
    } else if (stage.requestFullscreen) {
      stage.requestFullscreen().catch(() => toast(t('camera.live.fullscreenUnavailable'), 'warn', 2500));
    } else {
      toast(t('camera.live.fullscreenUnavailable'), 'warn', 2500);
    }
  }

  function closePtzPop() {
    if (ptzDocHandler) {
      document.removeEventListener('mousedown', ptzDocHandler, true);
      ptzDocHandler = null;
    }
    if (ptzPop) {
      if (ptzPop.pad) ptzPop.pad.destroy();
      ptzPop.host.remove();
      ptzPop = null;
    }
  }

  function togglePtzPad() {
    if (ptzPop) {
      closePtzPop();
      return;
    }
    const pad = createPtzPad(cam);
    const host = el('div', { class: 'cam-ptz-pop' }, [pad.root]);
    host.addEventListener('click', (e) => e.stopPropagation());
    host.addEventListener('mousedown', (e) => e.stopPropagation());
    ptzPop = { host, pad };
    stage.appendChild(host);
    ptzDocHandler = (e) => {
      if (ptzPop && ptzPop.host && !ptzPop.host.contains(e.target) && e.target !== ptzBtn && !ptzBtn.contains(e.target)) {
        closePtzPop();
      }
    };
    document.addEventListener('mousedown', ptzDocHandler, true);
  }

  /* ---- external updates ---- */

  function setCamera(next) {
    if (destroyed || !next) return;
    const prevEnabled = cam && cam.enabled !== false;
    const prevSt = currentState();
    cam = next;
    img.alt = liveAlt();
    ptzBtn.hidden = !camHasPtz(cam);
    const nextSt = currentState();
    if (nextSt === 'disabled') {
      syncMask();
      return;
    }
    if (nextSt === 'online' || nextSt === 'connecting') {
      const wasLive = prevEnabled && (prevSt === 'online' || prevSt === 'connecting');
      if (!wasLive || !img.getAttribute('src')) {
        hasFrame = false;
        retryStream(true);
      } else if (!hasFrame) {
        syncMask();
      } else {
        setMaskHidden(true);
      }
    } else {
      syncMask();
    }
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    stopRetry();
    closePtzPop();
    img.removeAttribute('src');
  }

  // Initial stream/mask setup.
  syncMask();

  return { root, setCamera, destroy };
}
