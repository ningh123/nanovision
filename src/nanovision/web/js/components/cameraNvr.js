// Camera workspace — NVR playback mode (ONVIF Profile G via server relay).
// Loads GET /cameras/{id}/nvr, lists recordings for a selected day on a 24h
// timeline, and plays mediaUrl('/cameras/{id}/nvr/playback.mjpeg', {start})
// in an <img>. Degraded states (not configured / unsupported / device error /
// no recordings / load error) always render an explanatory card or message.

import { t } from '../i18n.js';
import { el, icon, parseTs, formatDateTime, tsString } from '../ui.js';
import { api, mediaUrl } from '../api.js';
import {
  apiErrorText, dayKey, dateFromDayKey, addDays, vendorLabel,
} from './cameraShared.js';

/**
 * @param {object} ctx { cameraId, camera, openSettings(opts) }
 * @returns {{ root, applyParams(params), setCamera(cam), destroy() }}
 */
export function createNvrView(ctx) {
  const cameraId = ctx.cameraId;
  let destroyed = false;

  /* ---- state ---- */
  let config = null;
  let configLoading = true;
  let configError = null;
  let configSeq = 0;

  let selectedDate = dayKey(new Date());
  let dayStart = dateFromDayKey(selectedDate) || new Date(new Date().setHours(0, 0, 0, 0));
  let dayEnd = addDays(dayStart, 1);

  let recordings = [];
  let recLoading = false;
  let recError = null;
  let recDegraded = null; // { kind: 'notConfigured'|'unsupported'|'deviceError', message }
  let recLoadedDay = null;
  let recSeq = 0;

  let selectedTs = null; // unix seconds selected/seek position
  let pendingTs = null; // deep-link ts waiting for config/recordings
  let playing = false;
  let streamLoading = false;
  let streamError = null;
  let streamNote = '';
  let streamSeq = 0;

  /* ---- persistent DOM refs (workspace is rebuilt per degraded card) ---- */
  let workspace = null;
  let dateInput = null;
  let readoutEl = null;
  let playBtn = null;
  let stopBtn = null;
  let timelineRanges = null;
  let timelineMarker = null;
  let timelineBar = null;
  let timelineStatus = null;
  let statusLine = null;
  let img = null;
  let stageMask = null;

  const root = el('div', { class: 'cam-nvr' });

  /* ---- helpers ---- */

  function setDayBoundsFromKey(key) {
    const d = dateFromDayKey(key);
    if (!d) return;
    dayStart = d;
    dayEnd = addDays(d, 1);
  }

  function dayStartSec() {
    return dayStart.getTime() / 1000;
  }

  function dayEndSec() {
    return dayEnd.getTime() / 1000;
  }

  function recordingsInDay() {
    const a = dayStartSec();
    const b = dayEndSec();
    return recordings
      .filter((r) => r.end > a && r.start < b)
      .map((r) => ({ ...r, clampedStart: Math.max(r.start, a), clampedEnd: Math.min(r.end, b) }));
  }

  function fmtClock(sec) {
    return tsString(sec) || '--:--:--';
  }

  function normalizeRecordings(items) {
    const out = [];
    for (const it of Array.isArray(items) ? items : []) {
      if (!it) continue;
      const s = parseTs(it.start_ts !== undefined ? it.start_ts : it.start);
      const e = parseTs(it.end_ts !== undefined ? it.end_ts : it.end);
      if (!s || !e) continue;
      const start = s.getTime() / 1000;
      const end = Math.max(e.getTime() / 1000, start);
      out.push({
        token: it.recording_token || it.token || null,
        sourceId: it.source_id || null,
        name: it.name || '',
        start,
        end,
        duration: Number(it.duration_seconds) > 0
          ? Number(it.duration_seconds)
          : Math.max(0, end - start),
      });
    }
    out.sort((x, y) => x.start - y.start);
    return out;
  }

  /* ---- cards (degraded states) ---- */

  function cardView({ iconName, title, text, details, actions }) {
    const children = [
      el('span', { class: 'cam-nvr-card-icon' }, [icon(iconName, 30)]),
      el('div', { class: 'cam-nvr-card-title' }, [title]),
    ];
    if (text) children.push(el('div', { class: 'cam-nvr-card-text' }, [String(text)]));
    if (details && details.length) {
      children.push(el('div', { class: 'cam-nvr-card-details' }, details));
    }
    if (actions && actions.length) {
      children.push(el('div', { class: 'cam-nvr-card-actions' }, actions.map((a) => a)));
    }
    return el('div', { class: 'cam-nvr-card' }, children);
  }

  function btn(label, kind, onClick) {
    const b = el('button', { class: kind === 'primary' ? 'btn btn-primary' : 'btn', type: 'button' }, [label]);
    b.addEventListener('click', onClick);
    return b;
  }

  function configButton(label) {
    return btn(label || t('camera.nvr.configure'), 'primary', () => {
      if (typeof ctx.openSettings === 'function') ctx.openSettings({ nvr: true });
    });
  }

  function deviceDetailsText(info) {
    const d = info && typeof info === 'object' ? info : {};
    const bits = [];
    const join = (a, b) => [a, b].filter((v) => v !== undefined && v !== null && String(v).trim() !== '').join(' ');
    const vendor = join(d.manufacturer, d.model);
    if (vendor) bits.push(vendor);
    if (d.firmware_version) bits.push(t('camera.nvr.firmware', { version: d.firmware_version }));
    if (d.serial_number) bits.push(t('camera.nvr.serial', { serial: d.serial_number }));
    return bits.join(' · ');
  }

  function probeErrorText() {
    if (config && config.probe_error) return String(config.probe_error);
    return '';
  }

  /* ---- state resolution ---- */

  function degradedState() {
    if (configLoading && !config) {
      return { kind: 'loading' };
    }
    if (configError && !config) {
      return {
        kind: 'loadError',
        card: cardView({
          iconName: 'warning',
          title: t('camera.nvr.configErrorTitle'),
          text: configError,
          actions: [
            btn(t('camera.common.retry'), 'primary', reloadConfig),
            configButton(),
          ],
        }),
      };
    }
    if (!config) return { kind: 'loading' };
    if (!config.configured) {
      return {
        kind: 'notConfigured',
        card: cardView({
          iconName: 'film',
          title: t('camera.nvr.notConfiguredTitle'),
          text: t('camera.nvr.notConfiguredText'),
          details: [
            el('div', { class: 'nvx-hint' }, [t('camera.nvr.notConfiguredHint')]),
          ],
          actions: [configButton(t('camera.nvr.configureNvr')), btn(t('camera.common.retry'), null, reloadConfig)],
        }),
      };
    }
    if (recDegraded) {
      if (recDegraded.kind === 'notConfigured') {
        return {
          kind: 'notConfigured',
          card: cardView({
            iconName: 'film',
            title: t('camera.nvr.notConfiguredTitle'),
            text: recDegraded.message || t('camera.nvr.notConfiguredText'),
            actions: [configButton(t('camera.nvr.configureNvr')), btn(t('camera.common.retry'), null, retryRecordings)],
          }),
        };
      }
      if (recDegraded.kind === 'unsupported') {
        return {
          kind: 'unsupported',
          card: cardView({
            iconName: 'info',
            title: t('camera.nvr.unsupportedTitle'),
            text: recDegraded.message || t('camera.nvr.unsupportedText'),
            details: capabilityDetails(),
            actions: [configButton(t('camera.nvr.configureNvr')), btn(t('camera.common.retry'), null, retryRecordings)],
          }),
        };
      }
      return {
        kind: 'deviceError',
        card: cardView({
          iconName: 'warning',
          title: t('camera.nvr.deviceErrorTitle'),
          text: recDegraded.message || t('camera.nvr.deviceErrorText'),
          actions: [configButton(t('camera.nvr.configureNvr')), btn(t('camera.common.retry'), null, retryRecordings)],
        }),
      };
    }
    if (config.probe_error && config.supported !== true) {
      return {
        kind: 'deviceError',
        card: cardView({
          iconName: 'warning',
          title: t('camera.nvr.deviceErrorTitle'),
          text: probeErrorText(),
          details: capabilityDetails(),
          actions: [configButton(t('camera.nvr.configureNvr')), btn(t('camera.common.retry'), null, reloadConfig)],
        }),
      };
    }

    if (config.supported === false) {
      return {
        kind: 'unsupported',
        card: cardView({
          iconName: 'info',
          title: t('camera.nvr.unsupportedTitle'),
          text: probeErrorText() || t('camera.nvr.unsupportedText'),
          details: capabilityDetails(),
          actions: [configButton(t('camera.nvr.configureNvr')), btn(t('camera.common.retry'), null, reloadConfig)],
        }),
      };
    }
    return null;
  }

  function capabilityDetails() {
    const rows = [];
    const infoText = deviceDetailsText(config && config.device_info);
    if (infoText) rows.push(el('div', { class: 'nvx-hint' }, [infoText]));
    const vendor = (config && (config.vendor_detected || config.vendor)) || 'auto';
    rows.push(el('div', { class: 'nvx-hint' }, [
      t('camera.nvr.vendorLine', { vendor: vendorLabel(vendor) }),
    ]));
    const caps = (config && config.capabilities) || {};
    rows.push(el('div', { class: 'cam-nvr-caps' }, [
      capChip(t('camera.nvr.capSearch'), !!caps.search),
      capChip(t('camera.nvr.capReplay'), !!caps.replay),
    ]));
    return rows;
  }

  function capChip(label, on) {
    return el('span', { class: 'nvx-kbadge' + (on ? ' onvif' : '') }, [`${label}: ${on ? t('camera.common.yes') : t('camera.common.no')}`]);
  }

  function renderState() {
    if (destroyed) return;
    const deg = degradedState();
    if (deg) {
      if (deg.kind === 'loading') {
        if (!root.querySelector('.cam-nvr-card.cam-nvr-loading-card')) {
          const card = cardView({ iconName: 'refresh', title: t('camera.nvr.loading') });
          card.classList.add('cam-nvr-loading-card');
          root.replaceChildren(card);
        }
        return;
      }
      // Detach workspace; stop any stream since degraded panel replaces video.
      if (workspace && workspace.isConnected) {
        stopStream({ silent: true });
        workspace = null;
        bindWorkspace(null);
      }
      root.replaceChildren(deg.card);
      return;
    }
    if (!workspace || !workspace.isConnected) {
      buildWorkspace();
      root.replaceChildren(workspace);
    }
    renderControls();
    renderTimeline();
    renderStatus();
    renderPlayerUi();
  }

  /* ---- workspace DOM ---- */

  function bindWorkspace(next) {
    workspace = next;
    if (!next) {
      dateInput = null;
      readoutEl = null;
      playBtn = null;
      stopBtn = null;
      timelineRanges = null;
      timelineMarker = null;
      timelineBar = null;
      timelineStatus = null;
      statusLine = null;
      img = null;
      stageMask = null;
    }
  }

  function toolIconButton(name, title, onClick) {
    const b = el('button', { class: 'btn btn-ghost btn-icon', type: 'button', title, 'aria-label': title }, [icon(name, 15)]);
    b.addEventListener('click', onClick);
    return b;
  }

  function buildWorkspace() {
    dateInput = el('input', {
      class: 'input cam-nvr-date',
      type: 'date',
      'aria-label': t('camera.nvr.dateLabel'),
      title: t('camera.nvr.dateLabel'),
    });
    dateInput.value = selectedDate;
    dateInput.addEventListener('change', () => {
      const key = dateInput.value;
      if (!dateFromDayKey(key)) {
        dateInput.value = selectedDate;
        return;
      }
      selectedDate = key;
      setDayBoundsFromKey(key);
      recLoadedDay = null;
      recError = null;
      recDegraded = null;
      recLoading = false;
      recordings = [];
      if (selectedTs != null && (selectedTs < dayStartSec() || selectedTs >= dayEndSec())) selectedTs = null;
      pendingTs = null;
      stopStream();
      renderState();
      loadRecordings();
    });

    const refreshBtn = toolIconButton('refresh', t('camera.nvr.refresh'), () => {
      if (!config) reloadConfig();
      else loadRecordings();
    });

    readoutEl = el('span', { class: 'cam-nvr-readout mono' }, ['—']);

    playBtn = el('button', { class: 'btn btn-primary btn-sm', type: 'button' }, [
      icon('play', 14), el('span', {}, [t('camera.nvr.play')]),
    ]);
    playBtn.addEventListener('click', () => {
      const ranges = recordingsInDay();
      if (!ranges.length) {
        setStreamNote(t('camera.nvr.noRecordingsThisDay'));
        renderStatus();
        return;
      }
      let target = selectedTs;
      if (target == null || target < dayStartSec() || target >= dayEndSec()) {
        target = ranges[0].start;
      }
      playAt(target);
    });

    stopBtn = el('button', { class: 'btn btn-sm', type: 'button' }, [
      icon('pause', 14), el('span', {}, [t('camera.nvr.stop')]),
    ]);
    stopBtn.addEventListener('click', () => stopStream());

    const cfgBtn = toolIconButton('settings', t('camera.nvr.configureNvr'), () => {
      if (typeof ctx.openSettings === 'function') ctx.openSettings({ nvr: true });
    });

    const controls = el('div', { class: 'cam-nvr-controls' }, [
      dateInput,
      refreshBtn,
      el('span', { class: 'cam-nvr-ctrl-sep' }),
      playBtn,
      stopBtn,
      readoutEl,
      el('span', { class: 'flex-spacer' }),
      cfgBtn,
    ]);

    /* ---- player stage ---- */
    img = el('img', { class: 'cam-stream cam-nvr-stream', alt: t('camera.nvr.streamAlt') });
    img.style.visibility = 'hidden';
    stageMask = el('div', { class: 'cam-mask cam-nvr-mask' });
    img.addEventListener('load', () => {
      if (destroyed) return;
      img.style.visibility = 'visible';
      streamLoading = false;
      streamError = null;
      renderPlayerUi();
      renderStatus();
    });
    img.addEventListener('error', () => {
      if (destroyed) return;
      if (!img.getAttribute('src')) return;
      img.style.visibility = 'hidden';
      streamSeq += 1;
      streamLoading = false;
      playing = false;
      streamError = t('camera.nvr.playbackError');
      renderPlayerUi();
      renderStatus();
    });
    const stage = el('div', { class: 'cam-video-stage cam-nvr-stage' }, [img, stageMask]);

    /* ---- timeline ---- */
    const hours = el('div', { class: 'cam-tl-hours' });
    for (let h = 0; h <= 24; h += 3) {
      hours.append(el('span', { class: 'cam-tl-hour', style: { left: `${(h / 24) * 100}%` } }, [
        h === 24 ? '24:00' : `${String(h).padStart(2, '0')}:00`,
      ]));
    }
    timelineRanges = el('div', { class: 'cam-tl-ranges' });
    timelineMarker = el('div', { class: 'cam-tl-marker', hidden: true });
    timelineBar = el('div', {
      class: 'cam-tl-bar',
      role: 'group',
      'aria-label': t('camera.nvr.timelineLabel'),
      title: t('camera.nvr.timelineHint'),
    }, [timelineRanges, timelineMarker]);
    timelineBar.addEventListener('click', (e) => {
      if (e.target && e.target.closest && e.target.closest('.cam-tl-range')) return; // block handles start
      if (e.target && e.target.closest && e.target.closest('button')) return;
      const rect = timelineBar.getBoundingClientRect();
      if (!rect.width) return;
      const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      const ts = dayStartSec() + frac * (dayEndSec() - dayStartSec());
      onTimelinePoint(ts);
    });

    timelineStatus = el('div', { class: 'cam-tl-status' });
    statusLine = el('div', { class: 'cam-nvr-statusline' });

    const timelineWrap = el('div', { class: 'cam-nvr-timeline' }, [
      el('div', { class: 'nvx-label' }, [t('camera.nvr.timelineTitle')]),
      hours,
      timelineBar,
      timelineStatus,
    ]);

    workspace = el('div', { class: 'cam-nvr-ws' }, [
      controls,
      stage,
      timelineWrap,
      statusLine,
    ]);
    bindWorkspace(workspace);
    renderControls();
    renderTimeline();
    renderStatus();
    renderPlayerUi();
  }

  /* ---- timeline rendering ---- */

  function renderTimeline() {
    if (!timelineRanges || !timelineBar) return;
    timelineRanges.replaceChildren();
    timelineStatus.replaceChildren();
    timelineBar.classList.toggle('empty', !recordingsInDay().length);
    const ds = dayStartSec();
    const span = Math.max(1, dayEndSec() - ds);
    const ranges = recordingsInDay();
    for (const r of ranges) {
      const left = ((r.clampedStart - ds) / span) * 100;
      const width = Math.max(((r.clampedEnd - r.clampedStart) / span) * 100, 0.35);
      const dur = Math.max(1, Math.round(r.clampedEnd - r.clampedStart));
      const title = t('camera.nvr.rangeTitle', {
        start: fmtClock(r.clampedStart),
        end: fmtClock(r.clampedEnd),
        seconds: dur,
      });
      const block = el('button', {
        class: 'cam-tl-range',
        type: 'button',
        style: { left: `${left}%`, width: `${width}%` },
        title: `${title} · ${formatDateTime(r.clampedStart)}`,
        'aria-label': title,
      });
      block.addEventListener('click', (e) => {
        e.stopPropagation();
        playAt(r.start, r.token);
      });
      timelineRanges.append(block);
    }
    if (recLoading) {
      timelineStatus.append(el('span', { class: 'cam-tl-loading' }, [
        el('span', { class: 'spinner' }), el('span', {}, [t('camera.nvr.loadingRecordings')]),
      ]));
      timelineBar.classList.add('loading');
    } else {
      timelineBar.classList.remove('loading');
    }
    if (recError) {
      const retry = el('button', { class: 'btn btn-sm', type: 'button' }, [t('camera.common.retry')]);
      retry.addEventListener('click', () => loadRecordings());
      timelineStatus.append(el('div', { class: 'cam-tl-error' }, [
        icon('warning', 14), el('span', {}, [recError]), retry,
      ]));
    } else if (!recLoading && !ranges.length) {
      timelineStatus.append(el('div', { class: 'cam-tl-empty' }, [t('camera.nvr.noRecordingsThisDay')]));
    }
    updateMarker();
  }

  function updateMarker() {
    if (!timelineMarker) return;
    if (selectedTs == null || selectedTs < dayStartSec() || selectedTs > dayEndSec()) {
      timelineMarker.hidden = true;
      return;
    }
    const frac = (selectedTs - dayStartSec()) / Math.max(1, dayEndSec() - dayStartSec());
    timelineMarker.hidden = false;
    timelineMarker.style.left = `${Math.min(100, Math.max(0, frac * 100))}%`;
  }

  function onTimelinePoint(ts) {
    if (destroyed) return;
    const ranges = recordingsInDay();
    if (!ranges.length) {
      selectedTs = ts;
      setStreamNote(t('camera.nvr.noRecordingsThisDay'));
      renderTimeline();
      renderPlayerUi();
      renderStatus();
      return;
    }
    const covering = ranges.find((r) => ts >= r.start - 0.5 && ts < r.end);
    if (covering) {
      playAt(ts, covering.token);
      return;
    }
    selectedTs = ts;
    setStreamNote(t('camera.nvr.noRecordingAtTime', { time: fmtClock(ts) }));
    renderTimeline();
    renderPlayerUi();
    renderStatus();
  }

  /* ---- player / controls ---- */

  function setStreamNote(text) {
    streamNote = text || '';
  }

  function renderControls() {
    if (!playBtn || !stopBtn) return;
    if (readoutEl) {
      readoutEl.textContent = selectedTs != null ? (formatDateTime(selectedTs) || fmtClock(selectedTs)) : '—';
      readoutEl.title = selectedTs != null ? formatDateTime(selectedTs) : '';
    }
    stopBtn.disabled = !playing && !streamLoading && !streamError;
    playBtn.disabled = recLoading;
  }

  function renderStatus() {
    if (!statusLine) return;
    const ranges = recordingsInDay();
    let text = '';
    let warn = false;
    if (recLoading) {
      text = t('camera.nvr.loadingRecordings');
    } else if (recError) {
      text = recError;
      warn = true;
    } else if (!ranges.length) {
      text = t('camera.nvr.noRecordingsThisDay');
      warn = true;
    } else {
      text = t('camera.nvr.recordingsCount', { n: ranges.length, date: selectedDate });
    }
    if (streamNote) {
      text = text ? `${text} · ${streamNote}` : streamNote;
    }
    if (streamError) {
      text = streamError;
      warn = true;
    }
    statusLine.replaceChildren();
    if (text) {
      statusLine.append(el('span', { class: warn ? 'cam-nvr-status-warn' : '' }, [text]));
    }
  }

  function renderPlayerUi() {
    if (!stageMask || !img) return;
    const ranges = recordingsInDay();
    const hideMask = () => {
      stageMask.hidden = true;
      stageMask.style.display = 'none';
    };
    const showMask = (children) => {
      stageMask.replaceChildren(...children);
      stageMask.hidden = false;
      stageMask.style.display = '';
    };

    if (streamError) {
      const retry = el('button', { class: 'btn btn-sm btn-primary', type: 'button' }, [t('camera.common.retry')]);
      retry.addEventListener('click', () => {
        const target = selectedTs != null ? selectedTs : (ranges[0] ? ranges[0].start : null);
        if (target != null) playAt(target);
        else setStreamNote(t('camera.nvr.noRecordingsThisDay'));
      });
      const cfg = el('button', { class: 'btn btn-sm', type: 'button' }, [t('camera.nvr.configureNvr')]);
      cfg.addEventListener('click', () => {
        if (typeof ctx.openSettings === 'function') ctx.openSettings({ nvr: true });
      });
      showMask([
        el('span', { class: 'cam-mask-icon' }, [icon('warning', 28)]),
        el('div', { class: 'cam-mask-title' }, [streamError]),
        el('div', { class: 'cam-mask-sub' }, [t('camera.nvr.playbackErrorHint')]),
        el('div', { class: 'cam-mask-actions' }, [retry, cfg]),
      ]);
    } else if (streamLoading) {
      showMask([
        el('span', { class: 'cam-mask-icon' }, [el('span', { class: 'spinner' })]),
        el('div', { class: 'cam-mask-title' }, [t('camera.nvr.loadingStream')]),
        el('div', { class: 'cam-mask-sub' }, [selectedTs != null ? formatDateTime(selectedTs) : '']),
      ]);
    } else if (playing) {
      hideMask();
    } else if (!ranges.length) {
      showMask([
        el('span', { class: 'cam-mask-icon' }, [icon('film', 28)]),
        el('div', { class: 'cam-mask-title' }, [t('camera.nvr.noRecordingsTitle')]),
        el('div', { class: 'cam-mask-sub' }, [recLoading ? t('camera.nvr.loadingRecordings') : t('camera.nvr.noRecordingsThisDay')]),
      ]);
    } else {
      showMask([
        el('span', { class: 'cam-mask-icon' }, [icon('clock', 28)]),
        el('div', { class: 'cam-mask-title' }, [t('camera.nvr.idleTitle')]),
        el('div', { class: 'cam-mask-sub' }, [t('camera.nvr.idleHint')]),
      ]);
    }
    renderControls();
    updateMarker();
  }

  /* ---- streaming ---- */

  function findCovering(ranges, ts) {
    return ranges.find((r) => ts >= r.start - 0.5 && ts < r.end) || null;
  }

  function playAt(ts, tokenIgnored) {
    void tokenIgnored;
    if (destroyed) return;
    let target = Number(ts);
    if (!Number.isFinite(target)) return;
    const ranges = recordingsInDay();
    if (!ranges.length) {
      selectedTs = target;
      setStreamNote(t('camera.nvr.noRecordingsThisDay'));
      renderTimeline();
      renderPlayerUi();
      renderStatus();
      return;
    }
    let covering = findCovering(ranges, target);
    let note = '';
    if (!covering) {
      const next = ranges.find((r) => r.start >= target);
      const snap = next || ranges[ranges.length - 1];
      target = snap.start;
      covering = snap;
      note = t('camera.nvr.gapJump', { time: fmtClock(target) });
    }
    if (!workspace || !workspace.isConnected) {
      renderState();
    }
    if (!img) return;
    selectedTs = target;
    streamError = null;
    streamNote = note;
    streamLoading = true;
    playing = true;
    streamSeq += 1;
    renderTimeline();
    renderControls();
    renderStatus();
    renderPlayerUi();
    img.src = mediaUrl(`/cameras/${cameraId}/nvr/playback.mjpeg`, {
      start: String(Math.floor(target)),
    });
  }

  function stopStream({ silent = false } = {}) {
    streamSeq += 1;
    playing = false;
    streamLoading = false;
    streamError = null;
    if (img) {
      img.removeAttribute('src');
      img.style.visibility = 'hidden';
    }
    if (silent) return;
    if (!silent) setStreamNote('');
    renderControls();
    renderPlayerUi();
    renderStatus();
  }

  /* ---- data loading ---- */

  async function loadConfig() {
    const seq = ++configSeq;
    configLoading = true;
    configError = null;
    if (!config) renderState();
    try {
      const res = await api.get(`/cameras/${encodeURIComponent(cameraId)}/nvr`);
      if (destroyed || seq !== configSeq) return;
      config = res && typeof res === 'object' ? res : {};
      configLoading = false;
      configError = null;
      recDegraded = null;
      renderState();
      if (config.configured && config.supported !== false) {
        maybeLoadRecordings();
      }
    } catch (err) {
      if (destroyed || seq !== configSeq) return;
      configLoading = false;
      config = null;
      configError = apiErrorText(err);
      renderState();
    }
  }

  function reloadConfig() {
    loadConfig();
  }

  function retryRecordings() {
    recDegraded = null;
    recError = null;
    recLoadedDay = null;
    renderState();
    loadRecordings();
  }

  function maybeLoadRecordings() {
    if (destroyed || !config || !config.configured) return;
    if (config.supported === false) return;
    if (recDegraded) return;
    if (recLoading) return;
    if (recLoadedDay === selectedDate) return;
    loadRecordings();
  }

  async function loadRecordings() {
    if (destroyed) return;
    const seq = ++recSeq;
    recLoading = true;
    recError = null;
    recDegraded = null;
    if (workspace && workspace.isConnected) {
      renderTimeline();
      renderStatus();
      renderControls();
    }
    const from = new Date(dayStart).toISOString();
    const to = new Date(dayEnd).toISOString();
    const qs = new URLSearchParams({ from, to, limit: '200' });
    try {
      const res = await api.get(`/cameras/${encodeURIComponent(cameraId)}/nvr/recordings?${qs.toString()}`);
      if (destroyed || seq !== recSeq) return;
      recLoading = false;
      if (res && res.supported === false) {
        recordings = [];
        recLoadedDay = selectedDate;
        recDegraded = { kind: 'unsupported', message: t('camera.nvr.unsupportedText') };
        renderState();
        return;
      }
      recordings = normalizeRecordings(res && res.items);
      recLoadedDay = selectedDate;
      renderState();
      if (pendingTs != null) {
        applyPendingSeek();
      } else {
        renderTimeline();
        renderStatus();
        renderPlayerUi();
      }
    } catch (err) {
      if (destroyed || seq !== recSeq) return;
      recLoading = false;
      const code = err && err.code;
      const serverMessage = (err && err.message) ? String(err.message) : apiErrorText(err);
      if (code === 'nvr_not_configured') {
        recDegraded = { kind: 'notConfigured', message: serverMessage };
        renderState();
      } else if (code === 'unsupported_capability' || (err && err.status === 501)) {
        recDegraded = { kind: 'unsupported', message: serverMessage };
        renderState();
      } else if (code === 'onvif_error' || (err && err.status === 502)) {
        recDegraded = { kind: 'deviceError', message: serverMessage };
        renderState();
      } else {
        recError = apiErrorText(err);
        if (workspace && workspace.isConnected) {
          renderTimeline();
          renderStatus();
          renderPlayerUi();
        } else {
          renderState();
        }
      }
    }
  }

  /* ---- deep links ---- */

  function applyPendingSeek() {
    if (pendingTs == null) return;
    const ts = pendingTs;
    pendingTs = null;
    const key = dayKey(ts * 1000);
    if (key !== selectedDate) {
      selectedDate = key;
      setDayBoundsFromKey(key);
      recLoadedDay = null;
      recError = null;
      recDegraded = null;
      recordings = [];
      stopStream({ silent: true });
      pendingTs = ts;
      renderState();
      loadRecordings();
      return;
    }
    const ranges = recordingsInDay();
    selectedTs = ts;
    if (!ranges.length) {
      setStreamNote(t('camera.nvr.noRecordingsThisDay'));
      renderTimeline();
      renderStatus();
      renderPlayerUi();
      return;
    }
    playAt(ts);
  }

  function applyParams(params) {
    if (!params || typeof params.get !== 'function') return;
    const raw = params.get('ts');
    if (raw === null || raw === undefined || raw === '') return;
    const d = parseTs(raw);
    if (!d) return;
    const sec = d.getTime() / 1000;
    pendingTs = sec;
    const key = dayKey(d.getTime());
    if (key !== selectedDate) {
      selectedDate = key;
      setDayBoundsFromKey(key);
      recLoadedDay = null;
      recError = null;
      recDegraded = null;
      recLoading = false;
      recordings = [];
      selectedTs = sec;
      stopStream({ silent: true });
      renderState();
      if (config && config.configured && config.supported !== false) loadRecordings();
      return;
    }
    if (recLoadedDay === selectedDate && !recLoading && !recDegraded) {
      applyPendingSeek();
    } else if (config && config.configured && config.supported !== false) {
      renderState();
      loadRecordings();
    }
  }

  function setCamera(next) {
    if (destroyed || !next) return;
    // The NVR view only depends on the camera id; header/labels are page-owned.
  }

  function destroy() {
    if (destroyed) return;
    destroyed = true;
    configSeq += 1;
    recSeq += 1;
    streamSeq += 1;
    if (img) {
      img.removeAttribute('src');
      img.style.visibility = 'hidden';
    }
    root.replaceChildren();
  }

  // Kick off loading.
  loadConfig();

  return { root, applyParams, setCamera, destroy };
}
