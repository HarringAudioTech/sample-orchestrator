document.addEventListener('DOMContentLoaded', () => {
    const section = document.getElementById('passage-chunking-section');
    if (!section) return;

    const form = document.getElementById('chunk-form');
    const submitBtn = document.getElementById('chunk-submit-btn');
    const countBadge = document.getElementById('passage-count-badge');
    const jobPanel = document.getElementById('chunk-job-panel');
    const jobProgress = document.getElementById('chunk-job-progress');
    const jobMessage = document.getElementById('chunk-job-message');
    const jobStatusBadge = document.getElementById('chunk-job-status-badge');
    const jobSummary = document.getElementById('chunk-job-summary');
    const deltaNote = document.getElementById('chunk-delta-note');
    const timelinePanel = document.getElementById('chunk-timeline-panel');
    const timelineSvg = document.getElementById('chunk-timeline-svg');
    const levelSvg = document.getElementById('chunk-level-svg');
    const timelineStats = document.getElementById('chunk-timeline-stats');
    const windowLabel = document.getElementById('tl-window-label');
    const tableWrap = document.getElementById('passage-chunks-wrap');
    const tableBody = document.getElementById('passage-chunks-body');
    const emptyState = document.getElementById('passage-chunks-empty');
    const svgNS = 'http://www.w3.org/2000/svg';

    let pollTimer = null;
    let lastChunks = [];
    let tlResult = null;
    let tlDuration = 0;
    let tlViewStart = 0;
    let tlViewEnd = 0;
    let prevCompletedSnapshot = null;

    const formatClock = sec => {
        if (sec == null || !Number.isFinite(sec)) return '—';
        const m = Math.floor(sec / 60);
        const s = (sec % 60).toFixed(1).padStart(4, '0');
        return `${m}:${s}`;
    };

    const formatRange = (start, end) => `${formatClock(start)}–${formatClock(end)}`;

    const el = (tag, attrs, parent) => {
        const node = document.createElementNS(svgNS, tag);
        Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
        parent.append(node);
        return node;
    };

    function drawTimelineWindow() {
        if (!timelinePanel || !timelineSvg || !levelSvg || !tlResult) return;
        if (!tlResult.timeline_peaks?.length || tlDuration <= 0) return;

        timelinePanel.hidden = false;
        const span = Math.max(0.5, tlViewEnd - tlViewStart);
        const peaks = tlResult.timeline_peaks;
        const levels = tlResult.timeline_rms_db || [];
        const readyByIndex = new Set((lastChunks || []).map(c => Number(c.chunk_index)));

        const x = t => ((t - tlViewStart) / span) * 1200;

        // 1) Main waveform + high-contrast top ribbon + kept/pending/silence bands
        timelineSvg.replaceChildren();
        (tlResult.silence_gaps || []).forEach(([s, e]) => {
            if (e <= tlViewStart || s >= tlViewEnd) return;
            const cs = Math.max(tlViewStart, s);
            const ce = Math.min(tlViewEnd, e);
            const x0 = x(cs);
            const w = Math.max(1, x(ce) - x0);
            el('rect', {
                x: x0.toFixed(1),
                y: 2,
                width: w.toFixed(1),
                height: 6,
                fill: '#e11d48',
            }, timelineSvg);
            const rect = el('rect', {
                x: x0.toFixed(1),
                y: 10,
                width: w.toFixed(1),
                height: 122,
                fill: '#64748b',
                'fill-opacity': 0.24,
                'data-silence-gap': 'true',
            }, timelineSvg);
            const title = document.createElementNS(svgNS, 'title');
            title.textContent = `Discarded silence: ${formatRange(s, e)} (${(e - s).toFixed(1)} s)`;
            rect.append(title);
        });

        const planned = tlResult.planned_passages || [];
        planned.forEach(p => {
            if (p.active_end <= tlViewStart || p.active_start >= tlViewEnd) return;
            const isReady = readyByIndex.has(Number(p.index));
            const cs = Math.max(tlViewStart, p.active_start);
            const ce = Math.min(tlViewEnd, p.active_end);
            const x0 = x(cs);
            const w = Math.max(2, x(ce) - x0);
            el('rect', {
                x: x0.toFixed(1),
                y: 2,
                width: w.toFixed(1),
                height: 6,
                fill: isReady ? '#059669' : '#d97706',
            }, timelineSvg);
            const rect = el('rect', {
                x: x0.toFixed(1),
                y: 10,
                width: w.toFixed(1),
                height: 122,
                fill: isReady ? '#047857' : '#d97706',
                'fill-opacity': isReady ? 0.18 : 0.16,
                stroke: isReady ? '#047857' : '#d97706',
                'stroke-width': 1.5,
                'stroke-dasharray': isReady ? 'none' : '4 2',
                'data-passage-status': isReady ? 'ready' : 'pending',
                'data-passage-index': String(p.index),
                style: isReady ? 'cursor: pointer' : 'cursor: default',
            }, timelineSvg);
            const title = document.createElementNS(svgNS, 'title');
            title.textContent = `Passage #${p.index} (${isReady ? 'ready' : 'extracting'}): ${formatRange(p.active_start, p.active_end)} (${(p.active_end - p.active_start).toFixed(1)} s, ${Number(p.rms_db ?? 0).toFixed(1)} dBFS)`;
            rect.append(title);
            if (isReady) {
                rect.addEventListener('click', () => {
                    const row = tableBody?.querySelector(`[data-chunk-row="${p.index}"]`);
                    if (row) {
                        row.scrollIntoView({ behavior: 'smooth', block: 'center' });
                        row.classList.add('bg-primary/15');
                        setTimeout(() => row.classList.remove('bg-primary/15'), 2000);
                    }
                });
            }
            if (w >= 26) {
                const lbl = el('text', {
                    x: (x0 + 4).toFixed(1),
                    y: 24,
                    fill: isReady ? '#065f46' : '#92400e',
                    'font-size': 11,
                    'font-weight': 600,
                    'pointer-events': 'none',
                }, timelineSvg);
                lbl.textContent = `#${p.index}`;
            }
        });

        let maxPeak = 0;
        peaks.forEach(v => { if (v > maxPeak) maxPeak = v; });
        const scale = Math.max(maxPeak, 1e-4);
        const midY = 72;
        const amp = 52;
        const pathParts = [];
        for (let i = 0; i < peaks.length; i++) {
            const t = ((i + 0.5) / peaks.length) * tlDuration;
            if (t < tlViewStart || t > tlViewEnd) continue;
            const px = x(t);
            const dy = (peaks[i] / scale) * amp;
            pathParts.push(`M${px.toFixed(1)},${(midY - dy).toFixed(1)}V${(midY + dy).toFixed(1)}`);
        }
        el('line', { x1: 0, x2: 1200, y1: midY, y2: midY, stroke: '#cbd5e1', 'stroke-width': 1, 'pointer-events': 'none' }, timelineSvg);
        el('path', { d: pathParts.join(' '), stroke: '#0369a1', 'stroke-width': 1.0, fill: 'none', 'pointer-events': 'none' }, timelineSvg);

        for (let i = 0; i <= 4; i++) {
            const t = tlViewStart + (span * i) / 4;
            const tx = i === 4 ? 1192 : Math.max(6, (i * 1200) / 4);
            const txt = el('text', {
                x: tx,
                y: 152,
                'text-anchor': i === 4 ? 'end' : i === 0 ? 'start' : 'middle',
                fill: 'currentColor',
                opacity: 0.75,
                'font-size': 12,
                'pointer-events': 'none',
            }, timelineSvg);
            txt.textContent = formatClock(t);
        }

        // 2) Loudness profile (dBFS) with noise floor & hysteresis lines
        levelSvg.replaceChildren();
        const dbToY = db => {
            const clamped = Math.max(-96, Math.min(0, Number(db)));
            return 8 + ((0 - clamped) / 96) * 70;
        };
        [-24, -48, -72].forEach(refDb => {
            const ry = dbToY(refDb);
            el('line', { x1: 0, x2: 1200, y1: ry.toFixed(1), y2: ry.toFixed(1), stroke: '#e2e8f0', 'stroke-width': 1 }, levelSvg);
        });

        if (levels.length) {
            const pts = [];
            for (let i = 0; i < levels.length; i++) {
                const t = (i / Math.max(levels.length - 1, 1)) * tlDuration;
                if (t < tlViewStart || t > tlViewEnd) continue;
                pts.push(`${x(t).toFixed(1)},${dbToY(levels[i]).toFixed(1)}`);
            }
            if (pts.length) {
                el('polyline', { points: pts.join(' '), stroke: '#0369a1', 'stroke-width': 1.25, fill: 'none', 'pointer-events': 'none' }, levelSvg);
            }
        }

        const drawThreshold = (db, color, labelText, attrName, offsetY = -3) => {
            if (db == null || !Number.isFinite(Number(db))) return;
            const ty = dbToY(db);
            el('line', {
                x1: 0, x2: 1200, y1: ty.toFixed(1), y2: ty.toFixed(1),
                stroke: color, 'stroke-width': 1.5, 'stroke-dasharray': '5 3',
                [attrName]: String(db),
            }, levelSvg);
            const lbl = el('text', {
                x: 1194,
                y: Math.max(12, Math.min(82, ty + offsetY)).toFixed(1),
                'text-anchor': 'end',
                fill: color,
                'font-size': 10,
                'font-weight': 600,
                'pointer-events': 'none',
            }, levelSvg);
            lbl.textContent = labelText;
        };

        drawThreshold(tlResult.noise_floor_db, '#64748b', `Floor ${Number(tlResult.noise_floor_db).toFixed(1)} dB`, 'data-floor-db', 11);
        drawThreshold(tlResult.threshold_enter_db, '#d97706', `Enter ${Number(tlResult.threshold_enter_db).toFixed(1)} dB`, 'data-enter-db', -3);
        drawThreshold(tlResult.threshold_exit_db, '#047857', `Exit ${Number(tlResult.threshold_exit_db).toFixed(1)} dB`, 'data-exit-db', -3);

        if (timelineStats) {
            const active = Number(tlResult.total_active_seconds || 0).toFixed(1);
            const removed = Number(tlResult.silence_removed_seconds || 0).toFixed(1);
            timelineStats.textContent = `Kept ${readyByIndex.size}/${planned.length} passages (${active} s) · Discarded ${removed} s silence`;
        }
        if (windowLabel) {
            windowLabel.textContent = `Showing ${formatRange(tlViewStart, tlViewEnd)} of ${formatClock(tlDuration)}`;
        }
    }

    function setTimelineResult(result, extractedChunks) {
        if (!result || !result.timeline_peaks?.length || !result.duration) return;
        const newDur = Number(result.duration);
        if (!tlResult || Math.abs(newDur - tlDuration) > 0.01) {
            tlViewStart = 0;
            tlViewEnd = newDur;
        }
        tlDuration = newDur;
        tlResult = result;
        if (extractedChunks) lastChunks = extractedChunks;
        drawTimelineWindow();
    }

    function setTlWindow(start, end) {
        if (!tlDuration) return;
        const span = Math.min(tlDuration, Math.max(2.0, end - start));
        tlViewStart = Math.max(0, Math.min(start, tlDuration - span));
        tlViewEnd = tlViewStart + span;
        drawTimelineWindow();
    }

    function locateChunk(chunkIndex) {
        if (!tlResult?.planned_passages?.length) return;
        const p = tlResult.planned_passages.find(item => Number(item.index) === Number(chunkIndex));
        if (!p) return;
        const dur = p.active_end - p.active_start;
        const pad = Math.max(5.0, dur * 0.5);
        setTlWindow(p.active_start - pad, p.active_end + pad);
        timelinePanel?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    function bindLocateButtons(root) {
        root.querySelectorAll('[data-locate-chunk]').forEach(btn => {
            btn.addEventListener('click', () => locateChunk(Number(btn.dataset.locateChunk)));
        });
    }

    document.getElementById('tl-zoom-in')?.addEventListener('click', () => {
        const center = (tlViewStart + tlViewEnd) / 2;
        const half = (tlViewEnd - tlViewStart) / 4;
        setTlWindow(center - half, center + half);
    });
    document.getElementById('tl-zoom-out')?.addEventListener('click', () => {
        const center = (tlViewStart + tlViewEnd) / 2;
        const half = tlViewEnd - tlViewStart;
        setTlWindow(center - half, center + half);
    });
    document.getElementById('tl-zoom-all')?.addEventListener('click', () => setTlWindow(0, tlDuration));
    document.getElementById('tl-pan-left')?.addEventListener('click', () => {
        const shift = (tlViewEnd - tlViewStart) * 0.4;
        setTlWindow(tlViewStart - shift, tlViewEnd - shift);
    });
    document.getElementById('tl-pan-right')?.addEventListener('click', () => {
        const shift = (tlViewEnd - tlViewStart) * 0.4;
        setTlWindow(tlViewStart + shift, tlViewEnd + shift);
    });

    function renderChunks(chunks) {
        if (!tableBody || !tableWrap || !emptyState) return;
        lastChunks = chunks || [];
        if (countBadge) {
            countBadge.textContent = `${lastChunks.length} passages`;
        }
        if (!lastChunks.length) {
            tableWrap.hidden = true;
            emptyState.hidden = false;
            tableBody.replaceChildren();
            return;
        }
        emptyState.hidden = true;
        tableWrap.hidden = false;
        tableBody.replaceChildren();

        lastChunks.forEach(chunk => {
            const tr = document.createElement('tr');
            tr.dataset.chunkRow = String(chunk.chunk_index ?? '');
            const tdIdx = document.createElement('td');
            tdIdx.className = 'font-mono text-xs';
            tdIdx.textContent = `#${chunk.chunk_index ?? ''}`;

            const tdName = document.createElement('td');
            const link = document.createElement('a');
            link.href = chunk.view_url;
            link.className = 'font-medium text-primary underline';
            link.textContent = chunk.name;
            tdName.append(link);

            const tdRange = document.createElement('td');
            tdRange.className = 'font-mono text-xs whitespace-nowrap';
            tdRange.textContent = formatRange(chunk.source_start_time, chunk.source_end_time);

            const tdDur = document.createElement('td');
            tdDur.className = 'font-mono text-xs whitespace-nowrap';
            tdDur.textContent = chunk.duration != null ? `${chunk.duration.toFixed(1)} s` : '—';

            const tdBpm = document.createElement('td');
            tdBpm.className = 'font-mono text-xs whitespace-nowrap';
            tdBpm.textContent = chunk.bpm > 0 ? `${Math.round(chunk.bpm)}` : '—';

            const tdRms = document.createElement('td');
            tdRms.className = 'font-mono text-xs whitespace-nowrap';
            tdRms.textContent = chunk.rms_db != null ? `${chunk.rms_db.toFixed(1)} dB` : '—';

            const tdSamples = document.createElement('td');
            tdSamples.className = 'font-mono text-xs';
            tdSamples.textContent = String(chunk.sample_count ?? 0);

            const tdAudio = document.createElement('td');
            const audio = document.createElement('audio');
            audio.controls = true;
            audio.preload = 'none';
            audio.className = 'h-8 max-w-[180px]';
            audio.src = chunk.audio_url;
            tdAudio.append(audio);

            const tdActions = document.createElement('td');
            const actionWrap = document.createElement('div');
            actionWrap.className = 'flex flex-wrap gap-1';
            const locateBtn = document.createElement('button');
            locateBtn.type = 'button';
            locateBtn.className = 'btn btn-xs btn-ghost whitespace-nowrap';
            locateBtn.dataset.locateChunk = String(chunk.chunk_index ?? '');
            locateBtn.textContent = 'Locate';
            const procLink = document.createElement('a');
            procLink.href = chunk.process_url;
            procLink.className = 'btn btn-xs btn-primary whitespace-nowrap';
            procLink.textContent = 'Find Loops';
            actionWrap.append(locateBtn, procLink);
            tdActions.append(actionWrap);

            tr.append(tdIdx, tdName, tdRange, tdDur, tdBpm, tdRms, tdSamples, tdAudio, tdActions);
            tableBody.append(tr);
        });
        bindLocateButtons(tableBody);
    }

    function updateJobPanel(data) {
        if (!jobPanel) return;
        jobPanel.hidden = false;
        const status = data.status || 'queued';
        const pct = Math.max(0, Math.min(100, Math.round((data.progress || 0) * 100)));
        if (jobProgress) jobProgress.value = pct;
        if (jobMessage) jobMessage.textContent = data.message || status;
        if (jobStatusBadge) {
            jobStatusBadge.textContent = status.charAt(0).toUpperCase() + status.slice(1);
            jobStatusBadge.className = `badge badge-sm ${
                status === 'completed'
                    ? 'badge-success'
                    : status === 'failed'
                        ? 'badge-error'
                        : 'badge-primary'
            }`;
        }
        if (status === 'queued' || status === 'running') {
            if (jobSummary) jobSummary.textContent = 'Running new split…';
            if (deltaNote) deltaNote.textContent = '';
        } else if (jobSummary && data.result && status === 'completed') {
            const parts = [];
            if (data.result.noise_floor_db != null) {
                parts.push(`Noise floor ${data.result.noise_floor_db.toFixed(1)} dBFS`);
            }
            if (data.result.threshold_enter_db != null && data.result.threshold_exit_db != null) {
                parts.push(`Hysteresis ${data.result.threshold_enter_db.toFixed(1)} / ${data.result.threshold_exit_db.toFixed(1)} dBFS`);
            }
            if (data.result.silence_removed_seconds != null) {
                parts.push(`${data.result.silence_removed_seconds.toFixed(1)} s silence removed`);
            }
            jobSummary.textContent = parts.join(' · ');
            if (deltaNote && prevCompletedSnapshot) {
                const newCount = Number(data.result.chunk_count ?? lastChunks.length);
                const newSil = Number(data.result.silence_removed_seconds ?? 0);
                const dc = newCount - prevCompletedSnapshot.count;
                const ds = newSil - prevCompletedSnapshot.silence;
                const fmtSigned = (v, d = 0) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;
                deltaNote.textContent = `Change from previous split: ${prevCompletedSnapshot.count} → ${newCount} passages (${fmtSigned(dc)}) · ${prevCompletedSnapshot.silence.toFixed(1)} s → ${newSil.toFixed(1)} s silence removed (${fmtSigned(ds, 1)} s)`;
                prevCompletedSnapshot = null;
            }
        }
        if (submitBtn) {
            submitBtn.disabled = status === 'queued' || status === 'running';
        }
    }

    async function pollStatus(statusUrl) {
        clearTimeout(pollTimer);
        try {
            const resp = await fetch(statusUrl, { headers: { Accept: 'application/json' } });
            if (!resp.ok) return;
            const data = await resp.json();
            updateJobPanel(data);
            if (data.chunks) renderChunks(data.chunks);
            if (data.result && data.result.timeline_peaks?.length) {
                setTimelineResult(data.result, data.chunks || []);
            }
            if (data.status === 'queued' || data.status === 'running') {
                pollTimer = setTimeout(() => pollStatus(statusUrl), 1000);
            } else if (submitBtn && data.chunks && data.chunks.length) {
                submitBtn.textContent = 'Re-split passages';
            }
        } catch (_) {
            pollTimer = setTimeout(() => pollStatus(statusUrl), 2000);
        }
    }

    if (form) {
        form.addEventListener('submit', async event => {
            event.preventDefault();
            if (tlResult) {
                prevCompletedSnapshot = {
                    count: Number(tlResult.chunk_count ?? lastChunks.length),
                    silence: Number(tlResult.silence_removed_seconds ?? 0),
                };
            } else {
                prevCompletedSnapshot = null;
            }
            if (submitBtn) submitBtn.disabled = true;
            try {
                const resp = await fetch(form.action, {
                    method: 'POST',
                    body: new FormData(form),
                    headers: {
                        Accept: 'application/json',
                        'X-Requested-With': 'fetch',
                    },
                });
                const data = await resp.json();
                if (!resp.ok) {
                    throw new Error(data.detail || `Chunking request failed (${resp.status})`);
                }
                updateJobPanel({
                    status: data.status,
                    progress: 0,
                    message: 'Queued for silence-based passage chunking…',
                });
                if (typeof window.refreshGlobalJobs === 'function') {
                    window.refreshGlobalJobs();
                }
                pollStatus(data.status_url);
            } catch (err) {
                if (submitBtn) submitBtn.disabled = false;
                updateJobPanel({
                    status: 'failed',
                    progress: 0,
                    message: err.message,
                });
            }
        });
    }

    // Hydrate initial timeline & Locate buttons from server-rendered DOM.
    if (tableBody) bindLocateButtons(tableBody);
    const initialDataNode = document.getElementById('initial-chunk-timeline-data');
    if (initialDataNode) {
        try {
            const initialResult = JSON.parse(initialDataNode.textContent || '{}');
            const existingRows = Array.from(tableBody?.querySelectorAll('tr') || []).map(tr => {
                const idxTxt = (tr.querySelector('td')?.textContent || '').replace('#', '').trim();
                return { chunk_index: Number(idxTxt) };
            }).filter(c => Number.isFinite(c.chunk_index) && c.chunk_index > 0);
            setTimelineResult(initialResult, existingRows);
        } catch (_) {}
    }

    const initialStatusUrl = section.dataset.activeJobUrl;
    if (initialStatusUrl) {
        pollStatus(initialStatusUrl);
    }
});
