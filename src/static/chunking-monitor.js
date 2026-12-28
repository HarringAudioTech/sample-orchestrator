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
    const timelineWaveform = document.getElementById('chunk-timeline-waveform');
    const levelSvg = document.getElementById('chunk-level-svg');
    const timelineStats = document.getElementById('chunk-timeline-stats');
    const windowLabel = document.getElementById('tl-window-label');
    const tableWrap = document.getElementById('passage-chunks-wrap');
    const tableBody = document.getElementById('passage-chunks-body');
    const emptyState = document.getElementById('passage-chunks-empty');
    const svgNS = 'http://www.w3.org/2000/svg';
    const WS = window.SampleWaveSurfer;

    let pollTimer = null;
    let lastChunks = [];
    let tlResult = null;
    let tlDuration = 0;
    let tlViewStart = 0;
    let tlViewEnd = 0;
    let tlWaveSurfer = null;
    let tlPeaksSignature = '';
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

    function drawLevelWindow() {
        if (!levelSvg || !tlResult || tlDuration <= 0) return;
        const span = Math.max(0.5, tlViewEnd - tlViewStart);
        const levels = tlResult.timeline_rms_db || [];
        const x = t => ((t - tlViewStart) / span) * 1200;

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

        const readyByIndex = new Set((lastChunks || []).map(c => Number(c.chunk_index)));
        const planned = tlResult.planned_passages || [];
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
        const peaks = result.timeline_peaks;
        const sig = `${newDur}:${peaks.length}:${peaks[0]}:${peaks[peaks.length - 1]}`;
        if (!tlResult || Math.abs(newDur - tlDuration) > 0.01) {
            tlViewStart = 0;
            tlViewEnd = newDur;
        }
        tlDuration = newDur;
        tlResult = result;
        if (extractedChunks) lastChunks = extractedChunks;
        if (timelinePanel) timelinePanel.hidden = false;

        const readyByIndex = new Set((lastChunks || []).map(c => Number(c.chunk_index)));
        if (timelineWaveform && WS?.createPassageTimeline) {
            if (!tlWaveSurfer || sig !== tlPeaksSignature) {
                if (tlWaveSurfer) {
                    tlWaveSurfer.destroy();
                    tlWaveSurfer = null;
                }
                timelineWaveform.replaceChildren();
                tlPeaksSignature = sig;
                tlWaveSurfer = WS.createPassageTimeline({
                    container: timelineWaveform,
                    peaks,
                    duration: tlDuration,
                    silenceGaps: tlResult.silence_gaps || [],
                    plannedPassages: tlResult.planned_passages || [],
                    readyIndices: readyByIndex,
                    onPassageClick: idx => {
                        const row = tableBody?.querySelector(`[data-chunk-row="${idx}"]`);
                        if (row) {
                            row.scrollIntoView({ behavior: 'smooth', block: 'center' });
                            row.classList.add('bg-primary/15');
                            setTimeout(() => row.classList.remove('bg-primary/15'), 2000);
                        }
                    },
                    onWindowChange: (start, end) => {
                        tlViewStart = start;
                        tlViewEnd = end;
                        drawLevelWindow();
                    },
                });
            } else {
                tlWaveSurfer.updateRegions(
                    tlResult.silence_gaps || [],
                    tlResult.planned_passages || [],
                    readyByIndex
                );
            }
        }
        drawLevelWindow();
    }

    function setTlWindow(start, end) {
        if (!tlDuration) return;
        const span = Math.min(tlDuration, Math.max(2.0, end - start));
        tlViewStart = Math.max(0, Math.min(start, tlDuration - span));
        tlViewEnd = tlViewStart + span;
        if (tlWaveSurfer) {
            tlWaveSurfer.fitRange(tlViewStart, tlViewEnd);
        }
        drawLevelWindow();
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
    document.getElementById('tl-zoom-all')?.addEventListener('click', () => {
        if (!tlDuration) return;
        tlViewStart = 0;
        tlViewEnd = tlDuration;
        if (tlWaveSurfer) tlWaveSurfer.zoomAll();
        drawLevelWindow();
    });
    document.getElementById('tl-pan-left')?.addEventListener('click', () => {
        const shift = (tlViewEnd - tlViewStart) * 0.4;
        if (tlWaveSurfer) tlWaveSurfer.panBy(-shift);
        else setTlWindow(tlViewStart - shift, tlViewEnd - shift);
    });
    document.getElementById('tl-pan-right')?.addEventListener('click', () => {
        const shift = (tlViewEnd - tlViewStart) * 0.4;
        if (tlWaveSurfer) tlWaveSurfer.panBy(shift);
        else setTlWindow(tlViewStart + shift, tlViewEnd + shift);
    });

    window.addEventListener('pagehide', () => {
        if (tlWaveSurfer) {
            tlWaveSurfer.destroy();
            tlWaveSurfer = null;
        }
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
