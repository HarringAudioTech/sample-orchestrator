document.addEventListener('DOMContentLoaded', () => {
    const bench = document.getElementById('loop-workbench');
    if (!bench) return;
    const $ = id => document.getElementById(id);
    const form = bench.closest('form');
    const section = bench.closest('.workflow-config');
    const mode = $('processing_mode');
    const waveform = $('source-waveform');
    const status = $('plan-status');
    const preview = $('preview-plan');
    const previewFragmentsWrap = $('preview-fragments-wrap');
    const previewFragments = $('preview-fragments');
    const list = $('planned-slices');
    const audio = $('source-audio');
    const transport = $('loop-transport');
    const submit = form.querySelector('button[type="submit"]');
    const svgNS = 'http://www.w3.org/2000/svg';

    const DEFAULT_WEIGHTS = {
        beat_alignment: 0.12,
        spectral_similarity: 0.08,
        duration_quantization: 0.06,
        zero_crossing_cleanliness: 0.05,
        rms_energy_consistency: 0.08,
        onset_regularity: 0.05,
        spectral_stability: 0.08,
        boundary_masking: 0.08,
        repetition_support: 0.09,
        periodic_recurrence: 0.09,
        harmonic_similarity: 0.12,
        musical_coherence: 0.10,
    };

    const FRAGMENT_WEIGHTS = {
        internal_seam_continuity: 0.12,
        reset_seam_continuity: 0.18,
        spectral_continuity: 0.14,
        boundary_masking: 0.14,
        rms_energy_consistency: 0.08,
        harmonic_similarity: 0.14,
        musical_coherence: 0.12,
        stretch_cleanliness: 0.08,
    };

    const RAW_SEAM_SETTINGS = Object.freeze({
        preset: 'natural',
        crossfade_ms: 0.0,
        crossfade_curve: 'smoothstep',
        crossfade_mode: 'auto',
        seam_nudge_mode: 'off',
        seam_search_ms: 0.0,
    });

    const SEAM_PRESETS = {
        natural: { ...RAW_SEAM_SETTINGS },
        smooth: {
            preset: 'smooth',
            crossfade_ms: 10.0,
            crossfade_curve: 'smoothstep',
            crossfade_mode: 'auto',
            seam_nudge_mode: 'rigid',
            seam_search_ms: 10.0,
        },
        soft: {
            preset: 'soft',
            crossfade_ms: 30.0,
            crossfade_curve: 'smoothstep',
            crossfade_mode: 'auto',
            seam_nudge_mode: 'rigid',
            seam_search_ms: 10.0,
        },
    };

    const GRANULAR_SEAM_IDS = new Set([
        'loop-seam',
        'loop-crossfade-ms',
        'loop-crossfade-curve',
        'loop-crossfade-mode',
        'loop-seam-nudge-mode',
        'loop-seam-search-ms',
    ]);

    const defaultSeamSettings = () => ({ ...SEAM_PRESETS.smooth });
    const seamSignature = s =>
        `${s.crossfade_ms}:${s.crossfade_curve}:${s.crossfade_mode}:${s.seam_nudge_mode}:${s.seam_search_ms}`;

    function seamSummaryText(s) {
        if (!s) return '';
        const xfade = Number(s.crossfade_ms) || 0;
        const nudge = s.seam_nudge_mode === 'off'
            ? 'no nudge'
            : `${s.seam_nudge_mode} ±${Number(s.seam_search_ms) || 0}ms`;
        if (xfade <= 0 && s.seam_nudge_mode === 'off') return 'Raw · 0ms · no nudge';
        if (xfade <= 0) return `0ms · ${nudge}`;
        return `${xfade.toFixed(xfade % 1 === 0 ? 0 : 1)}ms · ${s.crossfade_curve} · ${s.crossfade_mode} · ${nudge}`;
    }

    let overview, windowData, context;
    let playing = null;
    let playingA = null;
    let gainB = null;
    let gainA = null;
    let slices = [];
    let selected = -1;
    let revision = 0;
    let windowRevision = 0;
    let playbackRevision = 0;
    let renderRevision = 0;
    let seamDataRevision = 0;
    let planToken = null;
    let busy = false;
    let exporting = false;
    let viewStart = 0;
    let viewEnd = 1;
    let drag = null;
    let editTimer;
    let advancedRegions = null;
    let regionsRevision = 0;
    let regionsTimer;
    let startedAt = 0;
    let playingDuration = 0;
    let playingOffset = 0;
    let loopViewMode = 'centered';
    let seamZoomMs = 25;
    let seamFocusMode = false;
    let seamFocusStart = 0;
    let seamFocusLength = 0;
    let currentBuffer = null;
    let currentSeamData = null;
    let currentAsset = null;
    let abEnabled = false;
    let abActiveSlot = 'B';
    let pinnedA = null;

    const seconds = value => `${value.toFixed(3)} s`;
    const effectiveBpm = () => {
        const input = $('loop_bpm');
        const val = input ? Number(input.value) : NaN;
        if (Number.isFinite(val) && val >= 20 && val <= 300) return val;
        return overview?.bpm || 120;
    };
    const element = (tag, attrs, parent = waveform) => {
        const node = document.createElementNS(svgNS, tag);
        Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
        parent.append(node);
        return node;
    };
    async function readResponse(response) {
        if (!response.ok) {
            let message = `Request failed (${response.status})`;
            try {
                const body = await response.json();
                if (typeof body.detail === 'string') message = body.detail;
            } catch (_) {}
            throw new Error(message);
        }
        return response;
    }
    const json = async response => (await readResponse(response)).json();

    function stop() {
        playbackRevision += 1;
        if (playing) {
            try { playing.stop(); } catch (_) {}
            playing.disconnect();
            playing = null;
        }
        if (playingA) {
            try { playingA.stop(); } catch (_) {}
            playingA.disconnect();
            playingA = null;
        }
        if (gainB) { gainB.disconnect(); gainB = null; }
        if (gainA) { gainA.disconnect(); gainA = null; }
        transport.dataset.looping = 'false';
        transport.textContent = 'Stopped';
    }

    function clearRenderedView() {
        $('rendered-seam').replaceChildren();
        $('full-loop-waveform').replaceChildren();
        $('seam-diagnostics').replaceChildren();
        $('loop-progress').value = 0;
        $('render-details').textContent = 'Waiting for the updated production render.';
        currentBuffer = null;
        currentSeamData = null;
        currentAsset = null;
        delete transport.dataset.renderToken;
        delete transport.dataset.renderedDuration;
    }

    function updateAbUi() {
        const btn = $('ab-compare');
        const badge = $('ab-status');
        if (!btn || !badge) return;
        const aLabel = pinnedA ? `A: Pinned (${pinnedA.label})` : 'A: Raw (0ms, no nudge)';
        if (!abEnabled) {
            btn.setAttribute('aria-pressed', 'false');
            btn.textContent = 'Compare vs A';
            btn.classList.remove('btn-warning', 'btn-primary');
            btn.classList.add('btn-outline');
            badge.textContent = aLabel;
        } else {
            btn.setAttribute('aria-pressed', 'true');
            btn.textContent = abActiveSlot === 'A' ? 'Listening: A (flip to B)' : 'Listening: B (flip to A)';
            btn.classList.remove('btn-outline');
            if (abActiveSlot === 'A') {
                btn.classList.add('btn-warning');
                btn.classList.remove('btn-primary');
            } else {
                btn.classList.add('btn-primary');
                btn.classList.remove('btn-warning');
            }
            badge.textContent = `${aLabel} · Active: ${abActiveSlot}`;
        }
    }

    function updateSourceSummary() {
        if (!overview) return;
        const bpm = effectiveBpm();
        const isOverride = Math.abs(bpm - overview.bpm) > 1e-4;
        const label = isOverride
            ? '(manual override)'
            : overview.tempo_fallback
                ? '(fallback estimate)'
                : overview.bpm_snapped
                    ? `(snapped from ${overview.raw_bpm.toFixed(2)})`
                    : '(estimated)';
        $('source-summary').textContent = `${seconds(overview.duration)} · ${overview.sample_rate} Hz · ${bpm.toFixed(bpm % 1 === 0 ? 1 : 2)} BPM ${label} · one bar ≈ ${seconds(240 / bpm)}`;
    }

    function loopPhaseToFullX(phase, duration) {
        if (duration <= 0) return 0;
        const p = ((phase % duration) + duration) % duration;
        if (loopViewMode === 'linear') return p / duration * 800;
        const half = duration / 2;
        return p >= half ? (p - half) / duration * 800 : (p + half) / duration * 800;
    }

    function animate() {
        if (playing && context && playingDuration > 0) {
            const latency = (context.outputLatency || context.baseLatency || 0);
            const rawElapsed = Math.max(0, context.currentTime - startedAt - latency);
            let phase;
            let pass;
            if (seamFocusMode && seamFocusLength > 0) {
                const subElapsed = playingOffset + rawElapsed;
                const subPhase = subElapsed % seamFocusLength;
                phase = (seamFocusStart + subPhase) % playingDuration;
                pass = Math.floor(subElapsed / seamFocusLength) + 1;
                transport.dataset.pass = pass;
                transport.textContent = `Loop ${selected + 1} · seam focus pass ${pass} · ${seconds(phase)} / ${seconds(playingDuration)}${abEnabled ? ` · [${abActiveSlot}]` : ''}`;
            } else {
                const elapsed = rawElapsed + playingOffset;
                phase = elapsed % playingDuration;
                pass = Math.floor(elapsed / playingDuration) + 1;
                transport.dataset.pass = pass;
                transport.textContent = `Loop ${selected + 1} · pass ${pass} · ${seconds(phase)} / ${seconds(playingDuration)}${abEnabled ? ` · [${abActiveSlot}]` : ''}`;
            }
            $('loop-progress').value = phase / playingDuration;
            const playhead = $('full-loop-waveform')?.querySelector('[data-playhead="true"]');
            if (playhead) {
                const px = loopPhaseToFullX(phase, playingDuration);
                playhead.setAttribute('x1', px);
                playhead.setAttribute('x2', px);
                playhead.setAttribute('visibility', 'visible');
            }
            const seamPlayhead = $('rendered-seam')?.querySelector('[data-seam-playhead="true"]');
            if (seamPlayhead) {
                const halfS = (currentSeamData?.half_ms || seamZoomMs) / 1000.0;
                const distFromEnd = playingDuration - phase;
                if (distFromEnd <= halfS) {
                    const sx = (1 - distFromEnd / halfS) * 400;
                    seamPlayhead.setAttribute('x1', sx);
                    seamPlayhead.setAttribute('x2', sx);
                    seamPlayhead.setAttribute('visibility', 'visible');
                } else if (phase <= halfS) {
                    const sx = 400 + (phase / halfS) * 400;
                    seamPlayhead.setAttribute('x1', sx);
                    seamPlayhead.setAttribute('x2', sx);
                    seamPlayhead.setAttribute('visibility', 'visible');
                } else {
                    seamPlayhead.setAttribute('visibility', 'hidden');
                }
            }
        }
        requestAnimationFrame(animate);
    }

    function activeRegions() {
        if (!overview) return [];
        if (mode.value === 'guided') return overview.regions[form.elements.loop_silence.value] || [];
        return advancedRegions || [[0, overview.duration]];
    }

    function updateRegions() {
        const request = ++regionsRevision;
        clearTimeout(regionsTimer);
        advancedRegions = null;
        if (mode.value !== 'advanced') return;
        regionsTimer = setTimeout(async () => {
            const input = section.querySelector('[name="param_2_loop_detection.silence_top_db"]');
            const url = new URL(bench.dataset.regionsUrl);
            if (!input || input.value === 'null' || input.value === '') url.searchParams.set('enabled', 'false');
            else url.searchParams.set('top_db', input.value);
            try {
                const result = await json(await fetch(url));
                if (request !== regionsRevision) return;
                advancedRegions = result.regions;
                draw();
            } catch (error) {
                if (request === regionsRevision) $('region-summary').textContent = error.message;
            }
        }, 250);
    }

    function draw() {
        if (!overview) return;
        const focusedBoundary = document.activeElement?.dataset.boundary;
        waveform.replaceChildren();
        const span = viewEnd - viewStart;
        const x = time => (time - viewStart) / span * 1200;
        const rect = (start, end, attrs) => {
            if (end <= viewStart || start >= viewEnd) return null;
            return element('rect', {
                x: Math.max(0, x(start)),
                y: 8,
                width: Math.max(1, Math.min(1200, x(end)) - Math.max(0, x(start))),
                height: 208,
                ...attrs,
            });
        };
        let cursor = 0;
        let excluded = 0;
        activeRegions().forEach(([start, end]) => {
            if (start > cursor) {
                rect(cursor, start, { fill: '#64748b', 'fill-opacity': 0.22, 'data-excluded': 'true' });
                excluded += start - cursor;
            }
            cursor = end;
        });
        if (cursor < overview.duration) {
            rect(cursor, overview.duration, { fill: '#64748b', 'fill-opacity': 0.22, 'data-excluded': 'true' });
            excluded += overview.duration - cursor;
        }
        $('region-summary').textContent = overview.silent
            ? 'No audible material detected. Choose another source recording.'
            : mode.value === 'advanced' && !advancedRegions
                ? 'Updating quiet-passage analysis…'
                : `${seconds(excluded)} of quiet gaps excluded automatically · ${activeRegions().length} active passages`;
        const data = windowData || { start: 0, end: overview.duration, waveform: overview.waveform };
        const scale = Math.max(overview.peak, 1e-10);
        const y = value => 112 - value / scale * 98;
        const path = data.waveform.map(([low, high], i) => {
            const time = data.start + i / data.waveform.length * (data.end - data.start);
            return time >= viewStart && time <= viewEnd ? `M${x(time)},${y(low)}V${y(high)}` : '';
        }).join(' ');
        element('path', { d: path, stroke: '#0369a1', 'stroke-width': 1, 'pointer-events': 'none' });
        for (let i = 0; i <= 4; i++) {
            const label = element('text', { x: i * 290 + 5, y: 236, fill: 'currentColor', 'font-size': 16 });
            label.textContent = seconds(viewStart + span * i / 4);
        }
        slices.forEach((slice, index) => {
            const region = rect(slice.start_time, slice.end_time, {
                fill: index === selected ? '#047857' : '#0f766e',
                'fill-opacity': index === selected ? 0.25 : 0.1,
                stroke: '#047857',
                'stroke-width': index === selected ? 3 : 1,
                'data-candidate': index,
                cursor: 'pointer',
            });
            if (region) {
                const title = document.createElementNS(svgNS, 'title');
                title.textContent = `Loop ${index + 1}: ${seconds(slice.start_time)}–${seconds(slice.end_time)}`;
                region.append(title);
            }
        });
        if (selected >= 0) {
            const slice = slices[selected];
            for (const boundary of ['start', 'end']) {
                const time = slice[`${boundary}_time`];
                if (time < viewStart || time > viewEnd) continue;
                element('rect', {
                    x: Math.min(1182, Math.max(0, x(time) - 9)),
                    y: 4,
                    width: 18,
                    height: 216,
                    fill: '#92400e',
                    'fill-opacity': 0.65,
                    'data-boundary': boundary,
                    role: 'slider',
                    tabindex: 0,
                    'aria-label': `Loop ${boundary}`,
                    'aria-valuemin': 0,
                    'aria-valuemax': overview.duration,
                    'aria-valuenow': time.toFixed(3),
                    'aria-valuetext': seconds(time),
                    cursor: 'ew-resize',
                });
            }
        }
        $('timeline-window').textContent = `Showing ${seconds(viewStart)}–${seconds(viewEnd)} of ${seconds(overview.duration)}`;
        if (focusedBoundary) waveform.querySelector(`[data-boundary="${focusedBoundary}"]`)?.focus({ preventScroll: true });
    }

    async function setWindow(start, end) {
        if (!overview) return;
        const span = Math.min(overview.duration, Math.max(0.05, end - start));
        viewStart = Math.max(0, Math.min(start, overview.duration - span));
        viewEnd = viewStart + span;
        windowData = null;
        const request = ++windowRevision;
        draw();
        if (span >= overview.duration * 0.99) return;
        const url = new URL(bench.dataset.waveformUrl);
        url.searchParams.set('start', viewStart);
        url.searchParams.set('end', viewEnd);
        try {
            const data = await json(await fetch(url));
            if (request !== windowRevision) return;
            windowData = data;
            draw();
        } catch (error) {
            if (request === windowRevision) status.textContent = error.message;
        }
    }

    function fitSelected() {
        if (selected < 0) return;
        const slice = slices[selected];
        const padding = (slice.end_time - slice.start_time) * 0.15;
        setWindow(slice.start_time - padding, slice.end_time + padding);
    }

    function bufferBins(buffer, targetBins = 240) {
        const samples = buffer.getChannelData(0);
        if (!samples.length) return [];
        const nBins = Math.min(targetBins, samples.length);
        const result = [];
        for (let i = 0; i < nBins; i++) {
            const start = Math.floor(i * samples.length / nBins);
            const end = Math.max(start + 1, Math.floor((i + 1) * samples.length / nBins));
            let low = Infinity;
            let high = -Infinity;
            for (let j = start; j < end; j++) {
                const value = samples[j];
                if (value < low) low = value;
                if (value > high) high = value;
            }
            result.push([low, high]);
        }
        return result;
    }

    function renderFullLoopWaveform(buffer, diag = null) {
        const svg = $('full-loop-waveform');
        if (!svg || !buffer) return;
        svg.replaceChildren();
        const width = 800;
        const height = 130;
        const midY = 62;
        const duration = buffer.duration;
        const sr = buffer.sampleRate;
        const bins = bufferBins(buffer, 600);
        const centered = loopViewMode === 'centered';

        // Shade crossfade region
        if (diag && (diag.pre_overlap_samples > 0 || diag.post_overlap_samples > 0)) {
            const preS = (diag.pre_overlap_samples || 0) / sr;
            const postS = (diag.post_overlap_samples || 0) / sr;
            if (centered) {
                if (preS > 0) {
                    const w = Math.max(2, preS / duration * width);
                    element('rect', { x: 400 - w, y: 6, width: w, height: 102, fill: '#f59e0b', 'fill-opacity': 0.22, 'pointer-events': 'none' }, svg);
                }
                if (postS > 0) {
                    const w = Math.max(2, postS / duration * width);
                    element('rect', { x: 400, y: 6, width: w, height: 102, fill: '#f59e0b', 'fill-opacity': 0.22, 'pointer-events': 'none' }, svg);
                }
            } else {
                if (preS > 0) {
                    const w = Math.max(2, preS / duration * width);
                    element('rect', { x: width - w, y: 6, width: w, height: 102, fill: '#f59e0b', 'fill-opacity': 0.22, 'pointer-events': 'none' }, svg);
                }
                if (postS > 0) {
                    const w = Math.max(2, postS / duration * width);
                    element('rect', { x: 0, y: 6, width: w, height: 102, fill: '#f59e0b', 'fill-opacity': 0.22, 'pointer-events': 'none' }, svg);
                }
            }
        }

        // Beat grid
        const beatDur = 60.0 / effectiveBpm();
        if (beatDur > 0 && duration / beatDur <= 64) {
            for (let t = beatDur; t < duration; t += beatDur) {
                const bx = loopPhaseToFullX(t, duration);
                const beatIdx = Math.round(t / beatDur);
                const isBar = beatIdx % 4 === 0;
                element('line', {
                    x1: bx, x2: bx, y1: 6, y2: 108,
                    stroke: isBar ? '#64748b' : '#cbd5e1',
                    'stroke-width': isBar ? 1.2 : 0.75,
                    'stroke-opacity': isBar ? 0.6 : 0.45,
                    'stroke-dasharray': isBar ? 'none' : '3 3',
                    'pointer-events': 'none',
                }, svg);
            }
        }

        element('line', { x1: 0, x2: width, y1: midY, y2: midY, stroke: '#cbd5e1', 'stroke-width': 1, 'stroke-opacity': 0.6, 'pointer-events': 'none' }, svg);

        const rotated = centered && bins.length
            ? [...bins.slice(Math.floor(bins.length / 2)), ...bins.slice(0, Math.floor(bins.length / 2))]
            : bins;
        if (rotated.length) {
            let peak = 0;
            rotated.forEach(([lo, hi]) => { peak = Math.max(peak, Math.abs(lo), Math.abs(hi)); });
            const scale = Math.max(peak, 1e-4);
            const y = val => midY - val / scale * 48;
            const path = rotated.map(([lo, hi], i) => {
                const bx = (i + 0.5) / rotated.length * width;
                let yHi = y(hi);
                let yLo = y(lo);
                if (Math.abs(yLo - yHi) < 1) { yHi -= 0.5; yLo += 0.5; }
                return `M${bx},${yHi}V${yLo}`;
            }).join(' ');
            element('path', { d: path, stroke: '#0369a1', 'stroke-width': 1.15, fill: 'none', 'pointer-events': 'none' }, svg);
        }

        if (centered) {
            element('line', { x1: 400, x2: 400, y1: 4, y2: 110, stroke: '#92400e', 'stroke-width': 2, 'stroke-dasharray': '4 2', 'pointer-events': 'none' }, svg);
            const seamTxt = element('text', { x: 406, y: 18, fill: '#92400e', 'font-size': 11, 'font-weight': 600, 'pointer-events': 'none' }, svg);
            seamTxt.textContent = 'SEAM';
            const l = element('text', { x: 8, y: 124, fill: 'currentColor', opacity: 0.7, 'font-size': 11, 'pointer-events': 'none' }, svg);
            l.textContent = `${seconds(duration / 2)}`;
            const m = element('text', { x: 400, y: 124, 'text-anchor': 'middle', fill: '#92400e', 'font-size': 11, 'pointer-events': 'none' }, svg);
            m.textContent = `${seconds(duration)} / 0.000 s`;
            const r = element('text', { x: 792, y: 124, 'text-anchor': 'end', fill: 'currentColor', opacity: 0.7, 'font-size': 11, 'pointer-events': 'none' }, svg);
            r.textContent = `${seconds(duration / 2)}`;
        } else {
            const l = element('text', { x: 8, y: 124, fill: 'currentColor', opacity: 0.7, 'font-size': 11, 'pointer-events': 'none' }, svg);
            l.textContent = '0.000 s';
            const m = element('text', { x: 400, y: 124, 'text-anchor': 'middle', fill: 'currentColor', opacity: 0.7, 'font-size': 11, 'pointer-events': 'none' }, svg);
            m.textContent = seconds(duration / 2);
            const r = element('text', { x: 792, y: 124, 'text-anchor': 'end', fill: 'currentColor', opacity: 0.7, 'font-size': 11, 'pointer-events': 'none' }, svg);
            r.textContent = seconds(duration);
        }

        element('line', {
            x1: 0, x2: 0, y1: 2, y2: 112,
            stroke: '#dc2626', 'stroke-width': 2,
            'data-playhead': 'true', visibility: 'hidden',
            'pointer-events': 'none',
        }, svg);
        svg.dataset.mode = loopViewMode;
        svg.dataset.duration = String(duration);
    }

    function renderDiagnosticsBadges(diag) {
        const container = $('seam-diagnostics');
        if (!container) return;
        container.replaceChildren();
        if (!diag || !Object.keys(diag).length) return;
        const badge = (text, cls = 'badge-ghost') => {
            const span = document.createElement('span');
            span.className = `badge badge-sm ${cls}`;
            span.textContent = text;
            container.append(span);
        };
        const hasDip = diag.crossfade_rms_dip_db !== undefined && diag.crossfade_rms_dip_db < -3.0;
        const hasSwell = diag.crossfade_rms_peak_db !== undefined && diag.crossfade_rms_peak_db > 1.5;
        if (diag.raw_jump_db !== undefined && diag.rendered_jump_db !== undefined) {
            const improved = diag.rendered_jump_db <= diag.raw_jump_db - 1.0;
            badge(`Jump: ${diag.raw_jump_db.toFixed(1)} → ${diag.rendered_jump_db.toFixed(1)} dB`, improved && !hasDip && !hasSwell ? 'badge-success' : 'badge-ghost');
        }
        if (hasDip) {
            const corrNote = diag.seam_phase_corr !== null && diag.seam_phase_corr !== undefined
                ? ` (corr ${diag.seam_phase_corr.toFixed(2)})`
                : '';
            badge(`Phase dip: ${diag.crossfade_rms_dip_db.toFixed(1)} dB${corrNote}`, diag.crossfade_rms_dip_db < -6.0 ? 'badge-error' : 'badge-warning');
        } else if (diag.seam_phase_corr !== null && diag.seam_phase_corr !== undefined && diag.seam_phase_corr < 0) {
            badge(`Out of phase (corr ${diag.seam_phase_corr.toFixed(2)})`, 'badge-warning');
        }
        if (hasSwell) {
            badge(`Fade swell: +${diag.crossfade_rms_peak_db.toFixed(1)} dB (try Smoothstep/Linear)`, 'badge-warning');
        }
        if (diag.crossfade_mode_used) {
            badge(`Mode: ${diag.crossfade_mode_used} (${(diag.crossfade_ms_actual || 0).toFixed(1)} ms)`);
        }
        if (diag.nudge_delta_start_ms !== undefined && diag.nudge_delta_end_ms !== undefined) {
            const fmt = v => `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
            badge(`Nudge: Δs ${fmt(diag.nudge_delta_start_ms)} ms, Δe ${fmt(diag.nudge_delta_end_ms)} ms`);
        }
        if (diag.raw_seam_score !== undefined && diag.rendered_seam_score !== undefined) {
            badge(`Seam: ${Math.round(diag.raw_seam_score * 100)}% → ${Math.round(diag.rendered_seam_score * 100)}%`);
        }
    }

    function segmentToPolylinePoints(seg, xStart, xEnd, scale, midY) {
        if (!seg) return [];
        const span = xEnd - xStart;
        if (seg.mode === 'samples' && seg.values?.length) {
            const vals = seg.values;
            const denom = Math.max(vals.length - 1, 1);
            return vals.map((v, i) => `${(xStart + i / denom * span).toFixed(2)},${(midY - v / scale * 72).toFixed(2)}`);
        }
        if (seg.mode === 'envelope' && seg.bins?.length) {
            const bins = seg.bins;
            const denom = Math.max(bins.length - 1, 1);
            return bins.map(([lo, hi], i) => `${(xStart + i / denom * span).toFixed(2)},${(midY - ((lo + hi) * 0.5) / scale * 72).toFixed(2)}`);
        }
        return [];
    }

    function segmentToPath(seg, xStart, xEnd, scale, midY) {
        if (!seg) return '';
        const span = xEnd - xStart;
        if (seg.mode === 'samples' && seg.values?.length) {
            const vals = seg.values;
            const denom = Math.max(vals.length - 1, 1);
            return vals.map((v, i) => `${i === 0 ? 'M' : 'L'}${(xStart + i / denom * span).toFixed(2)},${(midY - v / scale * 72).toFixed(2)}`).join(' ');
        }
        if (seg.mode === 'envelope' && seg.bins?.length) {
            const bins = seg.bins;
            return bins.map(([lo, hi], i) => {
                const bx = (xStart + (i + 0.5) / bins.length * span).toFixed(2);
                const yHi = (midY - hi / scale * 72).toFixed(2);
                const yLo = (midY - lo / scale * 72).toFixed(2);
                return `M${bx},${yHi}V${yLo}`;
            }).join(' ');
        }
        return '';
    }

    function drawSeamSvg(seamData, fallbackBuffer = null) {
        const svg = $('rendered-seam');
        svg.replaceChildren();
        const width = 800;
        const height = 180;
        const midY = 90;
        const showRaw = $('toggle-raw-overlay')?.checked !== false;

        let halfMs;
        let renderedTail, renderedHead, rawTail, rawHead, diag, sr;
        if (seamData) {
            halfMs = seamData.half_ms;
            sr = seamData.sample_rate;
            renderedTail = seamData.rendered_tail;
            renderedHead = seamData.rendered_head;
            rawTail = seamData.raw_tail;
            rawHead = seamData.raw_head;
            diag = seamData.seam_diagnostics || {};
        } else if (fallbackBuffer) {
            const samples = fallbackBuffer.getChannelData(0);
            sr = fallbackBuffer.sampleRate;
            const half = Math.min(Math.max(Math.floor(sr * (seamZoomMs / 1000)), 4), Math.floor(samples.length / 2));
            halfMs = half / sr * 1000;
            const pack = arr => {
                if (arr.length <= 1200) return { mode: 'samples', values: Array.from(arr) };
                const bins = [];
                for (let i = 0; i < 1200; i++) {
                    const s = Math.floor(i * arr.length / 1200);
                    const e = Math.max(s + 1, Math.floor((i + 1) * arr.length / 1200));
                    let lo = Infinity, hi = -Infinity;
                    for (let j = s; j < e; j++) { lo = Math.min(lo, arr[j]); hi = Math.max(hi, arr[j]); }
                    bins.push([lo, hi]);
                }
                return { mode: 'envelope', bins };
            };
            renderedTail = pack(samples.slice(samples.length - half));
            renderedHead = pack(samples.slice(0, half));
            diag = currentAsset?.metadata?.seam_diagnostics || {};
        } else {
            return 0;
        }

        const halfSec = halfMs / 1000;

        // Crossfade shading + gain curve guides
        const preS = (diag.pre_overlap_samples || 0) / (sr || 44100);
        const postS = (diag.post_overlap_samples || 0) / (sr || 44100);
        if (preS > 0 || postS > 0) {
            const prePx = Math.min(400, preS / halfSec * 400);
            const postPx = Math.min(400, postS / halfSec * 400);
            if (prePx > 0) {
                element('rect', { x: 400 - prePx, y: 12, width: prePx, height: 146, fill: '#f59e0b', 'fill-opacity': 0.14, 'pointer-events': 'none' }, svg);
            }
            if (postPx > 0) {
                element('rect', { x: 400, y: 12, width: postPx, height: 146, fill: '#f59e0b', 'fill-opacity': 0.14, 'pointer-events': 'none' }, svg);
            }
            const x0 = 400 - prePx;
            const x1 = 400 + postPx;
            if (x1 > x0) {
                element('path', { d: `M${x0},22 L${x1},152`, stroke: '#d97706', 'stroke-width': 1, 'stroke-dasharray': '3 3', opacity: 0.65, fill: 'none', 'pointer-events': 'none' }, svg);
                element('path', { d: `M${x0},152 L${x1},22`, stroke: '#0f766e', 'stroke-width': 1, 'stroke-dasharray': '3 3', opacity: 0.65, fill: 'none', 'pointer-events': 'none' }, svg);
            }
        }

        element('line', { x1: 0, x2: width, y1: midY, y2: midY, stroke: '#cbd5e1', 'stroke-width': 1, 'stroke-opacity': 0.6, 'pointer-events': 'none' }, svg);

        // Compute shared scale across raw + rendered
        let peak = 0;
        const measure = seg => {
            if (!seg) return;
            if (seg.mode === 'samples') seg.values?.forEach(v => { peak = Math.max(peak, Math.abs(v)); });
            else seg.bins?.forEach(([lo, hi]) => { peak = Math.max(peak, Math.abs(lo), Math.abs(hi)); });
        };
        measure(renderedTail);
        measure(renderedHead);
        if (showRaw) { measure(rawTail); measure(rawHead); }
        const scale = Math.max(peak, 1e-4);

        // Optional raw ghost trace
        if (showRaw && rawTail && rawHead) {
            const rawPath = `${segmentToPath(rawTail, 0, 400, scale, midY)} ${segmentToPath(rawHead, 400, 800, scale, midY)}`;
            element('path', {
                d: rawPath,
                stroke: '#94a3b8',
                'stroke-width': rawTail.mode === 'samples' ? 1.5 : 1.0,
                'stroke-dasharray': rawTail.mode === 'samples' ? '4 3' : 'none',
                opacity: 0.75,
                fill: 'none',
                'data-raw-seam': 'true',
                'pointer-events': 'none',
            }, svg);
        }

        // Envelope min/max bars when zoomed out
        if (renderedTail?.mode === 'envelope' || renderedHead?.mode === 'envelope') {
            const envPath = `${segmentToPath(renderedTail, 0, 400, scale, midY)} ${segmentToPath(renderedHead, 400, 800, scale, midY)}`;
            element('path', {
                d: envPath,
                stroke: '#0369a1',
                'stroke-width': 1.1,
                opacity: 0.7,
                fill: 'none',
                'pointer-events': 'none',
            }, svg);
        }

        // Always emit exactly one <polyline> for rendered trace (exact samples when zoomed in, envelope center when zoomed out)
        const polyPts = [
            ...segmentToPolylinePoints(renderedTail, 0, 400, scale, midY),
            ...segmentToPolylinePoints(renderedHead, 400, 800, scale, midY),
        ];
        element('polyline', {
            points: polyPts.join(' '),
            stroke: '#0369a1',
            'stroke-width': renderedTail?.mode === 'samples' ? 1.8 : 0.9,
            fill: 'none',
            'data-rendered-seam': 'true',
            'pointer-events': 'none',
        }, svg);

        // Repeat boundary marker
        element('line', { x1: 400, x2: 400, y1: 0, y2: height, stroke: '#92400e', 'stroke-width': 2, 'pointer-events': 'none' }, svg);
        const modeTag = renderedTail?.mode === 'samples' ? 'exact samples' : 'min/max envelope';
        const label = element('text', { x: 408, y: 18, fill: '#92400e', 'font-size': 12, 'font-weight': 600, 'pointer-events': 'none' }, svg);
        label.textContent = `repeat boundary (${modeTag})`;

        const leftTxt = element('text', { x: 8, y: 172, fill: 'currentColor', opacity: 0.7, 'font-size': 11, 'pointer-events': 'none' }, svg);
        leftTxt.textContent = `-${halfMs.toFixed(1)} ms`;
        const rightTxt = element('text', { x: 792, y: 172, 'text-anchor': 'end', fill: 'currentColor', opacity: 0.7, 'font-size': 11, 'pointer-events': 'none' }, svg);
        rightTxt.textContent = `+${halfMs.toFixed(1)} ms`;

        element('line', {
            x1: 400, x2: 400, y1: 0, y2: height,
            stroke: '#dc2626', 'stroke-width': 2,
            'data-seam-playhead': 'true', visibility: 'hidden',
            'pointer-events': 'none',
        }, svg);

        svg.dataset.zoomMs = String(seamZoomMs);
        svg.dataset.renderMode = renderedTail?.mode || 'fallback';
        renderDiagnosticsBadges(diag);
        return halfMs;
    }

    async function fetchAndDrawSeam(slice, asset, buffer) {
        const req = ++seamDataRevision;
        slice.seamDataCache ||= {};
        const cacheKey = `${asset.token}:${seamZoomMs}`;
        if (slice.seamDataCache[cacheKey]) {
            currentSeamData = slice.seamDataCache[cacheKey];
            const ms = drawSeamSvg(currentSeamData, buffer);
            renderFullLoopWaveform(buffer, currentSeamData.seam_diagnostics);
            return ms;
        }
        // Paint immediate fallback while fetching exact raw comparison
        const fallbackMs = drawSeamSvg(null, buffer);
        renderFullLoopWaveform(buffer, asset.metadata?.seam_diagnostics);
        try {
            const url = `${asset.audio_url}/seam-data?half_ms=${encodeURIComponent(seamZoomMs)}`;
            const data = await json(await fetch(url));
            if (req !== seamDataRevision || slice !== slices[selected]) return fallbackMs;
            slice.seamDataCache[cacheKey] = data;
            currentSeamData = data;
            const ms = drawSeamSvg(data, buffer);
            renderFullLoopWaveform(buffer, data.seam_diagnostics);
            return ms;
        } catch (_) {
            return fallbackMs;
        }
    }

    function sourceSliceBins(slice) {
        const source = windowData && slice.start_time >= windowData.start && slice.end_time <= windowData.end
            ? { start: windowData.start, end: windowData.end, waveform: windowData.waveform }
            : overview ? { start: 0, end: overview.duration, waveform: overview.waveform } : null;
        if (!source || !source.waveform?.length || source.end <= source.start) return [];
        const len = source.waveform.length;
        const span = source.end - source.start;
        const startIdx = Math.max(0, Math.min(len - 1, Math.floor((slice.start_time - source.start) / span * len)));
        const endIdx = Math.max(startIdx + 1, Math.min(len, Math.ceil((slice.end_time - source.start) / span * len)));
        return source.waveform.slice(startIdx, endIdx);
    }

    function loopPreviewBins(slice) {
        if (slice.renderedWaveform?.length) return slice.renderedWaveform;
        if (!slice.edited && slice.preview_waveform?.length) return slice.preview_waveform;
        return sourceSliceBins(slice);
    }

    function renderLoopPreview(svg, slice, index) {
        svg.replaceChildren();
        const bins = loopPreviewBins(slice);
        const mid = Math.floor(bins.length / 2);
        const rotated = bins.length ? [...bins.slice(mid), ...bins.slice(0, mid)] : [];
        const seamX = rotated.length ? ((rotated.length - mid) / rotated.length) * 360 : 180;
        const title = document.createElementNS(svgNS, 'title');
        title.textContent = slice.renderedWaveform
            ? `Loop ${index + 1} rendered waveform (repeat seam centered)`
            : `Loop ${index + 1} waveform preview (repeat seam centered)`;
        svg.append(title);
        element('rect', { x: seamX, y: 4, width: 360 - seamX, height: 80, fill: '#047857', 'fill-opacity': 0.06, 'pointer-events': 'none' }, svg);
        element('line', { x1: 0, x2: 360, y1: 44, y2: 44, stroke: '#cbd5e1', 'stroke-width': 1, 'stroke-opacity': 0.6, 'pointer-events': 'none' }, svg);
        if (rotated.length) {
            let clipPeak = 0;
            rotated.forEach(([low, high]) => {
                clipPeak = Math.max(clipPeak, Math.abs(low), Math.abs(high));
            });
            const scale = Math.max(clipPeak, (overview?.peak || 1) * 0.05, 1e-6);
            const y = value => 44 - (value / scale) * 30;
            const path = rotated.map(([low, high], i) => {
                const bx = (i + 0.5) / rotated.length * 360;
                let yHi = y(high);
                let yLo = y(low);
                if (Math.abs(yLo - yHi) < 1) { yHi -= 0.5; yLo += 0.5; }
                return `M${bx},${yHi}V${yLo}`;
            }).join(' ');
            element('path', { d: path, stroke: '#0369a1', 'stroke-width': 1.25, fill: 'none', 'pointer-events': 'none' }, svg);
        }
        element('line', { x1: seamX, x2: seamX, y1: 4, y2: 84, stroke: '#92400e', 'stroke-width': 2, 'stroke-dasharray': '4 2', 'data-seam-line': 'true', 'pointer-events': 'none' }, svg);
        const leftLabel = element('text', { x: 6, y: 13, fill: 'currentColor', opacity: 0.65, 'font-size': 10, 'pointer-events': 'none' }, svg);
        leftLabel.textContent = '2nd half →';
        const seamLabel = element('text', { x: Math.min(seamX + 4, 320), y: 13, fill: '#92400e', 'font-size': 10, 'font-weight': 600, 'pointer-events': 'none' }, svg);
        seamLabel.textContent = 'seam';
        const rightLabel = element('text', { x: 354, y: 13, 'text-anchor': 'end', fill: 'currentColor', opacity: 0.65, 'font-size': 10, 'pointer-events': 'none' }, svg);
        rightLabel.textContent = '→ 1st half';
        svg.dataset.source = slice.renderedWaveform ? 'rendered' : 'source';
    }

    function renderScoreBreakdown(slice) {
        const container = $('score-breakdown-body');
        if (!container) return;
        container.replaceChildren();
        const meta = slice.metadata || {};
        const scores = meta.loop_scores;
        if (slice.edited) {
            const warn = document.createElement('p');
            warn.className = 'text-xs text-warning';
            warn.textContent = 'Boundaries were edited — scores below reflect the original planned candidate before edits.';
            container.append(warn);
        }
        if (!scores || !Object.keys(scores).length) {
            const empty = document.createElement('p');
            empty.className = 'text-xs text-base-content/70';
            empty.textContent = 'No per-heuristic score breakdown available for this candidate.';
            container.append(empty);
            return;
        }
        const weights = meta.source === 'fractional_repeat' ? FRAGMENT_WEIGHTS : DEFAULT_WEIGHTS;
        const rows = Object.entries(scores)
            .map(([name, val]) => {
                const score = Number(val) || 0;
                const weight = weights[name] || 0;
                return { name, score, weight, contrib: score * weight };
            })
            .sort((a, b) => a.score - b.score);

        rows.forEach(({ name, score, weight, contrib }) => {
            const row = document.createElement('div');
            row.className = 'grid grid-cols-12 items-center gap-2 text-xs';
            row.dataset.heuristicRow = name;
            const label = document.createElement('span');
            label.className = 'col-span-5 font-mono truncate';
            label.textContent = name.replace(/_/g, ' ');
            const barWrap = document.createElement('div');
            barWrap.className = 'col-span-4';
            const bar = document.createElement('progress');
            bar.className = `progress w-full h-2 ${score < 0.55 ? 'progress-warning' : 'progress-primary'}`;
            bar.value = score;
            bar.max = 1;
            barWrap.append(bar);
            const numbers = document.createElement('span');
            numbers.className = 'col-span-3 text-right font-mono';
            numbers.textContent = `${Math.round(score * 100)}% (×${Math.round(weight * 100)}% = ${(contrib * 100).toFixed(1)})`;
            row.append(label, barWrap, numbers);
            container.append(row);
        });

        const musical = meta.musical_scores;
        if (musical && Object.keys(musical).length) {
            const subHead = document.createElement('p');
            subHead.className = 'text-xs font-semibold pt-2 text-base-content/70';
            subHead.textContent = 'Musical Coherence Sub-Rules';
            container.append(subHead);
            Object.entries(musical).forEach(([name, val]) => {
                const score = Number(val) || 0;
                const row = document.createElement('div');
                row.className = 'grid grid-cols-12 items-center gap-2 text-xs';
                const label = document.createElement('span');
                label.className = 'col-span-5 font-mono truncate pl-2 text-base-content/80';
                label.textContent = name.replace(/_/g, ' ');
                const barWrap = document.createElement('div');
                barWrap.className = 'col-span-4';
                const bar = document.createElement('progress');
                bar.className = `progress w-full h-1.5 ${score < 0.55 ? 'progress-warning' : 'progress-accent'}`;
                bar.value = score;
                bar.max = 1;
                barWrap.append(bar);
                const numbers = document.createElement('span');
                numbers.className = 'col-span-3 text-right font-mono';
                numbers.textContent = `${Math.round(score * 100)}%`;
                row.append(label, barWrap, numbers);
                container.append(row);
            });
        }
    }

    function syncSeamControlsFromSlice(slice) {
        if (!slice) return;
        const s = slice.seamSettings || defaultSeamSettings();
        slice.seamSettings = s;
        if ($('loop-seam')) $('loop-seam').value = s.preset || 'custom';
        if ($('loop-crossfade-ms')) $('loop-crossfade-ms').value = String(s.crossfade_ms);
        if ($('loop-crossfade-ms-value')) {
            const v = Number(s.crossfade_ms) || 0;
            $('loop-crossfade-ms-value').textContent = `${v.toFixed(1)} ms`;
        }
        if ($('loop-crossfade-curve')) $('loop-crossfade-curve').value = s.crossfade_curve;
        if ($('loop-crossfade-mode')) $('loop-crossfade-mode').value = s.crossfade_mode;
        if ($('loop-seam-nudge-mode')) $('loop-seam-nudge-mode').value = s.seam_nudge_mode;
        if ($('loop-seam-search-ms')) {
            $('loop-seam-search-ms').value = String(s.seam_search_ms);
            $('loop-seam-search-ms').disabled = section.hidden || mode.value !== 'guided' || s.seam_nudge_mode === 'off';
        }
        if ($('loop-seam-summary')) $('loop-seam-summary').textContent = seamSummaryText(s);
    }

    async function rendered(slice, overrideSeam = null) {
        const seam = overrideSeam || slice.seamSettings || defaultSeamSettings();
        const isGuided = mode.value === 'guided';
        const signature = `${slice.start_time}:${slice.end_time}:${renderRevision}:${isGuided ? seamSignature(seam) : 'adv'}`;
        if (!overrideSeam && slice.asset?.signature === signature) return slice.asset;
        if (!overrideSeam && slice.pending?.signature === signature) return slice.pending.promise;
        if (overrideSeam && slice.rawAsset?.signature === signature) return slice.rawAsset;

        const body = new FormData(form);
        body.set('start', slice.start_time);
        body.set('end', slice.end_time);
        if (isGuided) {
            body.set('loop_seam', seam.preset || 'custom');
            body.set('loop_crossfade_ms', String(seam.crossfade_ms));
            body.set('loop_crossfade_curve', seam.crossfade_curve);
            body.set('loop_crossfade_mode', seam.crossfade_mode);
            body.set('loop_seam_nudge_mode', seam.seam_nudge_mode);
            body.set('loop_seam_search_ms', String(seam.seam_search_ms));
        }
        if (planToken) {
            body.set('plan_token', planToken);
            body.set('candidate_index', slices.indexOf(slice));
        }
        const promise = (async () => {
            const result = await json(await fetch(bench.dataset.auditionUrl, { method: 'POST', body }));
            if (!overrideSeam) {
                const currentSig = `${slice.start_time}:${slice.end_time}:${renderRevision}:${mode.value === 'guided' ? seamSignature(slice.seamSettings) : 'adv'}`;
                if (currentSig !== signature || !slices.includes(slice)) {
                    throw new Error('Settings changed; audition updated boundaries again.');
                }
                slice.asset = { ...result, signature };
                return slice.asset;
            }
            slice.rawAsset = { ...result, signature };
            return slice.rawAsset;
        })();
        if (!overrideSeam) slice.pending = { signature, promise };
        try {
            return await promise;
        } finally {
            if (!overrideSeam && slice.pending?.promise === promise) slice.pending = null;
        }
    }

    function buildRotatedBuffer(buffer) {
        const len = buffer.length;
        const mid = Math.floor(len / 2);
        const out = context.createBuffer(buffer.numberOfChannels, len, buffer.sampleRate);
        for (let ch = 0; ch < buffer.numberOfChannels; ch++) {
            const src = buffer.getChannelData(ch);
            const dst = out.getChannelData(ch);
            dst.set(src.subarray(mid), 0);
            dst.set(src.subarray(0, mid), len - mid);
        }
        return out;
    }

    function startPlayback(buffer, offset = 0, bufferA = null) {
        if (playing) { try { playing.stop(); } catch (_) {} playing.disconnect(); playing = null; }
        if (playingA) { try { playingA.stop(); } catch (_) {} playingA.disconnect(); playingA = null; }
        if (gainB) { gainB.disconnect(); gainB = null; }
        if (gainA) { gainA.disconnect(); gainA = null; }

        const duration = buffer.duration;
        let playBufB = buffer;
        let playBufA = bufferA;
        let loopStart = 0;
        let loopEnd = duration;
        let startOffset = Math.max(0, Math.min(offset, Math.max(0, duration - 1e-4)));

        if (seamFocusMode && duration > 0.04) {
            const half = Math.min(duration * 0.45, 2 * (60 / effectiveBpm()));
            const mid = duration / 2;
            playBufB = buildRotatedBuffer(buffer);
            if (bufferA && bufferA.length === buffer.length) {
                playBufA = buildRotatedBuffer(bufferA);
            }
            loopStart = Math.max(0, mid - half);
            loopEnd = Math.min(duration, mid + half);
            seamFocusStart = (duration - half) % duration;
            seamFocusLength = loopEnd - loopStart;
            startOffset = loopStart;
            playingOffset = 0;
        } else {
            seamFocusStart = 0;
            seamFocusLength = 0;
            playingOffset = startOffset;
        }

        playingDuration = duration;
        startedAt = context.currentTime;

        if (abEnabled && playBufA) {
            gainB = context.createGain();
            gainA = context.createGain();
            gainB.gain.value = abActiveSlot === 'B' ? 1.0 : 0.0;
            gainA.gain.value = abActiveSlot === 'A' ? 1.0 : 0.0;
            gainB.connect(context.destination);
            gainA.connect(context.destination);

            playing = context.createBufferSource();
            playing.buffer = playBufB;
            playing.loop = true;
            playing.loopStart = loopStart;
            playing.loopEnd = loopEnd;
            playing.connect(gainB);

            playingA = context.createBufferSource();
            playingA.buffer = playBufA;
            playingA.loop = true;
            playingA.loopStart = loopStart;
            playingA.loopEnd = loopEnd;
            playingA.connect(gainA);

            const t0 = context.currentTime;
            startedAt = t0;
            playing.start(t0, startOffset);
            playingA.start(t0, startOffset);
        } else {
            playing = context.createBufferSource();
            playing.buffer = playBufB;
            playing.loop = true;
            playing.loopStart = loopStart;
            playing.loopEnd = loopEnd;
            playing.connect(context.destination);
            playing.start(0, startOffset);
        }
        transport.dataset.looping = 'true';
        updateAbUi();
    }

    function seekLoop(targetPhase) {
        if (!currentBuffer || !context) return;
        const offset = Math.max(0, Math.min(targetPhase, Math.max(0, currentBuffer.duration - 1e-4)));
        if (seamFocusMode) {
            seamFocusMode = false;
            const btn = $('seam-focus-loop');
            if (btn) {
                btn.setAttribute('aria-pressed', 'false');
                btn.classList.remove('btn-primary');
                btn.classList.add('btn-outline');
            }
        }
        startPlayback(currentBuffer, offset, abEnabled ? pinnedA?.buffer || slices[selected]?.rawBuffer : null);
    }

    async function ensureBufferA(slice) {
        if (pinnedA?.buffer) return pinnedA.buffer;
        const sig = `${slice.start_time}:${slice.end_time}`;
        if (slice.rawBuffer && slice.rawBufferSig === sig) return slice.rawBuffer;
        const rawAsset = await rendered(slice, RAW_SEAM_SETTINGS);
        const resp = await readResponse(await fetch(rawAsset.audio_url));
        const buf = await context.decodeAudioData(await resp.arrayBuffer());
        slice.rawBuffer = buf;
        slice.rawBufferSig = sig;
        return buf;
    }

    async function audition(nearSeam = false) {
        if (selected < 0) return;
        const index = selected;
        const slice = slices[index];
        stop();
        clearRenderedView();
        audio.pause();
        const request = playbackRevision;
        try {
            context ||= new AudioContext({ sampleRate: 44100 });
            await context.resume();
            transport.textContent = 'Rendering production loop…';
            const asset = await rendered(slice);
            const response = await readResponse(await fetch(asset.audio_url));
            const buffer = await context.decodeAudioData(await response.arrayBuffer());
            if (request !== playbackRevision || index !== selected || slice !== slices[index]) return;
            let bufferA = null;
            if (abEnabled) {
                try {
                    bufferA = await ensureBufferA(slice);
                } catch (_) {
                    abEnabled = false;
                }
                if (request !== playbackRevision || index !== selected || slice !== slices[index]) return;
            }
            currentBuffer = buffer;
            currentAsset = asset;
            const preroll = Math.min(buffer.duration * 0.5, 2 * (60 / effectiveBpm()));
            const offset = nearSeam ? Math.max(0, buffer.duration - preroll) : 0;
            startPlayback(buffer, offset, bufferA);
            transport.dataset.renderToken = asset.token;
            transport.dataset.renderedDuration = buffer.duration;
            slice.renderedWaveform = bufferBins(buffer, 240);
            const previewSvg = list.querySelector(`[data-loop-preview="${index}"]`);
            if (previewSvg) renderLoopPreview(previewSvg, slice, index);
            const seamMs = await fetchAndDrawSeam(slice, asset, buffer);
            if (request !== playbackRevision || index !== selected || slice !== slices[index]) return;
            const meta = asset.metadata;
            const renderedBars = (meta.duration * effectiveBpm() / 240).toFixed(2);
            $('render-details').textContent = `Actual rendered loop: ${seconds(meta.duration)} (${renderedBars} bars) · ${meta.sample_rate} Hz · ${meta.bit_depth} bit WAV. Source after seam alignment: ${seconds(meta.source_start_time)}–${seconds(meta.source_end_time)}. Magnifier shows ±${seamMs.toFixed(1)} ms across the repeat boundary.`;
        } catch (error) {
            if (request === playbackRevision) {
                transport.textContent = error.message;
                transport.dataset.looping = 'false';
            }
        }
    }

    function candidateLabel(slice, index) {
        const meta = slice.metadata || {};
        const isFragment = meta.source === 'fractional_repeat';
        const bpm = effectiveBpm();
        const bars = isFragment && meta.target_duration
            ? meta.target_duration * bpm / 240
            : (slice.end_time - slice.start_time) * bpm / 240;
        const score = slice.edited ? 'boundaries edited; score needs reassessment' : `heuristic score ${Math.round((meta.confidence || 0) * 100)}%`;
        let detail = '';
        if (isFragment) {
            const fragDur = meta.fragment_duration ?? (slice.end_time - slice.start_time);
            const reps = meta.repeat_count ?? ((meta.target_duration || fragDur) / fragDur);
            detail = ` · fractional repeat (${fragDur.toFixed(2)}s × ${reps.toFixed(2)})`;
            if (meta.stretch_factor && Math.abs(meta.stretch_factor - 1.0) > 0.003) {
                const pct = ((meta.stretch_factor - 1.0) * 100).toFixed(1);
                detail += ` · stretch ${pct > 0 ? '+' : ''}${pct}%`;
            }
            if (meta.seam_slide_source_end != null) {
                detail += ' · seam slide';
            }
        }
        return `Loop ${index + 1} · ${bars.toFixed(2)} bars · ${seconds(slice.start_time)}–${seconds(slice.end_time)}${detail} · ${score}`;
    }

    function drawList() {
        list.replaceChildren();
        slices.forEach((slice, index) => {
            slice.seamSettings ||= defaultSeamSettings();
            const card = document.createElement('div');
            card.className = `border rounded-box p-3 space-y-2 ${index === selected ? 'border-primary ring-1 ring-primary/40' : 'border-base-300'}`;
            const header = document.createElement('div');
            header.className = 'flex flex-wrap items-center justify-between gap-2';
            const label = document.createElement('label');
            label.className = 'flex items-center gap-2';
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.className = 'checkbox checkbox-sm';
            checkbox.checked = slice.included !== false;
            checkbox.setAttribute('aria-label', `Create loop ${index + 1}`);
            checkbox.addEventListener('change', () => { slice.included = checkbox.checked; });
            label.append(checkbox, `Create loop ${index + 1}`);
            const seamBadge = document.createElement('span');
            seamBadge.className = 'badge badge-xs badge-outline font-mono';
            seamBadge.dataset.seamBadge = String(index);
            seamBadge.textContent = seamSummaryText(slice.seamSettings);
            header.append(label, seamBadge);

            const play = document.createElement('button');
            play.type = 'button';
            play.className = 'btn btn-outline btn-sm w-full h-auto text-left';
            play.textContent = `Audition loop ${index + 1}`;
            play.setAttribute('aria-pressed', index === selected);
            play.addEventListener('click', () => selectCandidate(index));
            const description = document.createElement('p');
            description.textContent = candidateLabel(slice, index);
            const previewSvg = document.createElementNS(svgNS, 'svg');
            previewSvg.setAttribute('viewBox', '0 0 360 88');
            previewSvg.setAttribute('class', 'w-full border border-base-300 rounded-box bg-base-100 cursor-pointer');
            previewSvg.setAttribute('role', 'img');
            previewSvg.setAttribute('aria-label', `Loop ${index + 1} waveform with seam centered`);
            previewSvg.dataset.loopPreview = String(index);
            previewSvg.addEventListener('click', () => selectCandidate(index));
            renderLoopPreview(previewSvg, slice, index);
            card.append(header, description, previewSvg, play);
            if (!slice.edited && slice.metadata?.issues?.length) {
                const issues = document.createElement('p');
                issues.className = 'text-xs text-warning';
                issues.textContent = slice.metadata.issues.join('; ');
                card.append(issues);
            }
            list.append(card);
        });
    }

    function selectCandidate(index) {
        selected = index;
        const slice = slices[index];
        slice.seamSettings ||= defaultSeamSettings();
        $('loop-editor').hidden = false;
        $('selected-loop-heading').textContent = `Loop ${index + 1}`;
        $('per-loop-seam-badge').textContent = `Seam settings for Loop ${index + 1} only`;
        $('loop-start').value = slice.start_time.toFixed(6);
        $('loop-end').value = slice.end_time.toFixed(6);
        abEnabled = false;
        abActiveSlot = 'B';
        pinnedA = null;
        seamFocusMode = false;
        const focusBtn = $('seam-focus-loop');
        if (focusBtn) {
            focusBtn.setAttribute('aria-pressed', 'false');
            focusBtn.classList.remove('btn-primary');
            focusBtn.classList.add('btn-outline');
        }
        syncSeamControlsFromSlice(slice);
        renderScoreBreakdown(slice);
        updateAbUi();
        drawList();
        updateMode();
        fitSelected();
        audition();
    }

    function updateSelectedSeam(mutator) {
        if (selected < 0) return;
        const slice = slices[selected];
        slice.seamSettings ||= defaultSeamSettings();
        mutator(slice.seamSettings);
        slice.asset = null;
        slice.renderedWaveform = null;
        slice.seamDataCache = {};
        syncSeamControlsFromSlice(slice);
        const badge = list.querySelector(`[data-seam-badge="${selected}"]`);
        if (badge) badge.textContent = seamSummaryText(slice.seamSettings);
        stop();
        clearRenderedView();
        clearTimeout(editTimer);
        editTimer = setTimeout(() => audition(), 250);
    }

    function editBoundary(boundary, value, replay = true) {
        if (selected < 0 || !Number.isFinite(value)) return;
        const slice = slices[selected];
        if (boundary === 'start') value = Math.max(0, Math.min(value, slice.end_time - 0.02));
        else value = Math.min(overview.duration, Math.max(value, slice.start_time + 0.02));
        if (Math.abs(value - slice[`${boundary}_time`]) < 1e-6) return;
        slice[`${boundary}_time`] = value;
        const plannedStart = slice.planned_start_time ?? slice.start_time;
        const plannedEnd = slice.planned_end_time ?? slice.end_time;
        if (Math.abs(slice.start_time - plannedStart) < 1e-6 && Math.abs(slice.end_time - plannedEnd) < 1e-6) {
            slice.start_time = plannedStart;
            slice.end_time = plannedEnd;
            slice.edited = false;
        } else {
            slice.edited = true;
        }
        slice.asset = null;
        slice.rawAsset = null;
        slice.rawBuffer = null;
        slice.renderedWaveform = null;
        slice.seamDataCache = {};
        stop();
        clearRenderedView();
        $('loop-start').value = slice.start_time.toFixed(6);
        $('loop-end').value = slice.end_time.toFixed(6);
        $('render-details').textContent = 'Boundaries changed. Rendering the updated production loop.';
        renderScoreBreakdown(slice);
        draw();
        drawList();
        clearTimeout(editTimer);
        if (replay) editTimer = setTimeout(() => audition(), 300);
    }

    function updateMode() {
        const guided = mode.value === 'guided';
        $('guided-loop-controls').hidden = !guided;
        $('guided-loop-controls').querySelectorAll('input, select, button').forEach(el => {
            el.disabled = section.hidden || !guided;
        });
        section.querySelectorAll('.advanced-params input, .advanced-params select, .advanced-params textarea').forEach(el => {
            el.disabled = section.hidden || guided;
        });
        section.querySelector('.advanced-params').open = !guided;
        const disableGuidedSeam = !guided || section.hidden;
        GRANULAR_SEAM_IDS.forEach(id => {
            const el = $(id);
            if (!el) return;
            if (id === 'loop-seam-search-ms') {
                const nudgeMode = selected >= 0 ? slices[selected]?.seamSettings?.seam_nudge_mode : $('loop-seam-nudge-mode')?.value;
                el.disabled = disableGuidedSeam || nudgeMode === 'off';
            } else {
                el.disabled = disableGuidedSeam;
            }
        });
        preview.disabled = !overview || overview.silent || busy || section.hidden;
        if (previewFragmentsWrap && previewFragments) {
            const showFragments = guided && Boolean(planToken) && !section.hidden;
            previewFragmentsWrap.hidden = !showFragments;
            previewFragments.disabled = !showFragments || busy || !overview || overview.silent;
        }
        bench.querySelectorAll('[aria-label="Timeline navigation"] button').forEach(button => {
            button.disabled = !overview;
        });
        $('zoom-selection').disabled = !overview || selected < 0;
        submit.textContent = !section.hidden && (guided || slices.length) ? 'Create selected loops for review' : 'Run Workflow';
    }

    function invalidate() {
        revision += 1;
        renderRevision += 1;
        slices = [];
        planToken = null;
        selected = -1;
        abEnabled = false;
        abActiveSlot = 'B';
        pinnedA = null;
        clearTimeout(editTimer);
        stop();
        audio.pause();
        $('loop-editor').hidden = true;
        list.replaceChildren();
        status.textContent = 'Search settings changed. Find loops again to update the plan.';
        draw();
        updateMode();
    }

    function renderSettingsChanged() {
        renderRevision += 1;
        slices.forEach(slice => {
            slice.asset = null;
            slice.renderedWaveform = null;
            slice.seamDataCache = {};
        });
        stop();
        clearRenderedView();
        if (slices.length) drawList();
        if (selected >= 0) {
            clearTimeout(editTimer);
            editTimer = setTimeout(() => audition(), 300);
        }
    }

    form.addEventListener('input', event => {
        const target = event.target;
        if (target.id === 'toggle-raw-overlay' || target.id === 'allow_marginal_stretch') return;
        if (GRANULAR_SEAM_IDS.has(target.id)) {
            if (target.id === 'loop-seam') {
                const presetName = target.value;
                if (SEAM_PRESETS[presetName]) {
                    updateSelectedSeam(s => Object.assign(s, SEAM_PRESETS[presetName]));
                } else {
                    updateSelectedSeam(s => { s.preset = 'custom'; });
                }
            } else if (target.id === 'loop-crossfade-ms') {
                updateSelectedSeam(s => {
                    s.preset = 'custom';
                    s.crossfade_ms = Math.max(0, Number(target.value) || 0);
                });
            } else if (target.id === 'loop-crossfade-curve') {
                updateSelectedSeam(s => {
                    s.preset = 'custom';
                    s.crossfade_curve = target.value;
                });
            } else if (target.id === 'loop-crossfade-mode') {
                updateSelectedSeam(s => {
                    s.preset = 'custom';
                    s.crossfade_mode = target.value;
                });
            } else if (target.id === 'loop-seam-nudge-mode') {
                updateSelectedSeam(s => {
                    s.preset = 'custom';
                    s.seam_nudge_mode = target.value;
                    if (target.value !== 'off' && s.seam_search_ms <= 0) s.seam_search_ms = 10.0;
                });
            } else if (target.id === 'loop-seam-search-ms') {
                updateSelectedSeam(s => {
                    s.preset = 'custom';
                    s.seam_search_ms = Math.max(0, Math.min(50, Number(target.value) || 0));
                });
            }
            return;
        }
        if (target.name?.startsWith('param_4_')) {
            renderSettingsChanged();
            return;
        }
        if (target.id === 'loop_bpm') {
            updateSourceSummary();
            invalidate();
            return;
        }
        if (target.closest('#guided-loop-controls, .advanced-params') || target === mode) {
            if (target === mode || target.name === 'param_2_loop_detection.silence_top_db') updateRegions();
            invalidate();
        }
    });

    form.addEventListener('change', updateMode);
    $('workflow_name').addEventListener('change', invalidate);
    audio.addEventListener('play', stop);

    // Quick crossfade pills
    bench.querySelectorAll('[data-xfade-ms]').forEach(btn => {
        btn.addEventListener('click', () => {
            const ms = Number(btn.dataset.xfadeMs);
            updateSelectedSeam(s => {
                s.preset = 'custom';
                s.crossfade_ms = ms;
            });
        });
    });
    bench.querySelectorAll('[data-xfade-beats]').forEach(btn => {
        btn.addEventListener('click', () => {
            const beats = Number(btn.dataset.xfadeBeats);
            const ms = Math.min(250, Math.round(beats * (60000 / effectiveBpm()) * 2) / 2);
            updateSelectedSeam(s => {
                s.preset = 'custom';
                s.crossfade_ms = ms;
            });
        });
    });

    // Apply seam to all loops
    $('apply-seam-all')?.addEventListener('click', () => {
        if (selected < 0) return;
        const sourceSeam = { ...(slices[selected].seamSettings || defaultSeamSettings()) };
        slices.forEach((slice, idx) => {
            if (idx === selected) return;
            slice.seamSettings = { ...sourceSeam };
            slice.asset = null;
            slice.renderedWaveform = null;
            slice.seamDataCache = {};
        });
        drawList();
        status.textContent = `Applied Loop ${selected + 1} seam settings (${seamSummaryText(sourceSeam)}) to all ${slices.length} loops.`;
    });

    // BPM quick buttons
    $('bpm-half')?.addEventListener('click', () => {
        const next = Math.max(20, Math.round(effectiveBpm() * 0.5 * 100) / 100);
        $('loop_bpm').value = String(next);
        updateSourceSummary();
        invalidate();
    });
    $('bpm-double')?.addEventListener('click', () => {
        const next = Math.min(300, Math.round(effectiveBpm() * 2 * 100) / 100);
        $('loop_bpm').value = String(next);
        updateSourceSummary();
        invalidate();
    });
    $('bpm-reset')?.addEventListener('click', () => {
        if (!overview) return;
        $('loop_bpm').value = String(overview.bpm);
        updateSourceSummary();
        invalidate();
    });

    // Transport buttons
    $('play-loop').addEventListener('click', () => audition(false));
    $('hear-seam').addEventListener('click', () => audition(true));
    $('stop-loop').addEventListener('click', stop);
    $('seam-focus-loop')?.addEventListener('click', () => {
        seamFocusMode = !seamFocusMode;
        const btn = $('seam-focus-loop');
        btn.setAttribute('aria-pressed', String(seamFocusMode));
        btn.classList.toggle('btn-primary', seamFocusMode);
        btn.classList.toggle('btn-outline', !seamFocusMode);
        if (currentBuffer && context) {
            startPlayback(currentBuffer, 0, abEnabled ? pinnedA?.buffer || slices[selected]?.rawBuffer : null);
        }
    });

    // Phase-locked A/B compare
    $('ab-pin')?.addEventListener('click', () => {
        if (selected < 0 || !currentBuffer) return;
        const slice = slices[selected];
        pinnedA = {
            buffer: currentBuffer,
            label: seamSummaryText(slice.seamSettings),
            token: currentAsset?.token || null,
        };
        abEnabled = true;
        abActiveSlot = 'B';
        updateAbUi();
        status.textContent = `Pinned Loop ${selected + 1} (${pinnedA.label}) as A. Adjust seam controls to compare B against A.`;
    });

    $('ab-compare')?.addEventListener('click', async () => {
        if (selected < 0 || !currentBuffer) return;
        const slice = slices[selected];
        try {
            context ||= new AudioContext({ sampleRate: 44100 });
            await context.resume();
            if (!abEnabled) {
                transport.textContent = 'Preparing A/B comparison…';
                const bufferA = await ensureBufferA(slice);
                abEnabled = true;
                abActiveSlot = 'A';
                const latency = (context.outputLatency || context.baseLatency || 0);
                const phase = playing ? (Math.max(0, context.currentTime - startedAt - latency) + playingOffset) % playingDuration : 0;
                startPlayback(currentBuffer, phase, bufferA);
            } else {
                abActiveSlot = abActiveSlot === 'A' ? 'B' : 'A';
                if (gainA && gainB) {
                    const now = context.currentTime;
                    gainA.gain.cancelScheduledValues(now);
                    gainB.gain.cancelScheduledValues(now);
                    gainA.gain.setValueAtTime(gainA.gain.value, now);
                    gainB.gain.setValueAtTime(gainB.gain.value, now);
                    gainA.gain.linearRampToValueAtTime(abActiveSlot === 'A' ? 1.0 : 0.0, now + 0.005);
                    gainB.gain.linearRampToValueAtTime(abActiveSlot === 'B' ? 1.0 : 0.0, now + 0.005);
                }
                updateAbUi();
            }
        } catch (error) {
            status.textContent = error.message;
        }
    });

    // Full-loop waveform view toggle & click-to-seek
    $('loop-view-centered')?.addEventListener('click', () => {
        loopViewMode = 'centered';
        $('loop-view-centered').classList.add('btn-primary');
        $('loop-view-centered').classList.remove('btn-outline');
        $('loop-view-centered').setAttribute('aria-pressed', 'true');
        $('loop-view-linear').classList.remove('btn-primary');
        $('loop-view-linear').classList.add('btn-outline');
        $('loop-view-linear').setAttribute('aria-pressed', 'false');
        if (currentBuffer) renderFullLoopWaveform(currentBuffer, currentSeamData?.seam_diagnostics || currentAsset?.metadata?.seam_diagnostics);
    });
    $('loop-view-linear')?.addEventListener('click', () => {
        loopViewMode = 'linear';
        $('loop-view-linear').classList.add('btn-primary');
        $('loop-view-linear').classList.remove('btn-outline');
        $('loop-view-linear').setAttribute('aria-pressed', 'true');
        $('loop-view-centered').classList.remove('btn-primary');
        $('loop-view-centered').classList.add('btn-outline');
        $('loop-view-centered').setAttribute('aria-pressed', 'false');
        if (currentBuffer) renderFullLoopWaveform(currentBuffer, currentSeamData?.seam_diagnostics || currentAsset?.metadata?.seam_diagnostics);
    });
    $('full-loop-waveform')?.addEventListener('click', event => {
        if (!currentBuffer) return;
        const svg = $('full-loop-waveform');
        const rect = svg.getBoundingClientRect();
        if (!rect.width) return;
        const frac = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
        const dur = currentBuffer.duration;
        const target = loopViewMode === 'centered' ? ((frac + 0.5) % 1) * dur : frac * dur;
        seekLoop(target);
    });

    // Seam magnifier zoom buttons & raw overlay toggle
    bench.querySelectorAll('[data-seam-zoom]').forEach(btn => {
        btn.addEventListener('click', async () => {
            seamZoomMs = Number(btn.dataset.seamZoom);
            bench.querySelectorAll('[data-seam-zoom]').forEach(b => {
                const active = b === btn;
                b.classList.toggle('btn-primary', active);
                b.classList.toggle('btn-outline', !active);
            });
            if (selected >= 0 && currentAsset && currentBuffer) {
                const ms = await fetchAndDrawSeam(slices[selected], currentAsset, currentBuffer);
                const meta = currentAsset.metadata;
                const renderedBars = (meta.duration * effectiveBpm() / 240).toFixed(2);
                $('render-details').textContent = `Actual rendered loop: ${seconds(meta.duration)} (${renderedBars} bars) · ${meta.sample_rate} Hz · ${meta.bit_depth} bit WAV. Source after seam alignment: ${seconds(meta.source_start_time)}–${seconds(meta.source_end_time)}. Magnifier shows ±${ms.toFixed(1)} ms across the repeat boundary.`;
            }
        });
    });
    $('toggle-raw-overlay')?.addEventListener('change', () => {
        if (currentBuffer) drawSeamSvg(currentSeamData, currentBuffer);
    });

    // Keyboard shortcuts (ignored while typing in form fields)
    document.addEventListener('keydown', event => {
        const tag = document.activeElement?.tagName;
        if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || document.activeElement?.isContentEditable) return;
        if (selected < 0 || section.hidden || $('loop-editor').hidden) return;
        if (event.code === 'Space') {
            event.preventDefault();
            if (playing) stop();
            else audition(false);
        } else if (event.key === 's' || event.key === 'S') {
            event.preventDefault();
            audition(true);
        } else if (event.key === 'l' || event.key === 'L') {
            event.preventDefault();
            $('seam-focus-loop')?.click();
        } else if (event.key === 'c' || event.key === 'C') {
            event.preventDefault();
            $('ab-compare')?.click();
        }
    });

    $('loop-start').addEventListener('change', event => editBoundary('start', Number(event.target.value)));
    $('loop-end').addEventListener('change', event => editBoundary('end', Number(event.target.value)));
    $('zoom-selection').addEventListener('click', fitSelected);
    $('zoom-all').addEventListener('click', () => setWindow(0, overview.duration));
    $('zoom-in').addEventListener('click', () => {
        const center = (viewStart + viewEnd) / 2;
        const span = (viewEnd - viewStart) / 4;
        setWindow(center - span, center + span);
    });
    $('zoom-out').addEventListener('click', () => {
        const center = (viewStart + viewEnd) / 2;
        const span = viewEnd - viewStart;
        setWindow(center - span, center + span);
    });
    $('pan-left').addEventListener('click', () => {
        const span = viewEnd - viewStart;
        setWindow(viewStart - span / 2, viewEnd - span / 2);
    });
    $('pan-right').addEventListener('click', () => {
        const span = viewEnd - viewStart;
        setWindow(viewStart + span / 2, viewEnd + span / 2);
    });

    const pointerTime = event =>
        viewStart + Math.max(0, Math.min(1, (event.clientX - waveform.getBoundingClientRect().left) / waveform.getBoundingClientRect().width)) * (viewEnd - viewStart);
    waveform.addEventListener('pointerdown', event => {
        if (event.target.dataset.boundary) {
            event.preventDefault();
            drag = event.target.dataset.boundary;
            waveform.setPointerCapture(event.pointerId);
        }
    });
    waveform.addEventListener('pointermove', event => {
        if (drag) editBoundary(drag, pointerTime(event), false);
    });
    waveform.addEventListener('pointerup', event => {
        if (drag) {
            editBoundary(drag, pointerTime(event));
            drag = null;
            waveform.releasePointerCapture(event.pointerId);
            return;
        }
        if (event.target.dataset.candidate !== undefined) selectCandidate(Number(event.target.dataset.candidate));
        else if (overview) {
            audio.currentTime = pointerTime(event);
            status.textContent = `Source cued at ${seconds(audio.currentTime)}. Open original source playback to listen outside the selected loop.`;
        }
    });
    waveform.addEventListener('pointercancel', () => { drag = null; });
    waveform.addEventListener('keydown', event => {
        const boundary = event.target.dataset.boundary;
        if (!boundary || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
        event.preventDefault();
        editBoundary(boundary, slices[selected][`${boundary}_time`] + (event.key === 'ArrowLeft' ? -1 : 1) * (event.shiftKey ? 0.1 : 0.001));
        waveform.querySelector(`[data-boundary="${boundary}"]`)?.focus({ preventScroll: true });
    });

    preview.addEventListener('click', async () => {
        if (!form.reportValidity()) return;
        invalidate();
        const request = revision;
        busy = true;
        updateMode();
        status.textContent = 'Searching active passages for musical loops…';
        try {
            const result = await json(await fetch(bench.dataset.planUrl, { method: 'POST', body: new FormData(form) }));
            if (request !== revision) return;
            slices = result.slices.map(slice => ({
                ...slice,
                included: true,
                planned_start_time: slice.start_time,
                planned_end_time: slice.end_time,
                seamSettings: defaultSeamSettings(),
                seamDataCache: {},
            }));
            planToken = result.plan_token;
            drawList();
            draw();
            status.textContent = slices.length
                ? `${slices.length} loops found. Select one to hear its processed repeat, edit its boundaries or per-loop seam settings, and choose loops to create.`
                : 'No loops found. Try Explore, include softer material, or allow shorter loops.';
        } catch (error) {
            if (request === revision) status.textContent = error.message;
        } finally {
            busy = false;
            updateMode();
        }
    });

    if (previewFragments) {
        previewFragments.addEventListener('click', async () => {
            if (!form.reportValidity() || !planToken) return;
            const request = revision;
            busy = true;
            updateMode();
            status.textContent = 'Searching remaining passages for fractional-repeat loops…';
            try {
                const body = new FormData(form);
                body.set('plan_token', planToken);
                const result = await json(await fetch(bench.dataset.fragmentsUrl, { method: 'POST', body }));
                if (request !== revision) return;
                planToken = result.plan_token;
                const incoming = (result.fragments || []).map(slice => ({
                    ...slice,
                    included: true,
                    planned_start_time: slice.start_time,
                    planned_end_time: slice.end_time,
                    seamSettings: defaultSeamSettings(),
                    seamDataCache: {},
                }));
                slices = slices.concat(incoming);
                drawList();
                draw();
                status.textContent = incoming.length
                    ? `Added ${incoming.length} fractional-repeat loop${incoming.length === 1 ? '' : 's'} outside pass-1 perfect loops.`
                    : 'No additional fractional-repeat loops found outside pass-1 perfect loops.';
            } catch (error) {
                if (request === revision) status.textContent = error.message;
            } finally {
                busy = false;
                updateMode();
            }
        });
    }

    form.addEventListener('submit', async event => {
        if (section.hidden || (mode.value === 'advanced' && !slices.length)) return;
        event.preventDefault();
        if (exporting) return;
        const chosen = slices.filter(slice => slice.included !== false);
        if (!chosen.length) {
            status.textContent = 'Find loops and select at least one to create.';
            return;
        }
        exporting = true;
        bench.inert = true;
        submit.disabled = true;
        stop();
        try {
            status.textContent = 'Preparing selected production files…';
            const body = new FormData();
            for (const slice of chosen) body.append('tokens', (await rendered(slice)).token);
            const result = await json(await fetch(bench.dataset.acceptUrl, { method: 'POST', body }));
            window.location.assign(result.redirect_url);
        } catch (error) {
            status.textContent = error.message;
        } finally {
            exporting = false;
            bench.inert = false;
            submit.disabled = false;
        }
    });

    window.addEventListener('pagehide', () => { stop(); context?.close(); });
    updateMode();
    animate();
    fetch(bench.dataset.overviewUrl).then(json).then(result => {
        overview = result;
        viewEnd = result.duration;
        if ($('loop_bpm')) $('loop_bpm').value = String(result.bpm);
        if ($('bpm-snap-note')) {
            if (result.tempo_fallback) $('bpm-snap-note').textContent = 'Fallback tempo — adjust if known';
            else if (result.bpm_snapped) $('bpm-snap-note').textContent = `Snapped to integer from ${result.raw_bpm.toFixed(2)} BPM`;
            else $('bpm-snap-note').textContent = `Estimated ${result.bpm.toFixed(1)} BPM`;
        }
        updateSourceSummary();
        status.textContent = result.silent
            ? 'No audible material detected; loop search is disabled for this source.'
            : 'Quiet gaps have been identified automatically. Find loops to start listening and editing.';
        draw();
        updateMode();
    }).catch(error => {
        $('source-summary').textContent = error.message;
        status.textContent = 'Source analysis failed. Check that the source audio is readable.';
    });
});
