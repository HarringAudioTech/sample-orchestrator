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
    const WS = window.SampleWaveSurfer;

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
        seam_strategy: 'manual',
        crossfade_ms: 0.0,
        crossfade_curve: 'smoothstep',
        crossfade_mode: 'auto',
        seam_nudge_mode: 'off',
        seam_search_ms: 0.0,
    });

    const SEAM_PRESETS = {
        auto: {
            preset: 'auto',
            seam_strategy: 'auto',
            crossfade_ms: 0.0,
            crossfade_curve: 'smoothstep',
            crossfade_mode: 'auto',
            seam_nudge_mode: 'zero_crossing',
            seam_search_ms: 15.0,
        },
        natural: {
            preset: 'natural',
            seam_strategy: 'manual',
            crossfade_ms: 0.0,
            crossfade_curve: 'smoothstep',
            crossfade_mode: 'auto',
            seam_nudge_mode: 'zero_crossing',
            seam_search_ms: 15.0,
        },
        smooth: {
            preset: 'smooth',
            seam_strategy: 'manual',
            crossfade_ms: 10.0,
            crossfade_curve: 'smoothstep',
            crossfade_mode: 'auto',
            seam_nudge_mode: 'zero_crossing',
            seam_search_ms: 15.0,
        },
        soft: {
            preset: 'soft',
            seam_strategy: 'manual',
            crossfade_ms: 30.0,
            crossfade_curve: 'smoothstep',
            crossfade_mode: 'auto',
            seam_nudge_mode: 'zero_crossing',
            seam_search_ms: 15.0,
        },
    };

    const GRANULAR_SEAM_IDS = new Set([
        'loop-seam',
        'loop-crossfade-ms',
        'loop-crossfade-curve',
        'loop-crossfade-mode',
    ]);

    const defaultSeamSettings = () => ({ ...SEAM_PRESETS.auto });
    const seamSignature = s =>
        `${s.seam_strategy || 'auto'}:${s.crossfade_ms}:${s.crossfade_curve}:${s.crossfade_mode}:${s.seam_nudge_mode}:${s.seam_search_ms}`;

    function seamSummaryText(s, diag = null, defaultMetaSeam = null) {
        if (!s) return '';
        const effectiveDiag = diag || (defaultMetaSeam?.seam_strategy_used ? {
            seam_strategy_used: defaultMetaSeam.seam_strategy_used,
            crossfade_ms_actual: defaultMetaSeam.loop_crossfade_ms,
            crossfade_mode_used: defaultMetaSeam.crossfade_mode,
        } : null);
        if ((s.preset || 'auto') === 'auto' || s.seam_strategy === 'auto') {
            if (effectiveDiag && effectiveDiag.seam_strategy_used) {
                if (effectiveDiag.seam_strategy_used === 'natural_zero_crossing') {
                    return 'Auto → Natural 0ms';
                }
                if (effectiveDiag.seam_strategy_used === 'unclean_fallback') {
                    return 'Auto · rough seam';
                }
                const xf = Number(effectiveDiag.crossfade_ms_actual) || 0;
                const mode = effectiveDiag.crossfade_mode_used || 'auto';
                return `Auto → ${xf.toFixed(xf % 1 === 0 ? 0 : 1)}ms ${mode}`;
            }
            return 'Auto (Natural first)';
        }
        const xfade = Number(s.crossfade_ms) || 0;
        if (xfade <= 0) return 'Natural · 0ms';
        return `${xfade.toFixed(xfade % 1 === 0 ? 0 : 1)}ms · ${s.crossfade_curve} · ${s.crossfade_mode}`;
    }

    let overview, context;
    let sourceTimeline = null;
    let loopWaveform = null;
    let seamMagnifier = null;
    const cardWaveSurfers = new Map();
    let cardObserver = null;
    let syncingRegions = false;
    let playing = null;
    let playingA = null;
    let gainB = null;
    let gainA = null;
    let slices = [];
    let groupView = true;
    let selected = -1;
    const hasClusterVariants = () => slices.some(slice => slice.metadata?.cluster_role === 'variant');
    let revision = 0;
    let playbackRevision = 0;
    let renderRevision = 0;
    let seamDataRevision = 0;
    let planToken = null;
    let busy = false;
    let exporting = false;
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
        if (seamMagnifier) { seamMagnifier.destroy(); seamMagnifier = null; }
        if (loopWaveform) { loopWaveform.destroy(); loopWaveform = null; }
        $('rendered-seam')?.replaceChildren();
        $('full-loop-waveform')?.replaceChildren();
        $('seam-diagnostics')?.replaceChildren();
        $('loop-progress').value = 0;
        $('render-details').textContent = 'Waiting for the updated production render.';
        currentBuffer = null;
        currentSeamData = null;
        currentAsset = null;
        delete transport.dataset.renderToken;
        delete transport.dataset.renderedDuration;
    }

    function destroyCardWaveSurfers() {
        if (cardObserver) {
            cardObserver.disconnect();
            cardObserver = null;
        }
        cardWaveSurfers.forEach(instance => instance.destroy());
        cardWaveSurfers.clear();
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

    function renderBpmCandidates() {
        const wrap = $('bpm-candidates');
        if (!wrap) return;
        wrap.replaceChildren();
        const candidates = overview?.tempo_candidates || [];
        if (candidates.length <= 1) return;
        const current = effectiveBpm();
        const lbl = document.createElement('span');
        lbl.className = 'text-xs text-base-content/60 mr-1';
        lbl.textContent = 'Alt tempos:';
        wrap.append(lbl);
        candidates.forEach(item => {
            const val = Number(item.bpm);
            if (!Number.isFinite(val) || val <= 0) return;
            const btn = document.createElement('button');
            btn.type = 'button';
            const active = Math.abs(current - val) < 0.25;
            btn.className = `btn btn-xs font-mono ${active ? 'btn-primary' : 'btn-outline'}`;
            btn.dataset.bpmCandidate = String(val);
            btn.textContent = `${val % 1 === 0 ? val.toFixed(0) : val.toFixed(1)}`;
            btn.addEventListener('click', () => {
                if ($('loop_bpm')) $('loop_bpm').value = String(val);
                updateSourceSummary();
                renderBpmCandidates();
                invalidate();
            });
            wrap.append(btn);
        });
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
            loopWaveform?.setPhase(phase);
            seamMagnifier?.setLoopPhase(phase, playingDuration);
        }
        requestAnimationFrame(animate);
    }

    function activeRegions() {
        if (!overview) return [];
        if (mode.value === 'guided') return overview.silent ? [] : [[0, overview.duration]];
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

    function updateTimelineWindowLabel() {
        if (!overview) return;
        const win = sourceTimeline ? sourceTimeline.getVisibleWindow() : { start: 0, end: overview.duration };
        $('timeline-window').textContent = `Showing ${seconds(win.start)}–${seconds(win.end)} of ${seconds(overview.duration)}`;
    }

    function updateBoundarySliders() {
        const wrap = $('source-boundary-sliders');
        const hStart = $('handle-loop-start');
        const hEnd = $('handle-loop-end');
        if (!wrap || !hStart || !hEnd) return;
        if (!overview || selected < 0 || !slices[selected]) {
            wrap.hidden = true;
            return;
        }
        const slice = slices[selected];
        wrap.hidden = false;
        hStart.setAttribute('aria-valuemax', overview.duration.toFixed(6));
        hStart.setAttribute('aria-valuenow', slice.start_time.toFixed(6));
        hStart.setAttribute('aria-valuetext', seconds(slice.start_time));
        hStart.textContent = `Start: ${seconds(slice.start_time)}`;
        hEnd.setAttribute('aria-valuemax', overview.duration.toFixed(6));
        hEnd.setAttribute('aria-valuenow', slice.end_time.toFixed(6));
        hEnd.setAttribute('aria-valuetext', seconds(slice.end_time));
        hEnd.textContent = `End: ${seconds(slice.end_time)}`;
    }

    function updateRegionSummary() {
        if (!overview) return;
        let cursor = 0;
        let excluded = 0;
        activeRegions().forEach(([start, end]) => {
            if (start > cursor) excluded += start - cursor;
            cursor = end;
        });
        if (cursor < overview.duration) excluded += overview.duration - cursor;
        $('region-summary').textContent = overview.silent
            ? 'No audible material detected. Choose another source recording.'
            : mode.value === 'guided'
                ? 'Searching full recording (silence splitting happens during passage chunking).'
                : !advancedRegions
                    ? 'Updating quiet-passage analysis…'
                    : `${seconds(excluded)} of quiet gaps excluded automatically · ${activeRegions().length} active passages`;
    }

    function draw() {
        if (!overview) return;
        updateRegionSummary();
        updateBoundarySliders();
        updateTimelineWindowLabel();
        if (!sourceTimeline) return;
        syncingRegions = true;
        try {
            sourceTimeline.regions.clearRegions();
            let cursor = 0;
            let exIdx = 0;
            activeRegions().forEach(([start, end]) => {
                if (start > cursor) {
                    sourceTimeline.regions.addRegion({
                        id: `excluded-${exIdx++}`,
                        start: cursor,
                        end: start,
                        color: 'rgba(100, 116, 139, 0.24)',
                        drag: false,
                        resize: false,
                    });
                }
                cursor = end;
            });
            if (cursor < overview.duration) {
                sourceTimeline.regions.addRegion({
                    id: `excluded-${exIdx++}`,
                    start: cursor,
                    end: overview.duration,
                    color: 'rgba(100, 116, 139, 0.24)',
                    drag: false,
                    resize: false,
                });
            }
            const showOnlyLeads = groupView && hasClusterVariants();
            slices.forEach((slice, index) => {
                const isSelected = index === selected;
                if (showOnlyLeads && !isSelected && slice.metadata?.cluster_role === 'variant') return;
                sourceTimeline.regions.addRegion({
                    id: `candidate-${index}`,
                    start: slice.start_time,
                    end: slice.end_time,
                    color: isSelected ? 'rgba(4, 120, 87, 0.28)' : 'rgba(15, 118, 110, 0.14)',
                    drag: isSelected,
                    resize: isSelected,
                    minLength: 0.02,
                });
            });
        } finally {
            syncingRegions = false;
        }
    }

    function fitSelected() {
        if (selected < 0 || !sourceTimeline || !overview) return;
        const slice = slices[selected];
        const padding = (slice.end_time - slice.start_time) * 0.15;
        sourceTimeline.fitRange(slice.start_time - padding, slice.end_time + padding);
        updateTimelineWindowLabel();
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
        const container = $('full-loop-waveform');
        if (!container || !buffer) return;
        if (loopWaveform) { loopWaveform.destroy(); loopWaveform = null; }
        container.replaceChildren();
        loopWaveform = WS.createLoopWaveform({
            container,
            samples: buffer.getChannelData(0),
            duration: buffer.duration,
            sr: buffer.sampleRate,
            centered: loopViewMode === 'centered',
            diag,
            bpm: effectiveBpm(),
            onSeek: seekLoop,
        });
        container.dataset.mode = loopViewMode;
        container.dataset.duration = String(buffer.duration);
        container.dataset.ready = 'true';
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
        const macroOk = diag.macro_slope_aligned !== false;
        const isClean = diag.seam_clean === true;
        const strategyLabels = {
            natural_zero_crossing: 'Natural (0 ms)',
            auto_crossfade_5ms: 'Auto crossfade (5 ms)',
            auto_crossfade_15ms: 'Auto crossfade (15 ms)',
            auto_crossfade_30ms: 'Auto crossfade (30 ms)',
            unclean_fallback: 'Unclean fallback',
            manual: 'Manual',
        };
        if (isClean) {
            const stratLabel = strategyLabels[diag.seam_strategy_used] || `${(diag.crossfade_ms_actual || 0).toFixed(0)} ms`;
            badge(`Clean · ${stratLabel}`, 'badge-success');
        } else if (diag.seam_clean === false) {
            badge('Seam issue', 'badge-error');
            (diag.seam_rejection_reasons || []).forEach(reason => {
                badge(reason, 'badge-warning');
            });
        }
        if (diag.entry_zero_crossing === true && diag.exit_zero_crossing === true && macroOk && diag.seam_clean !== false) {
            badge('Zero-crossing cut', 'badge-success');
        } else if (diag.entry_zero_crossing === false || diag.exit_zero_crossing === false) {
            const inDb = diag.entry_level_db !== undefined ? diag.entry_level_db.toFixed(0) : '?';
            const outDb = diag.exit_level_db !== undefined ? diag.exit_level_db.toFixed(0) : '?';
            if (diag.seam_clean !== false) {
                badge(`Non-zero edge (in ${inDb} dB / out ${outDb} dB) — may click on entry/exit`, 'badge-warning');
            }
        } else if (!macroOk && diag.seam_clean !== false) {
            badge('Slope kink at repeat boundary', 'badge-warning');
        }
        if (diag.raw_jump_db !== undefined && diag.rendered_jump_db !== undefined) {
            const improved = diag.rendered_jump_db <= diag.raw_jump_db - 1.0;
            badge(`Jump: ${diag.raw_jump_db.toFixed(1)} → ${diag.rendered_jump_db.toFixed(1)} dB`, improved && !hasDip && !hasSwell && isClean ? 'badge-success' : 'badge-ghost');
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
        if (diag.raw_seam_score !== undefined && diag.rendered_seam_score !== undefined) {
            badge(`Seam: ${Math.round(diag.raw_seam_score * 100)}% → ${Math.round(diag.rendered_seam_score * 100)}%`);
        }
    }

    function drawSeamView(seamData, fallbackBuffer = null) {
        const container = $('rendered-seam');
        if (!container) return 0;
        if (seamMagnifier) { seamMagnifier.destroy(); seamMagnifier = null; }
        container.replaceChildren();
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

        seamMagnifier = WS.createSeamMagnifier({
            container,
            halfMs,
            requestedZoomMs: seamZoomMs,
            sr,
            renderedTail,
            renderedHead,
            rawTail,
            rawHead,
            showRaw,
            diag,
        });
        renderDiagnosticsBadges(diag);
        return halfMs;
    }

    async function fetchAndDrawSeam(slice, asset, buffer) {
        const req = ++seamDataRevision;
        slice.seamDataCache ||= {};
        const cacheKey = `${asset.token}:${seamZoomMs}`;
        if (slice.seamDataCache[cacheKey]) {
            currentSeamData = slice.seamDataCache[cacheKey];
            const ms = drawSeamView(currentSeamData, buffer);
            renderFullLoopWaveform(buffer, currentSeamData.seam_diagnostics);
            return ms;
        }
        const fallbackMs = drawSeamView(null, buffer);
        renderFullLoopWaveform(buffer, asset.metadata?.seam_diagnostics);
        try {
            const url = `${asset.audio_url}/seam-data?half_ms=${encodeURIComponent(seamZoomMs)}`;
            const data = await json(await fetch(url));
            if (req !== seamDataRevision || slice !== slices[selected]) return fallbackMs;
            slice.seamDataCache[cacheKey] = data;
            currentSeamData = data;
            const ms = drawSeamView(data, buffer);
            renderFullLoopWaveform(buffer, data.seam_diagnostics);
            return ms;
        } catch (_) {
            return fallbackMs;
        }
    }

    function sourceSliceBins(slice) {
        const source = overview ? { start: 0, end: overview.duration, waveform: overview.waveform } : null;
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

    function renderLoopPreview(container, slice, index) {
        if (cardWaveSurfers.has(index)) {
            cardWaveSurfers.get(index).destroy();
            cardWaveSurfers.delete(index);
        }
        container.replaceChildren();
        const bins = loopPreviewBins(slice);
        const dur = Math.max(0.02, (slice.end_time - slice.start_time) || 1);
        const instance = WS.createCardPreview({
            container,
            bins,
            duration: dur,
            sourceTag: slice.renderedWaveform ? 'rendered' : 'source',
        });
        cardWaveSurfers.set(index, instance);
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
            numbers.textContent = weight > 0
                ? `${Math.round(score * 100)}% (×${Math.round(weight * 100)}% = ${(contrib * 100).toFixed(1)})`
                : `${Math.round(score * 100)}%`;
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
        const isAuto = (s.preset || 'auto') === 'auto' || s.seam_strategy === 'auto';
        const diag = slice.asset?.metadata?.seam_diagnostics || null;
        if ($('loop-seam')) $('loop-seam').value = s.preset || 'auto';
        if ($('loop-crossfade-ms')) {
            const displayMs = isAuto && diag?.crossfade_ms_actual !== undefined
                ? Number(diag.crossfade_ms_actual)
                : Number(s.crossfade_ms) || 0;
            $('loop-crossfade-ms').value = String(displayMs);
            if ($('loop-crossfade-ms-value')) {
                $('loop-crossfade-ms-value').textContent = `${displayMs.toFixed(1)} ms`;
            }
        }
        const noFade = (Number(s.crossfade_ms) || 0) <= 0;
        const disableBase = section.hidden || mode.value !== 'guided';
        if ($('loop-crossfade-curve')) {
            $('loop-crossfade-curve').value = s.crossfade_curve;
            $('loop-crossfade-curve').disabled = disableBase || isAuto || noFade;
        }
        if ($('loop-crossfade-mode')) {
            $('loop-crossfade-mode').value = s.crossfade_mode;
            $('loop-crossfade-mode').disabled = disableBase || isAuto || noFade;
        }
        if ($('loop-seam-summary')) $('loop-seam-summary').textContent = seamSummaryText(s, diag);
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
            body.set('loop_seam', seam.preset || 'auto');
            if ((seam.preset || 'auto') !== 'auto' && seam.seam_strategy !== 'auto') {
                body.set('loop_crossfade_ms', String(seam.crossfade_ms));
                body.set('loop_crossfade_curve', seam.crossfade_curve);
                body.set('loop_crossfade_mode', seam.crossfade_mode);
                body.set('loop_seam_nudge_mode', seam.seam_nudge_mode);
            }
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
            syncSeamControlsFromSlice(slice);
            const activeBadge = list.querySelector(`[data-seam-badge="${index}"]`);
            if (activeBadge) activeBadge.textContent = seamSummaryText(slice.seamSettings, asset.metadata?.seam_diagnostics);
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

    function buildCard(slice, index, variants, useLazyObserver) {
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
        seamBadge.textContent = seamSummaryText(slice.seamSettings, slice.asset?.metadata?.seam_diagnostics, slice.metadata?.default_seam_settings);
        header.append(label, seamBadge);

        const play = document.createElement('button');
        play.type = 'button';
        play.className = 'btn btn-outline btn-sm w-full h-auto text-left';
        play.textContent = `Audition loop ${index + 1}`;
        play.setAttribute('aria-pressed', index === selected);
        play.addEventListener('click', () => selectCandidate(index));
        const description = document.createElement('p');
        description.textContent = candidateLabel(slice, index);
        const previewEl = document.createElement('div');
        previewEl.className = 'w-full max-w-full overflow-hidden border border-base-300 rounded-box bg-base-100 cursor-pointer p-1 min-h-[72px]';
        previewEl.setAttribute('role', 'region');
        previewEl.setAttribute('aria-label', `Loop ${index + 1} waveform with seam centered`);
        previewEl.dataset.loopPreview = String(index);
        previewEl.addEventListener('click', () => selectCandidate(index));
        card.append(header, description, previewEl, play);
        if (!slice.edited && slice.metadata?.issues?.length) {
            const issues = document.createElement('p');
            issues.className = 'text-xs text-warning';
            issues.textContent = slice.metadata.issues.join('; ');
            card.append(issues);
        }
        if (variants && variants.length) {
            const details = document.createElement('details');
            details.className = 'border-t border-base-300/70 pt-2 mt-1';
            details.dataset.variantDrawer = String(index);
            if (variants.some(v => v.index === selected)) details.open = true;
            const summary = document.createElement('summary');
            summary.className = 'cursor-pointer text-xs font-medium text-base-content/80';
            summary.textContent = `+${variants.length} related take${variants.length === 1 ? '' : 's'} (repeats / rotations / variants)`;
            details.append(summary);
            const rowsWrap = document.createElement('div');
            rowsWrap.className = 'space-y-2 pt-2';
            variants.forEach(({ slice: vSlice, index: vIdx }) => {
                vSlice.seamSettings ||= defaultSeamSettings();
                const row = document.createElement('div');
                row.className = `flex flex-wrap items-center justify-between gap-2 rounded border p-2 text-xs ${vIdx === selected ? 'border-primary bg-primary/5' : 'border-base-300/70'}`;
                row.dataset.variantRow = String(vIdx);
                const left = document.createElement('div');
                left.className = 'flex flex-wrap items-center gap-2 min-w-0';
                const vCheck = document.createElement('input');
                vCheck.type = 'checkbox';
                vCheck.className = 'checkbox checkbox-xs';
                vCheck.checked = vSlice.included !== false;
                vCheck.setAttribute('aria-label', `Create loop ${vIdx + 1}`);
                vCheck.addEventListener('change', () => { vSlice.included = vCheck.checked; });
                const relBadge = document.createElement('span');
                relBadge.className = 'badge badge-xs badge-ghost';
                relBadge.textContent = vSlice.metadata?.relation_summary || 'Variant';
                const vInfo = document.createElement('span');
                const vBpm = effectiveBpm();
                const vBars = (vSlice.end_time - vSlice.start_time) * vBpm / 240;
                const vScore = vSlice.edited ? 'edited' : `${Math.round((vSlice.metadata?.confidence || 0) * 100)}%`;
                vInfo.className = 'font-mono text-base-content/80';
                vInfo.textContent = `#${vIdx + 1} · ${vBars.toFixed(1)}b · ${seconds(vSlice.start_time)}–${seconds(vSlice.end_time)} · ${vScore}`;
                left.append(vCheck, relBadge, vInfo);

                const right = document.createElement('div');
                right.className = 'flex items-center gap-1';
                const vSeam = document.createElement('span');
                vSeam.className = 'badge badge-xs badge-outline font-mono';
                vSeam.dataset.seamBadge = String(vIdx);
                vSeam.textContent = seamSummaryText(vSlice.seamSettings, vSlice.asset?.metadata?.seam_diagnostics, vSlice.metadata?.default_seam_settings);
                const vBtn = document.createElement('button');
                vBtn.type = 'button';
                vBtn.className = 'btn btn-xs btn-outline';
                vBtn.textContent = 'Audition';
                vBtn.setAttribute('aria-label', `Audition loop ${vIdx + 1}`);
                vBtn.setAttribute('aria-pressed', vIdx === selected);
                vBtn.addEventListener('click', () => selectCandidate(vIdx));
                right.append(vSeam, vBtn);
                row.append(left, right);
                rowsWrap.append(row);
            });
            details.append(rowsWrap);
            card.append(details);
        }
        list.append(card);
        if (index < 12 || index === selected || !useLazyObserver) {
            renderLoopPreview(previewEl, slice, index);
        } else {
            cardObserver.observe(previewEl);
        }
    }

    function drawList() {
        destroyCardWaveSurfers();
        list.replaceChildren();
        const clusterControls = $('plan-cluster-controls');
        const clusterSummary = $('plan-cluster-summary');
        const toggleBtn = $('toggle-cluster-view');
        const groupedAvailable = hasClusterVariants();
        if (clusterControls) clusterControls.hidden = !groupedAvailable;
        if (groupedAvailable) {
            const leadCount = slices.filter(s => s.metadata?.cluster_role !== 'variant').length;
            if (clusterSummary) {
                clusterSummary.textContent = `${leadCount} distinct loop famil${leadCount === 1 ? 'y' : 'ies'} · ${slices.length} total takes`;
            }
            if (toggleBtn) {
                toggleBtn.textContent = groupView ? 'Show all takes flat' : 'Group by family';
            }
        }
        const useLazyObserver = typeof IntersectionObserver !== 'undefined';
        if (useLazyObserver) {
            cardObserver = new IntersectionObserver(entries => {
                entries.forEach(entry => {
                    if (!entry.isIntersecting) return;
                    const el = entry.target;
                    const idx = Number(el.dataset.loopPreview);
                    cardObserver?.unobserve(el);
                    if (Number.isInteger(idx) && slices[idx] && !cardWaveSurfers.has(idx)) {
                        renderLoopPreview(el, slices[idx], idx);
                    }
                });
            }, { rootMargin: '200px 0px' });
        }
        if (groupView && groupedAvailable) {
            const variantsByLead = new Map();
            const leads = [];
            slices.forEach((slice, index) => {
                if (slice.metadata?.cluster_role === 'variant' && Number.isInteger(slice.metadata.lead_index) && slices[slice.metadata.lead_index]) {
                    const lIdx = slice.metadata.lead_index;
                    if (!variantsByLead.has(lIdx)) variantsByLead.set(lIdx, []);
                    variantsByLead.get(lIdx).push({ slice, index });
                } else {
                    leads.push({ slice, index });
                }
            });
            leads.forEach(({ slice, index }) => {
                buildCard(slice, index, variantsByLead.get(index) || [], useLazyObserver);
            });
        } else {
            slices.forEach((slice, index) => {
                buildCard(slice, index, [], useLazyObserver);
            });
        }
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
        draw();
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
        const activeSeam = selected >= 0 ? slices[selected]?.seamSettings : null;
        const isAuto = !activeSeam || (activeSeam.preset || 'auto') === 'auto' || activeSeam.seam_strategy === 'auto';
        const currentNoFade = (Number(activeSeam ? activeSeam.crossfade_ms : $('loop-crossfade-ms')?.value) || 0) <= 0;
        GRANULAR_SEAM_IDS.forEach(id => {
            const el = $(id);
            if (!el) return;
            if (id === 'loop-crossfade-curve' || id === 'loop-crossfade-mode') {
                el.disabled = disableGuidedSeam || isAuto || currentNoFade;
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
        const clusterControls = $('plan-cluster-controls');
        if (clusterControls) clusterControls.hidden = true;
        destroyCardWaveSurfers();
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
                    updateSelectedSeam(s => {
                        s.preset = 'custom';
                        s.seam_strategy = 'manual';
                    });
                }
            } else if (target.id === 'loop-crossfade-ms') {
                updateSelectedSeam(s => {
                    s.preset = 'custom';
                    s.seam_strategy = 'manual';
                    s.crossfade_ms = Math.max(0, Number(target.value) || 0);
                });
            } else if (target.id === 'loop-crossfade-curve') {
                updateSelectedSeam(s => {
                    s.preset = 'custom';
                    s.seam_strategy = 'manual';
                    s.crossfade_curve = target.value;
                });
            } else if (target.id === 'loop-crossfade-mode') {
                updateSelectedSeam(s => {
                    s.preset = 'custom';
                    s.seam_strategy = 'manual';
                    s.crossfade_mode = target.value;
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
            renderBpmCandidates();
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
                s.seam_strategy = 'manual';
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
                s.seam_strategy = 'manual';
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
        renderBpmCandidates();
        invalidate();
    });
    $('bpm-double')?.addEventListener('click', () => {
        const next = Math.min(300, Math.round(effectiveBpm() * 2 * 100) / 100);
        $('loop_bpm').value = String(next);
        updateSourceSummary();
        renderBpmCandidates();
        invalidate();
    });
    $('bpm-reset')?.addEventListener('click', () => {
        if (!overview) return;
        $('loop_bpm').value = String(overview.bpm);
        updateSourceSummary();
        renderBpmCandidates();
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
        if (currentBuffer) drawSeamView(currentSeamData, currentBuffer);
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
    $('zoom-all').addEventListener('click', () => {
        if (!sourceTimeline || !overview) return;
        sourceTimeline.ws.zoom(0);
        sourceTimeline.ws.setScroll(0);
        updateTimelineWindowLabel();
    });
    $('zoom-in').addEventListener('click', () => {
        if (!sourceTimeline || !overview) return;
        const win = sourceTimeline.getVisibleWindow();
        const center = (win.start + win.end) / 2;
        const span = Math.max(0.05, (win.end - win.start) / 4);
        sourceTimeline.fitRange(center - span / 2, center + span / 2);
        updateTimelineWindowLabel();
    });
    $('zoom-out').addEventListener('click', () => {
        if (!sourceTimeline || !overview) return;
        const win = sourceTimeline.getVisibleWindow();
        const center = (win.start + win.end) / 2;
        const span = Math.min(overview.duration, (win.end - win.start) * 2);
        sourceTimeline.fitRange(center - span / 2, center + span / 2);
        updateTimelineWindowLabel();
    });
    $('pan-left').addEventListener('click', () => {
        if (!sourceTimeline || !overview) return;
        const win = sourceTimeline.getVisibleWindow();
        const span = win.end - win.start;
        sourceTimeline.ws.setScrollTime(Math.max(0, win.start - span / 2));
        updateTimelineWindowLabel();
    });
    $('pan-right').addEventListener('click', () => {
        if (!sourceTimeline || !overview) return;
        const win = sourceTimeline.getVisibleWindow();
        const span = win.end - win.start;
        sourceTimeline.ws.setScrollTime(Math.min(Math.max(0, overview.duration - span), win.start + span / 2));
        updateTimelineWindowLabel();
    });

    ['handle-loop-start', 'handle-loop-end'].forEach(id => {
        const handle = $(id);
        if (!handle) return;
        handle.addEventListener('keydown', event => {
            const boundary = handle.dataset.boundary;
            if (!boundary || selected < 0 || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
            event.preventDefault();
            editBoundary(boundary, slices[selected][`${boundary}_time`] + (event.key === 'ArrowLeft' ? -1 : 1) * (event.shiftKey ? 0.1 : 0.001));
            handle.focus({ preventScroll: true });
        });
    });

    $('toggle-cluster-view')?.addEventListener('click', () => {
        groupView = !groupView;
        drawList();
        draw();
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
            groupView = true;
            slices = result.slices.map(slice => ({
                ...slice,
                included: slice.metadata?.cluster_role !== 'variant',
                planned_start_time: slice.start_time,
                planned_end_time: slice.end_time,
                seamSettings: defaultSeamSettings(),
                seamDataCache: {},
            }));
            planToken = result.plan_token;
            drawList();
            draw();
            if (slices.length) {
                const leadCount = slices.filter(s => s.metadata?.cluster_role !== 'variant').length;
                status.textContent = hasClusterVariants()
                    ? `${leadCount} loop famil${leadCount === 1 ? 'y' : 'ies'} (${slices.length} total takes). Select one to hear its processed repeat, edit its boundaries or per-loop seam settings, and choose loops to create.`
                    : `${slices.length} loops found. Select one to hear its processed repeat, edit its boundaries or per-loop seam settings, and choose loops to create.`;
            } else {
                status.textContent = 'No loops found. Try Explore, adjust BPM, or allow shorter/longer loops.';
            }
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

    window.addEventListener('pagehide', () => {
        stop();
        destroyCardWaveSurfers();
        if (seamMagnifier) { seamMagnifier.destroy(); seamMagnifier = null; }
        if (loopWaveform) { loopWaveform.destroy(); loopWaveform = null; }
        if (sourceTimeline) { sourceTimeline.destroy(); sourceTimeline = null; }
        context?.close();
    });
    updateMode();
    animate();
    fetch(bench.dataset.overviewUrl).then(json).then(result => {
        overview = result;
        if ($('loop_bpm')) $('loop_bpm').value = String(result.bpm);
        if ($('bpm-snap-note')) {
            const confPct = Math.round((Number(result.bpm_confidence) || 0) * 100);
            const gridErr = result.bpm_grid_error_ms;
            const gridDrift = result.bpm_grid_drift_ms;
            const gridParts = [];
            if (gridErr !== null && gridErr !== undefined && Number.isFinite(Number(gridErr))) {
                gridParts.push(`grid ±${Number(gridErr).toFixed(1)} ms`);
            }
            if (gridDrift !== null && gridDrift !== undefined && Number.isFinite(Number(gridDrift))) {
                gridParts.push(`drift ${Number(gridDrift).toFixed(1)} ms`);
            }
            const gridNote = gridParts.length ? ` · ${gridParts.join(', ')}` : '';
            if (result.tempo_fallback) {
                $('bpm-snap-note').textContent = 'Fallback tempo — adjust if known';
                $('bpm-snap-note').className = 'text-xs text-warning';
            } else if (result.needs_bpm_review) {
                $('bpm-snap-note').textContent = `Low tempo confidence (${confPct}%)${gridNote} — verify BPM or pick an alternate tempo`;
                $('bpm-snap-note').className = 'text-xs text-warning';
            } else if (result.bpm_snapped) {
                $('bpm-snap-note').textContent = `Snapped to integer from ${result.raw_bpm.toFixed(2)} BPM (${confPct}% confidence${gridNote})`;
                $('bpm-snap-note').className = 'text-xs text-base-content/70';
            } else {
                $('bpm-snap-note').textContent = `Estimated ${result.bpm.toFixed(1)} BPM (${confPct}% confidence${gridNote})`;
                $('bpm-snap-note').className = 'text-xs text-base-content/70';
            }
        }
        renderBpmCandidates();
        updateSourceSummary();
        status.textContent = result.silent
            ? 'No audible material detected; loop search is disabled for this source.'
            : 'Quiet gaps have been identified automatically. Find loops to start listening and editing.';
        if (sourceTimeline) { sourceTimeline.destroy(); sourceTimeline = null; }
        sourceTimeline = WS.createSourceTimeline({
            container: waveform,
            media: audio,
            height: 150,
            onReady: () => {
                draw();
                updateTimelineWindowLabel();
            },
            onZoom: updateTimelineWindowLabel,
            onScroll: updateTimelineWindowLabel,
            onInteraction: time => {
                if (overview) {
                    status.textContent = `Source cued at ${seconds(time)}. Open original source playback to listen outside the selected loop.`;
                }
            },
            onRegionClick: region => {
                const idx = Number(region.id.slice('candidate-'.length));
                if (Number.isInteger(idx) && slices[idx]) selectCandidate(idx);
            },
            onRegionUpdated: (region, side) => {
                if (syncingRegions) return;
                const idx = Number(region.id.slice('candidate-'.length));
                if (idx !== selected || !slices[idx]) return;
                if (side === 'start') {
                    editBoundary('start', region.start, true);
                } else if (side === 'end') {
                    editBoundary('end', region.end, true);
                } else {
                    const slice = slices[idx];
                    slice.start_time = Math.max(0, Math.min(region.start, overview.duration - 0.02));
                    slice.end_time = Math.min(overview.duration, Math.max(region.end, slice.start_time + 0.02));
                    slice.edited = true;
                    slice.asset = null;
                    slice.rawAsset = null;
                    slice.rawBuffer = null;
                    slice.renderedWaveform = null;
                    slice.seamDataCache = {};
                    stop();
                    clearRenderedView();
                    $('loop-start').value = slice.start_time.toFixed(6);
                    $('loop-end').value = slice.end_time.toFixed(6);
                    updateBoundarySliders();
                    renderScoreBreakdown(slice);
                    drawList();
                    clearTimeout(editTimer);
                    editTimer = setTimeout(() => audition(), 300);
                }
            },
        });
        if (result.silent) {
            sourceTimeline.ws.load('', [new Float32Array([0, 0])], Math.max(result.duration || 1, 0.01));
        } else if (result.waveform?.length) {
            const peaks = new Float32Array(result.waveform.length * 2);
            result.waveform.forEach(([lo, hi], i) => { peaks[i * 2] = lo; peaks[i * 2 + 1] = hi; });
            sourceTimeline.ws.load(audio.src, [peaks], result.duration);
        } else {
            sourceTimeline.ws.load(audio.src);
        }
        draw();
        updateMode();
    }).catch(error => {
        $('source-summary').textContent = error.message;
        status.textContent = 'Source analysis failed. Check that the source audio is readable.';
    });
});
