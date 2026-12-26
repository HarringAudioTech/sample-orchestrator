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
    let overview, windowData, context, playing;
    let slices = [];
    let selected = -1;
    let revision = 0;
    let windowRevision = 0;
    let playbackRevision = 0;
    let renderRevision = 0;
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
    const seconds = value => `${value.toFixed(3)} s`;
    const element = (tag, attrs, parent = waveform) => {
        const node = document.createElementNS(svgNS, tag);
        Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
        parent.append(node);
        return node;
    };
    async function readResponse(response) {
        if (!response.ok) {
            let message = `Request failed (${response.status})`;
            try { const body = await response.json(); if (typeof body.detail === 'string') message = body.detail; } catch (_) {}
            throw new Error(message);
        }
        return response;
    }
    const json = async response => (await readResponse(response)).json();
    function stop() {
        playbackRevision += 1;
        if (playing) { playing.stop(); playing.disconnect(); playing = null; }
        transport.dataset.looping = 'false';
        transport.textContent = 'Stopped';
    }
    function clearRenderedView() {
        $('rendered-seam').replaceChildren();
        $('loop-progress').value = 0;
        $('render-details').textContent = 'Waiting for the updated production render.';
        delete transport.dataset.renderToken;
        delete transport.dataset.renderedDuration;
    }
    function animate() {
        if (playing && context) {
            const elapsed = context.currentTime - startedAt + playingOffset;
            const phase = elapsed % playingDuration;
            $('loop-progress').value = phase / playingDuration;
            const pass = Math.floor(elapsed / playingDuration) + 1;
            transport.dataset.pass = pass;
            transport.textContent = `Loop ${selected + 1} · pass ${pass} · ${seconds(phase)} / ${seconds(playingDuration)}`;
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
            } catch (error) { if (request === regionsRevision) $('region-summary').textContent = error.message; }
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
            return element('rect', {x: Math.max(0, x(start)), y: 8, width: Math.max(1, Math.min(1200, x(end)) - Math.max(0, x(start))), height: 208, ...attrs});
        };
        let cursor = 0;
        let excluded = 0;
        activeRegions().forEach(([start, end]) => {
            if (start > cursor) { rect(cursor, start, {fill: '#64748b', 'fill-opacity': 0.22, 'data-excluded': 'true'}); excluded += start - cursor; }
            cursor = end;
        });
        if (cursor < overview.duration) { rect(cursor, overview.duration, {fill: '#64748b', 'fill-opacity': 0.22, 'data-excluded': 'true'}); excluded += overview.duration - cursor; }
        $('region-summary').textContent = overview.silent ? 'No audible material detected. Choose another source recording.' : mode.value === 'advanced' && !advancedRegions ? 'Updating quiet-passage analysis…' : `${seconds(excluded)} of quiet gaps excluded automatically · ${activeRegions().length} active passages`;
        const data = windowData || {start: 0, end: overview.duration, waveform: overview.waveform};
        const scale = Math.max(overview.peak, 1e-10);
        const y = value => 112 - value / scale * 98;
        const path = data.waveform.map(([low, high], i) => {
            const time = data.start + i / data.waveform.length * (data.end - data.start);
            return time >= viewStart && time <= viewEnd ? `M${x(time)},${y(low)}V${y(high)}` : '';
        }).join(' ');
        element('path', {d: path, stroke: '#0369a1', 'stroke-width': 1, 'pointer-events': 'none'});
        for (let i = 0; i <= 4; i++) {
            const label = element('text', {x: i * 290 + 5, y: 236, fill: 'currentColor', 'font-size': 16});
            label.textContent = seconds(viewStart + span * i / 4);
        }
        slices.forEach((slice, index) => {
            const region = rect(slice.start_time, slice.end_time, {fill: index === selected ? '#047857' : '#0f766e', 'fill-opacity': index === selected ? 0.25 : 0.1, stroke: '#047857', 'stroke-width': index === selected ? 3 : 1, 'data-candidate': index, cursor: 'pointer'});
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
                element('rect', {x: Math.min(1182, Math.max(0, x(time) - 9)), y: 4, width: 18, height: 216, fill: '#92400e', 'fill-opacity': 0.65, 'data-boundary': boundary, role: 'slider', tabindex: 0, 'aria-label': `Loop ${boundary}`, 'aria-valuemin': 0, 'aria-valuemax': overview.duration, 'aria-valuenow': time.toFixed(3), 'aria-valuetext': seconds(time), cursor: 'ew-resize'});
            }
        }
        $('timeline-window').textContent = `Showing ${seconds(viewStart)}–${seconds(viewEnd)} of ${seconds(overview.duration)}`;
        if (focusedBoundary) waveform.querySelector(`[data-boundary="${focusedBoundary}"]`)?.focus({preventScroll: true});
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
        } catch (error) { if (request === windowRevision) status.textContent = error.message; }
    }
    function fitSelected() {
        if (selected < 0) return;
        const slice = slices[selected];
        const padding = (slice.end_time - slice.start_time) * 0.15;
        setWindow(slice.start_time - padding, slice.end_time + padding);
    }
    function renderSeam(buffer) {
        const svg = $('rendered-seam');
        svg.replaceChildren();
        const samples = buffer.getChannelData(0);
        const half = Math.min(Math.floor(buffer.sampleRate * 0.1), Math.floor(samples.length / 4));
        const points = [];
        for (let i = 0; i < 800; i++) {
            const position = Math.floor((i % 400) / 399 * (half - 1));
            const value = samples[i < 400 ? samples.length - half + position : position];
            points.push(`${i},${80 - value * 68}`);
        }
        element('polyline', {points: points.join(' '), stroke: '#0369a1', fill: 'none'}, svg);
        element('line', {x1: 400, x2: 400, y1: 0, y2: 160, stroke: '#92400e', 'stroke-width': 2}, svg);
        const label = element('text', {x: 410, y: 20, fill: 'currentColor', 'font-size': 14}, svg);
        label.textContent = 'repeat boundary';
        return half / buffer.sampleRate * 1000;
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
    function sourceSliceBins(slice) {
        const source = windowData && slice.start_time >= windowData.start && slice.end_time <= windowData.end
            ? {start: windowData.start, end: windowData.end, waveform: windowData.waveform}
            : overview ? {start: 0, end: overview.duration, waveform: overview.waveform} : null;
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
        element('rect', {x: seamX, y: 4, width: 360 - seamX, height: 80, fill: '#047857', 'fill-opacity': 0.06, 'pointer-events': 'none'}, svg);
        element('line', {x1: 0, x2: 360, y1: 44, y2: 44, stroke: '#cbd5e1', 'stroke-width': 1, 'stroke-opacity': 0.6, 'pointer-events': 'none'}, svg);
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
                if (Math.abs(yLo - yHi) < 1) {
                    yHi -= 0.5;
                    yLo += 0.5;
                }
                return `M${bx},${yHi}V${yLo}`;
            }).join(' ');
            element('path', {d: path, stroke: '#0369a1', 'stroke-width': 1.25, fill: 'none', 'pointer-events': 'none'}, svg);
        }
        element('line', {x1: seamX, x2: seamX, y1: 4, y2: 84, stroke: '#92400e', 'stroke-width': 2, 'stroke-dasharray': '4 2', 'data-seam-line': 'true', 'pointer-events': 'none'}, svg);
        const leftLabel = element('text', {x: 6, y: 13, fill: 'currentColor', opacity: 0.65, 'font-size': 10, 'pointer-events': 'none'}, svg);
        leftLabel.textContent = '2nd half →';
        const seamLabel = element('text', {x: Math.min(seamX + 4, 320), y: 13, fill: '#92400e', 'font-size': 10, 'font-weight': 600, 'pointer-events': 'none'}, svg);
        seamLabel.textContent = 'seam';
        const rightLabel = element('text', {x: 354, y: 13, 'text-anchor': 'end', fill: 'currentColor', opacity: 0.65, 'font-size': 10, 'pointer-events': 'none'}, svg);
        rightLabel.textContent = '→ 1st half';
        svg.dataset.source = slice.renderedWaveform ? 'rendered' : 'source';
    }
    async function rendered(slice) {
        const signature = `${slice.start_time}:${slice.end_time}:${renderRevision}`;
        if (slice.asset?.signature === signature) return slice.asset;
        if (slice.pending?.signature === signature) return slice.pending.promise;
        const body = new FormData(form);
        body.set('start', slice.start_time);
        body.set('end', slice.end_time);
        if (planToken) { body.set('plan_token', planToken); body.set('candidate_index', slices.indexOf(slice)); }
        const promise = (async () => {
            const result = await json(await fetch(bench.dataset.auditionUrl, {method: 'POST', body}));
            if (`${slice.start_time}:${slice.end_time}:${renderRevision}` !== signature || !slices.includes(slice)) throw new Error('Settings changed; audition updated boundaries again.');
            slice.asset = {...result, signature};
            return slice.asset;
        })();
        slice.pending = {signature, promise};
        try { return await promise; }
        finally { if (slice.pending?.promise === promise) slice.pending = null; }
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
            context ||= new AudioContext({sampleRate: 44100});
            await context.resume();
            transport.textContent = 'Rendering production loop…';
            const asset = await rendered(slice);
            const response = await readResponse(await fetch(asset.audio_url));
            const buffer = await context.decodeAudioData(await response.arrayBuffer());
            if (request !== playbackRevision || index !== selected || slice !== slices[index]) return;
            playing = context.createBufferSource();
            playing.buffer = buffer;
            playing.loop = true;
            playing.loopStart = 0;
            playing.loopEnd = buffer.duration;
            playing.connect(context.destination);
            playingDuration = buffer.duration;
            playingOffset = nearSeam ? Math.max(0, buffer.duration - 0.35) : 0;
            startedAt = context.currentTime;
            playing.start(0, playingOffset);
            transport.dataset.looping = 'true';
            transport.dataset.renderToken = asset.token;
            transport.dataset.renderedDuration = buffer.duration;
            const seamMs = renderSeam(buffer).toFixed(1);
            slice.renderedWaveform = bufferBins(buffer, 240);
            const previewSvg = list.querySelector(`[data-loop-preview="${index}"]`);
            if (previewSvg) renderLoopPreview(previewSvg, slice, index);
            const meta = asset.metadata;
            const renderedBars = (meta.duration * overview.bpm / 240).toFixed(2);
            $('render-details').textContent = `Actual rendered loop: ${seconds(meta.duration)} (${renderedBars} bars) · ${meta.sample_rate} Hz · ${meta.bit_depth} bit WAV. Source after seam alignment: ${seconds(meta.source_start_time)}–${seconds(meta.source_end_time)}. The plot shows the final ${seamMs} ms followed by the first ${seamMs} ms of this exact file.`;
        } catch (error) {
            if (request === playbackRevision) { transport.textContent = error.message; transport.dataset.looping = 'false'; }
        }
    }
    function candidateLabel(slice, index) {
        const meta = slice.metadata || {};
        const isFragment = meta.source === 'fractional_repeat';
        const bars = isFragment && meta.target_duration
            ? meta.target_duration * overview.bpm / 240
            : (slice.end_time - slice.start_time) * overview.bpm / 240;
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
            const card = document.createElement('div');
            card.className = 'border border-base-300 rounded-box p-3 space-y-2';
            const label = document.createElement('label');
            label.className = 'flex items-center gap-2';
            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.className = 'checkbox checkbox-sm';
            checkbox.checked = slice.included !== false;
            checkbox.setAttribute('aria-label', `Create loop ${index + 1}`);
            checkbox.addEventListener('change', () => { slice.included = checkbox.checked; });
            label.append(checkbox, `Create loop ${index + 1}`);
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
            card.append(label, description, previewSvg, play);
            if (!slice.edited && slice.metadata?.issues?.length) {
                const issues = document.createElement('p');
                issues.textContent = slice.metadata.issues.join('; ');
                card.append(issues);
            }
            list.append(card);
        });
    }
    function selectCandidate(index) {
        selected = index;
        $('loop-editor').hidden = false;
        $('selected-loop-heading').textContent = `Loop ${index + 1}`;
        $('loop-start').value = slices[index].start_time.toFixed(6);
        $('loop-end').value = slices[index].end_time.toFixed(6);
        drawList();
        updateMode();
        fitSelected();
        audition();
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
        slice.renderedWaveform = null;
        stop();
        clearRenderedView();
        $('loop-start').value = slice.start_time.toFixed(6);
        $('loop-end').value = slice.end_time.toFixed(6);
        $('render-details').textContent = 'Boundaries changed. Rendering the updated production loop.';
        draw();
        drawList();
        clearTimeout(editTimer);
        if (replay) editTimer = setTimeout(() => audition(), 300);
    }
    function updateMode() {
        const guided = mode.value === 'guided';
        $('guided-loop-controls').hidden = !guided;
        $('guided-loop-controls').querySelectorAll('input, select').forEach(el => { el.disabled = section.hidden || !guided; });
        section.querySelectorAll('.advanced-params input, .advanced-params select, .advanced-params textarea').forEach(el => { el.disabled = section.hidden || guided; });
        section.querySelector('.advanced-params').open = !guided;
        $('loop-seam').disabled = !guided || section.hidden;
        preview.disabled = !overview || overview.silent || busy || section.hidden;
        if (previewFragmentsWrap && previewFragments) {
            const showFragments = guided && Boolean(planToken) && !section.hidden;
            previewFragmentsWrap.hidden = !showFragments;
            previewFragments.disabled = !showFragments || busy || !overview || overview.silent;
        }
        bench.querySelectorAll('[aria-label="Timeline navigation"] button').forEach(button => { button.disabled = !overview; });
        $('zoom-selection').disabled = !overview || selected < 0;
        submit.textContent = !section.hidden && (guided || slices.length) ? 'Create selected loops for review' : 'Run Workflow';
    }
    function invalidate() {
        revision += 1;
        renderRevision += 1;
        slices = [];
        planToken = null;
        selected = -1;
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
        slices.forEach(slice => { slice.asset = null; slice.renderedWaveform = null; });
        stop();
        clearRenderedView();
        if (slices.length) drawList();
        if (selected >= 0) { clearTimeout(editTimer); editTimer = setTimeout(() => audition(), 300); }
    }
    form.addEventListener('input', event => {
        const target = event.target;
        if (target.id === 'loop-seam' || target.name?.startsWith('param_4_')) renderSettingsChanged();
        else if (target.id === 'allow_marginal_stretch') return;
        else if (target.closest('#guided-loop-controls, .advanced-params') || target === mode) {
            if (target === mode || target.name === 'param_2_loop_detection.silence_top_db') updateRegions();
            invalidate();
        }
    });
    form.addEventListener('change', updateMode);
    $('workflow_name').addEventListener('change', invalidate);
    audio.addEventListener('play', stop);
    $('play-loop').addEventListener('click', () => audition());
    $('hear-seam').addEventListener('click', () => audition(true));
    $('stop-loop').addEventListener('click', stop);
    $('loop-start').addEventListener('change', event => editBoundary('start', Number(event.target.value)));
    $('loop-end').addEventListener('change', event => editBoundary('end', Number(event.target.value)));
    $('zoom-selection').addEventListener('click', fitSelected);
    $('zoom-all').addEventListener('click', () => setWindow(0, overview.duration));
    $('zoom-in').addEventListener('click', () => { const center = (viewStart + viewEnd) / 2; const span = (viewEnd - viewStart) / 4; setWindow(center - span, center + span); });
    $('zoom-out').addEventListener('click', () => { const center = (viewStart + viewEnd) / 2; const span = viewEnd - viewStart; setWindow(center - span, center + span); });
    $('pan-left').addEventListener('click', () => { const span = viewEnd - viewStart; setWindow(viewStart - span / 2, viewEnd - span / 2); });
    $('pan-right').addEventListener('click', () => { const span = viewEnd - viewStart; setWindow(viewStart + span / 2, viewEnd + span / 2); });
    const pointerTime = event => viewStart + Math.max(0, Math.min(1, (event.clientX - waveform.getBoundingClientRect().left) / waveform.getBoundingClientRect().width)) * (viewEnd - viewStart);
    waveform.addEventListener('pointerdown', event => {
        if (event.target.dataset.boundary) { event.preventDefault(); drag = event.target.dataset.boundary; waveform.setPointerCapture(event.pointerId); }
    });
    waveform.addEventListener('pointermove', event => { if (drag) editBoundary(drag, pointerTime(event), false); });
    waveform.addEventListener('pointerup', event => {
        if (drag) { editBoundary(drag, pointerTime(event)); drag = null; waveform.releasePointerCapture(event.pointerId); return; }
        if (event.target.dataset.candidate !== undefined) selectCandidate(Number(event.target.dataset.candidate));
        else if (overview) { audio.currentTime = pointerTime(event); status.textContent = `Source cued at ${seconds(audio.currentTime)}. Open original source playback to listen outside the selected loop.`; }
    });
    waveform.addEventListener('pointercancel', () => { drag = null; });
    waveform.addEventListener('keydown', event => {
        const boundary = event.target.dataset.boundary;
        if (!boundary || !['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
        event.preventDefault();
        editBoundary(boundary, slices[selected][`${boundary}_time`] + (event.key === 'ArrowLeft' ? -1 : 1) * (event.shiftKey ? 0.1 : 0.001));
        waveform.querySelector(`[data-boundary="${boundary}"]`)?.focus({preventScroll: true});
    });
    preview.addEventListener('click', async () => {
        if (!form.reportValidity()) return;
        invalidate();
        const request = revision;
        busy = true;
        updateMode();
        status.textContent = 'Searching active passages for musical loops…';
        try {
            const result = await json(await fetch(bench.dataset.planUrl, {method: 'POST', body: new FormData(form)}));
            if (request !== revision) return;
            slices = result.slices.map(slice => ({
                ...slice,
                included: true,
                planned_start_time: slice.start_time,
                planned_end_time: slice.end_time,
            }));
            planToken = result.plan_token;
            drawList();
            draw();
            status.textContent = slices.length ? `${slices.length} loops found. Select one to hear its processed repeat, edit its boundaries, and choose loops to create.` : 'No loops found. Try Explore, include softer material, or allow shorter loops.';
        } catch (error) { if (request === revision) status.textContent = error.message; }
        finally { busy = false; updateMode(); }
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
                const result = await json(await fetch(bench.dataset.fragmentsUrl, {method: 'POST', body}));
                if (request !== revision) return;
                planToken = result.plan_token;
                const incoming = (result.fragments || []).map(slice => ({
                    ...slice,
                    included: true,
                    planned_start_time: slice.start_time,
                    planned_end_time: slice.end_time,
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
        if (!chosen.length) { status.textContent = 'Find loops and select at least one to create.'; return; }
        exporting = true;
        bench.inert = true;
        submit.disabled = true;
        stop();
        try {
            status.textContent = 'Preparing selected production files…';
            const body = new FormData();
            for (const slice of chosen) body.append('tokens', (await rendered(slice)).token);
            const result = await json(await fetch(bench.dataset.acceptUrl, {method: 'POST', body}));
            window.location.assign(result.redirect_url);
        } catch (error) { status.textContent = error.message; }
        finally { exporting = false; bench.inert = false; submit.disabled = false; }
    });
    window.addEventListener('pagehide', () => { stop(); context?.close(); });
    updateMode();
    animate();
    fetch(bench.dataset.overviewUrl).then(json).then(result => {
        overview = result;
        viewEnd = result.duration;
        $('source-summary').textContent = `${seconds(result.duration)} · ${result.sample_rate} Hz · ${result.bpm.toFixed(1)} BPM ${result.tempo_fallback ? '(fallback estimate)' : '(estimated)'} · one bar ≈ ${seconds(240 / result.bpm)}`;
        status.textContent = result.silent ? 'No audible material detected; loop search is disabled for this source.' : 'Quiet gaps have been identified automatically. Find loops to start listening and editing.';
        draw();
        updateMode();
    }).catch(error => { $('source-summary').textContent = error.message; status.textContent = 'Source analysis failed. Check that the source audio is readable.'; });
});
