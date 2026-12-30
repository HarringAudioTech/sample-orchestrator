/* Reusable WaveSurfer.js v8 wrappers for Sample Orchestrator.
 * Loaded after local vendor bundles:
 *   wavesurfer.min.js, regions.min.js, timeline.min.js, zoom.min.js
 */
(function (global) {
    'use strict';

    function getWS() {
        const WS = global.WaveSurfer;
        if (!WS) {
            throw new Error('WaveSurfer library failed to load.');
        }
        return WS;
    }

    function safeDestroy(ws) {
        if (!ws) return;
        try {
            ws.destroy();
        } catch (_) {
            // Ignore double-destroy during rapid re-renders
        }
    }

    function binsToSignedPeaks(bins) {
        if (!bins || !bins.length) {
            return new Float32Array([0, 0]);
        }
        // Interleave [low, high] pairs so WaveSurfer renders exact min/max envelope
        const out = new Float32Array(bins.length * 2);
        for (let i = 0; i < bins.length; i++) {
            const pair = bins[i];
            out[i * 2] = Number(pair[0]) || 0;
            out[i * 2 + 1] = Number(pair[1]) || 0;
        }
        return out;
    }

    function rotateArrayByHalf(arr) {
        const len = arr.length;
        if (len < 2) return arr;
        const mid = Math.floor(len / 2);
        const out = new Float32Array(len);
        out.set(arr.subarray(mid), 0);
        out.set(arr.subarray(0, mid), len - mid);
        return out;
    }

    function findCursorEl(ws) {
        try {
            const wrapper = ws.getWrapper();
            return wrapper ? wrapper.querySelector('[part="cursor"]') : null;
        } catch (_) {
            return null;
        }
    }

    function makeMarkerLabel(text, color) {
        const span = document.createElement('span');
        span.textContent = text;
        span.style.cssText = [
            `color: ${color || '#92400e'}`,
            'font-size: 11px',
            'font-weight: 600',
            'padding: 1px 4px',
            'white-space: nowrap',
            'pointer-events: none',
            'background: rgba(255,255,255,0.85)',
            'border-radius: 3px',
            'margin-left: 3px',
            'display: inline-block',
        ].join(';');
        return span;
    }

    function styleSeamMarkerElement(el, widthPx = 2, color = '#92400e') {
        if (!el) return;
        el.style.width = `${widthPx}px`;
        el.style.minWidth = `${widthPx}px`;
        el.style.backgroundColor = color;
        el.style.borderLeft = `${widthPx}px solid ${color}`;
        el.style.pointerEvents = 'none';
        el.style.zIndex = '4';
    }

    function createSourceTimeline({
        container,
        media,
        height = 150,
        onReady,
        onZoom,
        onScroll,
        onInteraction,
        onRegionClick,
        onRegionUpdated,
    }) {
        const WS = getWS();
        const regions = WS.Regions.create();
        const timeline = WS.Timeline.create({
            height: 22,
            timeInterval: 0.5,
            style: { fontSize: '11px', color: '#475569' },
        });
        const zoom = WS.Zoom.create({
            exponentialZooming: true,
            scale: 0.5,
            maxZoom: 1200,
        });

        const ws = WS.create({
            container,
            media,
            height,
            waveColor: '#0369a1',
            progressColor: '#0f766e',
            cursorColor: '#dc2626',
            cursorWidth: 2,
            normalize: true,
            dragToSeek: true,
            autoScroll: true,
            autoCenter: false,
            fillParent: true,
            sampleRate: 16000,
            plugins: [regions, timeline, zoom],
        });

        regions.on('region-created', region => {
            if (!region.element) return;
            if (region.id.startsWith('candidate-')) {
                region.element.dataset.candidate = region.id.slice('candidate-'.length);
                region.element.style.cursor = 'pointer';
            } else if (region.id.startsWith('excluded-')) {
                region.element.dataset.excluded = 'true';
                region.element.style.pointerEvents = 'none';
            }
        });

        if (onRegionClick) {
            regions.on('region-clicked', (region, e) => {
                if (region.id.startsWith('candidate-')) {
                    e.stopPropagation();
                    onRegionClick(region, e);
                }
            });
        }
        if (onRegionUpdated) {
            regions.on('region-updated', (region, side) => {
                if (region.id.startsWith('candidate-')) {
                    onRegionUpdated(region, side);
                }
            });
        }
        if (onReady) ws.on('ready', onReady);
        if (onZoom) ws.on('zoom', onZoom);
        if (onScroll) ws.on('scroll', onScroll);
        if (onInteraction) ws.on('interaction', onInteraction);

        function getVisibleWindow() {
            const dur = ws.getDuration() || 0;
            if (dur <= 0) return { start: 0, end: 0 };
            const wrapper = ws.getWrapper();
            const totalW = wrapper ? wrapper.scrollWidth : 0;
            const viewW = ws.getWidth() || 0;
            const scrollPx = ws.getScroll() || 0;
            if (totalW <= 0 || viewW <= 0 || totalW <= viewW + 1) {
                return { start: 0, end: dur };
            }
            const start = Math.max(0, Math.min(dur, (scrollPx / totalW) * dur));
            const end = Math.max(start, Math.min(dur, ((scrollPx + viewW) / totalW) * dur));
            return { start, end };
        }

        function fitRange(startSec, endSec) {
            const dur = ws.getDuration() || 0;
            const viewW = ws.getWidth() || 600;
            if (dur <= 0 || endSec <= startSec) return;
            const span = Math.max(0.05, Math.min(dur, endSec - startSec));
            const pxPerSec = viewW / span;
            ws.zoom(Math.min(1200, Math.max(viewW / dur, pxPerSec)));
            ws.setScrollTime(Math.max(0, Math.min(dur - span, startSec)));
        }

        return {
            ws,
            regions,
            getVisibleWindow,
            fitRange,
            destroy() {
                safeDestroy(ws);
            },
        };
    }

    function createLoopWaveform({
        container,
        samples,
        duration,
        sr,
        centered = true,
        diag = null,
        bpm = 120,
        onSeek,
    }) {
        const WS = getWS();
        const safeDur = Math.max(Number(duration) || 0, 0.01);
        const rawArr = samples instanceof Float32Array ? samples : new Float32Array(samples || [0, 0]);
        const displayArr = centered ? rotateArrayByHalf(rawArr) : rawArr;
        const regions = WS.Regions.create();
        const timeline = WS.Timeline.create({
            height: 18,
            style: { fontSize: '10px', color: '#64748b' },
            formatTimeCallback: sec => {
                const phase = centered ? ((sec + safeDur / 2) % safeDur) : sec;
                return `${phase.toFixed(2)}s`;
            },
        });

        const ws = WS.create({
            container,
            height: 112,
            waveColor: '#0369a1',
            progressColor: '#0369a1',
            cursorColor: '#dc2626',
            cursorWidth: 2,
            normalize: true,
            interact: true,
            dragToSeek: true,
            autoScroll: false,
            fillParent: true,
            peaks: [displayArr],
            duration: safeDur,
            plugins: [regions, timeline],
        });

        regions.on('region-created', region => {
            if (region.id === 'seam-line') {
                region.element.dataset.seamLine = 'true';
                styleSeamMarkerElement(region.element, 2, '#92400e');
            } else if (region.id.startsWith('bar-line-')) {
                styleSeamMarkerElement(region.element, 1, 'rgba(100,116,139,0.45)');
            } else if (region.id.startsWith('xfade-')) {
                region.element.style.pointerEvents = 'none';
            }
        });

        ws.on('ready', () => {
            const sampleRate = sr || 44100;
            if (diag && (diag.pre_overlap_samples > 0 || diag.post_overlap_samples > 0)) {
                const preS = Math.min(safeDur / 2, (diag.pre_overlap_samples || 0) / sampleRate);
                const postS = Math.min(safeDur / 2, (diag.post_overlap_samples || 0) / sampleRate);
                if (centered) {
                    if (preS > 0) {
                        regions.addRegion({
                            id: 'xfade-pre',
                            start: Math.max(0, safeDur / 2 - preS),
                            end: safeDur / 2,
                            color: 'rgba(245, 158, 11, 0.25)',
                            drag: false,
                            resize: false,
                        });
                    }
                    if (postS > 0) {
                        regions.addRegion({
                            id: 'xfade-post',
                            start: safeDur / 2,
                            end: Math.min(safeDur, safeDur / 2 + postS),
                            color: 'rgba(245, 158, 11, 0.25)',
                            drag: false,
                            resize: false,
                        });
                    }
                } else {
                    if (preS > 0) {
                        regions.addRegion({
                            id: 'xfade-pre',
                            start: Math.max(0, safeDur - preS),
                            end: safeDur,
                            color: 'rgba(245, 158, 11, 0.25)',
                            drag: false,
                            resize: false,
                        });
                    }
                    if (postS > 0) {
                        regions.addRegion({
                            id: 'xfade-post',
                            start: 0,
                            end: Math.min(safeDur, postS),
                            color: 'rgba(245, 158, 11, 0.25)',
                            drag: false,
                            resize: false,
                        });
                    }
                }
            }

            const beatDur = bpm > 0 ? 60.0 / bpm : 0;
            if (beatDur > 0 && safeDur / beatDur <= 64) {
                let idx = 0;
                for (let t = beatDur; t < safeDur - 1e-4; t += beatDur) {
                    if (idx % 4 === 3) {
                        const vt = centered ? ((t + safeDur / 2) % safeDur) : t;
                        if (Math.abs(vt - (centered ? safeDur / 2 : 0)) > 0.02) {
                            regions.addRegion({
                                id: `bar-line-${idx}`,
                                start: vt,
                                end: vt,
                                color: 'rgba(100,116,139,0.45)',
                                drag: false,
                                resize: false,
                            });
                        }
                    }
                    idx += 1;
                }
            }

            regions.addRegion({
                id: 'seam-line',
                start: centered ? safeDur / 2 : 0,
                end: centered ? safeDur / 2 : 0,
                color: '#92400e',
                content: makeMarkerLabel('repeat seam', '#92400e'),
                drag: false,
                resize: false,
            });
        });

        if (onSeek) {
            ws.on('interaction', visualTime => {
                const phase = centered ? ((visualTime + safeDur / 2) % safeDur) : visualTime;
                onSeek(Math.max(0, Math.min(safeDur - 1e-5, phase)));
            });
        }

        function setPhase(phase) {
            const p = ((phase % safeDur) + safeDur) % safeDur;
            const visualTime = centered ? ((p + safeDur / 2) % safeDur) : p;
            ws.setTime(visualTime);
        }

        return {
            ws,
            regions,
            setPhase,
            destroy() {
                safeDestroy(ws);
            },
        };
    }

    function createCardPreview({ container, bins, duration, sourceTag = 'source' }) {
        const WS = getWS();
        const safeDur = Math.max(Number(duration) || 1, 0.01);
        let rotatedBins = [];
        if (bins && bins.length) {
            const mid = Math.floor(bins.length / 2);
            rotatedBins = [...bins.slice(mid), ...bins.slice(0, mid)];
        }
        const peaks = binsToSignedPeaks(rotatedBins);
        const regions = WS.Regions.create();

        const ws = WS.create({
            container,
            height: 64,
            waveColor: '#0369a1',
            progressColor: '#0369a1',
            cursorWidth: 0,
            normalize: true,
            interact: false,
            fillParent: true,
            peaks: [peaks],
            duration: safeDur,
            plugins: [regions],
        });

        regions.on('region-created', region => {
            if (region.id === 'seam-line') {
                region.element.dataset.seamLine = 'true';
                styleSeamMarkerElement(region.element, 2, '#92400e');
            }
        });

        ws.on('ready', () => {
            regions.addRegion({
                id: 'seam-line',
                start: safeDur / 2,
                end: safeDur / 2,
                color: '#92400e',
                drag: false,
                resize: false,
            });
        });

        container.dataset.source = sourceTag;

        return {
            ws,
            destroy() {
                safeDestroy(ws);
            },
        };
    }

    function drawSignedSegment(ctx, seg, xStart, xEnd, scale, midY, ampH) {
        if (!seg) return;
        const span = xEnd - xStart;
        if (seg.mode === 'samples' && seg.values && seg.values.length) {
            const vals = seg.values;
            const denom = Math.max(vals.length - 1, 1);
            ctx.beginPath();
            for (let i = 0; i < vals.length; i++) {
                const x = xStart + (i / denom) * span;
                const y = midY - (vals[i] / scale) * ampH;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
        } else if (seg.mode === 'envelope' && seg.bins && seg.bins.length) {
            const bins = seg.bins;
            const n = bins.length;
            ctx.beginPath();
            for (let i = 0; i < n; i++) {
                const x = xStart + ((i + 0.5) / n) * span;
                const yHi = midY - (bins[i][1] / scale) * ampH;
                const yLo = midY - (bins[i][0] / scale) * ampH;
                ctx.moveTo(x, yHi);
                ctx.lineTo(x, Math.max(yLo, yHi + 0.8));
            }
            ctx.stroke();
        }
    }

    function createSeamMagnifier({
        container,
        halfMs,
        requestedZoomMs,
        sr,
        renderedTail,
        renderedHead,
        rawTail,
        rawHead,
        showRaw = true,
        diag = null,
    }) {
        const WS = getWS();
        const safeHalfMs = Math.max(Number(halfMs) || 25, 0.5);
        const halfSec = safeHalfMs / 1000.0;
        const totalDur = halfSec * 2;
        const regions = WS.Regions.create();
        const timeline = WS.Timeline.create({
            height: 18,
            style: { fontSize: '10px', color: '#64748b' },
            formatTimeCallback: sec => {
                const relMs = (sec - halfSec) * 1000.0;
                const sign = relMs > 0.05 ? '+' : '';
                return `${sign}${relMs.toFixed(1)} ms`;
            },
        });

        let peak = 0;
        const measure = seg => {
            if (!seg) return;
            if (seg.mode === 'samples' && seg.values) {
                for (let i = 0; i < seg.values.length; i++) {
                    const a = Math.abs(seg.values[i]);
                    if (a > peak) peak = a;
                }
            } else if (seg.bins) {
                for (let i = 0; i < seg.bins.length; i++) {
                    const lo = Math.abs(seg.bins[i][0]);
                    const hi = Math.abs(seg.bins[i][1]);
                    if (lo > peak) peak = lo;
                    if (hi > peak) peak = hi;
                }
            }
        };
        measure(renderedTail);
        measure(renderedHead);
        if (showRaw) {
            measure(rawTail);
            measure(rawHead);
        }
        const scale = Math.max(peak, 1e-4);

        const renderFunction = (_channels, ctx) => {
            const w = ctx.canvas.width;
            const h = ctx.canvas.height;
            const midY = h / 2;
            const ampH = h * 0.42;
            const halfW = w / 2;
            const dpr = Math.max(1, global.devicePixelRatio || 1);

            ctx.clearRect(0, 0, w, h);

            // Zero line
            ctx.save();
            ctx.strokeStyle = '#cbd5e1';
            ctx.lineWidth = Math.max(1, dpr * 0.8);
            ctx.beginPath();
            ctx.moveTo(0, midY);
            ctx.lineTo(w, midY);
            ctx.stroke();
            ctx.restore();

            // Optional un-crossfaded ghost overlay
            if (showRaw && rawTail && rawHead) {
                ctx.save();
                ctx.strokeStyle = '#94a3b8';
                ctx.globalAlpha = 0.8;
                ctx.lineWidth = (rawTail.mode === 'samples' ? 1.5 : 1.0) * dpr;
                if (rawTail.mode === 'samples') {
                    ctx.setLineDash([4 * dpr, 3 * dpr]);
                }
                drawSignedSegment(ctx, rawTail, 0, halfW, scale, midY, ampH);
                drawSignedSegment(ctx, rawHead, halfW, w, scale, midY, ampH);
                ctx.restore();
            }

            // Rendered waveform (exact signed samples or min/max envelope)
            ctx.save();
            ctx.strokeStyle = '#0369a1';
            ctx.lineWidth = (renderedTail?.mode === 'samples' ? 1.8 : 1.1) * dpr;
            ctx.lineJoin = 'round';
            drawSignedSegment(ctx, renderedTail, 0, halfW, scale, midY, ampH);
            drawSignedSegment(ctx, renderedHead, halfW, w, scale, midY, ampH);
            ctx.restore();
        };

        const ws = WS.create({
            container,
            height: 168,
            waveColor: '#0369a1',
            progressColor: '#0369a1',
            cursorColor: '#dc2626',
            cursorWidth: 2,
            interact: false,
            fillParent: true,
            peaks: [new Float32Array(256)],
            duration: totalDur,
            renderFunction,
            plugins: [regions, timeline],
        });

        regions.on('region-created', region => {
            if (region.id === 'seam-line') {
                region.element.dataset.seamLine = 'true';
                styleSeamMarkerElement(region.element, 2, '#92400e');
            } else if (region.id.startsWith('xfade-')) {
                region.element.style.pointerEvents = 'none';
            }
        });

        const modeTag = renderedTail?.mode === 'samples' ? 'exact samples' : 'min/max envelope';
        ws.on('ready', () => {
            const sampleRate = sr || 44100;
            const preS = Math.min(halfSec, ((diag && diag.pre_overlap_samples) || 0) / sampleRate);
            const postS = Math.min(halfSec, ((diag && diag.post_overlap_samples) || 0) / sampleRate);
            if (preS > 0) {
                regions.addRegion({
                    id: 'xfade-pre',
                    start: Math.max(0, halfSec - preS),
                    end: halfSec,
                    color: 'rgba(245, 158, 11, 0.16)',
                    drag: false,
                    resize: false,
                });
            }
            if (postS > 0) {
                regions.addRegion({
                    id: 'xfade-post',
                    start: halfSec,
                    end: Math.min(totalDur, halfSec + postS),
                    color: 'rgba(245, 158, 11, 0.16)',
                    drag: false,
                    resize: false,
                });
            }
            regions.addRegion({
                id: 'seam-line',
                start: halfSec,
                end: halfSec,
                color: '#92400e',
                content: makeMarkerLabel(`repeat boundary (${modeTag})`, '#92400e'),
                drag: false,
                resize: false,
            });
            const cursorEl = findCursorEl(ws);
            if (cursorEl) cursorEl.style.visibility = 'hidden';
        });

        function setLoopPhase(phase, loopDuration) {
            const cursorEl = findCursorEl(ws);
            if (!loopDuration || loopDuration <= 0) {
                if (cursorEl) cursorEl.style.visibility = 'hidden';
                return;
            }
            const distFromEnd = loopDuration - phase;
            if (distFromEnd <= halfSec) {
                ws.setTime(Math.max(0, halfSec - distFromEnd));
                if (cursorEl) cursorEl.style.visibility = 'visible';
            } else if (phase <= halfSec) {
                ws.setTime(Math.min(totalDur, halfSec + phase));
                if (cursorEl) cursorEl.style.visibility = 'visible';
            } else if (cursorEl) {
                cursorEl.style.visibility = 'hidden';
            }
        }

        container.dataset.zoomMs = String(requestedZoomMs ?? Math.round(safeHalfMs));
        container.dataset.renderMode = renderedTail?.mode || 'fallback';

        return {
            ws,
            regions,
            setLoopPhase,
            destroy() {
                safeDestroy(ws);
            },
        };
    }

    function unsignedPeaksToSigned(peaks) {
        if (!peaks || !peaks.length) {
            return new Float32Array([0, 0]);
        }
        let maxPeak = 0;
        for (let i = 0; i < peaks.length; i++) {
            const v = Math.abs(Number(peaks[i]) || 0);
            if (v > maxPeak) maxPeak = v;
        }
        const scale = Math.max(maxPeak, 1e-4);
        const out = new Float32Array(peaks.length * 2);
        for (let i = 0; i < peaks.length; i++) {
            const amp = Math.min(1, Math.abs(Number(peaks[i]) || 0) / scale);
            out[i * 2] = -amp;
            out[i * 2 + 1] = amp;
        }
        return out;
    }

    function formatClock(sec) {
        if (sec == null || !Number.isFinite(sec)) return '0:00.0';
        const m = Math.floor(sec / 60);
        const s = (sec % 60).toFixed(1).padStart(4, '0');
        return `${m}:${s}`;
    }

    function createPassageTimeline({
        container,
        peaks,
        duration,
        silenceGaps = [],
        plannedPassages = [],
        readyIndices = new Set(),
        onPassageClick,
        onWindowChange,
    }) {
        const WS = getWS();
        const safeDur = Math.max(Number(duration) || 0, 0.01);
        const signedPeaks = unsignedPeaksToSigned(peaks);
        const regions = WS.Regions.create();
        const timeline = WS.Timeline.create({
            height: 22,
            style: { fontSize: '11px', color: '#475569' },
            formatTimeCallback: formatClock,
        });
        const zoom = WS.Zoom.create({
            exponentialZooming: true,
            scale: 0.5,
            maxZoom: 400,
        });

        const metaById = new Map();
        const ws = WS.create({
            container,
            height: 132,
            waveColor: '#0369a1',
            progressColor: '#0369a1',
            cursorWidth: 0,
            interact: false,
            normalize: true,
            fillParent: true,
            peaks: [signedPeaks],
            duration: safeDur,
            plugins: [regions, timeline, zoom],
        });

        regions.on('region-created', region => {
            if (!region.element) return;
            const info = metaById.get(region.id);
            if (region.id.startsWith('silence-')) {
                region.element.dataset.silenceGap = 'true';
                region.element.style.borderTop = '4px solid #e11d48';
                region.element.style.pointerEvents = 'none';
                if (info?.title) region.element.title = info.title;
            } else if (region.id.startsWith('passage-')) {
                const isReady = Boolean(info?.isReady);
                region.element.dataset.passageStatus = isReady ? 'ready' : 'pending';
                region.element.dataset.passageIndex = String(info?.index ?? '');
                region.element.style.borderTop = `4px solid ${isReady ? '#059669' : '#d97706'}`;
                region.element.style.borderLeft = `1.5px ${isReady ? 'solid' : 'dashed'} ${isReady ? '#047857' : '#d97706'}`;
                region.element.style.borderRight = `1.5px ${isReady ? 'solid' : 'dashed'} ${isReady ? '#047857' : '#d97706'}`;
                region.element.style.cursor = isReady ? 'pointer' : 'default';
                if (info?.title) region.element.title = info.title;
            }
        });

        if (onPassageClick) {
            regions.on('region-clicked', (region, e) => {
                if (!region.id.startsWith('passage-')) return;
                const info = metaById.get(region.id);
                if (!info?.isReady) return;
                e.stopPropagation();
                onPassageClick(info.index);
            });
        }

        function getVisibleWindow() {
            const dur = ws.getDuration() || safeDur;
            if (dur <= 0) return { start: 0, end: 0 };
            const wrapper = ws.getWrapper();
            const totalW = wrapper ? wrapper.scrollWidth : 0;
            const viewW = ws.getWidth() || 0;
            const scrollPx = ws.getScroll() || 0;
            if (totalW <= 0 || viewW <= 0 || totalW <= viewW + 1) {
                return { start: 0, end: dur };
            }
            const start = Math.max(0, Math.min(dur, (scrollPx / totalW) * dur));
            const end = Math.max(start, Math.min(dur, ((scrollPx + viewW) / totalW) * dur));
            return { start, end };
        }

        function emitWindow() {
            if (!onWindowChange) return;
            const win = getVisibleWindow();
            onWindowChange(win.start, win.end);
        }

        function applyRegions(nextSilence, nextPassages, nextReady) {
            const readySet = nextReady instanceof Set
                ? nextReady
                : new Set((nextReady || []).map(Number));
            regions.clearRegions();
            metaById.clear();

            (nextSilence || []).forEach((gap, i) => {
                if (!gap || gap.length !== 2) return;
                const s = Math.max(0, Math.min(safeDur, Number(gap[0])));
                const e = Math.max(s, Math.min(safeDur, Number(gap[1])));
                if (e <= s) return;
                const id = `silence-${i}`;
                metaById.set(id, {
                    title: `Discarded silence: ${formatClock(s)}–${formatClock(e)} (${(e - s).toFixed(1)} s)`,
                });
                regions.addRegion({
                    id,
                    start: s,
                    end: e,
                    color: 'rgba(100, 116, 139, 0.24)',
                    drag: false,
                    resize: false,
                });
            });

            (nextPassages || []).forEach(p => {
                const idx = Number(p.index || 0);
                const s = Math.max(0, Math.min(safeDur, Number(p.active_start || 0)));
                const e = Math.max(s, Math.min(safeDur, Number(p.active_end || 0)));
                if (e <= s) return;
                const isReady = readySet.has(idx);
                const id = `passage-${idx}`;
                metaById.set(id, {
                    index: idx,
                    isReady,
                    title: `Passage #${idx} (${isReady ? 'ready' : 'extracting'}): ${formatClock(s)}–${formatClock(e)} (${(e - s).toFixed(1)} s, ${Number(p.rms_db ?? 0).toFixed(1)} dBFS)`,
                });
                regions.addRegion({
                    id,
                    start: s,
                    end: e,
                    color: isReady ? 'rgba(4, 120, 87, 0.18)' : 'rgba(217, 119, 6, 0.16)',
                    content: makeMarkerLabel(`#${idx}`, isReady ? '#065f46' : '#92400e'),
                    drag: false,
                    resize: false,
                });
            });
        }

        function fitRange(startSec, endSec) {
            const viewW = ws.getWidth() || 600;
            const span = Math.max(0.5, Math.min(safeDur, endSec - startSec));
            if (span >= safeDur - 1e-4) {
                ws.zoom(0);
                ws.setScroll(0);
            } else {
                const pxPerSec = viewW / span;
                ws.zoom(Math.min(400, Math.max(viewW / safeDur, pxPerSec)));
                ws.setScrollTime(Math.max(0, Math.min(safeDur - span, startSec)));
            }
            emitWindow();
        }

        function zoomAll() {
            ws.zoom(0);
            ws.setScroll(0);
            emitWindow();
        }

        function panBy(deltaSec) {
            const win = getVisibleWindow();
            const span = win.end - win.start;
            const nextStart = Math.max(0, Math.min(Math.max(0, safeDur - span), win.start + deltaSec));
            ws.setScrollTime(nextStart);
            emitWindow();
        }

        let initialReadyApplied = false;
        ws.on('ready', () => {
            if (!initialReadyApplied) {
                initialReadyApplied = true;
                applyRegions(silenceGaps, plannedPassages, readyIndices);
            }
            emitWindow();
        });
        ws.on('zoom', emitWindow);
        ws.on('scroll', emitWindow);

        return {
            ws,
            regions,
            getVisibleWindow,
            fitRange,
            zoomAll,
            panBy,
            updateRegions: applyRegions,
            destroy() {
                safeDestroy(ws);
            },
        };
    }

    function createAudioPlayer({ container, media, height = 72 }) {
        const WS = getWS();
        const timeline = WS.Timeline.create({
            height: 18,
            style: { fontSize: '10px', color: '#64748b' },
        });
        const ws = WS.create({
            container,
            media,
            height,
            waveColor: '#0369a1',
            progressColor: '#0f766e',
            cursorColor: '#dc2626',
            cursorWidth: 2,
            normalize: true,
            dragToSeek: true,
            fillParent: true,
            plugins: [timeline],
        });
        return {
            ws,
            destroy() {
                safeDestroy(ws);
            },
        };
    }

    global.SampleWaveSurfer = {
        createSourceTimeline,
        createLoopWaveform,
        createCardPreview,
        createSeamMagnifier,
        createPassageTimeline,
        createAudioPlayer,
        safeDestroy,
    };
})(window);
