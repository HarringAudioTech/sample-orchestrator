document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('import-audio-form');
    if (!form) return;

    const panel = document.getElementById('upload-progress-panel');
    const bar = document.getElementById('upload-progress-bar');
    const text = document.getElementById('upload-progress-text');
    const submitBtn = form.querySelector('button[type="submit"]');

    const formatMB = bytes => `${(bytes / (1024 * 1024)).toFixed(1)} MB`;

    form.addEventListener('submit', event => {
        if (!window.XMLHttpRequest || !form.reportValidity()) return;
        event.preventDefault();

        const xhr = new XMLHttpRequest();
        xhr.open('POST', form.action, true);
        xhr.setRequestHeader('Accept', 'application/json');
        xhr.setRequestHeader('X-Requested-With', 'fetch');

        if (submitBtn) submitBtn.disabled = true;
        if (panel) panel.hidden = false;
        if (bar) {
            bar.value = 0;
            bar.classList.remove('progress-error');
            bar.classList.add('progress-primary');
        }
        if (text) text.textContent = 'Starting upload…';

        xhr.upload.addEventListener('progress', e => {
            if (!e.lengthComputable) {
                if (text) text.textContent = `Uploading ${formatMB(e.loaded)}…`;
                return;
            }
            const pct = Math.min(100, Math.round((e.loaded / e.total) * 100));
            if (bar) bar.value = pct;
            if (text) text.textContent = `Uploading ${formatMB(e.loaded)} / ${formatMB(e.total)} (${pct}%)…`;
        });

        xhr.upload.addEventListener('load', () => {
            if (bar) bar.value = 100;
            if (text) {
                text.textContent = 'Upload received — saving recording and queuing background passage chunking…';
            }
        });

        xhr.addEventListener('load', () => {
            if (xhr.status >= 200 && xhr.status < 300) {
                try {
                    const data = JSON.parse(xhr.responseText);
                    if (data.redirect_url) {
                        window.location.assign(data.redirect_url);
                        return;
                    }
                } catch (_) {}
            }
            let message = `Upload failed (${xhr.status})`;
            try {
                const err = JSON.parse(xhr.responseText);
                if (typeof err.detail === 'string') message = err.detail;
            } catch (_) {}
            if (bar) {
                bar.classList.remove('progress-primary');
                bar.classList.add('progress-error');
            }
            if (text) text.textContent = message;
            if (submitBtn) submitBtn.disabled = false;
        });

        xhr.addEventListener('error', () => {
            if (bar) {
                bar.classList.remove('progress-primary');
                bar.classList.add('progress-error');
            }
            if (text) text.textContent = 'Network error while uploading audio. Please try again.';
            if (submitBtn) submitBtn.disabled = false;
        });

        xhr.send(new FormData(form));
    });
});
