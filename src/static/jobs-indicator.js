document.addEventListener('DOMContentLoaded', () => {
    const bar = document.getElementById('global-jobs-bar');
    const list = document.getElementById('global-jobs-list');
    if (!bar || !list || !bar.dataset.activeJobsUrl) return;

    const url = bar.dataset.activeJobsUrl;
    let timer = null;
    let hadActive = false;

    function renderJobs(jobs) {
        if (!jobs || !jobs.length) {
            if (hadActive) {
                hadActive = false;
                list.replaceChildren();
                const done = document.createElement('div');
                done.className = 'flex items-center justify-between gap-2 text-xs font-medium text-success';
                done.textContent = 'Background processing complete.';
                list.append(done);
                bar.hidden = false;
                setTimeout(() => {
                    if (!hadActive) bar.hidden = true;
                }, 4000);
            } else {
                bar.hidden = true;
            }
            return false;
        }

        hadActive = true;
        bar.hidden = false;
        list.replaceChildren();
        jobs.forEach(job => {
            const pct = Math.max(0, Math.min(100, Math.round((job.progress || 0) * 100)));
            const row = document.createElement('div');
            row.className = 'flex flex-wrap items-center gap-3 text-xs';

            const label = document.createElement('span');
            label.className = 'font-semibold whitespace-nowrap';
            label.textContent = `${job.recording_name}:`;

            const progress = document.createElement('progress');
            progress.className = 'progress progress-primary w-32 h-2';
            progress.value = pct;
            progress.max = 100;
            progress.setAttribute('aria-label', `${job.recording_name} progress`);

            const pctTxt = document.createElement('span');
            pctTxt.className = 'font-mono whitespace-nowrap';
            pctTxt.textContent = `${pct}%`;

            const msg = document.createElement('span');
            msg.className = 'text-base-content/80 truncate max-w-md';
            msg.textContent = job.message || job.status;

            const link = document.createElement('a');
            link.href = job.view_url;
            link.className = 'link link-primary font-medium ml-auto whitespace-nowrap';
            link.textContent = 'Open recording';

            row.append(label, progress, pctTxt, msg, link);
            list.append(row);
        });
        return true;
    }

    async function checkJobs() {
        clearTimeout(timer);
        try {
            const resp = await fetch(url, { headers: { Accept: 'application/json' } });
            if (!resp.ok) return;
            const data = await resp.json();
            const stillActive = renderJobs(data.jobs || []);
            if (stillActive) {
                timer = setTimeout(checkJobs, 1500);
            }
        } catch (_) {
            if (hadActive) timer = setTimeout(checkJobs, 3000);
        }
    }

    window.refreshGlobalJobs = checkJobs;
    checkJobs();
});
