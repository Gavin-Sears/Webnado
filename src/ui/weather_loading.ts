import type { WeatherProgress } from '../weather/weather_api';

// Full-screen progress while the worker prepares weather for a new area.
// It matches the startup screen (#loading in index.html), which takes over after the page reloads.

const STEPS = [
    { key: 'request', label: 'Request' },
    { key: 'download', label: 'Download NOAA HRRR' },
    { key: 'decode', label: 'Decode and crop' },
    { key: 'pack', label: 'Pack for the GPU' },
    { key: 'open', label: 'Open simulator' },
] as const;
type StepKey = typeof STEPS[number]['key'];

export interface WeatherLoading {
    update(message: string, progress?: WeatherProgress): void;
    opening(): void;
    fail(message: string): void;
    close(): void;
}

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = '') {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
}

function megabytes(bytes: number) {
    return `${(bytes / 1e6).toFixed(0)} MB`;
}

function duration(seconds: number) {
    const whole = Math.max(0, Math.round(seconds));
    return whole < 60 ? `${whole} s` : `${Math.floor(whole / 60)} min ${String(whole % 60).padStart(2, '0')} s`;
}

export function showWeatherLoading(place: string, when: string, onCancel: () => void): WeatherLoading {
    const overlay = element('div', 'weather-loading');
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-label', `Preparing weather for ${place}`);

    const card = element('div', 'weather-loading-card');
    const brand = element('strong', 'weather-loading-brand', 'Webnado');
    const title = element('h2', '', place);
    const subtitle = element('p', 'weather-loading-when', `${when} · NOAA HRRR 3 km · 50 levels`);

    const steps = element('ol', 'weather-loading-steps');
    const stepItems = new Map<StepKey, HTMLLIElement>();
    for (const step of STEPS) {
        const item = element('li', '', step.label);
        stepItems.set(step.key, item);
        steps.append(item);
    }

    const bar = element('div', 'weather-loading-bar');
    const fill = element('div', 'weather-loading-fill');
    bar.append(fill);
    bar.setAttribute('role', 'progressbar');
    bar.setAttribute('aria-valuemin', '0');
    bar.setAttribute('aria-valuemax', '100');

    const status = element('p', 'weather-loading-status', 'Contacting the weather worker…');
    status.setAttribute('aria-live', 'polite');
    const detail = element('p', 'weather-loading-detail');
    const hint = element('p', 'weather-loading-hint',
        'HRRR stores each field for the whole U.S., so a new hour downloads roughly 500 MB. '
        + 'Other places at an hour that was already loaded take seconds.');

    const actions = element('div', 'weather-loading-actions');
    const cancel = element('button', '', 'Cancel');
    cancel.type = 'button';
    actions.append(cancel);

    card.append(brand, title, subtitle, steps, bar, status, detail, hint, actions);
    overlay.append(card);
    document.body.append(overlay);
    requestAnimationFrame(() => overlay.classList.add('visible'));
    cancel.focus();

    const started = performance.now();
    let current: StepKey = 'request';
    let fraction = 0;
    let lastBytes: { bytes: number; time: number } | undefined;
    let speed = 0;  // smoothed bytes per second
    let closed = false;

    const setStep = (key: StepKey) => {
        current = key;
        const index = STEPS.findIndex(step => step.key === key);
        STEPS.forEach((step, position) => {
            const item = stepItems.get(step.key)!;
            item.classList.toggle('done', position < index);
            item.classList.toggle('active', position === index);
        });
    };
    const setFraction = (value: number) => {
        // Never move backwards, e.g. between a download and the first decode report.
        fraction = Math.max(fraction, Math.min(1, value));
        fill.style.width = `${(fraction * 100).toFixed(1)}%`;
        bar.setAttribute('aria-valuenow', String(Math.round(fraction * 100)));
    };
    setStep('request');
    setFraction(0.02);

    const elapsed = element('span', 'weather-loading-elapsed');
    actions.prepend(elapsed);
    const tick = setInterval(() => {
        elapsed.textContent = `Elapsed ${duration((performance.now() - started) / 1000)}`;
    }, 250);

    const finish = () => {
        if (closed) return;
        closed = true;
        clearInterval(tick);
        overlay.classList.remove('visible');
        overlay.addEventListener('transitionend', () => overlay.remove(), { once: true });
        setTimeout(() => overlay.remove(), 600);
    };
    cancel.addEventListener('click', () => {
        finish();
        onCancel();
    });
    overlay.addEventListener('keydown', event => {
        if (event.key === 'Escape') cancel.click();
    });

    return {
        update(message, progress) {
            // The detail line carries the numbers; keep the headline short.
            status.textContent = progress?.stage ? message.split(' · ')[0] : message;
            if (!progress?.stage) return;
            setStep(progress.stage);
            if (progress.fraction !== undefined) setFraction(progress.fraction);
            const parts: string[] = [];
            if (progress.stage === 'download' && progress.totalBytes) {
                const now = performance.now() / 1000;
                const bytes = progress.bytes ?? 0;
                if (lastBytes && now > lastBytes.time && bytes >= lastBytes.bytes) {
                    const instant = (bytes - lastBytes.bytes) / (now - lastBytes.time);
                    speed = speed ? 0.7 * speed + 0.3 * instant : instant;
                }
                lastBytes = { bytes, time: now };
                parts.push(`${megabytes(bytes)} of ${megabytes(progress.totalBytes)}`);
                if (speed > 1e5) {
                    parts.push(`${(speed / 1e6).toFixed(1)} MB/s`);
                    parts.push(`about ${duration((progress.totalBytes - bytes) / speed)} left`);
                }
            } else if (progress.stage === 'decode' && progress.totalFields) {
                parts.push(`${progress.fields ?? 0} of ${progress.totalFields} fields`);
            }
            detail.textContent = parts.join(' · ');
        },
        opening() {
            setStep('open');
            setFraction(1);
            status.textContent = 'Opening the simulator with the new weather…';
            detail.textContent = '';
            cancel.disabled = true;
        },
        fail(message) {
            overlay.classList.add('failed');
            stepItems.get(current)?.classList.add('failed');
            status.textContent = message;
            detail.textContent = '';
            hint.hidden = true;
            cancel.textContent = 'Back';
            cancel.focus();
        },
        close: finish,
    };
}
