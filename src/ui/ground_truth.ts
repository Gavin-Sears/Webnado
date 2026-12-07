import type { GUI } from 'lil-gui';

import type { VolumetricRenderer } from '../renderers/volumetric';
import type { Stage } from '../stage/stage';
import { startProfileGraphs } from '../weather/profile_graphs';

// Demo mode (demo.ts) keeps a checkbox under this name. Lab mode uses the
// Advanced folder below. They do not run at the same time: main.ts builds one
// or the other from the lab query.
const listeners = new Set<(enabled: boolean) => void>();

export const groundTruth = {
    enabled: false,
    set(enabled: boolean) {
        this.enabled = enabled;
        listeners.forEach(listener => listener(enabled));
    },
    onChange(listener: (enabled: boolean) => void) {
        listeners.add(listener);
        return () => listeners.delete(listener);
    }
};

// Compare with ground truth, a folder inside Advanced (controls.ts).
// Start both posts to /api/custom-test (vite.config.ts). That starts
// tools/custom-case-job.mjs: one HRRR hour, packed for the solver, and WRF
// from the same files. The right-hand picture is that packed NOAA volume.
// The graphs are the center column: red is WRF at the solver's lead time
// (tools/read-wrf-profile.mjs), blue is the solver (profile_graphs.ts).
// The date and hour boxes are filled from the loaded custom-YYYYMMDD-HHz
// case, so they name the cube on screen rather than a leftover default.
// Enable is the only switch for the second picture. The folder can stay
// open, with the graphs, while the world view is still one simulation.
export function buildGroundTruth(advanced: GUI, stage: Stage, renderer: VolumetricRenderer) {
    const params = new URLSearchParams(location.search);
    const loaded = params.get('weather')?.match(/custom-(\d{4})(\d{2})(\d{2})-(\d{2})z/);
    const state = {
        enabled: false,
        date: loaded ? `${loaded[1]}-${loaded[2]}-${loaded[3]}` : '2026-05-21',
        hour: loaded ? Number(loaded[4]) : 17,
        latitude: Number(params.get('lat') || '41.32'),
        longitude: Number(params.get('lon') || '-96.3669'),
    };
    const folder = advanced.addFolder('Compare with ground truth');
    const enable = folder.add(state, 'enabled').name('Enable').onChange(() => sync());
    folder.add(state, 'date').name('Date');
    folder.add(state, 'hour').name('Hour UTC');
    folder.add(state, 'latitude').name('Latitude');
    folder.add(state, 'longitude').name('Longitude');
    const status = document.createElement('p');
    status.className = 'control-help';
    status.setAttribute('role', 'status');
    status.textContent = stage.weather.spatial
        ? 'Enable puts the NOAA cube on the right. Start both runs a new hour from the fields above.'
        : 'Start both downloads that HRRR hour, then reloads this page and starts WRF.';
    folder.add({
        start() {
            void runCustomCase(state, status);
        },
    }, 'start').name('Start both');
    folder.$children.append(status);

    const graphs = document.createElement('div');
    graphs.className = 'ground-graph-mount';
    folder.$children.append(graphs);

    const labels = document.createElement('div');
    labels.className = 'ground-split-labels';
    labels.innerHTML = '<span>Solver</span><span>WRF / NOAA</span>';
    document.body.append(labels);

    // The right picture needs a packed cube. Closing the folder turns Enable
    // off, so the two views do not stay up behind a collapsed section.
    // lil-gui toggles lil-closed on the title click before this listener; the
    // microtask reads the class after that toggle.
    const sync = () => {
        const split = state.enabled && !!stage.weather.spatial;
        renderer.setGroundTruthSplit(split);
        document.body.classList.toggle('ground-split', split);
    };
    folder.$title.addEventListener('click', () => queueMicrotask(() => {
        if (!folder.domElement.classList.contains('lil-closed')) return;
        state.enabled = false;
        enable.updateDisplay();
        sync();
    }));
    if (params.get('view') === 'compare') folder.open();
    else folder.close();
    sync();

    if (stage.weather.spatial) {
        startProfileGraphs(stage.weather, () => stage.solver.storm.elapsed, stage.fields, graphs);
    }
}

async function runCustomCase(
    state: { date: string; hour: number; latitude: number; longitude: number },
    status: HTMLElement,
) {
    const button = status.parentElement?.querySelector<HTMLButtonElement>('button');
    const body = {
        date: state.date,
        hour: state.hour,
        latitude: state.latitude,
        longitude: state.longitude,
    };
    if (!/^\d{4}-\d{2}-\d{2}$/.test(body.date) || body.hour < 0 || body.hour > 23
        || !Number.isFinite(body.latitude) || !Number.isFinite(body.longitude)) {
        status.textContent = 'Enter a date, an hour from 0 to 23 UTC, and a latitude and longitude.';
        return;
    }
    if (button) button.disabled = true;
    status.textContent = 'Starting the download, the solver pack, and WRF.';
    try {
        const response = await fetch('/api/custom-test', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        const payload = await response.json() as { id?: string; message?: string };
        if (!response.ok || !payload.id) throw new Error(payload.message || 'The test run did not start.');
        status.textContent = payload.message || 'Working.';
        for (;;) {
            await new Promise(resolve => setTimeout(resolve, 1000));
            const check = await fetch(`/api/custom-test?id=${encodeURIComponent(payload.id)}`);
            const update = await check.json() as { phase?: string; message?: string; url?: string };
            status.textContent = update.message || update.phase || 'Working.';
            if (update.url && !location.href.includes(payload.id)) {
                const next = new URL(update.url);
                next.searchParams.set('view', 'compare');
                location.assign(next.href);
                return;
            }
            if (update.phase === 'error') throw new Error(update.message || 'The run stopped.');
            if (update.phase === 'done') return;
        }
    } catch (error) {
        status.textContent = error instanceof Error ? error.message : 'The test run did not start.';
        if (button) button.disabled = false;
    }
}
