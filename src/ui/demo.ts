import { DEBUG_EXPLANATIONS, DEBUG_VIEW_NAMES, type VolumetricRenderer } from '../renderers/volumetric';
import type { Stage } from '../stage/stage';
import { experimentUrl, preparedCases, preparedCaseUrl, type PreparedCase } from '../weather/weather_selection';
import { groundTruth } from './ground_truth';
import { loadDemoState, saveDemoState, soundingParams } from './demo_state';
import { browserTimeZone, formatLocal, fromInputValue, timeZoneAt, toInputValue, validTimeZone, zoneAbbreviation } from './local_time';
import './demo.css';

interface Place {
    label: string;
    latitude: number;
    longitude: number;
    timeZone?: string;
}

// Start of Open-Meteo's pressure-level data
const FIRST_SOUNDING = new Date('2021-03-23T00:00:00Z');
const HOUR_MS = 3600 * 1000;

// Nearest UTC hour, not past the current one
function soundingHour(instant: Date): Date {
    return new Date(Math.min(Math.round(instant.getTime() / HOUR_MS), Math.floor(Date.now() / HOUR_MS)) * HOUR_MS);
}

const COORDINATES = /^\s*(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)\s*$/;

async function findPlaces(text: string): Promise<Place[]> {
    const match = text.match(COORDINATES);
    if (match) {
        const latitude = Number(match[1]), longitude = Number(match[2]);
        if (Math.abs(latitude) <= 90 && Math.abs(longitude) <= 180) {
            return [{ label: `${latitude.toFixed(4)}, ${longitude.toFixed(4)}`, latitude, longitude }];
        }
        return [];
    }
    const query = new URLSearchParams({ name: text, count: '6', language: 'en', format: 'json' });
    const response = await fetch(`https://geocoding-api.open-meteo.com/v1/search?${query}`);
    if (!response.ok) throw new Error(`Search returned HTTP ${response.status}`);
    const data = await response.json() as { results?: { name: string; admin1?: string; country?: string; latitude: number; longitude: number; timezone?: string }[] };
    return (data.results ?? []).map(result => ({
        label: [result.name, result.admin1, result.country].filter(Boolean).join(', '),
        latitude: result.latitude,
        longitude: result.longitude,
        timeZone: validTimeZone(result.timezone)
    }));
}

// Leads with the sounding's local time
function localStatus(status: string, timeZone: string): string {
    const match = status.match(/^(\d{4}-\d{2}-\d{2}) (\d{2}):00 UTC/);
    if (!match) return status;
    const time = new Date(`${match[1]}T${match[2]}:00:00Z`);
    return `Sounding ${formatLocal(time, timeZone)} (${match[2]}:00 UTC)${status.slice(match[0].length)}`;
}

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = ''): HTMLElementTagNameMap[K] {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
}

export function buildDemoControls(stage: Stage, renderer: VolumetricRenderer) {
    const { weather, solver, gis } = stage;
    const query = new URLSearchParams(location.search);
    const caseName = query.get('case');
    const hurricane = caseName === 'hurricane' || caseName === 'hurricane-hindcast';
    const inSoundingMode = !weather.spatial && caseName !== 'elreno' && !hurricane;
    const saved = loadDemoState();
    if (inSoundingMode && query.has('lat') && query.has('lon')) {
        saveDemoState({ sounding: soundingParams(new URL(location.href)) });
    }

    const panel = element('section', 'demo-panel');
    panel.setAttribute('aria-label', 'Webnado controls');
    const header = element('header', 'demo-header');
    header.append(element('h1', '', 'Webnado'));
    const collapse = element('button', 'demo-collapse', '–');
    collapse.setAttribute('aria-label', 'Collapse controls');
    collapse.addEventListener('click', () => {
        const collapsed = panel.classList.toggle('collapsed');
        saveDemoState({ collapsed });
        collapse.textContent = collapsed ? '+' : '–';
        collapse.setAttribute('aria-label', collapsed ? 'Expand controls' : 'Collapse controls');
    });
    header.append(collapse);
    if (saved.collapsed) collapse.click();
    const body = element('div', 'demo-body');
    panel.append(header, body);

    const sounding = element('div', 'demo-section');
    sounding.append(element('h2', '', 'Weather at a place and time'));
    let notice = '';

    // The step counts hours from min, a UTC hour, so half-hour zones show :30
    const dateTime = element('input');
    dateTime.type = 'datetime-local';
    dateTime.step = '3600';
    dateTime.setAttribute('aria-label', 'Date and hour at the location');
    const zoneNote = element('p', 'demo-help');
    let requested = new Date(`${weather.date}T${String(weather.hour).padStart(2, '0')}:00:00Z`);
    // An entered time keeps its clock time when the place changes
    let typed = false;
    let zone = browserTimeZone();
    let zoneKnown = false;
    let soundingZone = zone;
    const showDateTime = () => {
        dateTime.min = toInputValue(FIRST_SOUNDING, zone);
        dateTime.max = toInputValue(soundingHour(new Date()), zone);
        if (typed) {
            const entered = fromInputValue(dateTime.value, zone);
            if (entered) requested = soundingHour(entered);
        }
        dateTime.value = toInputValue(requested, zone);
        const abbreviation = zoneAbbreviation(requested, zone);
        zoneNote.textContent = zoneKnown ? `Hourly · time at the location (${abbreviation})` : `Hourly · your time zone (${abbreviation})`;
        zoneNote.title = zoneKnown ? zone : `${zone}; the location's time zone is unknown`;
    };
    let zoneRequest = 0;
    const useZoneOf = async (chosen: Place) => {
        const request = ++zoneRequest;
        const found = chosen.timeZone ?? await timeZoneAt(chosen.latitude, chosen.longitude);
        if (request !== zoneRequest) return;
        zone = found ?? browserTimeZone();
        zoneKnown = found !== undefined;
        showDateTime();
    };
    dateTime.addEventListener('change', () => {
        const entered = fromInputValue(dateTime.value, zone);
        if (entered && entered <= new Date()) {
            requested = soundingHour(entered);
            typed = true;
            dateTime.value = toInputValue(requested, zone);
        }
    });
    const now = element('button', '', 'Now');
    now.type = 'button';
    now.setAttribute('aria-label', 'Use the current hour');
    now.addEventListener('click', () => {
        requested = soundingHour(new Date());
        typed = false;
        showDateTime();
    });
    const dateRow = element('div', 'demo-date');
    dateRow.append(dateTime, now);
    const when = element('div', 'demo-when');
    when.append(dateRow, zoneNote);

    const searchRow = element('form', 'demo-search');
    const search = element('input');
    search.type = 'search';
    search.placeholder = 'City or latitude, longitude';
    search.setAttribute('aria-label', 'Location');
    search.value = query.get('place') || `${weather.site.latitude.toFixed(4)}, ${weather.site.longitude.toFixed(4)}`;
    const searchButton = element('button', '', 'Find');
    searchButton.type = 'submit';
    searchRow.append(search, searchButton);
    const results = element('ul', 'demo-results');
    results.hidden = true;

    let place: Place = { label: search.value, latitude: weather.site.latitude, longitude: weather.site.longitude };
    const choose = (chosen: Place) => {
        place = chosen;
        search.value = chosen.label;
        results.hidden = true;
        void useZoneOf(chosen);
    };
    searchRow.addEventListener('submit', async event => {
        event.preventDefault();
        const text = search.value.trim();
        if (!text) return;
        results.replaceChildren(element('li', 'demo-muted', 'Searching…'));
        results.hidden = false;
        try {
            const places = await findPlaces(text);
            if (places.length === 1 && COORDINATES.test(text)) {
                choose(places[0]);
                return;
            }
            results.replaceChildren(...(places.length ? places.map(found => {
                const item = element('li');
                const button = element('button', '', found.label);
                button.type = 'button';
                button.addEventListener('click', () => choose(found));
                item.append(button);
                return item;
            }) : [element('li', 'demo-muted', 'No places found.')]));
        } catch (error) {
            results.replaceChildren(element('li', 'demo-muted', String(error)));
        }
    });

    showDateTime();
    void useZoneOf(place).then(() => { soundingZone = zone; });

    const loadSounding = element('button', 'demo-primary', 'Load sounding');
    loadSounding.addEventListener('click', async () => {
        const entered = fromInputValue(dateTime.value, zone);
        if (!entered) {
            notice = 'Choose a date and hour.';
            return;
        }
        if (entered < FIRST_SOUNDING) {
            notice = `Soundings are available from ${formatLocal(FIRST_SOUNDING, zone)}. Older storms need a prepared case.`;
            return;
        }
        if (entered > new Date()) {
            notice = 'Soundings are past or current weather. Choose an hour up to now.';
            return;
        }
        notice = '';
        const soundingTime = soundingHour(entered);
        requested = soundingTime;
        dateTime.value = toInputValue(soundingTime, zone);
        const settings = {
            lat: place.latitude.toFixed(5), lon: place.longitude.toFixed(5),
            date: soundingTime.toISOString().slice(0, 10), hour: String(soundingTime.getUTCHours()),
            place: place.label
        };
        if (!inSoundingMode) {
            // Prepared storms run a different experiment, so the sounding opens a fresh page
            const url = experimentUrl('sounding', undefined);
            url.searchParams.set('domain', 'storm');
            for (const [key, value] of Object.entries(settings)) url.searchParams.set(key, value);
            location.assign(url.href);
            return;
        }
        const url = new URL(location.href);
        for (const [key, value] of Object.entries(settings)) url.searchParams.set(key, value);
        history.replaceState(null, '', url);
        saveDemoState({ sounding: soundingParams(url) });
        weather.site.latitude = place.latitude;
        weather.site.longitude = place.longitude;
        weather.date = settings.date;
        weather.hour = soundingTime.getUTCHours();
        soundingZone = zone;
        gis.showLocation(place.latitude, place.longitude);
        await weather.load();
    });
    sounding.append(searchRow, results, when, loadSounding);

    const storms = element('div', 'demo-section');
    storms.append(element('h2', '', 'Historical storms'));
    const stormSelect = element('select');
    stormSelect.setAttribute('aria-label', 'Historical storm');
    stormSelect.append(new Option('Choose a storm…', ''), new Option('El Reno · May 24, 2011 (idealized)', 'elreno'));
    if (caseName === 'elreno') stormSelect.value = 'elreno';
    const prepared = new Map<string, PreparedCase>();
    const showCurrentStorm = () => {
        const loaded = query.get('weather');
        if (!weather.spatial || !loaded) return;
        const url = new URL(loaded, location.href).href;
        const manifest = [...prepared.values()].find(item => item.initialManifest === url)?.manifest ?? url;
        if (![...stormSelect.options].some(option => option.value === manifest)) {
            stormSelect.append(new Option('Current storm', manifest));
        }
        stormSelect.value = manifest;
    };
    preparedCases().then(cases => {
        for (const item of cases) {
            prepared.set(item.manifest, item);
            stormSelect.insertBefore(new Option(item.name, item.manifest), stormSelect.options[1]);
        }
        showCurrentStorm();
    }, showCurrentStorm);
    stormSelect.addEventListener('change', () => {
        const choice = stormSelect.value;
        if (!choice) return;
        const item = prepared.get(choice);
        location.assign((choice === 'elreno' ? experimentUrl('elreno', undefined)
            : item ? preparedCaseUrl(item, undefined)
            : experimentUrl(weather.spatial?.manifest.model === 'GFS' ? 'hurricane-hindcast' : 'hrrr', undefined, choice, true)).href);
    });
    storms.append(stormSelect);

    const views = element('div', 'demo-section');
    views.append(element('h2', '', 'View'));
    const viewSelect = element('select');
    viewSelect.setAttribute('aria-label', 'View');
    for (const [label, view] of Object.entries(DEBUG_VIEW_NAMES)) {
        viewSelect.append(new Option(label, view));
    }
    if (saved.view && !hurricane && Object.values(DEBUG_VIEW_NAMES).includes(saved.view)) {
        renderer.setDebugView(saved.view);
    }
    viewSelect.value = renderer.debugView;
    const viewHelp = element('p', 'demo-help');
    const showView = () => {
        viewHelp.textContent = DEBUG_EXPLANATIONS[viewSelect.value];
        viewHelp.title = viewHelp.textContent;
    };
    showView();
    viewSelect.addEventListener('change', () => {
        renderer.setDebugView(viewSelect.value);
        saveDemoState({ view: viewSelect.value });
        showView();
    });
    views.append(viewSelect, viewHelp);

    const run = element('div', 'demo-section demo-run');
    const pause = element('button', '', '');
    pause.addEventListener('click', () => { solver.paused = !solver.paused; });
    const restart = element('button', '', 'Restart');
    restart.addEventListener('click', () => solver.reset());
    run.append(pause, restart);

    const compareLabel = element('label', 'demo-check');
    const compare = element('input');
    compare.type = 'checkbox';
    if (saved.compare) groundTruth.set(true);
    compare.checked = groundTruth.enabled;
    compare.addEventListener('change', () => {
        groundTruth.set(compare.checked);
        saveDemoState({ compare: compare.checked });
    });
    compareLabel.append(compare, element('span', '', 'Compare with ground truth'));

    const status = element('p', 'demo-status');
    status.setAttribute('role', 'status');
    const lab = element('a', 'demo-lab', 'Research controls');
    const labUrl = new URL(location.href);
    labUrl.searchParams.set('lab', '');
    lab.href = labUrl.href;

    body.append(sounding, storms, views, run, compareLabel, status, lab);
    document.body.append(panel);

    const refresh = () => {
        pause.textContent = solver.paused ? 'Play' : 'Pause';
        pause.setAttribute('aria-pressed', String(solver.paused));
        status.textContent = notice || (inSoundingMode ? localStatus(weather.status, soundingZone)
            : solver.hurricane ? `Simulated ${(solver.hurricane.elapsed / 3600).toFixed(1)} h · peak wind ${solver.hurricane.ringWind.toFixed(1)} m/s`
            : weather.spatial ? `${weather.validTime} · ${solver.storm.phase}` : solver.storm.phase);
    };
    refresh();
    setInterval(refresh, 250);
}
