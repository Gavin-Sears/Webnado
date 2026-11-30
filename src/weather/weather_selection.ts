import type GUI from 'lil-gui';
import type { WeatherData } from './noaa_loader';
import { help } from '../ui/help';

export function experimentUrl(mode: 'hrrr' | 'elreno' | 'sounding' | 'hurricane' | 'hurricane-hindcast',
    resolution: string, input = '', initial = false) {
    // Start clean so settings from a different experiment cannot leak into a case.
    const url = new URL(location.pathname, location.origin);
    if (new URLSearchParams(location.search).has('profile')) url.searchParams.set('profile', '');
    const settings: Record<string, string> = mode === 'sounding'
        ? { res: resolution, domain: 'local' }
        : { case: mode, res: resolution, domain: 'storm-focus', precision: '32', state: '32', projection: 'anelastic', tke: 'deardorff' };
    if (mode === 'hrrr') Object.assign(settings, { weather: input, terrain: 'flat', follow: '1' });
    if (mode === 'hurricane') Object.assign(settings, { domain: 'hurricane', ocean: input === 'hurricane-cool' ? 'cool' : 'warm' });
    if (mode === 'hurricane-hindcast') Object.assign(settings, { domain: 'hurricane', weather: input, terrain: 'flat' });
    if (initial && (mode === 'hrrr' || mode === 'hurricane-hindcast')) {
        settings.weatherMode = 'initial';
        delete settings.follow;
        if (mode === 'hrrr') settings.domain = 'supercell';
    }
    if (mode === 'elreno') {
        Object.assign(settings, { frame: 'bunkers', lift: '10', duration: '1200', state: '16', tke: 'legacy' });
    }
    for (const [key, value] of Object.entries(settings)) url.searchParams.set(key, value);
    return url;
}

export async function buildWeatherSelection(gui: GUI, weather: WeatherData) {
    const folder = gui.addFolder('Experiment');
    folder.$title.hidden = true;
    const state = { case: '', resolution: 'medium', initial: true, status: 'Loading prepared weather…' };
    const description = help(folder, 'Prepared 3D weather contains a modeled storm. A sounding is one vertical profile, shared across the domain.');
    const choices: Record<string, string> = {};
    const descriptions = new Map<string, string>();
    const gfsCases = new Set<string>();
    const snapshots = new Map<string, string>();
    const catalogUrl = new URL(`${import.meta.env.BASE_URL}weather/catalog.json`, location.origin);
    try {
        const response = await fetch(catalogUrl);
        if (!response.ok) throw new Error('Catalog unavailable');
        const cases = await response.json() as { name: string; manifest: string; model?: 'GFS'; initialManifest?: string }[];
        for (const item of cases) {
            const manifest = new URL(item.manifest, catalogUrl).href;
            choices[item.name] = manifest;
            if (item.model === 'GFS') gfsCases.add(manifest);
            if (item.initialManifest) snapshots.set(manifest, new URL(item.initialManifest, catalogUrl).href);
            descriptions.set(manifest, `${item.name}. NOAA ${item.model ?? 'HRRR'} 3D weather. The solver evolves the storm from these starting conditions.`);
        }
        state.status = cases.length ? '' : 'No prepared cases.';
    } catch {
        state.status = 'Prepared cases unavailable.';
    }
    choices['El Reno · May 24, 2011 (triggered)'] = 'elreno';
    choices['Sounding'] = 'sounding';
    choices['Hurricane · warm ocean (30 °C)'] = 'hurricane-warm';
    choices['Hurricane · cool ocean (23 °C)'] = 'hurricane-cool';
    const hurricaneDescription = 'Idealized tropical atmosphere with a weak starting vortex. The ocean exchanges heat, moisture, and momentum with the air.';
    descriptions.set('hurricane-warm', hurricaneDescription);
    descriptions.set('hurricane-cool', hurricaneDescription);
    descriptions.set('elreno', 'Idealized El Reno sounding experiment. A nonrotating updraft starts the storm for 20 simulated minutes, then fades. This is not weather-only replay.');
    descriptions.set('sounding', 'Explore any location with a vertical sounding from Open-Meteo, or try the local thermal and shear experiments. This does not import an existing 3D storm.');
    const current = new URLSearchParams(location.search);
    const hindcast = current.get('case') === 'hurricane-hindcast';
    const spatial = current.get('case') === 'hrrr' || hindcast;
    const weatherParameter = current.get('weather');
    const currentWeather = weatherParameter ? new URL(weatherParameter, location.href).href : '';
    const catalogCase = [...snapshots].find(([, snapshot]) => snapshot === currentWeather)?.[0] ?? currentWeather;
    state.initial = !spatial || current.get('weatherMode') === 'initial';
    state.case = spatial ? catalogCase
        : current.get('case') === 'elreno' ? 'elreno'
        : current.get('case') === 'hurricane' ? (current.get('ocean') === 'cool' ? 'hurricane-cool' : 'hurricane-warm')
        : 'sounding';
    if (state.case && !Object.values(choices).includes(state.case)) {
        choices[hindcast ? 'Hurricane Ian · Sep 28, 2022 (GFS)' : 'Current custom 3D weather'] = state.case;
        if (hindcast) {
            gfsCases.add(state.case);
            descriptions.set(state.case, 'Archived GFS weather for Hurricane Ian.');
        }
    }
    state.resolution = current.has('case') && current.has('res') ? current.get('res')! : 'medium';
    if (!['low', 'medium', 'high'].includes(state.resolution)) state.resolution = 'medium';
    const updateDescription = () => {
        description.textContent = descriptions.get(state.case) ?? 'Custom 3D HRRR weather. The outcome depends on the supplied weather and grid.';
        const use3D = choices['Sounding'] !== state.case && state.case !== 'elreno' && !state.case.startsWith('hurricane-');
        weatherMode.show(use3D && !gfsCases.has(state.case));
    };
    folder.add(state, 'case', choices).name('Case').onChange(updateDescription);
    const weatherMode = folder.add(state, 'initial').name('Initial snapshot only');
    folder.add(state, 'resolution', { Low: 'low', Medium: 'medium', High: 'high' }).name('Simulation grid');
    help(folder, 'High matches the Iowa and Kansas research grid. Medium is cheaper and may evolve differently. Loading restarts the page.');
    const launch = folder.add({ load: () => {
        const mode = gfsCases.has(state.case) ? 'hurricane-hindcast'
            : state.case.startsWith('hurricane-') ? 'hurricane'
            : state.case === 'elreno' || state.case === 'sounding' ? state.case : 'hrrr';
        const initial = mode === 'hurricane-hindcast' ? state.initial || state.case !== currentWeather : state.initial;
        const input = initial ? snapshots.get(state.case) ?? state.case : state.case;
        location.assign(experimentUrl(mode, state.resolution, input, initial).href);
    } }, 'load').name('Load');
    launch.domElement.classList.add('control-primary');
    const status = help(folder, state.status);
    status.setAttribute('role', 'status');
    updateDescription();

    const custom = gui.addFolder('Location');
    help(custom, 'Soundings work for other locations today. A full 3D HRRR storm needs prepared data or a connected weather service; choosing a tornado location alone does not recreate its tornado.');
    if (weather.spatial || weather.scenario === 'elreno' || current.get('case') === 'hurricane') {
        custom.add({ open: () => location.assign(experimentUrl('sounding', 'medium').href) }, 'open').name('Open custom sounding mode');
    } else {
        custom.add(weather.site, 'latitude', -90, 90, 0.001).name('Latitude');
        custom.add(weather.site, 'longitude', -180, 180, 0.001).name('Longitude');
        custom.add(weather, 'date').name('Date (YYYY-MM-DD)');
        custom.add(weather, 'hour', 0, 23, 1).name('Hour (UTC)');
        custom.add(weather, 'load').name('Load sounding');
        custom.add(weather, 'status').name('Weather status').listen().disable();
    }
    custom.close();

    const hrrr = custom.addFolder('Full 3D weather');
    const remote = { manifest: '', model: 'hrrr' as 'hrrr' | 'hurricane-hindcast' };
    const weatherStatus = help(hrrr, '');
    weatherStatus.setAttribute('role', 'status');
    hrrr.add(remote, 'manifest').name('Manifest URL');
    hrrr.add(remote, 'model', { HRRR: 'hrrr', GFS: 'hurricane-hindcast' }).name('Weather model');
    hrrr.add({ load: () => {
        try {
            const url = new URL(remote.manifest);
            if (!['http:', 'https:'].includes(url.protocol)) throw new Error('Use an HTTP or HTTPS manifest URL');
            location.assign(experimentUrl(remote.model, state.resolution, url.href, true).href);
        } catch {
            weatherStatus.textContent = 'Enter a full HTTP or HTTPS weather manifest URL.';
        }
    } }, 'load').name('Load 3D weather URL');
    const endpoint = import.meta.env.VITE_WEATHER_API_URL as string | undefined;
    if (!endpoint) {
        help(hrrr, 'This static website has no HRRR preparation service connected. Use a prepared case above or a hosted manifest URL. Python preparation runs outside the browser.');
        return;
    }
    help(hrrr, 'Prepare a CONUS crop from NOAA HRRR. Dates from December 2, 2020 onward; availability varies. This downloads and prepares data on the weather server.');
    const request = { latitude: weather.site.latitude, longitude: weather.site.longitude,
        date: weather.date, hour: 18, forecast: 1 };
    hrrr.add(request, 'latitude', 25, 49, 0.001).name('Center latitude');
    hrrr.add(request, 'longitude', -124, -67, 0.001).name('Center longitude');
    hrrr.add(request, 'date').name('Cycle date (UTC)');
    hrrr.add(request, 'hour', 0, 23, 1).name('Cycle hour (UTC)');
    hrrr.add(request, 'forecast', 1, 16, 1).name('First forecast hour');
    const api = new URL(endpoint.endsWith('/') ? endpoint : endpoint + '/', location.href);
    let busy = false;
    const prepare = hrrr.add({ prepare: async () => {
        if (busy) return;
        busy = true;
        prepare.disable();
        try {
            weatherStatus.textContent = 'Requesting 3D weather…';
            const response = await fetch(new URL('jobs', api), { method: 'POST',
                headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request) });
            let job = await response.json();
            if (!response.ok) throw new Error(job.error ?? 'Weather request failed');
            while (job.status !== 'ready') {
                if (job.status === 'failed') throw new Error(job.message);
                weatherStatus.textContent = job.message ?? 'Preparing weather';
                await new Promise(resolve => setTimeout(resolve, 2000));
                const poll = await fetch(new URL(`jobs/${job.id}`, api));
                job = await poll.json();
                if (!poll.ok) throw new Error(job.error ?? 'Weather worker unavailable');
            }
            location.assign(experimentUrl('hrrr', state.resolution, new URL(job.manifest, api).href, true).href);
        } catch (error) {
            weatherStatus.textContent = error instanceof Error ? error.message : String(error);
        } finally {
            busy = false;
            prepare.enable();
        }
    } }, 'prepare').name('Prepare and load 3D weather');
}
