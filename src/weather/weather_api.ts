interface WeatherRequest {
    latitude: number;
    longitude: number;
    date: string;
    hour: number;
    forecast: number;
}

// Reported by tools/weather/prepare.py while a job runs.
export interface WeatherProgress {
    stage?: 'download' | 'decode' | 'pack';
    fraction?: number;      // 0..1 across the whole job
    bytes?: number;         // HRRR bytes downloaded or already cached
    totalBytes?: number;
    fields?: number;        // fields decoded
    totalFields?: number;
}

type WeatherJob =
    | { status: 'ready'; manifest: string }
    | { status: 'queued' | 'working'; id: string; message?: string; progress?: WeatherProgress }
    | { status: 'failed'; message?: string };

export const weatherApiEndpoint = import.meta.env.VITE_WEATHER_API_URL?.trim();

async function readJob(response: Response): Promise<WeatherJob> {
    const job = await response.json().catch(() => undefined);
    if (!response.ok || !job) {
        throw new Error(job?.error ?? `The weather service returned HTTP ${response.status}.`);
    }
    return job;
}

function wait(milliseconds: number, signal?: AbortSignal) {
    return new Promise<void>((resolve, reject) => {
        const timer = setTimeout(resolve, milliseconds);
        signal?.addEventListener('abort', () => {
            clearTimeout(timer);
            reject(signal.reason);
        }, { once: true });
    });
}

// Aborting stops waiting; the worker still finishes and caches the snapshot for next time.
export async function prepareInitialWeather(request: WeatherRequest,
    onProgress: (message: string, progress?: WeatherProgress) => void, signal?: AbortSignal) {
    if (!weatherApiEndpoint) throw new Error('Custom 3D weather is unavailable. Choose a prepared historical storm.');
    const api = new URL(`${weatherApiEndpoint.replace(/\/$/, '')}/`, location.href);
    onProgress('Requesting 3D HRRR weather…');
    let job: WeatherJob;
    try {
        job = await readJob(await fetch(new URL('jobs', api), {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ ...request, initial: true }),
            signal,
        }));
    } catch (error) {
        if (signal?.aborted) throw error;
        throw new Error(`The weather service at ${api.origin} did not respond. Is the worker running?`);
    }
    while (job.status === 'queued' || job.status === 'working') {
        onProgress(job.message ?? 'Preparing 3D weather…', job.progress);
        await wait(750, signal);
        job = await readJob(await fetch(new URL(`jobs/${encodeURIComponent(job.id)}`, api), { cache: 'no-store', signal }));
    }
    if (job.status === 'ready' && job.manifest) return new URL(job.manifest, api).href;
    throw new Error(job.status === 'failed' ? job.message ?? 'This HRRR snapshot could not be prepared.' : 'The weather service did not return a snapshot.');
}
