import { labMode } from '../mode';

// Storage can be unavailable, so failures are ignored

const KEY = 'webnado.demo';
const SOUNDING_PARAMS = ['lat', 'lon', 'date', 'hour', 'place'] as const;

export interface DemoState {
    sounding?: Partial<Record<typeof SOUNDING_PARAMS[number], string>>;
    view?: string;
    compare?: boolean;
    satellite?: boolean;
    collapsed?: boolean;
}

export function loadDemoState(): DemoState {
    try {
        const state = JSON.parse(localStorage.getItem(KEY) ?? '{}');
        return state && typeof state === 'object' ? state : {};
    } catch {
        return {};
    }
}

export function saveDemoState(changes: DemoState) {
    try {
        localStorage.setItem(KEY, JSON.stringify({ ...loadDemoState(), ...changes }));
    } catch {
        // not saved
    }
}

export function soundingParams(url: URL): DemoState['sounding'] {
    return Object.fromEntries(SOUNDING_PARAMS.flatMap(key => url.searchParams.has(key) ? [[key, url.searchParams.get(key)!]] : []));
}

// Call before the stage reads the URL
export function resumeLastSounding() {
    const url = new URL(location.href);
    if (labMode || ['lat', 'lon', 'case', 'weather'].some(key => url.searchParams.has(key))) {
        return;
    }
    const saved = loadDemoState().sounding;
    if (!saved?.lat || !saved.lon) {
        return;
    }
    for (const [key, value] of Object.entries(saved)) {
        if (value !== undefined) url.searchParams.set(key, value);
    }
    history.replaceState(null, '', url);
}
