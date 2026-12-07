// GOES-East visible frames saved next to a prepared case by tools/weather/goes.py (goes-hNN.json).
export interface GoesFrame {
    satellite: string;
    hour: number;
    targetUtc: string;
    scanStartUtc: string;
    scanEndUtc: string;
    widthMeters: number;
    spacingMeters: number;
    size: number;
    solarZenithDeg: number;
    night: boolean;
    viewZenithDeg: number;
    // albedo * 254, 255 = no data; rows north to south, columns west to east
    pixels: Uint8Array;
}

export const MAX_GOES_HOUR = 6;

export async function loadGoesFrame(manifestUrl: string, hour: number): Promise<GoesFrame> {
    const url = new URL(`goes-h${String(hour).padStart(2, '0')}.json`, new URL(manifestUrl, location.href));
    const response = await fetch(url);
    // Static hosts answer a missing file with the app page, so only JSON counts.
    const json = response.headers.get('Content-Type')?.includes('json');
    const body = json ? await response.json() : undefined;
    if (!response.ok || !json) {
        throw new Error(body?.error ?? 'No satellite frame was prepared for this case.');
    }
    const binary = atob(body.albedo);
    const pixels = Uint8Array.from(binary, character => character.charCodeAt(0));
    if (pixels.length !== body.size * body.size) throw new Error('The satellite frame is incomplete.');
    return { ...body, pixels };
}
