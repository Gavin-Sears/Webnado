// Wall-clock time in IANA time zones

export function browserTimeZone(): string {
    return Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC';
}

export function validTimeZone(name: unknown): string | undefined {
    if (typeof name !== 'string' || !name) return undefined;
    try {
        new Intl.DateTimeFormat('en-US', { timeZone: name });
        return name;
    } catch {
        return undefined;
    }
}

function wallClock(instant: Date, timeZone: string) {
    const parts = new Intl.DateTimeFormat('en-US', {
        timeZone, hourCycle: 'h23',
        year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit'
    }).formatToParts(instant);
    const get = (type: string) => Number(parts.find(part => part.type === type)?.value);
    return { year: get('year'), month: get('month'), day: get('day'), hour: get('hour') % 24, minute: get('minute') };
}

// Minutes the zone is ahead of UTC
function offsetMinutes(instant: Date, timeZone: string): number {
    const clock = wallClock(instant, timeZone);
    const asUtc = Date.UTC(clock.year, clock.month - 1, clock.day, clock.hour, clock.minute);
    return Math.round((asUtc - Math.floor(instant.getTime() / 60000) * 60000) / 60000);
}

const pad = (value: number, length = 2) => String(value).padStart(length, '0');

// The datetime-local input format
export function toInputValue(instant: Date, timeZone: string): string {
    const c = wallClock(instant, timeZone);
    return `${pad(c.year, 4)}-${pad(c.month)}-${pad(c.day)}T${pad(c.hour)}:${pad(c.minute)}`;
}

// A time skipped by daylight time resolves to just after the skip
export function fromInputValue(value: string, timeZone: string): Date | undefined {
    const match = value.match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
    if (!match) return undefined;
    const [year, month, day, hour, minute] = match.slice(1).map(Number);
    const guess = Date.UTC(year, month - 1, day, hour, minute);
    const first = new Date(guess - offsetMinutes(new Date(guess), timeZone) * 60000);
    const second = new Date(guess - offsetMinutes(first, timeZone) * 60000);
    if (toInputValue(second, timeZone) === value.slice(0, 16)) {
        return second;
    }
    return first > second ? first : second;
}

// "May 21, 2024, 3:00 PM CDT"
export function formatLocal(instant: Date, timeZone: string): string {
    return new Intl.DateTimeFormat('en-US', {
        timeZone, year: 'numeric', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZoneName: 'short'
    }).format(instant);
}

export function zoneAbbreviation(instant: Date, timeZone: string): string {
    return new Intl.DateTimeFormat('en-US', { timeZone, timeZoneName: 'short' })
        .formatToParts(instant).find(part => part.type === 'timeZoneName')?.value ?? timeZone;
}

const zoneCache = new Map<string, Promise<string | undefined>>();

// Undefined if the Open-Meteo lookup fails
export function timeZoneAt(latitude: number, longitude: number): Promise<string | undefined> {
    const key = `${latitude.toFixed(3)},${longitude.toFixed(3)}`;
    let zone = zoneCache.get(key);
    if (!zone) {
        const query = new URLSearchParams({
            latitude: latitude.toFixed(4), longitude: longitude.toFixed(4), timezone: 'auto', forecast_days: '1'
        });
        zone = fetch(`https://api.open-meteo.com/v1/forecast?${query}`, { signal: AbortSignal.timeout(10000) })
            .then(response => response.ok ? response.json() : undefined)
            .then(data => validTimeZone(data?.timezone))
            .catch(() => undefined);
        zoneCache.set(key, zone);
    }
    return zone;
}
