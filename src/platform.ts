// Per-platform defaults. Lab mode uses them only with ?platform=phone|tablet|computer.

import { labMode } from './mode';

export type Platform = 'phone' | 'tablet' | 'computer';

export interface PlatformProfile {
    grid: string;
    quality: string;
    maxPixelRatio: number;
    scatteringOctaves: number;
    dust: boolean;
    imageryPixels: number;
    tileErrorTarget: number;  // higher loads coarser tiles
}

// TODO(performance sweep): replace with measured settings
export const PLATFORM_PROFILES: Record<Platform, PlatformProfile> = {
    phone: { grid: 'low', quality: 'minimum', maxPixelRatio: 1, scatteringOctaves: 1, dust: false, imageryPixels: 1024, tileErrorTarget: 32 },
    tablet: { grid: 'low', quality: 'minimum', maxPixelRatio: 1, scatteringOctaves: 1, dust: false, imageryPixels: 1024, tileErrorTarget: 32 },
    computer: { grid: 'medium', quality: 'medium', maxPixelRatio: 2, scatteringOctaves: 3, dust: true, imageryPixels: 2048, tileErrorTarget: 8 }
};

function isPlatform(value: string | null): value is Platform {
    return value !== null && Object.hasOwn(PLATFORM_PROFILES, value);
}

// iPadOS reports a Mac user agent
function detectPlatform(): Platform {
    const agent = navigator.userAgent;
    const hints = (navigator as Navigator & { userAgentData?: { mobile?: boolean } }).userAgentData;
    if (/iPhone|iPod/.test(agent) || (/Android/.test(agent) && /Mobile/.test(agent)) || hints?.mobile === true) {
        return 'phone';
    }
    if (/iPad|Android/.test(agent) || (/Macintosh/.test(agent) && navigator.maxTouchPoints > 1)) {
        return 'tablet';
    }
    return 'computer';
}

const requested = new URLSearchParams(location.search).get('platform');
export const platform: Platform = isPlatform(requested) ? requested : detectPlatform();

export const activeProfile: PlatformProfile | undefined = !labMode || isPlatform(requested)
    ? PLATFORM_PROFILES[platform] : undefined;
