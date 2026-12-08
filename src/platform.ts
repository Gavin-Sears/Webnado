// Per-platform settings. Lab mode uses LAB_SETTINGS unless ?platform=phone|tablet|computer is given.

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
    tileCacheMB: number;      // shared by all tile layers
    loadSiblings: boolean;
    snapshotDomain: string;   // domain for single-snapshot HRRR cases
}

// TODO(performance sweep): replace with measured settings
// Phones keep the 32 km snapshot domain so their low grid stays at 500 m cells
export const PLATFORM_PROFILES: Record<Platform, PlatformProfile> = {
    phone: { grid: 'low', quality: 'minimum', maxPixelRatio: 1, scatteringOctaves: 1, dust: false, imageryPixels: 512, tileErrorTarget: 64, tileCacheMB: 64, loadSiblings: false, snapshotDomain: 'storm-focus' },
    tablet: { grid: 'low', quality: 'minimum', maxPixelRatio: 1, scatteringOctaves: 1, dust: false, imageryPixels: 1024, tileErrorTarget: 48, tileCacheMB: 128, loadSiblings: false, snapshotDomain: 'supercell' },
    computer: { grid: 'medium', quality: 'medium', maxPixelRatio: 2, scatteringOctaves: 3, dust: true, imageryPixels: 2048, tileErrorTarget: 8, tileCacheMB: 400, loadSiblings: true, snapshotDomain: 'supercell' }
};

const LAB_SETTINGS: PlatformProfile = { ...PLATFORM_PROFILES.computer, maxPixelRatio: Infinity };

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

export const usesPlatformProfile = !labMode || isPlatform(requested);
export const settings: PlatformProfile = usesPlatformProfile ? PLATFORM_PROFILES[platform] : LAB_SETTINGS;
