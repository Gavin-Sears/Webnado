import * as THREE from 'three/webgpu';
import { positionWorld, texture, uniform, vec2 } from 'three/tsl';
import { activeProfile } from '../platform';

// Satellite imagery as one texture over the domain. ?imagery=0 turns it off.
// A TSL color node, since ImageOverlayPlugin uses onBeforeCompile, which WebGPURenderer ignores
export const drapeImagery = new URLSearchParams(location.search).get('imagery') !== '0';

const ION_ASSET = 2;  // Bing Maps Aerial
const TEXTURE_SIZE = activeProfile?.imageryPixels ?? 2048;
const COVERAGE = 1.5;  // of the domain size, so the edge fade has imagery

export class DomainImagery {
    readonly material: THREE.MeshStandardNodeMaterial;
    attribution = '';
    private readonly offset = uniform(new THREE.Vector2());
    private readonly size = uniform(new THREE.Vector2(1, 1));
    // x east, z south
    private readonly center = uniform(new THREE.Vector2());
    requestedCenter: [number, number] = [0, 0];
    private readonly canvas = document.createElement('canvas');
    private readonly map = new THREE.CanvasTexture(this.canvas);
    private request = 0;

    constructor(fallbackColor: THREE.ColorRepresentation) {
        this.map.colorSpace = THREE.SRGBColorSpace;
        this.map.flipY = false;
        this.map.anisotropy = 8;
        this.material = new THREE.MeshStandardNodeMaterial({ color: fallbackColor, roughness: 1 });
    }

    drape(object: THREE.Object3D) {
        object.traverse(child => {
            if (child instanceof THREE.Mesh) {
                child.material = this.material;
            }
        });
    }

    setOffset(x: number, z: number) {
        this.offset.value.set(x, z);
    }

    // Meters. The current imagery stays until the new one is ready.
    async load(latitude: number, longitude: number, eastWest: number, northSouth: number, token: string, east = 0, north = 0) {
        const request = ++this.request;
        this.requestedCenter = [east, north];
        const width = eastWest * COVERAGE;
        const depth = northSouth * COVERAGE;
        const tiles = await bingTiles(token);
        if (request !== this.request) return;
        this.attribution = tiles.attribution;

        const latitudeRadians = THREE.MathUtils.degToRad(latitude);
        // WGS84 meters per degree
        const metersPerLatitude = 111132.954 - 559.822 * Math.cos(2 * latitudeRadians) + 1.175 * Math.cos(4 * latitudeRadians);
        const metersPerLongitude = 111412.84 * Math.cos(latitudeRadians) - 93.5 * Math.cos(3 * latitudeRadians);
        latitude += north / metersPerLatitude;
        longitude += east / metersPerLongitude;
        const westEdge = longitude - width / 2 / metersPerLongitude;
        const eastEdge = longitude + width / 2 / metersPerLongitude;
        const northEdge = latitude + depth / 2 / metersPerLatitude;
        const southEdge = latitude - depth / 2 / metersPerLatitude;

        const pixelsX = width >= depth ? TEXTURE_SIZE : Math.round(TEXTURE_SIZE * width / depth);
        const pixelsY = width >= depth ? Math.round(TEXTURE_SIZE * depth / width) : TEXTURE_SIZE;
        const metersPerPixel = width / pixelsX;
        const zoom = Math.min(tiles.zoomMax, Math.max(1,
            Math.ceil(Math.log2(156543.03 * Math.cos(latitudeRadians) / metersPerPixel))));

        const scale = 2 ** zoom;
        const tileX = (lon: number) => (lon + 180) / 360 * scale;
        const tileY = (lat: number) => {
            const r = THREE.MathUtils.degToRad(lat);
            return (1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2 * scale;
        };
        const x0 = tileX(westEdge), x1 = tileX(eastEdge), y0 = tileY(northEdge), y1 = tileY(southEdge);

        // Resampled to be linear in latitude, like the ground
        const mercator = document.createElement('canvas');
        const tileSize = tiles.tileSize;
        mercator.width = Math.ceil((x1 - x0) * tileSize);
        mercator.height = Math.ceil((y1 - y0) * tileSize);
        const context = mercator.getContext('2d')!;
        const jobs: Promise<void>[] = [];
        for (let ty = Math.floor(y0); ty < y1; ty++) {
            for (let tx = Math.floor(x0); tx < x1; tx++) {
                jobs.push(loadImage(tiles.url(tx, ty, zoom)).then(image => {
                    context.drawImage(image, (tx - x0) * tileSize, (ty - y0) * tileSize, tileSize, tileSize);
                }, () => {}));
            }
        }
        await Promise.all(jobs);
        if (request !== this.request) return;

        this.canvas.width = pixelsX;
        this.canvas.height = pixelsY;
        const output = this.canvas.getContext('2d')!;
        for (let row = 0; row < pixelsY; row++) {
            const lat = northEdge - (row + 0.5) / pixelsY * (northEdge - southEdge);
            const source = (tileY(lat) - y0) * tileSize;
            output.drawImage(mercator, 0, source, mercator.width, 1, 0, row, pixelsX, 1);
        }
        this.map.needsUpdate = true;

        // u west to east, v north to south (flipY is off)
        this.size.value.set(width, depth);
        this.center.value.set(east, -north);
        const earth = positionWorld.xz.sub(this.offset);
        this.material.colorNode = texture(this.map, earth.sub(this.center).div(this.size).add(vec2(0.5)));
        this.material.needsUpdate = true;
    }

    dispose() {
        this.request++;
        this.map.dispose();
        this.material.dispose();
    }
}

interface TileSource {
    url: (x: number, y: number, zoom: number) => string;
    tileSize: number;
    zoomMax: number;
    attribution: string;
}

async function bingTiles(token: string): Promise<TileSource> {
    const endpoint = await fetchJson(`https://api.cesium.com/v1/assets/${ION_ASSET}/endpoint?access_token=${token}`);
    if (endpoint.externalType !== 'BING') {
        throw new Error(`Imagery asset ${ION_ASSET} is ${endpoint.externalType ?? endpoint.type}, expected Bing`);
    }
    const { url, mapStyle, key } = endpoint.options;
    const metadata = (await fetchJson(`${url}/REST/v1/Imagery/Metadata/${mapStyle}?key=${key}&uriScheme=https`))
        .resourceSets[0].resources[0];
    const subdomains: string[] = metadata.imageUrlSubdomains;
    return {
        tileSize: metadata.imageWidth,
        zoomMax: metadata.zoomMax,
        attribution: ['Imagery © Microsoft Bing', ...(endpoint.attributions ?? [])
            .map((a: { html: string }) => a.html.replace(/<[^>]*>/g, '').trim())].filter(Boolean).join(' | '),
        url: (x, y, zoom) => {
            let quadkey = '';
            for (let level = zoom; level > 0; level--) {
                const bit = 1 << (level - 1);
                quadkey += (x & bit ? 1 : 0) + (y & bit ? 2 : 0);
            }
            return metadata.imageUrl
                .replace('{subdomain}', subdomains[(x + y) % subdomains.length])
                .replace('{quadkey}', quadkey)
                .replace('{culture}', 'en-US');
        }
    };
}

async function fetchJson(url: string) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Imagery request returned HTTP ${response.status}`);
    return response.json();
}

function loadImage(url: string): Promise<HTMLImageElement> {
    return new Promise((resolve, reject) => {
        const image = new Image();
        image.crossOrigin = 'anonymous';
        image.onload = () => resolve(image);
        image.onerror = reject;
        image.src = url;
    });
}
