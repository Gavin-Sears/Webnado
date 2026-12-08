import { groundElevation } from './elevation';
import { Box3, Matrix4, MathUtils, Object3D, Sphere, Vector3 } from 'three';
import { OBB, TilesRenderer } from '3d-tiles-renderer';
import { CesiumIonAuthPlugin, GLTFExtensionsPlugin, LoadRegionPlugin, OBBRegion, QuantizedMeshPlugin } from '3d-tiles-renderer/plugins';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

import { constants } from '../shaders/shaders';
import type { Site } from '../stage/stage';
import { settings } from '../platform';

// Load radius, as a multiple of the domain size
const LOAD_MARGIN = 1.2;

export class TileLayer {
    readonly tiles: TilesRenderer;
    private readonly draco = new DRACOLoader();
    private readonly region = new OBBRegion({
        mask: true,
        errorTarget: Infinity,  // the camera still decides the detail
        obb: new OBB(new Box3(
            new Vector3(-constants.domainX, -20000, -constants.domainZ).multiplyScalar(LOAD_MARGIN / 2),
            new Vector3(constants.domainX, 20000, constants.domainZ).multiplyScalar(LOAD_MARGIN / 2)))
    });

    constructor(
        url: string,
        readonly material: number,
        site: Site | undefined,
        assetId: string | undefined,
        onChange: () => void,
        onError: (message: string) => void,
        automaticElevation = true,
        onAnchor?: (latitude: number, longitude: number, elevation: number) => void,
        manualElevation?: number,
        onModel?: (scene: Object3D) => void
    ) {
        this.tiles = new TilesRenderer(url);
        this.tiles.errorTarget = settings.tileErrorTarget;
        this.tiles.lruCache.maxBytesSize = settings.tileCacheMB * 1024 * 1024;
        this.tiles.lruCache.minBytesSize = 0.75 * this.tiles.lruCache.maxBytesSize;
        this.tiles.loadSiblings = settings.loadSiblings;
        this.draco.setDecoderPath('https://www.gstatic.com/draco/versioned/decoders/1.5.7/');
        this.tiles.registerPlugin(new GLTFExtensionsPlugin({ dracoLoader: this.draco }));
        const regions = new LoadRegionPlugin();
        regions.addRegion(this.region);
        this.tiles.registerPlugin(regions);
        if (assetId) {
            this.tiles.registerPlugin(new CesiumIonAuthPlugin({
                apiToken: import.meta.env.VITE_CESIUM_ION_TOKEN,
                assetId,
                autoRefreshToken: true,
                assetTypeHandler(type, tiles) {
                    if (type === 'TERRAIN') {
                        tiles.registerPlugin(new QuantizedMeshPlugin({}));
                    } else {
                        throw new Error(`Unsupported Cesium asset type: ${type}`);
                    }
                }
            }));
        }
        let aligned = site !== undefined;
        this.tiles.addEventListener('load-root-tileset', async () => {
            let latitude = site?.latitude ?? 0;
            let longitude = site?.longitude ?? 0;
            let height = site?.elevation ?? 0;
            if (!site) {
                const sphere = new Sphere();
                this.tiles.getBoundingSphere(sphere);
                if (sphere.center.length() < this.tiles.ellipsoid.radius.x * 0.5) {
                    const local = new Matrix4().makeRotationX(-Math.PI / 2);
                    const center = sphere.center.clone().applyMatrix4(local);
                    local.setPosition(center.negate());
                    local.decompose(this.tiles.group.position, this.tiles.group.quaternion, this.tiles.group.scale);
                    this.tiles.group.updateMatrixWorld(true);
                    this.updateRegion();
                    onChange();
                    return;
                }
                const coordinates = this.tiles.ellipsoid.getPositionToCartographic(sphere.center, {});
                latitude = MathUtils.radToDeg(coordinates.lat);
                longitude = MathUtils.radToDeg(coordinates.lon);
                height = coordinates.height;
            }
            aligned = true;
            if (!site && automaticElevation) {
                this.tiles.group.visible = false;
                try {
                    height = await groundElevation(latitude, longitude);
                } catch (error) {
                    onError(String(error));
                    return;
                }
            }
            if (!site && !automaticElevation && manualElevation !== undefined) height = manualElevation;
            onAnchor?.(latitude, longitude, height);
            this.tiles.group.visible = true;
            const frame = this.tiles.ellipsoid.getEastNorthUpFrame(
                MathUtils.degToRad(latitude), MathUtils.degToRad(longitude), height, new Matrix4()
            );
            const local = new Matrix4().makeRotationX(-Math.PI / 2).multiply(frame.invert());
            local.decompose(this.tiles.group.position, this.tiles.group.quaternion, this.tiles.group.scale);
            this.tiles.group.updateMatrixWorld(true);
            this.updateRegion();
            onChange();
        });
        this.tiles.addEventListener('load-model', event => {
            onModel?.(event.scene);
            if (!aligned) {
                this.tiles.group.updateMatrixWorld(true);
                event.scene.updateWorldMatrix(true, true);
                const bounds = new Box3().setFromObject(event.scene);
                if (event.scene.parent !== this.tiles.group) {
                    bounds.applyMatrix4(this.tiles.group.matrixWorld);
                }
                if (!bounds.isEmpty()) {
                    this.tiles.group.position.y -= bounds.min.y;
                    this.tiles.group.updateMatrixWorld(true);
                    this.updateRegion();
                    aligned = true;
                }
            }
            onChange();
        });
        this.tiles.addEventListener('tile-visibility-change', onChange);
        this.tiles.addEventListener('load-error', event => onError(event.error.message));
    }

    // Call when the tiles group or a parent moves
    updateRegion() {
        this.tiles.group.updateWorldMatrix(true, false);
        this.region.obb.transform.copy(this.tiles.group.matrixWorld).invert();
        this.region.obb.update();
    }

    loadedScenes(): Object3D[] {
        const scenes: Object3D[] = [];
        this.tiles.forEachLoadedModel((scene, tile) => {
            if (!this.tiles.visibleTiles.has(tile)) {
                return;
            }
            const bounds = new Box3().setFromObject(scene);
            if (!bounds.isEmpty()) {
                scenes.push(scene);
            }
        });
        return scenes;
    }

    dispose() {
        this.tiles.dispose();
        this.draco.dispose();
    }
}
