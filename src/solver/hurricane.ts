import { constants } from '../shaders/shaders';
import type { Fields } from '../stage/fields';
import { VortexProfile } from './vortex_profile';

export function tropicalAtmosphere(): Float32Array {
    const values = new Float32Array(constants.atmosphereSlices * 8);
    const layerHeight = constants.domainY / constants.atmosphereSlices;
    let pressure = 101000;
    for (let layer = 0; layer < constants.atmosphereSlices; layer++) {
        const height = (layer + 0.5) * layerHeight;
        const temperature = 299.5 - 0.0065 * Math.min(height, 14500);
        const scaleHeight = 287.05 * temperature / 9.80665;
        const midpointPressure = pressure * Math.exp(-0.5 * layerHeight / scaleHeight);
        const celsius = temperature - 273.15;
        const vaporPressure = 611.2 * Math.exp(17.67 * celsius / (243.5 + celsius));
        const humidity = 0.32 + 0.43 * Math.exp(-height / 3900);
        const vapor = 622 * humidity * vaporPressure / (midpointPressure - humidity * vaporPressure);
        const theta = temperature * (100000 / midpointPressure) ** (287.05 / 1004);
        const density = midpointPressure / (287.05 * temperature * (1 + 0.00061 * vapor));
        values.set([theta, vapor, 0, 0, midpointPressure, temperature, density, 0], layer * 8);
        pressure *= Math.exp(-layerHeight / scaleHeight);
    }
    return values;
}

export class HurricaneExperiment {
    elapsed = 0;
    ringWind = 0;
    windRadiusKm = 0;
    inflow = 0;
    readonly windHeight = 0.5 * constants.domainY / constants.gridY;

    private readonly profile = new VortexProfile();
    private measuring = false;
    private nextSample = 0;
    private generation = 0;

    reset() {
        this.generation++;
        this.elapsed = 0;
        this.ringWind = 0;
        this.windRadiusKm = 0;
        this.inflow = 0;
        this.nextSample = 0;
    }

    async observe(fields: Fields) {
        if (this.measuring || this.elapsed < this.nextSample || this.elapsed === 0) return;
        const elapsed = this.elapsed;
        const generation = this.generation;
        this.nextSample = (Math.floor(elapsed / 300) + 1) * 300;
        this.measuring = true;
        try {
            const rings = await this.profile.measure(fields, [0, this.windHeight, 0], 10000);
            if (generation !== this.generation || !rings.length) return;
            const strongest = rings.reduce((best, ring) => ring.tangential > best.tangential ? ring : best);
            this.ringWind = strongest.tangential;
            this.windRadiusKm = strongest.radius / 1000;
            this.inflow = Math.max(0, ...rings.map(ring => -ring.outward));
        } catch (error) {
            if (generation === this.generation) console.warn('Hurricane wind measurement failed', error);
        } finally {
            this.measuring = false;
        }
    }

    destroy() {
        this.generation++;
        this.profile.destroy();
    }
}
