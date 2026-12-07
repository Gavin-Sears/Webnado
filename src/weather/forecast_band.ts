import { constants } from "../shaders/shaders";
import type { SliceRead } from "./slice_readback";
import { texel } from "./slice_readback";
import type { SpatialSample, SpatialWeather } from "./spatial_weather";

// Quantities the Inspect comparison charts actually draw (source_view.ts).
// Rain is rain water still in the air, in g/kg. The packed cube has no
// rain-gauge total in millimeters, so these charts do not show one.
export interface ForecastMetrics {
    temperature: number;
    wind: number;
    humidity: number;
    rain: number;
}

export interface ForecastSpread {
    mean: ForecastMetrics;
    low: ForecastMetrics;
    high: ForecastMetrics;
}

export const METRICS: { key: keyof ForecastMetrics; title: string; unit: string }[] = [
    { key: "temperature", title: "Temperature", unit: "°C" },
    { key: "wind", title: "Wind", unit: "m/s" },
    { key: "humidity", title: "Humidity", unit: "%" },
    { key: "rain", title: "Rain water", unit: "g/kg" }
];

export interface BackgroundState {
    theta: number;
    vapor: number;
    pressure: number;
}

function relativeHumidity(vapor: number, celsius: number, pressure: number): number {
    const saturation = 611.2 * Math.exp(17.67 * celsius / (celsius + 243.5));
    const capacity = 622 * saturation / Math.max(pressure - saturation, 1);
    return 100 * vapor / Math.max(capacity, 0.01);
}

function fromArchive(sample: SpatialSample): ForecastMetrics {
    const celsius = sample.temperature - 273.15;
    return {
        temperature: celsius,
        wind: Math.hypot(sample.east, sample.south),
        humidity: relativeHumidity(sample.vapor, celsius, sample.pressure),
        rain: sample.rain
    };
}

function percentile(values: number[], fraction: number): number {
    if (values.length === 0) return 0;
    const sorted = [...values].sort((left, right) => left - right);
    const index = Math.min(sorted.length - 1, Math.round((sorted.length - 1) * fraction));
    return sorted[index];
}

function summarize(samples: ForecastMetrics[]): ForecastSpread {
    const spread = {} as ForecastSpread;
    const empty = { temperature: 0, wind: 0, humidity: 0, rain: 0 };
    spread.mean = { ...empty };
    spread.low = { ...empty };
    spread.high = { ...empty };
    for (const key of METRICS.map(metric => metric.key)) {
        const values = samples.map(sample => sample[key]).filter(Number.isFinite);
        const total = values.reduce((sum, value) => sum + value, 0);
        spread.mean[key] = values.length ? total / values.length : 0;
        spread.low[key] = percentile(values, 0.2);
        spread.high[key] = percentile(values, 0.8);
    }
    return spread;
}

// The band is the spread of HRRR inside the simulation window, not a set of
// separate tornado tracks. A wide band means the next hour still depends on
// where in the box you stand.
export function archiveSpread(weather: SpatialWeather, height: number, time: number): ForecastSpread {
    const duration = (weather.manifest.frames - 1) * weather.manifest.intervalSeconds;
    const clamped = Math.max(0, Math.min(time, duration));
    const frame = Math.min(Math.floor(clamped / weather.manifest.intervalSeconds), weather.manifest.frames - 2);
    const blend = clamped / weather.manifest.intervalSeconds - frame;
    const { gridX, gridZ, domainX, domainZ } = constants;
    const stride = Math.max(4, Math.floor(gridX / 16));
    const samples: ForecastMetrics[] = [];
    for (let z = 0; z < gridZ; z += stride) {
        for (let x = 0; x < gridX; x += stride) {
            const east = ((x + 0.5) / gridX - 0.5) * domainX;
            const south = ((z + 0.5) / gridZ - 0.5) * domainZ;
            const earlier = fromArchive(weather.sample(east, height, south, frame));
            const later = fromArchive(weather.sample(east, height, south, frame + 1));
            samples.push({
                temperature: earlier.temperature * (1 - blend) + later.temperature * blend,
                wind: earlier.wind * (1 - blend) + later.wind * blend,
                humidity: earlier.humidity * (1 - blend) + later.humidity * blend,
                rain: earlier.rain * (1 - blend) + later.rain * blend
            });
        }
    }
    return summarize(samples);
}

export function backgroundAt(weather: SpatialWeather, height: number): BackgroundState {
    const column = weather.referenceColumn(constants.atmosphereSlices, constants.domainY, constants.domainX, constants.domainZ);
    const position = height / constants.domainY * constants.atmosphereSlices - 0.5;
    const lower = Math.max(0, Math.min(constants.atmosphereSlices - 2, Math.floor(position)));
    const mix = Math.min(1, Math.max(0, position - lower));
    const at = (channel: number) => column[lower * 8 + channel] * (1 - mix) + column[(lower + 1) * 8 + channel] * mix;
    return { theta: at(0), vapor: at(1), pressure: at(4) };
}

export function simulationMetrics(thermo: SliceRead, velocity: SliceRead, background: BackgroundState): ForecastMetrics {
    const samples: ForecastMetrics[] = [];
    const stride = Math.max(2, Math.floor(thermo.width / 32));
    for (let z = 0; z < thermo.depth; z += stride) {
        for (let x = 0; x < thermo.width; x += stride) {
            const state = texel(thermo, x, z);
            const motion = texel(velocity, x, z);
            const theta = state[0] + background.theta;
            const celsius = theta * (background.pressure / 1e5) ** 0.2857 - 273.15;
            const vapor = Math.max(0, state[1] + background.vapor);
            samples.push({
                temperature: celsius,
                wind: Math.hypot(motion[0], motion[2]),
                humidity: relativeHumidity(vapor, celsius, background.pressure),
                rain: Math.max(0, state[3])
            });
        }
    }
    return summarize(samples).mean;
}

export function paintOverlay(canvas: HTMLCanvasElement, archive: Float32Array, simulation: Float32Array, scale: number) {
    const width = canvas.width = Math.round(Math.sqrt(archive.length));
    const height = archive.length / width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) return;
    const image = context.createImageData(width, height);
    for (let index = 0; index < archive.length; index++) {
        const archiveTone = scale > 0 ? Math.min(1, Math.max(0, archive[index] / scale)) : 0;
        const simulationTone = scale > 0 ? Math.min(1, Math.max(0, simulation[index] / scale)) : 0;
        image.data.set([
            Math.round(230 * simulationTone),
            Math.round(50 * Math.min(archiveTone, simulationTone)),
            Math.round(230 * archiveTone),
            Math.round(30 + 200 * Math.max(archiveTone, simulationTone))
        ], index * 4);
    }
    context.putImageData(image, 0, 0);
}

export function spreadOverTime(weather: SpatialWeather, height: number): { times: number[]; band: ForecastSpread[] } {
    const duration = Math.max(1, (weather.manifest.frames - 1) * weather.manifest.intervalSeconds);
    const times: number[] = [];
    for (let time = 0; time <= duration; time += duration / 8) times.push(time);
    return { times, band: times.map(time => archiveSpread(weather, height, time)) };
}

function tickLabel(key: keyof ForecastMetrics, value: number): string {
    if (key === "humidity") return value.toFixed(0);
    if (key === "rain") return value.toFixed(2);
    return value.toFixed(1);
}

export function paintMetricChart(
    canvas: HTMLCanvasElement,
    duration: number,
    times: number[],
    band: ForecastSpread[],
    key: keyof ForecastMetrics,
    history: { time: number; sample: ForecastMetrics }[]
) {
    const width = canvas.width = 340;
    const plotHeight = canvas.height = 180;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, width, plotHeight);
    const archivedLow = band.map(item => item.low[key]);
    const archivedHigh = band.map(item => item.high[key]);
    const simulated = history.map(item => item.sample[key]);
    let low = Math.min(...archivedLow, ...(simulated.length ? simulated : archivedLow));
    let high = Math.max(...archivedHigh, ...(simulated.length ? simulated : archivedHigh));
    if (high - low < 1e-3) high = low + 1;
    const padLeft = 46;
    const padRight = 14;
    const padTop = 16;
    const padBottom = 28;
    const xOf = (time: number) => padLeft + (width - padLeft - padRight) * time / duration;
    const yOf = (value: number) => padTop + (plotHeight - padTop - padBottom) * (1 - (value - low) / (high - low));
    context.font = "11px system-ui, sans-serif";
    context.fillStyle = "#8ea0ab";
    context.textAlign = "right";
    context.fillText(tickLabel(key, high), padLeft - 6, padTop + 4);
    context.fillText(tickLabel(key, low), padLeft - 6, plotHeight - padBottom);
    context.textAlign = "left";
    context.fillText("0 h", padLeft, plotHeight - 8);
    context.textAlign = "right";
    context.fillText(`${Math.round(duration / 3600)} h`, width - padRight, plotHeight - 8);
    context.beginPath();
    band.forEach((item, index) => context.lineTo(xOf(times[index]), yOf(item.high[key])));
    for (let index = band.length - 1; index >= 0; index--) context.lineTo(xOf(times[index]), yOf(band[index].low[key]));
    context.closePath();
    context.fillStyle = "rgba(125, 168, 196, 0.35)";
    context.fill();
    context.beginPath();
    context.strokeStyle = "#e0c48a";
    context.lineWidth = 1.5;
    band.forEach((item, index) => {
        const x = xOf(times[index]);
        const y = yOf(item.mean[key]);
        if (index === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
    });
    context.stroke();
    if (history.length > 0) {
        const span = history[history.length - 1].time - history[0].time;
        context.fillStyle = "#f4f7f8";
        context.strokeStyle = "#f4f7f8";
        if (span < duration * 0.04) {
            const item = history[history.length - 1];
            context.beginPath();
            context.arc(xOf(Math.min(item.time, duration)), yOf(item.sample[key]), 4, 0, Math.PI * 2);
            context.fill();
        } else {
            context.beginPath();
            history.forEach((item, index) => {
                const x = xOf(Math.min(item.time, duration));
                const y = yOf(item.sample[key]);
                if (index === 0) context.moveTo(x, y);
                else context.lineTo(x, y);
            });
            context.stroke();
        }
    }
}
