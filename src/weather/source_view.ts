import { GUI } from "lil-gui";

// Inspect → Show comparison. Horizontal sections of the packed NOAA cube
// against one height of the solver, read with readSlice() so the GPU is not
// asked for the whole volume. Rain on these charts is in-air g/kg.
// The Advanced ground-truth folder is separate (src/ui/ground_truth.ts).

import { constants } from "../shaders/shaders";
import type { VolumetricRenderer } from "../renderers/volumetric";
import type { Fields } from "../stage/fields";
import type { WeatherData } from "./noaa_loader";
import { help } from "../ui/help";
import { backgroundAt, METRICS, paintMetricChart, simulationMetrics, spreadOverTime, type ForecastMetrics } from "./forecast_band";
import { readSlice, texel, type SliceRead } from "./slice_readback";
import type { SpatialSample } from "./spatial_weather";

type FieldName = "condensate" | "cloud" | "rain" | "vertical wind";

const FIELD_CHOICES: FieldName[] = ["condensate", "cloud", "rain", "vertical wind"];

function sourceValue(sample: SpatialSample, field: FieldName): number {
    if (field === "cloud") return sample.cloud;
    if (field === "rain") return sample.rain;
    if (field === "condensate") return sample.cloud + sample.rain;
    return sample.vertical;
}

function simulationValue(thermo: SliceRead, velocity: SliceRead | undefined, above: SliceRead | undefined, field: FieldName, x: number, z: number): number {
    if (field !== "vertical wind") {
        const sample = texel(thermo, x, z);
        if (field === "cloud") return sample[2];
        if (field === "rain") return sample[3];
        return sample[2] + sample[3];
    }

    const here = texel(velocity!, x, z)[1];
    const higher = above ? texel(above, x, z)[1] : here;
    return 0.5 * (here + higher);
}

interface SectionRow {
    level: number;
    source: Float32Array;
    simulation: Float32Array;
}

function shapeAmount(value: number, water: boolean): number {
    return water ? value : Math.abs(value);
}

function shapeThreshold(rows: SectionRow[], water: boolean): number {
    let peak = 0;
    for (const row of rows) {
        for (let index = 0; index < row.source.length; index++) {
            peak = Math.max(peak, shapeAmount(row.source[index], water), shapeAmount(row.simulation[index], water));
        }
    }
    return water ? Math.max(0.2, peak * 0.2) : Math.max(0.5, peak * 0.2);
}

function paintCoincident(canvas: HTMLCanvasElement, archive: Float32Array, simulation: Float32Array, threshold: number, water: boolean, cutZ: number) {
    const width = constants.gridX;
    const depth = constants.gridZ;
    canvas.width = width;
    canvas.height = depth;
    const context = canvas.getContext("2d");
    if (!context) return;
    const image = context.createImageData(width, depth);
    for (let z = 0; z < depth; z++) {
        for (let x = 0; x < width; x++) {
            const index = z * width + x;
            const reference = shapeAmount(archive[index], water) > threshold;
            const solver = shapeAmount(simulation[index], water) > threshold;
            const red = Math.min(255, (reference ? 168 : 0) + (solver ? 36 : 0));
            const green = Math.min(255, (reference ? 174 : 0) + (solver ? 188 : 0));
            const blue = Math.min(255, (reference ? 182 : 0) + (solver ? 214 : 0));
            const alpha = reference || solver ? 150 + (reference && solver ? 70 : 0) : 0;
            image.data.set([red, green, blue, alpha], index * 4);
        }
    }
    context.putImageData(image, 0, 0);
    context.strokeStyle = "#e0c48a";
    context.lineWidth = 1;
    const cut = (cutZ + 0.5) / depth * depth;
    context.beginPath();
    context.moveTo(0, cut);
    context.lineTo(width, cut);
    context.stroke();
}

function paintSection(canvas: HTMLCanvasElement, rows: SectionRow[], threshold: number, water: boolean) {
    const width = 560;
    const height = 340;
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.clearRect(0, 0, width, height);
    const { domainX, gridX, gridY, domainY } = constants;
    let reached = 0;
    for (const row of rows) {
        const meters = (row.level + 0.5) / gridY * domainY;
        for (let index = 0; index < gridX; index++) {
            if (shapeAmount(row.source[index], water) > threshold || shapeAmount(row.simulation[index], water) > threshold) {
                reached = Math.max(reached, meters);
            }
        }
    }
    const axisTop = Math.min(domainY, Math.max(2500, reached * 1.3));
    const padLeft = 54;
    const padRight = 16;
    const padTop = 14;
    const padBottom = 36;
    const xOf = (east: number) => padLeft + (width - padLeft - padRight) * (east + domainX / 2) / domainX;
    const yOf = (meters: number) => padTop + (height - padTop - padBottom) * (1 - meters / axisTop);
    context.strokeStyle = "#2c3c4a";
    context.strokeRect(padLeft, padTop, width - padLeft - padRight, height - padTop - padBottom);
    context.fillStyle = "#8ea0ab";
    context.font = "12px system-ui, sans-serif";
    context.textAlign = "center";
    context.fillText("east (km)", padLeft + (width - padLeft - padRight) / 2, height - 8);
    context.save();
    context.translate(16, padTop + (height - padTop - padBottom) / 2);
    context.rotate(-Math.PI / 2);
    context.fillText("height (km)", 0, 0);
    context.restore();
    context.textAlign = "right";
    context.fillText("0", padLeft - 6, height - padBottom + 4);
    context.fillText((axisTop / 1000).toFixed(1), padLeft - 6, padTop + 10);
    context.textAlign = "left";
    context.fillText((-(domainX / 2000)).toFixed(0), padLeft, height - padBottom + 16);
    context.textAlign = "right";
    context.fillText((domainX / 2000).toFixed(0), width - padRight, height - padBottom + 16);
    const band = Math.max(4, (height - padTop - padBottom) * (domainY / gridY * 2) / axisTop);
    for (const row of rows) {
        const meters = (row.level + 0.5) / gridY * domainY;
        const y = yOf(meters);
        fillRuns(context, row.source, y, threshold, water, "rgba(197, 204, 210, 0.55)", xOf, band);
        fillRuns(context, row.simulation, y + 1, threshold, water, "rgba(62, 198, 224, 0.7)", xOf, band);
    }
}

function fillRuns(context: CanvasRenderingContext2D, values: Float32Array, y: number, threshold: number, water: boolean, color: string, xOf: (east: number) => number, band: number) {
    const { gridX, domainX } = constants;
    context.fillStyle = color;
    let start = -1;
    const commit = (end: number) => {
        const east0 = ((start + 0.5) / gridX - 0.5) * domainX;
        const east1 = ((end + 0.5) / gridX - 0.5) * domainX;
        const left = xOf(Math.min(east0, east1));
        const right = xOf(Math.max(east0, east1));
        context.fillRect(left, y - band / 2, Math.max(2, right - left), band);
    };
    for (let x = 0; x <= values.length; x++) {
        const inside = x < values.length && shapeAmount(values[x], water) > threshold;
        if (inside && start < 0) start = x;
        if (!inside && start >= 0) {
            commit(x - 1);
            start = -1;
        }
    }
}

export function buildSourceView(gui: GUI, weather: WeatherData, seconds: () => number, fields: Fields, renderer: VolumetricRenderer) {
    if (!weather.spatial) return;
    const panel = document.createElement("div");
    panel.className = "weather-source-panel";
    panel.hidden = true;
    const maps = document.createElement("section");
    maps.className = "weather-maps";
    const mapTitle = document.createElement("div");
    mapTitle.className = "weather-kicker";
    const figures = document.createElement("div");
    figures.className = "weather-compare";
    const shapeLegend = document.createElement("div");
    shapeLegend.className = "weather-legend";
    shapeLegend.innerHTML = [
        "<span><i class=\"swatch reference\"></i>HRRR, the reference shape</span>",
        "<span><i class=\"swatch solver\"></i>our solver</span>",
        "<span><i class=\"swatch cut\"></i>section line</span>"
    ].join("");
    const planCanvas = document.createElement("canvas");
    planCanvas.className = "weather-plan";
    const sectionCanvas = document.createElement("canvas");
    sectionCanvas.className = "weather-section";
    const mapNote = document.createElement("div");
    mapNote.className = "weather-note";
    const chartBlock = document.createElement("section");
    chartBlock.className = "weather-charts-block";
    const chartTitle = document.createElement("div");
    chartTitle.className = "weather-kicker";
    chartTitle.textContent = "Four quantities at this height";
    const legend = document.createElement("div");
    legend.className = "weather-legend";
    legend.innerHTML = [
        "<span><i class=\"swatch band\"></i>middle 60% of HRRR in this window</span>",
        "<span><i class=\"swatch mean\"></i>HRRR mean</span>",
        "<span><i class=\"swatch sim\"></i>our solver now</span>"
    ].join("");
    const charts = document.createElement("div");
    charts.className = "weather-metrics";
    const metricCanvas = Object.fromEntries(METRICS.map(metric => {
        const canvas = document.createElement("canvas");
        canvas.className = "weather-profile";
        const figure = document.createElement("figure");
        const title = document.createElement("figcaption");
        title.textContent = `${metric.title} (${metric.unit})`;
        figure.append(canvas, title);
        charts.append(figure);
        return [metric.key, canvas];
    })) as Record<keyof ForecastMetrics, HTMLCanvasElement>;
    for (const [canvas, label] of [
        [planCanvas, "Horizontal cut, both shapes"],
        [sectionCanvas, "East–west section, both outlines"]
    ] as const) {
        const figure = document.createElement("figure");
        const title = document.createElement("figcaption");
        title.textContent = label;
        figure.append(canvas, title);
        figures.append(figure);
    }
    const chartNote = document.createElement("div");
    chartNote.className = "weather-note";
    maps.append(mapTitle, shapeLegend, figures, mapNote);
    chartBlock.append(chartTitle, legend, charts, chartNote);
    panel.append(maps, chartBlock);
    document.body.append(panel);

    const state = { visible: false, field: "condensate" as FieldName, height: 1000, refresh: () => void refresh() };
    const folder = gui.addFolder("Simulation and HRRR");
    help(folder, "Same field in the analysis and in the box. The difference is simulation minus HRRR. This is a model analysis, not a photograph or a radar scan.");
    folder.add(state, "visible").name("Show comparison").onChange(() => void refresh());
    folder.add(state, "field", FIELD_CHOICES).name("Field").onChange(() => void refresh());
    folder.add(state, "height", 0, constants.domainY, 100).name("Height above floor (m)").onFinishChange(() => void refresh());
    folder.add(state, "refresh").name("Snapshot");

    let ticket = 0;
    const history: { time: number; sample: ForecastMetrics }[] = [];
    let spreadHeight = -1;
    let spread: ReturnType<typeof spreadOverTime> | undefined;
    async function refresh() {
        const mine = ++ticket;
        panel.hidden = true;
        renderer.setReferenceCompare(state.visible);
        if (!state.visible || !weather.spatial) return;
        mapNote.textContent = "Reading the simulation…";
        try {
            const { gridY, domainY } = constants;
            const level = Math.min(gridY - 1, Math.max(0, Math.floor(state.height / domainY * gridY)));
            const thermoTexture = fields.thermo.textures[fields.thermo.index];
            const velocityTexture = fields.velocity.textures[fields.velocity.index];
            const thermo = await readSlice(thermoTexture, level);
            if (mine !== ticket) return;
            const velocity = await readSlice(velocityTexture, level);
            const above = state.field === "vertical wind" && level + 1 < gridY
                ? await readSlice(velocityTexture, level + 1) : undefined;
            if (mine !== ticket) return;
            const shown = drawSlice(level, thermo, velocity, above);
            const rows = [cutRow(state.field, level, thermo, velocity, above, shown.cutZ)];
            const step = 2;
            for (let y = 0; y < gridY; y += step) {
                if (y === level || mine !== ticket) continue;
                const slice = await readSlice(state.field === "vertical wind" ? velocityTexture : thermoTexture, y);
                const higher = state.field === "vertical wind" && y + 1 < gridY
                    ? await readSlice(velocityTexture, y + 1) : undefined;
                if (mine !== ticket) return;
                rows.push(cutRow(state.field, y, state.field === "vertical wind" ? undefined : slice,
                    state.field === "vertical wind" ? slice : velocity, higher, shown.cutZ));
            }
            rows.sort((left, right) => left.level - right.level);
            const water = state.field !== "vertical wind";
            const threshold = shapeThreshold(rows, water);
            paintCoincident(planCanvas, shown.source, shown.simulation, threshold, water, shown.cutZ);
            paintSection(sectionCanvas, rows, threshold, water);
            const unit = water ? "g/kg" : "m/s";
            const shownMeters = (level + 0.5) / gridY * domainY;
            mapTitle.textContent = "HRRR (gray) vs our solver (cyan)";
            mapNote.textContent = [
                `The shape is where ${state.field} exceeds ${threshold.toFixed(2)} ${unit}.`,
                `Horizontal cut at ${shownMeters.toFixed(0)} m, north up. The gold line is the east–west section.`,
                `On the section, gray and cyan are drawn on the same axes, so a mismatch in width or height is the size error.`,
                "In the world view, gray clouds are NOAA's HRRR and cyan clouds are our solver.",
                `This horizontal cut: bias ${shown.bias.toFixed(2)} ${unit}, RMSE ${shown.rmse.toFixed(2)} ${unit}.`,
                "HRRR is NOAA's analysis, used here as the reference shape."
            ].join(" ");
        } catch (error) {
            if (mine !== ticket) return;
            mapNote.textContent = error instanceof Error ? error.message : "The comparison could not be read.";
        }
    }

    window.setInterval(() => void recordForecast(), 3000);

    async function recordForecast() {
        if (!state.visible || !weather.spatial) return;
        const time = seconds();
        const previous = history[history.length - 1];
        if (previous && time - previous.time < 20) return;
        const { gridY, domainY } = constants;
        const level = Math.min(gridY - 1, Math.max(0, Math.floor(state.height / domainY * gridY)));
        const meters = (level + 0.5) / gridY * domainY;
        const thermo = await readSlice(fields.thermo.textures[fields.thermo.index], level);
        const velocity = await readSlice(fields.velocity.textures[fields.velocity.index], level);
        if (Math.abs(meters - spreadHeight) > 80) {
            history.length = 0;
            spread = undefined;
            spreadHeight = meters;
        }
        history.push({ time, sample: simulationMetrics(thermo, velocity, backgroundAt(weather.spatial, meters)) });
        spread ??= spreadOverTime(weather.spatial, meters);
        const duration = (weather.spatial.manifest.frames - 1) * weather.spatial.manifest.intervalSeconds;
        for (const metric of METRICS) {
            paintMetricChart(metricCanvas[metric.key], duration, spread.times, spread.band, metric.key, history);
        }
    }

    function drawSlice(level: number, thermo: SliceRead, velocity: SliceRead | undefined, above: SliceRead | undefined) {
        const compared = compare(state.field, level, thermo, velocity, above, 1, true);
        if (velocity && weather.spatial) {
            const meters = (level + 0.5) / constants.gridY * constants.domainY;
            if (Math.abs(meters - spreadHeight) > 80) {
                history.length = 0;
                spread = undefined;
                spreadHeight = meters;
            }
            const time = seconds();
            const previous = history[history.length - 1];
            if (!previous || time - previous.time > 20) {
                history.push({
                    time,
                    sample: simulationMetrics(thermo, velocity, backgroundAt(weather.spatial, meters))
                });
            }
            spread ??= spreadOverTime(weather.spatial, meters);
            const duration = (weather.spatial.manifest.frames - 1) * weather.spatial.manifest.intervalSeconds;
            for (const metric of METRICS) {
                paintMetricChart(metricCanvas[metric.key], duration, spread.times, spread.band, metric.key, history);
            }
        }
        const shownMeters = (level + 0.5) / constants.gridY * constants.domainY;
        chartTitle.textContent = `Forecast quantities at ${shownMeters.toFixed(0)} m`;
        chartNote.textContent = "Horizontal axis is the HRRR archive, in hours. The white dot is our solver at the start of the run. Rain is water still in the air, g/kg.";
        return { ...compared, cutZ: strongestColumn(compared.source) };
    }

    function strongestColumn(values: Float32Array): number {
        const width = constants.gridX;
        let best = -Infinity;
        let cut = Math.floor(constants.gridZ / 2);
        for (let z = 0; z < constants.gridZ; z++) {
            let sum = 0;
            for (let x = 0; x < width; x++) sum += values[z * width + x];
            if (sum > best) {
                best = sum;
                cut = z;
            }
        }
        return cut;
    }

    function frameBlend() {
        const sourceWeather = weather.spatial!;
        const duration = Math.max(0, (sourceWeather.manifest.frames - 1) * sourceWeather.manifest.intervalSeconds);
        const time = Math.max(0, Math.min(seconds(), duration));
        const frame = Math.min(Math.floor(time / Math.max(sourceWeather.manifest.intervalSeconds, 1)), Math.max(0, sourceWeather.manifest.frames - 2));
        const blend = sourceWeather.manifest.frames < 2 ? 0 : time / sourceWeather.manifest.intervalSeconds - frame;
        return { sourceWeather, frame, blend: Math.min(1, Math.max(0, blend)) };
    }

    function cutRow(field: FieldName, level: number, thermo: SliceRead | undefined, velocity: SliceRead | undefined, above: SliceRead | undefined, cutZ: number): SectionRow {
        const { gridX, gridY, gridZ, domainX, domainY, domainZ } = constants;
        const source = new Float32Array(gridX);
        const simulation = new Float32Array(gridX);
        const sampleHeight = (level + 0.5) / gridY * domainY;
        const south = ((cutZ + 0.5) / gridZ - 0.5) * domainZ;
        const { sourceWeather, frame, blend } = frameBlend();
        const laterFrame = Math.min(frame + 1, sourceWeather.manifest.frames - 1);
        for (let x = 0; x < gridX; x++) {
            const east = ((x + 0.5) / gridX - 0.5) * domainX;
            const earlier = sourceWeather.sample(east, sampleHeight, south, frame);
            const later = sourceWeather.sample(east, sampleHeight, south, laterFrame);
            source[x] = sourceValue(earlier, field) * (1 - blend) + sourceValue(later, field) * blend;
            simulation[x] = simulationValue(thermo ?? velocity!, velocity, above, field, x, cutZ);
        }
        return { level, source, simulation };
    }

    function compare(field: FieldName, level: number, thermo: SliceRead | undefined, velocity: SliceRead | undefined, above: SliceRead | undefined, stride: number, keep: boolean) {
        const sourceWeather = weather.spatial!;
        const time = Math.max(0, Math.min(seconds(), (sourceWeather.manifest.frames - 1) * sourceWeather.manifest.intervalSeconds));
        const last = Math.max(0, sourceWeather.manifest.frames - 1);
        const frame = Math.min(Math.floor(time / Math.max(sourceWeather.manifest.intervalSeconds, 1)), last);
        const next = Math.min(frame + 1, last);
        const blend = next === frame ? 0 : time / sourceWeather.manifest.intervalSeconds - frame;
        const { gridX, gridY, gridZ, domainX, domainY, domainZ } = constants;
        const sampleHeight = (level + 0.5) / gridY * domainY;
        const sliceSource = new Float32Array(keep ? gridX * gridZ : 0);
        const sliceSim = new Float32Array(keep ? gridX * gridZ : 0);
        const sliceDiff = new Float32Array(keep ? gridX * gridZ : 0);
        let sum = 0;
        let count = 0;
        let bias = 0;
        let shared = 0;
        const magnitudes: number[] = [];
        for (let z = 0; z < gridZ; z += stride) {
            for (let x = 0; x < gridX; x += stride) {
                const east = ((x + 0.5) / gridX - 0.5) * domainX;
                const south = ((z + 0.5) / gridZ - 0.5) * domainZ;
                const earlier = sourceWeather.sample(east, sampleHeight, south, frame);
                const later = sourceWeather.sample(east, sampleHeight, south, next);
                const observed = sourceValue(earlier, field) * (1 - blend) + sourceValue(later, field) * blend;
                const simulated = simulationValue(thermo ?? velocity!, velocity, above, field, x, z);
                const difference = simulated - observed;
                if (keep) {
                    const index = z * gridX + x;
                    sliceSource[index] = observed;
                    sliceSim[index] = simulated;
                    sliceDiff[index] = difference;
                    shared = Math.max(shared, observed, simulated, -observed, -simulated);
                    if (Number.isFinite(difference)) magnitudes.push(Math.abs(difference));
                }
                if (Number.isFinite(difference)) {
                    bias += difference;
                    sum += difference * difference;
                    count += 1;
                }
            }
        }
        magnitudes.sort((left, right) => left - right);
        return {
            source: sliceSource,
            simulation: sliceSim,
            difference: sliceDiff,
            shared,
            signed: magnitudes.length ? magnitudes[Math.min(magnitudes.length - 1, Math.floor(magnitudes.length * 0.98))] : 0,
            bias: count > 0 ? bias / count : 0,
            rmse: count > 0 ? Math.sqrt(sum / count) : 0
        };
    }
}
