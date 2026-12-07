import { constants } from "../shaders/shaders";
import type { Fields } from "../stage/fields";
import type { WeatherData } from "./noaa_loader";
import { readCenterProfile } from "./slice_readback";

const KAPPA = 0.2857;

interface WrfColumn {
    phase?: string;
    message?: string;
    elapsed?: number | null;
    heights: number[];
    temperature: number[];
    wind: number[];
}

// Live center-column profiles, drawn every second into the Advanced folder
// (ground_truth.ts). Height is the vertical axis, in meters above the
// ground. Temperature (°C) and wind speed (m/s) are horizontal.
// Red is the WRF time series at the tslist station. Blue is the solver
// at the domain center. The fetch sends the solver's elapsed seconds as t.
// The server returns the latest WRF step that is not ahead of that time,
// so a finished hour does not draw minute 60 while the solver is at minute 15.
// Solver temperature is (theta' + background theta) * (p/1e5)^KAPPA.
// KAPPA is Rd/cp, the same Poisson exponent the solver uses for temperature.
export function startProfileGraphs(weather: WeatherData, seconds: () => number, fields: Fields, mount: HTMLElement) {
    if (!weather.spatial) return;
    const caseId = (new URLSearchParams(location.search).get("weather") ?? "").match(/custom-\d{8}-\d{2}z/)?.[0];
    const panel = document.createElement("div");
    panel.className = "ground-graphs";
    const title = document.createElement("div");
    title.className = "weather-kicker";
    title.textContent = "Center column";
    const temperature = document.createElement("canvas");
    const wind = document.createElement("canvas");
    const note = document.createElement("div");
    note.className = "weather-note";
    note.textContent = "Red is WRF at this location. Blue is the solver. Updated every second.";
    panel.append(title, temperature, wind, note);
    mount.append(panel);

    const { gridX, gridY, gridZ, domainY, atmosphereSlices } = constants;
    const x = Math.min(gridX - 2, Math.floor(gridX / 2));
    const z = Math.min(gridZ - 2, Math.floor(gridZ / 2));
    const heights = Array.from({ length: gridY }, (_, level) => (level + 0.5) / gridY * domainY);
    let busy = false;
    let wrf: WrfColumn = { heights: [], temperature: [], wind: [] };

    const tick = async () => {
        if (busy || !weather.spatial) return;
        busy = true;
        try {
            const elapsed = Math.max(0, seconds());
            if (caseId) {
                const response = await fetch(`/api/wrf-profile?id=${caseId}&t=${Math.round(elapsed)}`);
                if (response.ok) wrf = await response.json() as WrfColumn;
            }
            const column = await readCenterProfile(
                fields.thermo.textures[fields.thermo.index],
                fields.velocity.textures[fields.velocity.index],
                weather.atmosphereBuffer,
                atmosphereSlices * 8 * 4,
                x, z,
            );
            const solverTemperature: number[] = [];
            const solverWind: number[] = [];
            for (let level = 0; level < gridY; level++) {
                const base = background(column.atmosphere, atmosphereSlices, gridY, level);
                const value = (column.thetaPrime[level] + base.theta) * Math.pow(base.pressure / 1e5, KAPPA);
                solverTemperature.push(value - 273.15);
                solverWind.push(Math.hypot(column.east[level], column.south[level]));
            }
            const redTemperature = wrf.heights.length ? { heights: wrf.heights, values: wrf.temperature } : null;
            const redWind = wrf.heights.length ? { heights: wrf.heights, values: wrf.wind } : null;
            paint(temperature, redTemperature, { heights, values: solverTemperature }, "Temperature (°C)", "Height (m)");
            paint(wind, redWind, { heights, values: solverWind }, "Wind speed (m/s)", "Height (m)");
            const wrfClock = wrf.elapsed == null ? "waiting" : `${Math.round(wrf.elapsed)} s`;
            title.textContent = `Center column · solver ${Math.round(elapsed)} s · WRF ${wrfClock}`;
            note.textContent = wrf.heights.length
                ? "Red is WRF at the same lead time as the solver, to the nearest saved step. Blue is the solver. Updated every second."
                : (wrf.message || "Red is waiting for WRF to write its first profile. Blue is the solver.");
        } catch (error) {
            note.textContent = error instanceof Error ? error.message : "The profile could not be read.";
        } finally {
            busy = false;
        }
    };
    void tick();
    window.setInterval(() => void tick(), 1000);
}

function background(atmosphere: Float32Array, slices: number, gridY: number, level: number) {
    const slice = Math.min(slices - 1, Math.max(0, (level + 0.5) / gridY * slices - 0.5));
    const lower = Math.floor(slice);
    const upper = Math.min(lower + 1, slices - 1);
    const mix = slice - lower;
    const at = (index: number, channel: number) => atmosphere[index * 8 + channel];
    return {
        theta: at(lower, 0) * (1 - mix) + at(upper, 0) * mix,
        pressure: at(lower, 4) * (1 - mix) + at(upper, 4) * mix,
    };
}

function paint(
    canvas: HTMLCanvasElement,
    red: { heights: number[]; values: number[] } | null,
    blue: { heights: number[]; values: number[] },
    valueLabel: string,
    heightLabel: string,
) {
    const width = 340;
    const height = 240;
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.fillStyle = "#10141c";
    context.fillRect(0, 0, width, height);
    const padLeft = 52;
    const padRight = 14;
    const padTop = 16;
    const padBottom = 36;
    const values = [...(red?.values ?? []), ...blue.values].filter(value => Number.isFinite(value));
    const low = values.length ? Math.min(...values) : 0;
    const high = values.length ? Math.max(...values) : 1;
    const span = Math.max(high - low, 1);
    const xMin = low - span * 0.08;
    const xMax = high + span * 0.08;
    const yMax = Math.max(1, ...blue.heights, ...(red?.heights ?? []));
    const plotWidth = width - padLeft - padRight;
    const plotHeight = height - padTop - padBottom;
    const xOf = (value: number) => padLeft + plotWidth * (value - xMin) / (xMax - xMin);
    const yOf = (meters: number) => padTop + plotHeight * (1 - meters / yMax);
    context.strokeStyle = "#2c3644";
    context.strokeRect(padLeft, padTop, plotWidth, plotHeight);
    context.fillStyle = "#c5d0dc";
    context.font = "11px system-ui, sans-serif";
    context.textAlign = "center";
    context.fillText(valueLabel, padLeft + plotWidth / 2, height - 8);
    context.textAlign = "left";
    context.fillText(xMin.toFixed(0), padLeft, height - 22);
    context.textAlign = "right";
    context.fillText(xMax.toFixed(0), width - padRight, height - 22);
    context.fillText(yMax.toFixed(0), padLeft - 6, padTop + 10);
    context.fillText("0", padLeft - 6, padTop + plotHeight);
    context.save();
    context.translate(14, padTop + plotHeight / 2);
    context.rotate(-Math.PI / 2);
    context.textAlign = "center";
    context.fillText(heightLabel, 0, 0);
    context.restore();
    const draw = (series: { heights: number[]; values: number[] }, color: string) => {
        context.beginPath();
        series.values.forEach((value, index) => {
            const x = xOf(value);
            const y = yOf(series.heights[index]);
            if (index === 0) context.moveTo(x, y);
            else context.lineTo(x, y);
        });
        context.strokeStyle = color;
        context.lineWidth = 1.6;
        context.stroke();
    };
    if (red && red.values.length) draw(red, "#ff4d3a");
    draw(blue, "#3aa0ff");
    context.font = "11px system-ui, sans-serif";
    context.textAlign = "left";
    context.fillStyle = "#ff4d3a";
    context.fillText("WRF", padLeft + 8, padTop + 14);
    context.fillStyle = "#3aa0ff";
    context.fillText("Solver", padLeft + 48, padTop + 14);
}
