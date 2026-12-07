import type { Stage } from '../stage/stage';
import { TopView } from '../solver/top_view';
import { constants } from '../shaders/shaders';
import { loadGoesFrame, MAX_GOES_HOUR, type GoesFrame } from '../weather/goes';

// Bottom-left widget: GOES-East visible imagery next to the simulation's own top view, once per simulated hour.
// The simulation is captured at each hour mark even while the widget is hidden, so turning it on later still
// shows earlier hours; satellite frames are only fetched while it is shown.

const HOUR = 3600;
// A capture taken this long after the hour mark still counts for that hour.
const CAPTURE_WINDOW = 600;
const BRIGHT = 0.3;

interface Capture {
    albedo: Float32Array;
    elapsed: number;
}

type FrameState = GoesFrame | Error | 'loading';

function element<K extends keyof HTMLElementTagNameMap>(tag: K, className = '', text = ''): HTMLElementTagNameMap[K] {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
}

function clock(seconds: number): string {
    const total = Math.max(0, Math.round(seconds));
    const minutes = Math.floor(total / 60) % 60;
    return `+${Math.floor(total / 3600)}:${String(minutes).padStart(2, '0')}`;
}

function utcTime(iso: string): string {
    return new Date(iso).toISOString().slice(11, 16) + ' UTC';
}

// Square-root brightness, as a display stretch shared by both images
function shade(albedo: number): number {
    return Math.round(255 * Math.sqrt(Math.max(0, Math.min(1, albedo))));
}

function draw(canvas: HTMLCanvasElement, width: number, height: number, albedoAt: (x: number, y: number) => number | undefined) {
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d')!;
    const image = context.createImageData(width, height);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const value = albedoAt(x, y);
            const index = 4 * (y * width + x);
            const level = value === undefined ? 0 : shade(value);
            image.data.set(value === undefined ? [70, 20, 30, 255] : [level, level, level, 255], index);
        }
    }
    context.putImageData(image, 0, 0);
}

function summary(values: number[]): string {
    if (!values.length) return '';
    const bright = values.filter(value => value > BRIGHT).length / values.length;
    const mean = values.reduce((total, value) => total + value, 0) / values.length;
    return `Bright cloud ${(100 * bright).toFixed(1)}% · mean albedo ${mean.toFixed(2)}`;
}

export class SatelliteCompare {
    private readonly root = element('section', 'satellite-compare');
    private readonly topView: TopView;
    private readonly captures = new Map<number, Capture>();
    private readonly frames = new Map<number, FrameState>();
    private readonly goesCanvas = element('canvas');
    private readonly simCanvas = element('canvas');
    private readonly goesCaption = element('p', 'satellite-caption');
    private readonly simCaption = element('p', 'satellite-caption');
    private readonly goesStats = element('p', 'satellite-stats');
    private readonly simStats = element('p', 'satellite-stats');
    private readonly goesMessage = element('p', 'satellite-message');
    private readonly hourLabel = element('span', 'satellite-hour');
    private readonly previous = element('button', '', '◀');
    private readonly next = element('button', '', '▶');
    private readonly upcoming = element('p', 'satellite-note');
    private readonly parallax = element('p', 'satellite-note');
    private pinned: number | undefined;
    private resetVersion: number;
    private lastElapsed = 0;
    private shown = false;
    private drawn = '';

    constructor(private readonly stage: Stage, private readonly manifestUrl: string, onClose: () => void) {
        this.topView = new TopView(stage.fields, stage.weather.spatialColumn);
        this.resetVersion = stage.solver.resetVersion;

        const header = element('header', 'satellite-header');
        header.append(element('h2', '', 'Satellite vs simulation · top view'));
        const close = element('button', 'satellite-close', '×');
        close.setAttribute('aria-label', 'Hide satellite comparison');
        close.addEventListener('click', onClose);
        header.append(close);

        const pane = (title: string, canvas: HTMLCanvasElement, caption: HTMLElement, stats: HTMLElement, message?: HTMLElement) => {
            const figure = element('figure', 'satellite-pane');
            const frame = element('div', 'satellite-image');
            frame.append(canvas);
            if (message) frame.append(message);
            const label = element('figcaption');
            label.append(element('strong', '', title), caption, stats);
            figure.append(frame, label);
            return figure;
        };
        const panes = element('div', 'satellite-panes');
        panes.append(pane('GOES-East visible', this.goesCanvas, this.goesCaption, this.goesStats, this.goesMessage),
            pane('Simulation', this.simCanvas, this.simCaption, this.simStats));

        const navigation = element('div', 'satellite-navigation');
        this.previous.setAttribute('aria-label', 'Earlier hour');
        this.next.setAttribute('aria-label', 'Later hour');
        this.previous.addEventListener('click', () => this.browse(-1));
        this.next.addEventListener('click', () => this.browse(1));
        navigation.append(this.previous, this.hourLabel, this.next);

        const caveat = element('p', 'satellite-note',
            'Compare cloud amount and size, not exact positions. Ice clouds such as cirrus are not simulated.');
        this.root.append(header, panes, navigation, this.upcoming, caveat, this.parallax);
        this.root.hidden = true;
        document.body.append(this.root);
        setInterval(() => this.tick(), 500);
        this.tick();
    }

    show(visible: boolean) {
        this.shown = visible;
        this.root.hidden = !visible;
        this.drawn = '';
        this.tick();
    }

    private get latest(): number | undefined {
        return this.captures.size ? Math.max(...this.captures.keys()) : undefined;
    }

    private browse(step: number) {
        const latest = this.latest;
        if (latest === undefined) return;
        const hour = Math.max(0, Math.min(latest, (this.pinned ?? latest) + step));
        this.pinned = hour === latest ? undefined : hour;
        this.tick();
    }

    private tick() {
        const { solver } = this.stage;
        const elapsed = solver.storm.elapsed;
        if (solver.resetVersion !== this.resetVersion || elapsed + 1 < this.lastElapsed) {
            this.resetVersion = solver.resetVersion;
            this.captures.clear();
            this.pinned = undefined;
            this.drawn = '';
        }
        this.lastElapsed = elapsed;
        const reached = Math.floor(elapsed / HOUR);
        if (reached <= MAX_GOES_HOUR && !this.captures.has(reached) && elapsed - reached * HOUR <= CAPTURE_WINDOW) {
            void this.topView.capture().then(albedo => {
                if (albedo && solver.resetVersion === this.resetVersion) {
                    this.captures.set(reached, { albedo, elapsed });
                    this.drawn = '';
                }
            });
        }
        if (!this.shown) return;
        const hour = this.pinned ?? this.latest ?? 0;
        for (const wanted of [hour, Math.min(reached + 1, MAX_GOES_HOUR)]) this.fetch(wanted);
        this.render(hour, elapsed, reached);
    }

    private fetch(hour: number) {
        if (this.frames.has(hour)) return;
        this.frames.set(hour, 'loading');
        loadGoesFrame(this.manifestUrl, hour).then(
            frame => this.frames.set(hour, frame),
            error => this.frames.set(hour, error instanceof Error ? error : new Error(String(error)))
        ).finally(() => { this.drawn = ''; });
    }

    private render(hour: number, elapsed: number, reached: number) {
        const latest = this.latest;
        this.hourLabel.textContent = `Hour +${hour}${this.pinned === undefined ? '' : ' (pinned)'}`;
        this.previous.disabled = latest === undefined || hour <= 0;
        this.next.disabled = latest === undefined || hour >= latest;
        const nextHour = reached + 1;
        this.upcoming.textContent = nextHour > MAX_GOES_HOUR
            ? `Satellite frames cover the first ${MAX_GOES_HOUR} simulated hours.`
            : `Simulated ${clock(elapsed)} · next pair at +${nextHour}:00 (in ${Math.ceil((nextHour * HOUR - elapsed) / 60)} simulated min)`;

        const frame = this.frames.get(hour);
        const capture = this.captures.get(hour);
        const key = `${hour}|${frame instanceof Error ? 'error' : frame === 'loading' ? 'loading' : frame ? 'frame' : ''}|${capture?.elapsed ?? ''}`;
        if (key === this.drawn) return;
        this.drawn = key;
        this.drawSimulation(capture, hour);
        this.drawSatellite(frame);
    }

    private drawSimulation(capture: Capture | undefined, hour: number) {
        const { width, height } = this.topView;
        if (!capture) {
            draw(this.simCanvas, 1, 1, () => 0);
            this.simCaption.textContent = hour === 0
                ? 'Turn this on before the run starts to capture hour +0.'
                : `Not captured at +${hour}:00.`;
            this.simStats.textContent = '';
            return;
        }
        draw(this.simCanvas, width, height, (x, y) => capture.albedo[x + width * y]);
        this.simCaption.textContent = `${clock(capture.elapsed)} simulated · ${constants.domainX / 1000} km box`;
        this.simStats.textContent = summary(Array.from(capture.albedo));
    }

    private drawSatellite(frame: FrameState | undefined) {
        this.goesMessage.hidden = true;
        this.parallax.textContent = '';
        if (!frame || frame === 'loading' || frame instanceof Error) {
            draw(this.goesCanvas, 1, 1, () => 0);
            this.goesCaption.textContent = '';
            this.goesStats.textContent = '';
            this.goesMessage.hidden = false;
            this.goesMessage.textContent = frame instanceof Error ? frame.message : 'Downloading the GOES scan…';
            return;
        }
        // Crop the 64 km frame to the simulated box, following a moved window.
        const { storm } = this.stage.solver;
        const spacing = frame.spacingMeters;
        const half = frame.widthMeters / 2;
        const columns = Math.round(constants.domainX / spacing);
        const rows = Math.round(constants.domainZ / spacing);
        const left = Math.round((storm.windowEast - constants.domainX / 2 + half) / spacing);
        const top = Math.round((half - storm.windowNorth - constants.domainZ / 2) / spacing);
        const values: number[] = [];
        draw(this.goesCanvas, columns, rows, (x, y) => {
            const column = left + x, row = top + y;
            if (column < 0 || row < 0 || column >= frame.size || row >= frame.size) return undefined;
            const pixel = frame.pixels[row * frame.size + column];
            if (pixel === 255) return undefined;
            values.push(pixel / 254);
            return pixel / 254;
        });
        this.goesCaption.textContent = `${frame.satellite} · scan ${utcTime(frame.scanStartUtc)} · ${spacing} m pixels`;
        this.goesStats.textContent = frame.night ? '' : summary(values);
        if (frame.night) {
            this.goesMessage.hidden = false;
            this.goesMessage.textContent = 'Night: no visible-light image.';
        }
        const shift = Math.tan(frame.viewZenithDeg * Math.PI / 180);
        this.parallax.textContent = `Satellite tilt: cloud tops appear shifted ${shift.toFixed(1)} km away from the satellite per km of height.`;
    }
}
