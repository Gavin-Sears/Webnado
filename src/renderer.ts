import { Profiler } from './profiler';
import { Stage } from './stage/stage';
import { constants } from './shaders/shaders';
import { settings } from './platform';

export var canvas: HTMLCanvasElement;
export var canvasFormat: GPUTextureFormat;
export var context: GPUCanvasContext;
export var device: GPUDevice;

export var aspectRatio: number;

export var profiler: Profiler | undefined;

const MAX_FRAMES_IN_FLIGHT = 2;

let stopped = false;

// Only the first failure is shown
export function showFatalError(message: string, error?: unknown) {
    if (stopped) {
        return;
    }
    stopped = true;

    let errorMessageElement = document.createElement("h1");
    errorMessageElement.textContent = message;
    errorMessageElement.style.paddingLeft = '0.4em';
    errorMessageElement.style.color = '#fff';
    document.body.innerHTML = '';
    document.body.appendChild(errorMessageElement);

    const stack = error instanceof Error ? error.stack : undefined;
    if (stack) {
        const details = document.createElement('pre');
        details.textContent = `${stack}\n\n${navigator.userAgent}`;
        details.style.cssText = 'margin:0 0.8em;color:#aab;font:12px monospace;white-space:pre-wrap;user-select:text';
        document.body.appendChild(details);
    }
}

const MAX_GPU_ERROR_MESSAGES = 20;
const gpuErrorMessages = new Set<string>();
let gpuErrorCount = 0;
let gpuErrorBanner: HTMLElement | undefined;
let gpuMemoryError: string | undefined;
let latestGpuError: string | undefined;
const pendingGpuPipelines = new Map<number, string>();
let lastCompletedPipeline: string | undefined;

// Logs each message once and keeps a count on screen
function reportGpuError(message: string) {
    gpuErrorCount++;
    latestGpuError = message;

    if (!gpuErrorMessages.has(message) && gpuErrorMessages.size < MAX_GPU_ERROR_MESSAGES) {
        gpuErrorMessages.add(message);
        console.error(`WebGPU error: ${message}`);
    }

    if (!gpuErrorBanner) {
        gpuErrorBanner = document.createElement("pre");
        gpuErrorBanner.style.cssText = "position:fixed;bottom:0;left:0;right:0;margin:0;padding:6px;font:12px monospace;color:#fff;background:#a00c;white-space:pre-wrap;pointer-events:none";
        document.body.appendChild(gpuErrorBanner);
    }
    gpuErrorBanner.textContent = `WebGPU errors: ${gpuErrorCount}. Latest:\n${message}`;
}

// Where in our code a pipeline or shader was created, skipping this file's wrappers
function callerStack() {
    return (new Error().stack ?? '').split('\n').filter(line => line && line !== 'Error' && !/callerStack|traceGpuCreation|renderer\.ts/.test(line)).slice(0, 4).join('\n');
}

// Shader compile messages with the offending source line, and pipeline errors with the pipeline's name
function traceGpuCreation(device: GPUDevice, trace: boolean) {
    let pipelineId = 0;
    const checkRejected = (label: string, error: unknown) => {
        if (stopped || (error instanceof DOMException && error.name === 'OperationError'
            && /instance dropped|device lost/i.test(error.message))) return;
        reportGpuError(`${label}: ${error}`);
    };

    const createShaderModule = device.createShaderModule.bind(device);
    device.createShaderModule = (descriptor) => {
        const module = createShaderModule(descriptor);
        const caller = callerStack();
        module.getCompilationInfo().then(info => {
            const lines = descriptor.code.split('\n');
            for (const m of info.messages) {
                if (m.type === 'info') {
                    continue;
                }
                const where = m.lineNum > 0 ? `:${m.lineNum}:${m.linePos}\n    ${lines[m.lineNum - 1]?.trim()}` : '';
                const text = `Shader "${descriptor.label ?? ''}" ${m.type}${where}\n${m.message}\n${caller}`;
                m.type === 'error' ? reportGpuError(text) : console.warn(text);
            }
        }).catch(error => checkRejected(`Shader "${module.label}"`, error));
        return module;
    };

    const scoped = <D extends GPUObjectDescriptorBase, R>(create: (descriptor: D) => R, describe: (descriptor: D) => string) => (descriptor: D) => {
        const id = ++pipelineId;
        const label = describe(descriptor);
        if (trace) {
            pendingGpuPipelines.set(id, label);
            console.info(`WebGPU pipeline requested: ${label}`);
        }
        device.pushErrorScope('validation');
        device.pushErrorScope('internal');
        const result = create(descriptor);
        const caller = callerStack();
        void Promise.all([device.popErrorScope(), device.popErrorScope()]).then(errors => {
            pendingGpuPipelines.delete(id);
            for (const error of errors) {
                if (error) reportGpuError(`${label}\n${error.message}\n${caller}`);
            }
            if (trace && errors.every(error => error === null)) {
                lastCompletedPipeline = label;
                console.info(`WebGPU pipeline checked: ${label}`);
            }
        }).catch(error => checkRejected(label, error));
        return result;
    };
    device.createComputePipeline = scoped(device.createComputePipeline.bind(device),
        d => `Compute pipeline "${d.label ?? ''}" (shader "${d.compute.module.label}", entry ${d.compute.entryPoint ?? 'default'})`);
    device.createRenderPipeline = scoped(device.createRenderPipeline.bind(device),
        d => `Render pipeline "${d.label ?? ''}" (vertex "${d.vertex.module.label}", fragment "${d.fragment?.module.label ?? 'none'}")`);
}

function writeMappedBuffers(device: GPUDevice) {
    const createBuffer = device.createBuffer.bind(device);
    const mappable = GPUBufferUsage.MAP_READ | GPUBufferUsage.MAP_WRITE;
    device.createBuffer = (descriptor) => {
        if (!descriptor.mappedAtCreation || descriptor.usage & mappable) {
            return createBuffer(descriptor);
        }
        const buffer = createBuffer({ ...descriptor, mappedAtCreation: false, usage: descriptor.usage | GPUBufferUsage.COPY_DST });
        const data = new ArrayBuffer(descriptor.size);
        Object.assign(buffer, {
            getMappedRange: () => data,
            unmap: () => {
                device.queue.writeBuffer(buffer, 0, data);
                Reflect.deleteProperty(buffer, 'getMappedRange');
                Reflect.deleteProperty(buffer, 'unmap');
            }
        });
        return buffer;
    };
}

let pendingSize: [number, number] | undefined;

function observeSize(entries?: ResizeObserverEntry[]) {
    const ratio = Math.min(window.devicePixelRatio, settings.maxPixelRatio);
    // Chrome's mobile emulation reports this box in CSS pixels
    const exactSize = ratio === window.devicePixelRatio ? entries?.[entries.length - 1].devicePixelContentBoxSize?.[0] : undefined;
    const width = exactSize?.inlineSize ?? canvas.clientWidth * ratio;
    const height = exactSize?.blockSize ?? canvas.clientHeight * ratio;
    pendingSize = [Math.round(width), Math.round(height)];
}

function applyPendingSize() {
    if (!pendingSize) {
        return;
    }
    const maxDim = device.limits.maxTextureDimension2D;
    const width = Math.max(1, Math.min(pendingSize[0], maxDim));
    const height = Math.max(1, Math.min(pendingSize[1], maxDim));
    pendingSize = undefined;
    if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
    }
    aspectRatio = canvas.width / canvas.height;
}

// CHECKITOUT: initializes WebGPU and creates anything shared by all renderers
export async function initWebGPU() {
    canvas = document.getElementById("mainCanvas") as HTMLCanvasElement;

    if (!navigator.gpu)
    {
        showFatalError("This browser doesn't support WebGPU! Try using Google Chrome.");
        throw new Error("WebGPU not supported on this browser");
    }

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter)
    {
        showFatalError("No appropriate GPU adapter found.");
        throw new Error("no appropriate GPUAdapter found");
    }

    const urlParams = new URLSearchParams(window.location.search);
    const profiling = urlParams.has("profile");

    // Three.js shares this device and can't add features later, so tile texture formats are requested here.
    // float32-filterable lets the raymarcher filter 32-bit thermo in hardware (see raymarchFragSrc).
    const wantedFeatures: GPUFeatureName[] = ["texture-compression-bc", "texture-compression-etc2", "texture-compression-astc", "float32-filterable"];
    if (profiling) {
        wantedFeatures.push("timestamp-query");
    }
    // Texture initialization can need a staging buffer as large as an RGBA32 volume.
    const volumeBytes = constants.gridX * constants.gridY * constants.gridZ * 16;
    const requiredLimits: Record<string, number> = {};
    if (volumeBytes > 256 * 1024 * 1024) {
        if (volumeBytes > adapter.limits.maxBufferSize) {
            throw new Error('This grid exceeds the GPU buffer limit. Choose a lower resolution.');
        }
        requiredLimits.maxBufferSize = volumeBytes;
    }
    device = await adapter.requestDevice({
        requiredFeatures: wantedFeatures.filter(feature => adapter.features.has(feature)),
        requiredLimits
    });

    device.addEventListener("uncapturederror", ({ error }) => {
        if (error instanceof GPUOutOfMemoryError) {
            gpuMemoryError = error.message || 'The browser reported a GPU memory allocation failure.';
        }
        reportGpuError(error.message || error.constructor.name);
    });
    const trace = urlParams.has('gpuTrace');
    traceGpuCreation(device, trace);
    writeMappedBuffers(device);
    console.log("GPU limits", Object.fromEntries(Object.entries(Object.getOwnPropertyDescriptors(GPUSupportedLimits.prototype))
        .filter(([, d]) => d.get).map(([name]) => [name, (device.limits as any)[name]])), "features", [...device.features]);

    device.lost.then((info) => {
        const loading = document.querySelector('#loading:not(.done) span');
        const { gridX, gridY, gridZ, scalarFormat, velocityFormat } = constants;
        const diagnostics = [
            new Date().toISOString(),
            `Stage: ${loading?.textContent || 'Running'}`,
            `GPU: ${adapter.info.description || adapter.info.device || adapter.info.vendor || 'Unavailable'}`,
            `Grid: ${gridX} × ${gridY} × ${gridZ} (${scalarFormat} state, ${velocityFormat} velocity)`,
            `Canvas: ${canvas.width} × ${canvas.height}`,
            `WebGPU device lost (${info.reason}): ${info.message || 'No message supplied by the browser.'}`,
            ...(trace ? [
                `Last pipeline checked: ${lastCompletedPipeline ?? 'None'}`,
                `Pipelines awaiting checks (${pendingGpuPipelines.size}):\n${[...pendingGpuPipelines.values()].slice(0, 8).join('\n') || 'None'}`
            ] : []),
            ...(gpuMemoryError ? [`GPU allocation error: ${gpuMemoryError}`] : []),
            ...(latestGpuError && latestGpuError !== gpuMemoryError ? [`Last WebGPU error: ${latestGpuError}`] : [])
        ].join('\n');
        console.error(diagnostics);
        if (stopped) return;
        showFatalError("The connection to the GPU was lost. Reload the page to restart.");

        const details = document.createElement('pre');
        details.textContent = diagnostics;
        details.style.cssText = 'margin:0.8em;max-height:55vh;overflow:auto;color:#b0d7e4;font:14px monospace;white-space:pre-wrap';
        document.body.appendChild(details);

        if (urlParams.get('case') === 'hrrr' && (urlParams.get('res') !== 'low' || settings.maxPixelRatio !== 1)) {
            const retryUrl = new URL(location.href);
            retryUrl.searchParams.set('res', 'low');
            retryUrl.searchParams.set('platform', 'phone');

            const retry = document.createElement('a');
            retry.textContent = 'Retry with lower GPU load';
            retry.href = retryUrl.href;
            retry.style.cssText = 'margin-left:0.8em;color:#b0d7e4';
            document.body.appendChild(retry);
        }
    });

    context = canvas.getContext("webgpu")!;
    canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
        device: device,
        format: canvasFormat,
    });

    observeSize();
    applyPendingSize();
    const resizeObserver = new ResizeObserver(observeSize);
    try {
        // this box also reports display scale changes
        resizeObserver.observe(canvas, { box: "device-pixel-content-box" });
    } catch {
        resizeObserver.observe(canvas); // browsers without that box
    }

    if (profiling) {
        profiler = new Profiler(device, adapter.info, canvas, urlParams);
    }

    console.log("WebGPU init successful");
}

export abstract class Renderer {
    protected stage: Stage;

    private prevTime = 0;
    private framesInFlight = 0;
    framesDrawn = 0;
    private frameRequestId: number;

    constructor(stage: Stage) {
        this.stage = stage;

        this.frameRequestId = requestAnimationFrame(this.onFrame);
    }

    // Subclasses that own GPU resources must destroy them here and call super.stop().
    // Simulation resources belong in Stage.
    stop(): void {
        cancelAnimationFrame(this.frameRequestId);
    }

    protected abstract draw(): void;

    private onFrameFinished = () => {
        this.framesInFlight--;
    };

    // CHECKITOUT: the main rendering loop
    // note that we use an arrow function so that scheduling a frame does not create a new closure
    private onFrame = (time: number) => {
        if (stopped) {
            return;
        }

        // This check stops us from queuing more frames when we have hit our max in flight frames
        if (this.framesInFlight >= MAX_FRAMES_IN_FLIGHT) {
            this.frameRequestId = requestAnimationFrame(this.onFrame);
            return;
        }
        this.framesInFlight++;

        // Use a try catch so that the screen doesn't just freeze when rendering fails
        try {
            applyPendingSize();
            profiler?.beginFrame(time);

            this.stage.camera.onFrame(this.prevTime === 0 ? 0 : time - this.prevTime);
            this.prevTime = time;

            this.draw();

            profiler?.endFrame(time);
            this.framesDrawn++;
        } catch (error) {
            console.error(error);
            // A lost device can surface here first, and its own report replaces this one
            const lost = device.lost.then(() => true);
            const waited = new Promise<boolean>(resolve => setTimeout(() => resolve(false), 500));
            void Promise.race([lost, waited]).then(deviceLost => {
                if (deviceLost) return;
                const memory = gpuMemoryError ? ` (GPU memory: ${gpuMemoryError})` : '';
                showFatalError(`Rendering stopped: ${error}${memory}`, error);
            });
            return;
        }

        device.queue.onSubmittedWorkDone().then(this.onFrameFinished);

        this.frameRequestId = requestAnimationFrame(this.onFrame);
    };
}
