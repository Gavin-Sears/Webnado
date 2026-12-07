import { device } from '../renderer';
import { constants } from '../shaders/shaders';
import type { Fields } from '../stage/fields';

// What a visible-band satellite would see looking straight down: per-column albedo from cloud and rain water.
// Optical depth tau = 3 W / (2 rho_water r_e) with r_e 10 um for cloud and 500 um for rain, then the two-stream
// albedo (1 - g) tau / (2 + (1 - g) tau) with g = 0.85 over ground of albedo 0.1.
// Ice is not simulated, so cirrus and anvils of ice are missing from this view.
const GROUND_ALBEDO = 0.1;

const shader = /* wgsl */`
@group(0) @binding(0) var thermo: texture_3d<f32>;
@group(0) @binding(1) var<storage, read> density: array<f32>;
@group(0) @binding(2) var<storage, read_write> albedo: array<f32>;

const levels = ${constants.gridY}u;
const cellHeight = ${constants.domainY / constants.gridY};
const groundAlbedo = ${GROUND_ALBEDO};

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= ${constants.gridX}u || id.y >= ${constants.gridZ}u) { return; }
    var depth = 0.0;
    for (var y = 0u; y < levels; y++) {
        let water = textureLoad(thermo, vec3u(id.x, y, id.y), 0);
        // g/kg to kg/m2 of the cell
        let mass = 0.001 * density[y] * cellHeight;
        depth += mass * (150.0 * max(water.z, 0.0) + 3.0 * max(water.w, 0.0));
    }
    let cloud = 0.15 * depth / (2.0 + 0.15 * depth);
    albedo[id.x + ${constants.gridX}u * id.y] = cloud
        + (1.0 - cloud) * (1.0 - cloud) * groundAlbedo / (1.0 - cloud * groundAlbedo);
}
`;

export class TopView {
    readonly width = constants.gridX;
    readonly height = constants.gridZ;
    private readonly pipeline: GPUComputePipeline;
    private readonly density: GPUBuffer;
    private readonly output: GPUBuffer;
    private busy = false;

    // column: the weather's reference profile (8 floats per slice over the domain height)
    constructor(private readonly fields: Fields, column: Float32Array | undefined) {
        const levels = new Float32Array(constants.gridY);
        const slices = column ? column.length / 8 : 0;
        for (let y = 0; y < constants.gridY; y++) {
            const height = (y + 0.5) / constants.gridY * constants.domainY;
            if (!slices) {
                levels[y] = 1.225 * Math.exp(-height / 8500);
                continue;
            }
            const slice = Math.max(0, Math.min(slices - 1, height / constants.domainY * slices - 0.5));
            const lower = Math.floor(slice);
            const upper = Math.min(lower + 1, slices - 1);
            levels[y] = column![lower * 8 + 6] * (1 - slice % 1) + column![upper * 8 + 6] * (slice % 1);
        }
        this.density = device.createBuffer({ label: 'top view density', size: levels.byteLength,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(this.density, 0, levels);
        this.output = device.createBuffer({ label: 'top view albedo', size: this.width * this.height * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const layout = device.createBindGroupLayout({ label: 'top view', entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: 'unfilterable-float', viewDimension: '3d' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ] });
        this.pipeline = device.createComputePipeline({
            label: 'top view',
            layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
            compute: { module: device.createShaderModule({ label: 'top view', code: shader }), entryPoint: 'main' }
        });
    }

    // Albedo per column, rows north to south (grid z) and columns west to east (grid x).
    // Undefined while an earlier capture is still reading back.
    async capture(): Promise<Float32Array | undefined> {
        if (this.busy) return undefined;
        this.busy = true;
        const staging = device.createBuffer({ label: 'top view readback', size: this.output.size,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        try {
            const encoder = device.createCommandEncoder({ label: 'top view' });
            const pass = encoder.beginComputePass({ label: 'top view' });
            pass.setPipeline(this.pipeline);
            pass.setBindGroup(0, device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [
                { binding: 0, resource: this.fields.thermo.read },
                { binding: 1, resource: { buffer: this.density } },
                { binding: 2, resource: { buffer: this.output } }
            ] }));
            pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8));
            pass.end();
            encoder.copyBufferToBuffer(this.output, 0, staging, 0, this.output.size);
            device.queue.submit([encoder.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            return new Float32Array(staging.getMappedRange().slice(0));
        } finally {
            staging.destroy();
            this.busy = false;
        }
    }

    destroy() {
        this.density.destroy();
        this.output.destroy();
    }
}
