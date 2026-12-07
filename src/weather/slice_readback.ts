import { device } from "../renderer";

// One horizontal row of a 3D field. The comparison copies this when the user asks
// for a snapshot. Copying the whole volume while the solver is submitting frames
// stalls the GPU, so the panel never asks for more than one height at a time.
export interface SliceRead {
    data: ArrayBuffer;
    bytesPerRow: number;
    width: number;
    depth: number;
    floats: boolean;
}

export async function readSlice(texture: GPUTexture, y: number): Promise<SliceRead> {
    const width = texture.width;
    const depth = texture.depthOrArrayLayers;
    const floats = texture.format === "rgba32float";
    const bytesPerTexel = floats ? 16 : 8;
    const bytesPerRow = Math.ceil(width * bytesPerTexel / 256) * 256;
    const buffer = device.createBuffer({
        label: "comparison slice",
        size: bytesPerRow * depth,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
    });

    try {
        const encoder = device.createCommandEncoder({ label: "comparison slice" });
        encoder.copyTextureToBuffer(
            { texture, origin: { x: 0, y, z: 0 } },
            { buffer, bytesPerRow, rowsPerImage: 1 },
            { width, height: 1, depthOrArrayLayers: depth }
        );
        device.queue.submit([encoder.finish()]);
        const copied = await Promise.race([
            buffer.mapAsync(GPUMapMode.READ).then(() => true),
            new Promise<boolean>(resolve => setTimeout(() => resolve(false), 8000))
        ]);
        if (!copied) {
            throw new Error("The simulation slice did not come back from the GPU.");
        }
        const data = buffer.getMappedRange().slice(0);
        buffer.unmap();
        return { data, bytesPerRow, width, depth, floats };
    } finally {
        buffer.destroy();
    }
}

function float16(bits: number): number {
    const sign = bits & 0x8000 ? -1 : 1;
    const exponent = (bits >> 10) & 0x1f;
    const fraction = bits & 0x03ff;
    if (exponent === 0) {
        return sign * 2 ** -14 * (fraction / 1024);
    }
    if (exponent === 31) {
        return fraction === 0 ? sign * Infinity : NaN;
    }
    return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
}

// RGBA texel. Thermo is theta', vapor', cloud, rain. Velocity stores the face value on each axis.
export function texel(slice: SliceRead, x: number, z: number): number[] {
    const bytesPerTexel = slice.floats ? 16 : 8;
    const offset = z * slice.bytesPerRow + x * bytesPerTexel;
    const view = new DataView(slice.data);
    const channels: number[] = [];
    for (let channel = 0; channel < 4; channel++) {
        channels.push(slice.floats
            ? view.getFloat32(offset + channel * 4, true)
            : float16(view.getUint16(offset + channel * 2, true)));
    }
    return channels;
}

// Center-column read for the live profile graphs (profile_graphs.ts).
// One submit copies a 2×1×2 velocity neighborhood and one thermo texel at
// every height, plus the background atmosphere column. Copying the whole
// volume, or the full atmosphere buffer, while the solver is submitting
// frames stalls the GPU.
// Velocity is staggered (common.wgsl): channel 0 is eastward wind on the
// x faces, channel 2 is the southward component on the z faces. The value
// at the cell center is the average of the two faces. Saved V is northward,
// so the southward component is what the texture stores.
export async function readCenterProfile(thermo: GPUTexture, velocity: GPUTexture, atmosphere: GPUBuffer, atmosphereBytes: number, x: number, z: number): Promise<{
    thetaPrime: Float32Array;
    east: Float32Array;
    south: Float32Array;
    atmosphere: Float32Array;
}> {
    const levels = thermo.height;
    const floats = thermo.format === "rgba32float";
    const texelBytes = floats ? 16 : 8;
    const rowBytes = 256;
    const velocityBytes = levels * rowBytes * 2;
    const thermoBytes = levels * rowBytes;
    const velocityBuffer = device.createBuffer({
        label: "profile velocity",
        size: velocityBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const thermoBuffer = device.createBuffer({
        label: "profile thermo",
        size: thermoBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const atmosphereBuffer = device.createBuffer({
        label: "profile atmosphere",
        size: atmosphereBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    try {
        const encoder = device.createCommandEncoder({ label: "profile column" });
        for (let level = 0; level < levels; level++) {
            encoder.copyTextureToBuffer(
                { texture: velocity, origin: { x, y: level, z } },
                { buffer: velocityBuffer, offset: level * rowBytes * 2, bytesPerRow: rowBytes, rowsPerImage: 1 },
                { width: 2, height: 1, depthOrArrayLayers: 2 }
            );
            encoder.copyTextureToBuffer(
                { texture: thermo, origin: { x, y: level, z } },
                { buffer: thermoBuffer, offset: level * rowBytes, bytesPerRow: rowBytes, rowsPerImage: 1 },
                { width: 1, height: 1, depthOrArrayLayers: 1 }
            );
        }
        encoder.copyBufferToBuffer(atmosphere, 0, atmosphereBuffer, 0, atmosphereBytes);
        device.queue.submit([encoder.finish()]);
        const copied = await Promise.race([
            Promise.all([
                velocityBuffer.mapAsync(GPUMapMode.READ),
                thermoBuffer.mapAsync(GPUMapMode.READ),
                atmosphereBuffer.mapAsync(GPUMapMode.READ),
            ]).then(() => true),
            new Promise<boolean>(resolve => setTimeout(() => resolve(false), 8000)),
        ]);
        if (!copied) throw new Error("The profile column did not come back from the GPU.");
        const velocityView = new DataView(velocityBuffer.getMappedRange().slice(0));
        const thermoView = new DataView(thermoBuffer.getMappedRange().slice(0));
        const air = new Float32Array(atmosphereBuffer.getMappedRange().slice(0));
        velocityBuffer.unmap();
        thermoBuffer.unmap();
        atmosphereBuffer.unmap();
        const thetaPrime = new Float32Array(levels);
        const east = new Float32Array(levels);
        const south = new Float32Array(levels);
        const at = (view: DataView, byte: number, channel: number) => floats
            ? view.getFloat32(byte + channel * 4, true)
            : float16(view.getUint16(byte + channel * 2, true));
        for (let level = 0; level < levels; level++) {
            thetaPrime[level] = at(thermoView, level * rowBytes, 0);
            const base = level * rowBytes * 2;
            const here = base + 0;
            const eastFace = base + texelBytes;
            const southFace = base + rowBytes;
            east[level] = 0.5 * (at(velocityView, here, 0) + at(velocityView, eastFace, 0));
            south[level] = 0.5 * (at(velocityView, here, 2) + at(velocityView, southFace, 2));
        }
        return { thetaPrime, east, south, atmosphere: air };
    } finally {
        velocityBuffer.destroy();
        thermoBuffer.destroy();
        atmosphereBuffer.destroy();
    }
}
