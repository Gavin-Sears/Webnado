import { spawn } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { chromium } from 'playwright';

const directory = process.argv[2];
if (!directory) throw new Error('Pass the case directory created by prepare_ian.py.');
const output = resolve(process.env.IAN_OUTPUT || directory, 'simulation');
await mkdir(output, { recursive: true });
const root = 'http://127.0.0.1:5199';
const vite = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--host', '127.0.0.1',
    '--port', '5199', '--strictPort'], { stdio: 'ignore', windowsHide: true });
let browser;
try {
    for (let attempt = 0; attempt < 120; attempt++) {
        if (vite.exitCode !== null) throw new Error('Vite exited before capture.');
        if (await fetch(root).then(response => response.ok, () => false)) break;
        await new Promise(resolve => setTimeout(resolve, 200));
    }
    browser = await chromium.launch({
        channel: process.env.TEST_BROWSER_CHANNEL || 'chromium',
        headless: true,
        args: ['--enable-unsafe-webgpu', '--force-high-performance-gpu'],
    });
    const page = await browser.newPage();
    const url = new URL('/ian-research', root);
    const grid = process.env.IAN_GRID || 'medium';
    const manifest = new URL('manifest.json', pathToFileURL(resolve(directory) + '/'));
    const settings = JSON.parse(await readFile(manifest, 'utf8'));
    const weatherRequests = [];
    page.on('request', request => {
        if (/\/(?:manifest\.json|state\.bin)$/.test(new URL(request.url()).pathname)) {
            weatherRequests.push(request.url());
        }
    });
    const casePath = manifest.pathname.replace(/^\/([A-Za-z]:\/)/, '$1');
    url.search = new URLSearchParams({
        case: 'hurricane-hindcast', res: grid, terrain: 'flat', weather: '/@fs/' + casePath,
        ...(settings.frames === 1 ? { weatherMode: 'initial' } : {}),
    }).toString();
    await page.route('**/ian-research?*', route => route.fulfill({
        contentType: 'text/html',
        body: '<!doctype html><canvas id="mainCanvas"></canvas>',
    }));
    page.on('pageerror', error => console.error(error.message));
    page.on('console', message => {
        if (message.type() === 'error') console.error(message.text());
    });
    await page.goto(url.href, { waitUntil: 'domcontentloaded', timeout: 120000 });
    const metadata = await page.evaluate(async () => {
        const runtime = await import('/src/renderer.ts');
        const { Stage } = await import('/src/stage/stage.ts');
        const { constants: c } = await import('/src/shaders/shaders.ts');
        await runtime.initWebGPU();
        const stage = await Stage.create();
        const { device } = runtime;
        const { solver, fields } = stage;
        const timeStep = solver.dt;
        const source = `
            @group(0) @binding(0) var velocity: texture_3d<f32>;
            @group(0) @binding(1) var thermo: texture_3d<f32>;
            @group(0) @binding(2) var<storage, read_write> output: array<vec4f>;

            @compute @workgroup_size(8, 8)
            fn main(@builtin(global_invocation_id) id: vec3u) {
                let dims = textureDimensions(velocity);
                if (id.x >= dims.x || id.y >= dims.z) { return; }
                let x = i32(id.x);
                let z = i32(id.y);
                let y = min(i32(dims.y) - 1, i32(900.0 * f32(dims.y) / ${c.domainY}.0));
                let cell = vec3i(x, y, z);
                let here = textureLoad(velocity, cell, 0);
                let east = textureLoad(velocity, vec3i(min(x + 1, i32(dims.x) - 1), y, z), 0).x;
                let south = textureLoad(velocity, vec3i(x, y, min(z + 1, i32(dims.z) - 1)), 0).z;
                let bottom = textureLoad(velocity, vec3i(x, 0, z), 0);
                let bottomEast = textureLoad(velocity, vec3i(min(x + 1, i32(dims.x) - 1), 0, z), 0).x;
                let bottomSouth = textureLoad(velocity, vec3i(x, 0, min(z + 1, i32(dims.z) - 1)), 0).z;
                let lowWind = 0.5 * vec2f(bottom.x + bottomEast, bottom.z + bottomSouth);
                var water = 0.0;
                for (var level = 0; level < i32(dims.y); level++) {
                    let q = textureLoad(thermo, vec3i(x, level, z), 0);
                    water += max(0.0, q.z + q.w) * ${c.domainY}.0 / f32(dims.y);
                }
                output[id.x + id.y * dims.x] = vec4f(water, 0.5 * (here.x + east),
                    0.5 * (here.z + south), length(lowWind));
            }
        `;
        const pipeline = await device.createComputePipelineAsync({
            layout: 'auto', compute: { module: device.createShaderModule({ code: source }), entryPoint: 'main' },
        });
        const size = c.gridX * c.gridZ * 16;
        const output = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const submit = encoder => device.queue.submit([encoder.finish()]);
        solver.paused = true;
        const reset = device.createCommandEncoder();
        solver.step(reset);
        submit(reset);

        window.captureIan = async seconds => {
            device.pushErrorScope('validation');
            solver.paused = false;
            for (let step = 0; solver.storm.elapsed < seconds; step++) {
                solver.dt = Math.min(timeStep, seconds - solver.storm.elapsed);
                const encoder = device.createCommandEncoder();
                if (!solver.step(encoder)) throw new Error('The simulation stopped before the target time.');
                submit(encoder);
                if (step % 20 === 19) await device.queue.onSubmittedWorkDone();
            }
            solver.dt = timeStep;
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(pipeline);
            pass.setBindGroup(0, device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: fields.velocity.read },
                    { binding: 1, resource: fields.thermo.read },
                    { binding: 2, resource: { buffer: output }},
                ],
            }));
            pass.dispatchWorkgroups(c.gridX / 8, c.gridZ / 8);
            pass.end();
            encoder.copyBufferToBuffer(output, 0, readback, 0, size);
            submit(encoder);
            await readback.mapAsync(GPUMapMode.READ);
            const bytes = new Uint8Array(readback.getMappedRange());
            let binary = '';
            for (let offset = 0; offset < bytes.length; offset += 16384) {
                binary += String.fromCharCode(...bytes.subarray(offset, offset + 16384));
            }
            readback.unmap();
            const error = await device.popErrorScope();
            if (error) throw new Error(error.message);
            return { seconds: solver.storm.elapsed, snapshotUtc: stage.weather.validTime, data: btoa(binary) };
        };
        return { grid: [c.gridX, c.gridY, c.gridZ], domain: [c.domainX, c.domainY, c.domainZ],
            dt: timeStep, lowWindHeight: 0.5 * c.domainY / c.gridY };
    });
    const shots = [];
    for (const hour of [0, 1, 2, 3, 4, 5, 6]) {
        const sample = await page.evaluate(seconds => window.captureIan(seconds), hour * 3600);
        const name = `hour-${hour}.bin`;
        await writeFile(resolve(output, name), Buffer.from(sample.data, 'base64'));
        shots.push({ name, seconds: sample.seconds, snapshotUtc: sample.snapshotUtc });
        console.log(`Captured hour ${hour} at ${sample.seconds} simulated seconds`);
    }
    if (settings.frames === 1 && (weatherRequests.length !== 2 || new Set(shots.map(shot => shot.snapshotUtc)).size !== 1)) {
        throw new Error('The initial-only run requested or advanced its weather input.');
    }
    await writeFile(resolve(output, 'run.json'), JSON.stringify({ ...metadata, shots, weatherRequests }, null, 2));
} finally {
    await browser?.close();
    vite.kill();
}
