// Multi scattering raymarch into a reduced resolution target (composite.fs.wgsl upsamples)
// Output: Cloud RGBA, with A as transmittance. Also cloud's average depth in meters at that point.

// must match writeParams() in volumetric.ts
struct RaymarchParams {
    sunDir: vec3f,          // toward the sun
    phaseG: f32,            // Henyey-Greenstein asymmetry
    sunColor: vec3f,
    extinction: f32,        // 1/m per g/kg of qc + qr
    ambientColor: vec3f,
    stepCells: f32,         // distance between samples, in cells
    targetSize: vec2u,      // size of this pass's target
    maxSteps: u32,
    shadowSteps: u32,
    shadowDistance: f32,    // meters
    jitterFrames: u32,      // 1 holds the noise still, more cycles it each frame
    brickSkipping: u32,
    debugView: u32,
    debugScale: f32,
    debugBoost: u32,         // density view: 1 makes faint cloud visible
    msOctaves: u32,
    msAttenuation: f32,
    msContribution: f32,
    msEccentricity: f32,
    blueNoiseToggle: u32,
    compareMode: u32        // 1 overlays both clouds. 2 shows the whole solver and the whole NOAA view side by side.
}

@group(0) @binding(0) var<uniform> camera: CameraUniforms;
@group(0) @binding(1) var<uniform> params: RaymarchParams;
@group(0) @binding(2) var thermo: texture_3d<f32>;
@group(0) @binding(3) var linearSampler: sampler;
@group(0) @binding(4) var sceneDepth: texture_depth_2d;
@group(0) @binding(5) var brickMax: texture_3d<f32>;   // largest qc + qr near each brick (bricks.cs.wgsl)
@group(0) @binding(6) var velocity: texture_3d<f32>;   // debug views only
@group(0) @binding(7) var obstacle: texture_3d<u32>;   // debug views only
@group(0) @binding(8) var dustVelocity: texture_3d<f32>; // debug views only
@group(0) @binding(9) var dustDensity: texture_3d<f32>;  // debug views only
@group(0) @binding(10) var blueNoise: texture_2d<f32>;   // tiling blue noise, 0-1 range in r
@group(0) @binding(11) var referenceCloud: texture_3d<f32>; // NOAA condensate, g/kg, same box as thermo

const pi = 3.14159265;
const earlyExitTransmittance = 0.01;
const emptyBrick = 1e-4;                // g/kg. Bricks under this value are empty
const boostDepth = 500.0;               // boosted density view
const brickDims = gridDims / ${brickSize};
const brickWorldSize = cellSize * f32(${brickSize});

const noHitDepth = select(100000.0, 1000000.0, ${hurricane} != 0);

// MATERIAL
// ========

fn sampleVolume(field: texture_3d<f32>, uvw: vec3f) -> vec4f {
    let dimensions = vec3i(textureDimensions(field));
    let position = clamp(uvw * vec3f(dimensions) - 0.5, vec3f(0), vec3f(dimensions - 1));
    let base = vec3i(floor(position));
    let fraction = fract(position);
    var value = vec4f(0);
    for (var z = 0; z < 2; z++) {
        for (var y = 0; y < 2; y++) {
            for (var x = 0; x < 2; x++) {
                let corner = vec3i(x, y, z);
                let weight = mix(1.0 - fraction, fraction, vec3f(corner));
                value += weight.x * weight.y * weight.z
                    * textureLoad(field, min(base + corner, dimensions - 1), 0);
            }
        }
    }
    return value;
}

// The only filtered read of thermo. Without float32-filterable, shaders.ts swaps the body for sampleVolume.
fn sampleThermo(uvw: vec3f) -> vec4f {
    return textureSampleLevel(thermo, linearSampler, uvw, 0.0);
}

// Fraction of light blocked per meter at a point (1/m)
fn referenceAmount(uvw: vec3f) -> f32 {
    if (params.compareMode != 1u) { return 0.0; }
    return max(sampleVolume(referenceCloud, uvw).x, 0.0);
}

fn extinctionAt(world: vec3f, pane: u32) -> f32 {
    let uvw = (world - domainMin) / domainSize;
    let q = sampleThermo(uvw);
    var amount = max(q.z + q.w, 0.0);
    if (params.compareMode == 1u) {
        amount = amount + referenceAmount(uvw);
    } else if (params.compareMode == 2u && pane == 1u) {
        amount = max(sampleVolume(referenceCloud, uvw).x, 0.0);
    }
    return max(amount * params.extinction, 0.0);
}

// How much scattered light goes cosTheta away from its original direction. Integrates to 1 over the sphere.
fn henyeyGreenstein(cosTheta: f32, g: f32) -> f32 {
    let denom = 1.0 + g * g - 2.0 * g * cosTheta;
    return (1.0 - g * g) / (4.0 * pi * denom * sqrt(denom));
}

// LIGHT
// =====

// Optical depth (unitless) between a point and the sun. 
// exp(-depth) is the fraction of sunlight that arrives.
fn sunOpticalDepth(world: vec3f, offset: f32, pane: u32) -> f32 {
    let distance = min(intersectDomain(world, params.sunDir).y, params.shadowDistance);
    let stepSize = distance / f32(params.shadowSteps);
    var opticalDepth = 0.0;
    for (var i = 0u; i < params.shadowSteps; i++) {
        opticalDepth += extinctionAt(world + params.sunDir * ((f32(i) + offset) * stepSize), pane);
    }
    return opticalDepth * stepSize;
}

const maxOctaves = 8u;

// Sun lighting and shadows
// additional octaves are dimmer (contribution), see thinner shadows (attenuation), and scatter more evenly (eccentricity)
fn inScattered(world: vec3f, phases: array<f32, maxOctaves>, shadowOffset: f32, pane: u32) -> vec3f {
    let depth = sunOpticalDepth(world, shadowOffset, pane);
    var sun = 0.0;
    var contribution = 1.0;
    var attenuation = 1.0;
    for (var i = 0u; i < min(params.msOctaves, maxOctaves); i++) {
        sun += contribution * phases[i] * exp(-depth * attenuation);
        contribution *= params.msContribution;
        attenuation *= params.msAttenuation;
    }
    return params.sunColor * sun + params.ambientColor;
}

// RAYS
// ====

fn safeInverse(dir: vec3f) -> vec3f {
    return 1.0 / select(dir, vec3f(1e-9), abs(dir) < vec3f(1e-9));
}

// vec2f with t at entry into sim grid and exit respectively. No hit if entry >= exit. 
fn intersectDomain(origin: vec3f, dir: vec3f) -> vec2f {
    let invDir = safeInverse(dir);
    let t0 = (domainMin - origin) * invDir;
    let t1 = (domainMin + domainSize - origin) * invDir;
    let tMin = min(t0, t1);
    let tMax = max(t0, t1);
    return vec2f(max(max(tMin.x, tMin.y), max(tMin.z, 0.0)), min(tMax.x, min(tMax.y, tMax.z)));
}

fn brickOf(world: vec3f) -> vec3i {
    return clamp(vec3i(floor((world - domainMin) / brickWorldSize)), vec3i(0), brickDims - 1);
}

// Ray steps needed to get from current position past the far side of the current brick.
// Used for skipping empty bricks
fn stepsToLeave(brick: vec3i, origin: vec3f, invDir: vec3f, t: f32, stepSize: f32) -> f32 {
    let brickMin = domainMin + vec3f(brick) * brickWorldSize;
    let tFar = max((brickMin - origin) * invDir, (brickMin + brickWorldSize - origin) * invDir);
    let tExit = min(tFar.x, min(tFar.y, tFar.z));
    return max(ceil((tExit - t) / stepSize), 1.0);
}

// Uses blue or interleaved noise, changes each frame if jitter is animated
fn jitterAt(pixel: vec2f) -> f32 {
    let frame = camera.frameIndex % params.jitterFrames;
    if (params.blueNoiseToggle != 0u) {
        let size = vec2u(textureDimensions(blueNoise));
        let noise = textureLoad(blueNoise, vec2u(pixel) % size, 0).r;

        // Adding the golden ratio each frame puts each pixel's 
        // new value in one of the largest gaps between its earlier ones.
        // You'll see the golden ratio used in other places for analogous reasons,
        // but thought it would be worth explaining at least once.
        return fract(noise + f32(frame) * 0.618034);
    }
    // Interleaved gradient noise (Jimenez 2014)
    let p = pixel + 5.588238 * f32(camera.frameIndex % params.jitterFrames);
    return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

struct MarchResult {
    color: vec4f,
    depth: f32
}

fn rayCellLength(dir: vec3f) -> f32 {
    return select(cellSize.x, 1.0 / length(dir / cellSize), ${hurricane} != 0);
}

fn march(origin: vec3f, dir: vec3f, tStart: f32, tEnd: f32, jitter: f32, pane: u32) -> MarchResult {
    // StepSize becomes larger if we can't reach the end
    let stepSize = max(params.stepCells * rayCellLength(dir), (tEnd - tStart) / f32(params.maxSteps));
    let invDir = safeInverse(dir);

    let cosTheta = dot(dir, params.sunDir);
    var phases: array<f32, maxOctaves>;
    var g = params.phaseG;
    for (var i = 0u; i < maxOctaves; i++) {
        // note that we multiply by 4pi so that even scattering evaluates to 1.0
        phases[i] = 4.0 * pi * henyeyGreenstein(cosTheta, g);
        g *= params.msEccentricity;
    }

    var t = tStart + jitter * stepSize;
    var light = vec3f(0.0);
    var transmittance = 1.0;
    var depthSum = 0.0;
    var weightSum = 0.0;
    for (var i = 0u; i < params.maxSteps && t < tEnd; i++) {
        let world = origin + dir * t;

        if (params.brickSkipping != 0u) {
            let brick = brickOf(world);
            if (textureLoad(brickMax, brick, 0).r < emptyBrick) {
                t += stepsToLeave(brick, origin, invDir, t, stepSize) * stepSize;
                continue;
            }
        }

        let extinction = extinctionAt(world, pane);
        if (extinction > 0.0) {
            // Fraction of light that makes it through this step unblocked (Beer-Lambert)
            // Notice that the scene (tEnd) can stop the ray as well
            let stepTransmittance = exp(-extinction * min(stepSize, tEnd - t));
            let stepNumber = floor((t - tStart) / stepSize);
            // Different shadow offset each step to prevent tiling
            let shadowOffset = fract(jitter + stepNumber * 0.618034);
            // Clouds barely absorb light, so the light a step blocks is the light it scatters
            // That fraction is at most 1, so long steps can't over-brighten (Hillaire 2015).
            // Dust will eventually require albedo
            let weight = transmittance * (1.0 - stepTransmittance);
            var scattered = inScattered(world, phases, shadowOffset, pane);
            if (params.compareMode == 1u) {
                let uvw = (world - domainMin) / domainSize;
                let q = sampleThermo(uvw);
                let ours = max(q.z + q.w, 0.0);
                let noaa = referenceAmount(uvw);
                let share = ours / max(ours + noaa, 1e-4);
                // Gray is NOAA. Cyan is our solver. A mix is where both have cloud.
                scattered *= mix(vec3f(0.62, 0.64, 0.66), vec3f(0.25, 0.85, 0.95), share);
            } else if (params.compareMode == 2u && pane == 1u) {
                scattered *= vec3f(0.72, 0.76, 0.80);
            }
            light += weight * scattered;
            depthSum += weight * t;
            weightSum += weight;
            transmittance *= stepTransmittance;
            if (transmittance < earlyExitTransmittance) {
                break;
            }
        }
        t += stepSize;
    }
    let depth = select(tEnd, depthSum / weightSum, weightSum > 1e-4);
    return MarchResult(vec4f(light, transmittance), depth);
}

// DEBUG VIEWS
// ===========

// black, red, yellow, white
fn heat(x: f32) -> vec3f {
    return clamp(vec3f(3.0 * x, 3.0 * x - 1.0, 3.0 * x - 2.0), vec3f(0.0), vec3f(1.0));
}

// Velocity (m/s) at a point
fn velocityAt(uvw: vec3f) -> vec3f {
    let half = 0.5 / vec3f(gridDims);
    return vec3f(
        sampleVolume(velocity, uvw + vec3f(half.x, 0.0, 0.0)).x,
        sampleVolume(velocity, uvw + vec3f(0.0, half.y, 0.0)).y,
        sampleVolume(velocity, uvw + vec3f(0.0, 0.0, half.z)).z
    );
}

fn dustVelocityAt(uvw: vec3f) -> vec3f {
    let half = 0.5 / vec3f(gridDims);
    return vec3f(
        textureSampleLevel(dustVelocity, linearSampler, uvw + vec3f(half.x, 0, 0), 0).x,
        textureSampleLevel(dustVelocity, linearSampler, uvw + vec3f(0, half.y, 0), 0).y,
        textureSampleLevel(dustVelocity, linearSampler, uvw + vec3f(0, 0, half.z), 0).z
    );
}

// Curl of velocity (1/s), by central differences one cell apart
fn vorticityAt(uvw: vec3f) -> vec3f {
    let cell = 1.0 / vec3f(gridDims);
    let dx = (velocityAt(uvw + vec3f(cell.x, 0.0, 0.0)) - velocityAt(uvw - vec3f(cell.x, 0.0, 0.0))) / (2.0 * cellSize.x);
    let dy = (velocityAt(uvw + vec3f(0.0, cell.y, 0.0)) - velocityAt(uvw - vec3f(0.0, cell.y, 0.0))) / (2.0 * cellSize.y);
    let dz = (velocityAt(uvw + vec3f(0.0, 0.0, cell.z)) - velocityAt(uvw - vec3f(0.0, 0.0, cell.z))) / (2.0 * cellSize.z);
    return vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
}

fn horizontalRotationAt(uvw: vec3f) -> vec2f {
    let cell = 1.0 / vec3f(gridDims);
    let dx = (velocityAt(uvw + vec3f(cell.x, 0, 0)) - velocityAt(uvw - vec3f(cell.x, 0, 0))) / (2.0 * cellSize.x);
    let dz = (velocityAt(uvw + vec3f(0, 0, cell.z)) - velocityAt(uvw - vec3f(0, 0, cell.z))) / (2.0 * cellSize.z);
    let trace = dx.x + dz.z;
    let determinant = dx.x * dz.z - dz.x * dx.z;
    let swirl = 0.5 * sqrt(max(0.0, 4.0 * determinant - trace * trace));
    return vec2f(dz.x - dx.z, swirl);
}

// Unlit, half a cell per step, unaffected by quality settings
fn debugMarch(origin: vec3f, dir: vec3f, tStart: f32, tEnd: f32) -> vec4f {
    let stepSize = 0.5 * rayCellLength(dir);
    var color = vec3f(0.0);
    var transmittance = 1.0;
    var t = tStart;
    for (var i = 0u; i < 2048u && t < tEnd && transmittance > earlyExitTransmittance; i++) {
        let world = origin + dir * t;
        let uvw = (world - domainMin) / domainSize;
        var sampleColor = vec3f(0.0);
        var opacity = 0.0;

        switch params.debugView {
            // qc + qr, white at debugScale. Opacity matches the real render, unless boosted: then it follows
            // debugScale instead, so faint clouds show up.
            case 1u: {
                let q = sampleThermo(uvw);
                let amount = (q.z + q.w) / params.debugScale;
                sampleColor = heat(amount);
                let extinction = select((q.z + q.w) * params.extinction, amount / boostDepth, params.debugBoost != 0u);
                opacity = 1.0 - exp(-extinction * stepSize);
            }
            // theta': red warmer than the background, blue colder, fully opaque at debugScale K
            case 2u: {
                let theta = sampleThermo(uvw).x;
                sampleColor = select(vec3f(0.2, 0.4, 1.0), vec3f(1.0, 0.3, 0.15), theta > 0.0);
                opacity = 0.05 * clamp(abs(theta) / params.debugScale, 0.0, 1.0);
            }
            // velocity (m/s). Color shows direction, and opacity grows with speed up to debugScale
            case 3u: {
                let v = velocityAt(uvw);
                let speed = length(v);
                sampleColor = 0.5 + 0.5 * v / max(speed, 1e-6);
                opacity = 0.05 * clamp(speed / params.debugScale, 0.0, 1.0);
            }
            // spin rate (1/s), colored like density and opaque at debugScale
            case 4u: {
                let spin = length(vorticityAt(uvw)) / params.debugScale;
                sampleColor = heat(spin);
                opacity = 0.05 * clamp(spin, 0.0, 1.0);
            }
            // brown terrain, gray buildings
            case 5u: {
                let cell = clamp(vec3i(floor(uvw * vec3f(gridDims))), vec3i(0), gridDims - 1);
                let material = textureLoad(obstacle, cell, 0).r;
                sampleColor = select(vec3f(0.75), vec3f(0.45, 0.32, 0.18), material == 1u);
                opacity = select(0.0, 1.0, material != 0u);
            }
            case 7u: {
                let cell = clamp(vec3i(floor(uvw * vec3f(gridDims))), vec3i(0), gridDims - 1);
                let amount = textureLoad(dustDensity, cell, 0).x / params.debugScale;
                sampleColor = heat(amount);
                opacity = 0.05 * clamp(amount, 0.0, 1.0);
            }
            case 8u: {
                let velocity = dustVelocityAt(uvw);
                let speed = length(velocity);
                sampleColor = 0.5 + 0.5 * velocity / max(speed, 1e-6);
                opacity = 0.05 * clamp(speed / params.debugScale, 0.0, 1.0);
            }
            case 9u, 10u: {
                let rotation = horizontalRotationAt(uvw);
                let amount = select(abs(rotation.x), rotation.y, params.debugView == 10u) / params.debugScale;
                sampleColor = select(vec3f(0.2, 0.4, 1.0), heat(amount), rotation.x >= 0.0);
                opacity = 0.1 * pow(clamp(amount, 0.0, 1.0), 3.0);
            }
            // bricks the raymarcher won't skip, in checkerboard pattern
            default: {
                let brick = brickOf(world);
                sampleColor = select(vec3f(0.2, 0.6, 1.0), vec3f(1.0, 0.6, 0.2), ((brick.x + brick.y + brick.z) & 1) == 1);
                opacity = select(0.0, 0.03, textureLoad(brickMax, brick, 0).r >= emptyBrick);
            }
        }

        color += transmittance * opacity * sampleColor;
        transmittance *= 1.0 - opacity;
        t += stepSize;
    }
    return vec4f(color, transmittance);
}

// MAIN
// ====

// converts low res to full res. Same mapping in composite.fs.wgsl
fn fullResPixel(pixel: vec2i, fullSize: vec2i) -> vec2i {
    let scale = vec2f(fullSize) / vec2f(params.targetSize);
    return min(vec2i((vec2f(pixel) + 0.5) * scale), fullSize - 1);
}

// Fits one full camera view into the left or the right half.
// A half of this wide canvas is too narrow for the full frame's aspect, so
// the picture keeps its proportions and sits in the middle band: full width
// of the half, half of its height. uv.y 0.25 and 0.75 are the top and bottom
// of that band. xy is the full-frame uv used to build the ray. z is 1 inside
// the picture and 0 in the bars. composite.fs.wgsl has the same mapping and
// samples the ground there, so the clouds stay on the ground.
fn splitPicture(uv: vec2f) -> vec3f {
    let localX = select(uv.x * 2.0, (uv.x - 0.5) * 2.0, uv.x >= 0.5);
    let imageY = (uv.y - 0.25) * 2.0;
    let inside = select(0.0, 1.0, imageY >= 0.0 && imageY <= 1.0);
    return vec3f(localX, clamp(imageY, 0.0, 1.0), inside);
}

struct RaymarchOutput {
    @location(0) color: vec4f,
    @location(1) depth: f32
}

fn oceanWindMap(world: vec3f) -> vec4f {
    let uvw = (world - domainMin) / domainSize;
    let speed = length(velocityAt(uvw).xz);
    let amount = clamp(speed / params.debugScale, 0.0, 1.0);
    let cool = mix(vec3f(0.015, 0.04, 0.075), vec3f(0.04, 0.32, 0.52), smoothstep(0.0, 0.65, amount));
    let color = mix(cool, vec3f(0.95, 0.43, 0.11), smoothstep(0.55, 1.0, amount));

    let spacing = 16000.0;
    let tile = floor(world.xz / spacing);
    let center = (tile + vec2f(0.5)) * spacing;
    let arrowUv = vec3f(center.x, world.y, center.y);
    let wind = velocityAt((arrowUv - domainMin) / domainSize).xz;
    let windSpeed = length(wind);
    let direction = wind / max(windSpeed, 1e-4);
    let offset = (world.xz - center) / spacing;
    let along = dot(offset, direction);
    let across = abs(dot(offset, vec2f(-direction.y, direction.x)));
    let tip = 0.30;
    let shaft = (1.0 - smoothstep(0.016, 0.043, across)) * step(abs(along), tip);
    let head = (1.0 - smoothstep(0.019, 0.050, abs(across - (tip - along) * 0.75)))
        * step(0.10, along) * step(along, tip);
    let arrow = max(shaft, head) * smoothstep(0.7, 3.0, windSpeed);
    return vec4f(mix(color, vec3f(0.8, 0.91, 1.0), 0.9 * arrow), 0);
}

@fragment
fn main(@builtin(position) fragCoord: vec4f) -> RaymarchOutput {
    let fullSize = vec2i(textureDimensions(sceneDepth));
    let pixel = fullResPixel(vec2i(fragCoord.xy), fullSize);
    let uv = (vec2f(pixel) + 0.5) / vec2f(fullSize);
    var ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    let rayUv = fragCoord.xy / vec2f(params.targetSize);
    var rayNdc = vec2f(rayUv.x * 2.0 - 1.0, 1.0 - rayUv.y * 2.0);
    var depthPixel = pixel;
    var pane = 0u;
    if (params.compareMode == 2u) {
        let picture = splitPicture(rayUv);
        if (abs(rayUv.x - 0.5) < 0.002 || picture.z < 0.5) {
            return RaymarchOutput(vec4f(0.0, 0.0, 0.0, 1.0), noHitDepth);
        }
        rayNdc = vec2f(picture.x * 2.0 - 1.0, 1.0 - picture.y * 2.0);
        ndc = rayNdc;
        depthPixel = min(vec2i(picture.xy * vec2f(fullSize)), fullSize - 1);
        pane = select(0u, 1u, rayUv.x >= 0.5);
    }
    let farPoint = camera.invViewProjMat * vec4f(rayNdc, 1.0, 1.0);

    let origin = camera.cameraPos;
    let dir = normalize(farPoint.xyz / farPoint.w - origin);

    var hit = intersectDomain(origin, dir);
    if (params.debugView == 11u) {
        let distance = (0.5 * cellSize.y - origin.y) * safeInverse(dir).y;
        if (distance >= hit.x && distance <= hit.y) {
            return RaymarchOutput(oceanWindMap(origin + dir * distance), distance);
        }
        return RaymarchOutput(vec4f(0.0, 0.0, 0.0, 1.0), noHitDepth);
    }

    // stop at opaque scene geometry
    let depth = textureLoad(sceneDepth, depthPixel, 0);
    if (depth < 1.0) {
        let scenePoint = camera.invViewProjMat * vec4f(ndc, depth, 1.0);
        hit.y = min(hit.y, length(scenePoint.xyz / scenePoint.w - origin));
    }

    if (hit.x >= hit.y) {
        return RaymarchOutput(vec4f(0.0, 0.0, 0.0, 1.0), noHitDepth);
    }
    if (params.debugView != 0u) {
        return RaymarchOutput(debugMarch(origin, dir, hit.x, hit.y), hit.x);
    }
    let result = march(origin, dir, hit.x, hit.y, jitterAt(fragCoord.xy), pane);
    return RaymarchOutput(result.color, result.depth);
}
