@compute @workgroup_size(8, 8, 4)
fn shiftStormWindow(@builtin(global_invocation_id) id: vec3u) {
    let cell = vec3i(id);
    if (!inside(cell)) {
        return;
    }
    let source = cell + vec3i(i32(storm.region.z), 0, i32(storm.region.w));
    let wind = quantizeToF16(background(f32(cell.y) + 0.5).state.zw);
    var velocity = vec4f(wind.x, 0, wind.y, 0);
    var thermo = vec4f(0);
    var energyValue = vec4f(0);
    if (inside(source)) {
        velocity = textureLoad(velocityIn, source, 0);
        thermo = textureLoad(thermoIn, source, 0);
        energyValue = textureLoad(turbulenceIn, source, 0);
    } else if (spatialWeather) {
        let position = vec3f(cell) + vec3f(0.5);
        let state = spatialState(position);
        thermo = state.thermo - vec4f(background(position.y).state.xy, 0, 0);
        energyValue = vec4f(state.energy, 0, 0, 0);
        for (var axis = 0; axis < 3; axis++) {
            var offset = vec3f(0.5);
            offset[axis] = 0.0;
            velocity[axis] = spatialState(vec3f(cell) + offset).wind[axis];
        }
    }
    textureStore(velocityOut, cell, velocity);
    textureStore(thermoOut, cell, thermo);
    textureStore(turbulenceOut, cell, energyValue);
}

@group(0) @binding(39) var<storage, read_write> weatherFacesOut: array<f32>;

// id.x runs along the side, id.y is the level, id.z picks x = 0, x = gridX, z = 0 or z = gridZ.
@compute @workgroup_size(8, 8, 1)
fn fillWeatherFaces(@builtin(global_invocation_id) id: vec3u) {
    let axis = select(0, 2, id.z >= 2u);
    let along = 2 - axis;
    if (!spatialWeather || id.z >= 4u || id.y >= u32(gridDims.y) || id.x >= u32(gridDims[along])) {
        return;
    }
    var cell = vec3i(0, i32(id.y), 0);
    cell[along] = i32(id.x);
    cell[axis] = select(0, gridDims[axis], id.z % 2u == 1u);
    // The same evaluation fieldFaceVelocity used to make for every boundary face it read.
    var offset = vec3f(0.5);
    offset[axis] = 0.0;
    weatherFacesOut[weatherFaceIndex(cell, axis)] = spatialState(vec3f(cell) + offset).wind[axis];
}

// Open outflow. HRRR's wind stays on every face where air enters. Where it leaves, the face takes the wind of the
// nearest interior face (zero gradient), so flow that has evolved inside the box is not forced to slow down or speed
// up at the edge, which would push air up or down along that side. One workgroup rescales the leaving flux so the
// box keeps the mass balance the pressure solve needs. Falls back to HRRR's faces when the interior flow is unusable.
const outflowThreads = 256u;
var<workgroup> outflowSums: array<vec2f, 256>;

struct OutflowFace {
    cell: vec3i,
    axis: i32,
    index: u32,
    outward: f32,   // +1 where the face normal points out of the box
    weight: f32,    // density times face area
}

fn outflowFace(index: u32) -> OutflowFace {
    const dims = vec3u(gridDims);
    var face: OutflowFace;
    face.index = index;
    var side: u32;
    var along: u32;
    var level: u32;
    if (index < 2u * dims.y * dims.z) {
        face.axis = 0;
        side = index / (dims.y * dims.z);
        level = (index % (dims.y * dims.z)) / dims.z;
        along = index % dims.z;
        face.cell = vec3i(select(0, gridDims.x, side == 1u), i32(level), i32(along));
    } else {
        let rest = index - 2u * dims.y * dims.z;
        face.axis = 2;
        side = rest / (dims.y * dims.x);
        level = (rest % (dims.y * dims.x)) / dims.x;
        along = rest % dims.x;
        face.cell = vec3i(i32(along), i32(level), select(0, gridDims.z, side == 1u));
    }
    face.outward = select(-1.0, 1.0, side == 1u);
    let area = cellSize.y * select(cellSize.x, cellSize.z, face.axis == 0);
    face.weight = select(0.0, airFaceDensity(face.cell, face.axis) * area, faceOpen(face.cell, face.axis));
    return face;
}

// Outward speed through the face: HRRR's where air enters, the interior's where HRRR has it leaving.
fn outflowSpeed(face: OutflowFace) -> vec2f {
    let weather = face.outward * weatherFacesOut[face.index];
    if (weather <= 0.0) {
        return vec2f(weather, 0.0);
    }
    var inner = face.cell;
    inner[face.axis] = select(1, gridDims[face.axis] - 1, face.outward > 0.0);
    return vec2f(0.0, max(face.outward * textureLoad(velocityIn, inner, 0)[face.axis], 0.0));
}

@compute @workgroup_size(256, 1, 1)
fn openWeatherOutflow(@builtin(local_invocation_index) thread: u32) {
    if (!spatialWeather) {
        return;
    }
    let total = 2u * u32(gridDims.y) * u32(gridDims.x + gridDims.z);
    var sums = vec2f(0);   // x: fixed inflow flux (negative), y: open outflow flux
    for (var index = thread; index < total; index += outflowThreads) {
        let face = outflowFace(index);
        sums += face.weight * outflowSpeed(face);
    }
    outflowSums[thread] = sums;
    workgroupBarrier();
    for (var stride = outflowThreads / 2u; stride > 0u; stride /= 2u) {
        if (thread < stride) {
            outflowSums[thread] += outflowSums[thread + stride];
        }
        workgroupBarrier();
    }
    let flux = outflowSums[0];
    let scale = -flux.x / max(flux.y, 1e-12);
    // Every thread reaches the same decision; each then writes only the faces it read.
    if (flux.y <= 0.0 || scale < 0.2 || scale > 5.0) {
        return;
    }
    for (var index = thread; index < total; index += outflowThreads) {
        let face = outflowFace(index);
        let speed = outflowSpeed(face);
        if (face.outward * weatherFacesOut[index] > 0.0) {
            weatherFacesOut[index] = face.outward * scale * speed.y;
        }
    }
}

@compute @workgroup_size(8, 8, 4)
fn shiftSurfaceResiduals(@builtin(global_invocation_id) id: vec3u) {
    if (id.y != 0u || id.x >= u32(gridDims.x) || id.z >= u32(gridDims.z)) {
        return;
    }
    let source = vec2i(id.xz) + vec2i(i32(storm.region.z), i32(storm.region.w));
    var value = vec4f(0);
    if (all(source >= vec2i(0)) && source.x < gridDims.x && source.y < gridDims.z) {
        value = surfaceResidual[u32(source.x + gridDims.x * source.y)];
    }
    surfaceResidualOut[id.x + u32(gridDims.x) * id.z] = value;
}

@compute @workgroup_size(8, 8, 4)
fn buildVelocityGradients(@builtin(global_invocation_id) id: vec3u) {
    let cell = vec3i(id);
    if (!inside(cell)) {
        return;
    }
    textureStore(velocityOut, cell, vec4f(velocityDerivative(cell, 0), 0));
    textureStore(vorticityOut, cell, vec4f(velocityDerivative(cell, 1), 0));
    textureStore(airGradientZOut, cell, vec4f(velocityDerivative(cell, 2), 0));
}

fn cachedDerivative(cell: vec3i, axis: i32) -> vec3f {
    if (axis == 0) {
        return textureLoad(airGradientX, cell, 0).xyz;
    }
    if (axis == 1) {
        return textureLoad(airGradientY, cell, 0).xyz;
    }
    return textureLoad(airGradientZ, cell, 0).xyz;
}

fn sampleDynamic(field: texture_3d<f32>, position: vec3f) -> vec4f {
    let coordinate = clamp(position - vec3f(0.5), vec3f(0), vec3f(gridDims - 1));
    let base = vec3i(floor(coordinate));
    let fraction = fract(coordinate);
    var result = vec4f(0);
    var total = 0.0;

    for (var z = 0; z < 2; z++) {
        for (var y = 0; y < 2; y++) {
            for (var x = 0; x < 2; x++) {
                let corner = vec3i(x, y, z);
                let cell = min(base + corner, gridDims - 1);
                if (fluid(cell)) {
                    let weight = mix(vec3f(1) - fraction, fraction, vec3f(corner));
                    let amount = weight.x * weight.y * weight.z;
                    result += amount * textureLoad(field, cell, 0);
                    total += amount;
                }
            }
        }
    }

    return result / max(total, 1e-6);
}

fn scalarNeighbor(field: texture_3d<f32>, cell: vec3i, neighbor: vec3i) -> vec4f {
    if (!fluid(neighbor)) {
        return textureLoad(field, cell, 0);
    }
    return textureLoad(field, neighbor, 0);
}

fn turbulenceLength() -> f32 {
    if (${tkeGeometricLength} != 0) {
        return pow(cellSize.x * cellSize.y * cellSize.z, 1.0 / 3.0);
    }
    return cellSize.x;
}

fn eddyViscosity(k: f32) -> f32 {
    let inverseSize = 1.0 / (cellSize * cellSize);
    // Explicit diffusion stays within its stability bound, including the symmetric stress term.
    let limit = 0.2 / (parameters.dt * (inverseSize.x + inverseSize.y + inverseSize.z)
        * max(1.0, 3.0 * parameters.mixing));
    // A small energy floor lets shear start producing turbulence from a resting state.
    return min(${tkeViscosity} * turbulenceLength() * sqrt(max(k, 1e-4)), limit) * parameters.turbulence;
}

fn buoyancyAt(cell: vec3i) -> f32 {
    let state = textureLoad(thermoIn, cell, 0);
    let air = background(f32(cell.y) + 0.5);
    return parameters.buoyancy * 9.81 * (state.x / air.state.x
        + 0.00061 * state.y - 0.001 * (state.z + state.w));
}

fn virtualTemperature(cell: vec3i) -> f32 {
    let nearest = clamp(cell, vec3i(0), gridDims - 1);
    let state = textureLoad(thermoIn, nearest, 0);
    let air = background(f32(nearest.y) + 0.5);
    return (air.state.x + state.x)
        * (1.0 + 0.00061 * (air.state.y + state.y) - 0.001 * (state.z + state.w));
}

@compute @workgroup_size(8, 8, 4)
fn energy(@builtin(global_invocation_id) id: vec3u) {
    let cell = vec3i(id);
    if (!inside(cell)) {
        return;
    }

    var result = vec4f(0);
    if (fluid(cell) && parameters.turbulence > 0.0) {
        let position = vec3f(cell) + vec3f(0.5);
        let previous = sampleDynamic(turbulenceIn, traceBack(position)).x;
        let viscosity = eddyViscosity(previous);
        let mixing = 3.0 * parameters.mixing * viscosity;
        let dx = cachedDerivative(cell, 0);
        let dy = cachedDerivative(cell, 1);
        let dz = cachedDerivative(cell, 2);
        let shear = vec3f(dx.y + dy.x, dx.z + dz.x, dy.z + dz.y);
        let strain = 2.0 * (dx.x * dx.x + dy.y * dy.y + dz.z * dz.z) + dot(shear, shear);
        let theta = background(position.y).state.x;
        let stratification = parameters.buoyancy * 9.81 / theta
            * (virtualTemperature(cell + vec3i(0, 1, 0)) - virtualTemperature(cell - vec3i(0, 1, 0)))
            / (2.0 * cellSize.y);
        var diffusion = 0.0;
        let center = textureLoad(turbulenceIn, cell, 0).x;

        for (var axis = 0; axis < 3; axis++) {
            let offset = axisOffset(axis);
            let lower = scalarNeighbor(turbulenceIn, cell, cell - offset).x;
            let upper = scalarNeighbor(turbulenceIn, cell, cell + offset).x;
            diffusion += viscosity * (upper - 2.0 * center + lower) / pow(cellSize[axis], 2.0);
        }

        // Warm-water, dimensionally normalized one-equation closure for Eqs. 5 and 6.
        let source = viscosity * strain - mixing * stratification + diffusion;
        let energyValue = max(0.0, previous + parameters.dt * source)
            / (1.0 + parameters.dt * ${tkeDissipation} * sqrt(max(previous, 0.0)) / turbulenceLength());
        let updatedViscosity = eddyViscosity(energyValue);
        result = vec4f(energyValue, updatedViscosity,
            3.0 * parameters.mixing * updatedViscosity, 0);
    }

    textureStore(turbulenceOut, cell, result);
}

fn referenceVelocity(cell: vec3i) -> vec3f {
    let height = f32(clamp(cell.y, 0, gridDims.y - 1)) + 0.5;
    let air = background(height);
    return quantizeToF16(vec3f(air.state.z, 0, air.state.w));
}

fn referenceDerivative(cell: vec3i, axis: i32) -> vec3f {
    if (axis != 1) {
        return vec3f(0);
    }
    let offset = axisOffset(axis);
    return quantizeToF16((referenceVelocity(cell + offset) - referenceVelocity(cell - offset))
        / (2.0 * cellSize[axis]));
}

fn stress(rawCell: vec3i, axis: i32) -> vec3f {
    var cell = rawCell;
    var neighbor = cell + axisOffset(axis);
    if (storm.timing.x > 0.0 && axis != 1) {
        // Continue the shear stress through open sides instead of creating an artificial edge force.
        cell = clamp(cell, vec3i(0), gridDims - 1);
        neighbor = clamp(neighbor, vec3i(0), gridDims - 1);
    }
    if (!fluid(cell) || !fluid(neighbor)) {
        return vec3f(0);
    }

    let viscosity = 0.5 * (textureLoad(turbulenceIn, cell, 0).y
        + textureLoad(turbulenceIn, neighbor, 0).y);
    var derivative = (centerVelocity(neighbor) - centerVelocity(cell)) / cellSize[axis];
    if (storm.timing.x > 0.0 && storm.damping.w > 0.0) {
        // The experiment maintains its reference column against background turbulent stress.
        derivative -= (referenceVelocity(neighbor) - referenceVelocity(cell)) / cellSize[axis];
    }
    var transpose = vec3f(0);
    for (var component = 0; component < 3; component++) {
        transpose[component] = 0.5 * (cachedDerivative(cell, component)[axis]
            + cachedDerivative(neighbor, component)[axis]);
        if (storm.timing.x > 0.0 && storm.damping.w > 0.0) {
            transpose[component] -= 0.5 * (referenceDerivative(cell, component)[axis]
                + referenceDerivative(neighbor, component)[axis]);
        }
    }
    return viscosity * (derivative + transpose);
}

@compute @workgroup_size(4, 4, 4)
fn atmosphericForces(@builtin(global_invocation_id) id: vec3u) {
    let cell = vec3i(id);
    if (!inside(cell)) {
        return;
    }

    var force = vec3f(0);
    if (fluid(cell)) {
        force = vec3f(0, buoyancyAt(cell), 0);
        for (var axis = 0; axis < 3; axis++) {
            let offset = axisOffset(axis);
            force += (stress(cell, axis) - stress(cell - offset, axis)) / cellSize[axis];
            // The balanced experiment absorbs the isotropic 2k/3 stress into pressure.
            if (storm.timing.x == 0.0 || storm.damping.w == 0.0) {
                let lower = scalarNeighbor(turbulenceIn, cell, cell - offset).x;
                let upper = scalarNeighbor(turbulenceIn, cell, cell + offset).x;
                force[axis] -= (upper - lower) / (3.0 * cellSize[axis]);
            }
        }
        if (storm.timing.x > 0.0 && !spatialWeather) {
            let world = domainMin + (vec3f(cell) + vec3f(0.5)) * cellSize;
            let velocity = centerVelocity(cell);
            let air = background(f32(cell.y) + 0.5);
            let damping = smoothstep(storm.damping.x, domainSize.y, world.y) * storm.damping.y;
            let ambient = quantizeToF16(vec3f(air.state.z, 0, air.state.w));
            force -= damping * (velocity - ambient);

            // Temporary lifting initiates convection without prescribing circulation.
            let radius = vec3f(storm.region.x, storm.region.y, storm.region.x);
            let distance = length((world - vec3f(0, storm.region.y, 0)) / radius);
            let shape = pow(max(0.0, cos(min(distance, 1.0) * 1.5707963)), 2.0);
            let fade = 1.0 - clamp((storm.timing.y - 0.75 * storm.timing.z) / (0.25 * storm.timing.z), 0.0, 1.0);
            let rate = (1.0 - exp(-0.5 * fade * parameters.dt)) / parameters.dt;
            force.y += rate * max(storm.timing.w * shape - velocity.y, 0.0);
        }
        if (spatialWeather && surfaceAir(cell)) {
            let surface = spatialSurface(vec3f(cell) + vec3f(0.5));
            if (surface.x > 0.0) {
                let wind = centerVelocity(cell) * vec3f(1, 0, 1);
                let height = 0.5 * cellSize.y;
                let coefficient = pow(0.4 / log((height + surface.x) / surface.x), 2.0);
                let rate = coefficient * length(wind) / cellSize.y;
                force -= wind * rate / (1.0 + parameters.dt * rate);
            }
        }
        if (${hurricane} != 0) {
            let wind = centerVelocity(cell);
            var coriolis = hurricaneCoriolis;
            if (spatialWeather) {
                let latitude = atmosphere[${atmosphereSlices}u + 1u].air.x;
                coriolis = 0.0001458423 * sin(latitude);
            }
            force += coriolis * vec3f(-wind.z, 0, wind.x);
            if (!spatialWeather && cell.y == 0) {
                let horizontal = wind * vec3f(1, 0, 1);
                let drag = 0.0015 * length(horizontal) / cellSize.y;
                force -= horizontal * drag / (1.0 + parameters.dt * drag);
            }
        }
    }
    textureStore(forceOut, cell, vec4f(force, 0));
}

fn totalForceAt(cell: vec3i) -> vec3f {
    let nearest = clamp(cell, vec3i(0), gridDims - 1);
    var feedback = vec3f(0);
    for (var axis = 0; axis < 3; axis++) {
        let upper = min(nearest + axisOffset(axis), gridDims - 1);
        feedback[axis] = 0.5 * (textureLoad(windForcing, nearest, 0)[axis]
            + textureLoad(windForcing, upper, 0)[axis]);
    }
    return textureLoad(forceIn, nearest, 0).xyz + feedback;
}

@compute @workgroup_size(8, 8, 4)
fn evolveVorticity(@builtin(global_invocation_id) id: vec3u) {
    let cell = vec3i(id);
    if (!inside(cell)) {
        return;
    }

    var rotation = vec3f(0);
    if (fluid(cell)) {
        let position = vec3f(cell) + vec3f(0.5);
        rotation = sampleDynamic(vorticityIn, traceBack(position)).xyz;

        let dx = velocityDerivative(cell, 0);
        let dy = velocityDerivative(cell, 1);
        let dz = velocityDerivative(cell, 2);
        var stretching = rotation.x * dx + rotation.y * dy + rotation.z * dz;
        if (anelasticAir) {
            stretching -= rotation * (dx.x + dy.y + dz.z);
        }
        let fx = (totalForceAt(cell + vec3i(1, 0, 0)) - totalForceAt(cell - vec3i(1, 0, 0))) / (2.0 * cellSize.x);
        let fy = (totalForceAt(cell + vec3i(0, 1, 0)) - totalForceAt(cell - vec3i(0, 1, 0))) / (2.0 * cellSize.y);
        let fz = (totalForceAt(cell + vec3i(0, 0, 1)) - totalForceAt(cell - vec3i(0, 0, 1))) / (2.0 * cellSize.z);
        rotation += parameters.dt * (stretching + vec3f(fy.z - fz.y, fz.x - fx.z, fx.y - fy.x));
    }

    textureStore(vorticityOut, cell, vec4f(rotation, length(rotation)));
}

@compute @workgroup_size(8, 8, 4)
fn mixThermo(@builtin(global_invocation_id) id: vec3u) {
    let cell = vec3i(id);
    if (!inside(cell)) {
        return;
    }

    var state = vec4f(0);
    if (fluid(cell)) {
        state = textureLoad(thermoIn, cell, 0);
        var flux = vec4f(0);
        let mixing = textureLoad(turbulenceIn, cell, 0).z;
        for (var axis = 0; axis < 3; axis++) {
            let offset = axisOffset(axis);
            for (var sign = -1; sign <= 1; sign += 2) {
                let neighbor = cell + sign * offset;
                if (fluid(neighbor)) {
                    let coefficient = 0.5 * (mixing + textureLoad(turbulenceIn, neighbor, 0).z);
                    flux += coefficient * (textureLoad(thermoIn, neighbor, 0) - state) / pow(cellSize[axis], 2.0);
                }
            }
        }
        state += parameters.dt * flux;
    }
    textureStore(thermoOut, cell, state);
}

const hurricaneRadius = 45000.0;
const hurricaneWind = 17.0;
const hurricaneWindHeight = 12000.0;
const hurricaneCoriolis = 0.0000616; // 25 degrees north, with +Z pointing south.

fn oceanSaturation(temperature: f32, pressure: f32) -> f32 {
    let celsius = temperature - 273.15;
    let vaporPressure = 611.2 * exp(17.67 * celsius / (celsius + 243.5));
    return 0.622 * vaporPressure / (pressure - vaporPressure);
}

fn hurricaneSeed(cell: vec3i) -> vec4f {
    let world = domainMin + (vec3f(cell) + vec3f(0.5)) * cellSize;
    let radius = length(world.xz);
    let r = radius / hurricaneRadius;
    let decay = exp(1.0 - r - world.y / hurricaneWindHeight);
    let air = background(f32(cell.y) + 0.5);
    let moistRing = exp(-pow((r - 1.0) / 0.9, 2.0) - pow(world.y / 6500.0, 2.0));
    let saturated = 1000.0 * oceanSaturation(air.air.y, air.air.x);
    let vapor = moistRing * max(0.0, 0.96 * saturated - air.state.y);

    // Approximate hydrostatic warm core for the seed's gradient wind.
    let centrifugal = pow(hurricaneWind * decay, 2.0) * (0.5 * r + 0.25);
    let coriolis = hurricaneCoriolis * hurricaneWind * hurricaneRadius * decay * (r + 1.0);
    let buoyancy = (2.0 * centrifugal + coriolis) / hurricaneWindHeight;
    let theta = air.state.x * (buoyancy / 9.80665 - 0.00061 * vapor);
    return vec4f(theta, vapor, 0, 0);
}

@compute @workgroup_size(8, 8, 4)
fn resetFields(@builtin(global_invocation_id) id: vec3u) {
    let cell = vec3i(id);
    if (!inside(cell)) {
        return;
    }
    let wind = quantizeToF16(background(f32(cell.y) + 0.5).state.zw);
    var velocity = vec3f(wind.x, 0, wind.y);
    var thermo = vec4f(0);
    var initialEnergy = 0.0;
    if (spatialWeather) {
        let position = vec3f(cell) + vec3f(0.5);
        let state = spatialFrame(position, 0u);
        initialEnergy = state.energy;
        thermo = state.thermo - vec4f(background(position.y).state.xy, 0, 0);
        for (var axis = 0; axis < 3; axis++) {
            var offset = vec3f(0.5);
            offset[axis] = 0.0;
            velocity[axis] = spatialFrame(vec3f(cell) + offset, 0u).wind[axis];
        }
    }
    if (${hurricane} != 0 && !spatialWeather) {
        let world = domainMin + (vec3f(cell) + vec3f(0.5)) * cellSize;
        thermo = hurricaneSeed(cell);
        for (var axis = 0; axis < 3; axis += 2) {
            var offset = vec3f(0);
            offset[axis] = 0.5 * cellSize[axis];
            let face = world - offset;
            let scaledRadius = length(face.xz) / hurricaneRadius;
            let speed = hurricaneWind * exp(1.0 - scaledRadius - face.y / hurricaneWindHeight)
                * (1.0 - smoothstep(120000.0, 170000.0, length(face.xz)));
            let tangent = vec3f(face.z, 0, -face.x) / hurricaneRadius;
            velocity[axis] = speed * tangent[axis];
        }
    }
    textureStore(velocityOut, cell, vec4f(velocity, 0));
    textureStore(thermoOut, cell, thermo);
    textureStore(vorticityOut, cell, vec4f(0));
    textureStore(turbulenceOut, cell, vec4f(initialEnergy, 0, 0, 0));
}

fn oceanFlux(cell: vec3i, state: vec4f, air: AtmosphereSample, exner: f32, oceanTemperature: f32) -> vec2f {
    let oceanVapor = oceanSaturation(oceanTemperature, air.air.x);
    let airTemperature = (air.state.x + state.x) * exner;
    let airVapor = 0.001 * (air.state.y + state.y);
    let wind = max(2.0, length(centerVelocity(cell).xz));
    let exchange = air.air.z * 0.0012 * wind;
    return exchange * vec2f(1004.0 * (oceanTemperature - airTemperature), oceanVapor - airVapor);
}

@compute @workgroup_size(8, 8, 4)
fn surfaceExchange(@builtin(global_invocation_id) id: vec3u) {
    let cell = vec3i(id);
    if (!inside(cell)) { return; }
    var state = textureLoad(thermoIn, cell, 0);
    if ((${hurricane} != 0 && cell.y == 0 && fluid(cell)) || (${hurricane} == 0 && surfaceAir(cell))) {
        let position = vec3f(cell) + vec3f(0.5);
        let air = background(position.y);
        let dryDensity = air.air.z / (1.0 + 0.001 * air.state.y);
        let exner = pow(air.air.x / 100000.0, 287.05 / 1004.0);
        // Positive source flux carries heat or moisture from the ground into the first air cell.
        let capacity = dryDensity * cellSize.y * vec2f(1004.0 * exner, 0.001);
        var flux: vec2f;
        if (${hurricane} != 0) {
            var oceanTemperature = f32(${oceanTemperature});
            if (spatialWeather) {
                let surface = spatialSurface(position);
                oceanTemperature = select(0.0, surface.w / max(surface.z, 0.5), surface.z > 0.5);
            }
            flux = vec2f(0);
            if (oceanTemperature >= 270.0) {
                flux = oceanFlux(cell, state, air, exner, oceanTemperature);
            }
        } else {
            let weatherFlux = spatialSurface(position);
            flux = vec2f(weatherFlux.y, weatherFlux.z / 2.5e6);
        }
        let increment = parameters.dt * flux;
        let index = id.x + u32(gridDims.x) * id.z;
        var pending = surfaceResidual[index].xy + increment;
        pending.y = max(pending.y, capacity.y * (-air.state.y - state.y));
        var rounded = state.xy + pending / capacity;
        if (${preciseScalars} == 0) {
            rounded = quantizeToF16(rounded);
            rounded = select(rounded, vec2f(0), abs(rounded) < vec2f(0.00006103515625));
        }
        // Keep unrepresented heat (J/m2) and water (kg/m2) in full precision.
        surfaceResidual[index] = vec4f(pending - (rounded - state.xy) * capacity, 0, 0);
        state = vec4f(rounded, state.zw);
    }
    textureStore(thermoOut, cell, state);
}

@compute @workgroup_size(8, 8, 4)
fn clearPressure(@builtin(global_invocation_id) id: vec3u) {
    if (inside(vec3i(id))) {
        textureStore(scalarOut, vec3i(id), vec4f(0));
    }
}

@compute @workgroup_size(8, 8, 4)
fn clearForcing(@builtin(global_invocation_id) id: vec3u) {
    if (inside(vec3i(id))) {
        textureStore(windForcingOut, vec3i(id), vec4f(0));
    }
}
