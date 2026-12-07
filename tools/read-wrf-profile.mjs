// Center column from the ASCII time series wrf.exe appends at the tslist
// station. tools/custom-case-job.mjs writes that station with prefix "cntr".
//   cntr.d01.TH  potential temperature, already full theta (K), not theta'
//   cntr.d01.UU  eastward wind (m/s)
//   cntr.d01.VV  northward wind (m/s)
//   cntr.d01.PH  geopotential height (m), already divided by g
//   cntr.d01.PR  pressure (Pa)
// The first number on a data line is hours since the run start. A short
// last line is still being written, so rows() drops any line whose level
// count does not match the longest complete row.
// elapsedSeconds, when finite, selects the latest shared row that is not
// ahead of the solver. Without it, the newest row is returned.
// Temperature is theta * (p/1e5)^(287.05/1004.5) − 273.15.
// Height is geopotential height minus the station terrain parsed from
// cntr.d01.TS ("… meters"). Wind speed is hypot(u, v).

import { existsSync, readFileSync, statSync } from 'node:fs'
import path from 'node:path'

const KAPPA = 287.05 / 1004.5

export function readWrfProfile(runDir, elapsedSeconds) {
    const theta = rows(path.join(runDir, 'cntr.d01.TH'))
    const east = rows(path.join(runDir, 'cntr.d01.UU'))
    const north = rows(path.join(runDir, 'cntr.d01.VV'))
    const height = rows(path.join(runDir, 'cntr.d01.PH'))
    const pressure = rows(path.join(runDir, 'cntr.d01.PR'))
    const latest = Number.isFinite(elapsedSeconds)
        ? atOrBefore(theta, east, north, height, pressure, elapsedSeconds)
        : newestShared(theta, east, north, height, pressure)
    if (!latest) return null
    const terrain = terrainMeters(path.join(runDir, 'cntr.d01.TS')) ?? latest.height.values[0]
    return {
        elapsed: latest.theta.time * 3600,
        heights: latest.height.values.map(level => level - terrain),
        temperature: latest.theta.values.map((value, index) =>
            value * Math.pow(latest.pressure.values[index] / 1e5, KAPPA) - 273.15),
        wind: latest.east.values.map((value, index) => Math.hypot(value, latest.north.values[index])),
    }
}

function rows(file) {
    if (!existsSync(file) || statSync(file).size === 0) return []
    const parsed = []
    for (const line of readFileSync(file, 'utf8').split('\n')) {
        const nums = line.trim().split(/\s+/).filter(Boolean).map(Number)
        if (nums.length < 2 || nums.some(value => !Number.isFinite(value))) continue
        parsed.push({ time: nums[0], values: nums.slice(1) })
    }
    if (!parsed.length) return []
    const levels = Math.max(...parsed.map(row => row.values.length))
    return parsed.filter(row => row.values.length === levels)
}

function sharedAt(theta, east, north, height, pressure, index) {
    const time = theta[index].time
    const match = name => {
        const row = name.find(item => item.time === time)
        return row && row.values.length === theta[index].values.length ? row : null
    }
    const found = {
        theta: theta[index],
        east: match(east),
        north: match(north),
        height: match(height),
        pressure: match(pressure),
    }
    return found.east && found.north && found.height && found.pressure ? found : null
}

function newestShared(theta, east, north, height, pressure) {
    for (let index = theta.length - 1; index >= 0; index--) {
        const found = sharedAt(theta, east, north, height, pressure, index)
        if (found) return found
    }
    return null
}

function atOrBefore(theta, east, north, height, pressure, elapsedSeconds) {
    let chosen = null
    for (let index = 0; index < theta.length; index++) {
        if (theta[index].time * 3600 > elapsedSeconds + 0.5) break
        const found = sharedAt(theta, east, north, height, pressure, index)
        if (found) chosen = found
    }
    return chosen
}

function terrainMeters(file) {
    if (!existsSync(file)) return null
    const match = readFileSync(file, 'utf8').match(/([\d.]+)\s+meters/)
    return match ? Number(match[1]) : null
}
