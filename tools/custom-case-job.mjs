// Download one HRRR hour, pack it for the solver, and run WRF from the same
// pressure files. vite.config.ts spawns this for Start both, without
// --browser, and the page opens itself when status.json gains a url.
// --browser is only for the CLI (tools/run-custom-case.mjs), which then
// launches tools/run-iowa-forecast.mjs.
// Output of a successful start, before wrf.exe has finished:
//   public/weather/<id>/manifest.json   the packed cube the solver loads
//   FRRR/custom/<id>/status.json         phase and the message the GUI shows
//   FRRR/custom/<id>/run/cntr.d01.*      the center column the red graphs read
// The solver domain is 64 km. This WRF domain is about 102 km (35×3 km),
// centered on the same latitude and longitude, so the columns match in
// place and not in their vertical grids. Each graph uses its own heights.

import { spawn } from 'node:child_process'
import { createWriteStream, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, symlinkSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const webnado = fileURLToPath(new URL('..', import.meta.url))
const frrr = path.join(webnado, '..', 'FRRR')
const python = process.env.WEBNADO_PYTHON || '/usr/local/bin/python3.12'
const swexRun = path.join(frrr, 'swex', 'run')
const swexWps = path.join(frrr, 'swex', 'wps')

const flags = parseArgs(process.argv.slice(2))
const id = `custom-${flags.date}-${String(flags.hour).padStart(2, '0')}z`
const caseDir = path.join(frrr, 'custom', id)
const statusFile = path.join(caseDir, 'status.json')

try {
    await main()
} catch (error) {
    const message = error instanceof Error ? error.message : String(error)
    writeStatus({ phase: 'error', message })
    console.error(message)
    process.exit(1)
}

async function main() {
    mkdirSync(caseDir, { recursive: true })
    writeStatus({ phase: 'download', message: `Downloading HRRR ${flags.date} ${String(flags.hour).padStart(2, '0')}Z.` })
    const srcDir = path.join(webnado, 'public', 'weather', `${id}-src`)
    const outDir = path.join(webnado, 'public', 'weather', id)
    const dataDir = path.join(frrr, 'data', `hrrr-${flags.date}`)
    const wpsDir = path.join(caseDir, 'wps')
    const runDir = path.join(caseDir, 'run')
    mkdirSync(srcDir, { recursive: true })
    mkdirSync(dataDir, { recursive: true })
    prepareWps(wpsDir)
    const forecasts = Array.from({ length: flags.hours + 1 }, (_, index) => index)
    const geogrid = runStep(wpsDir, './geogrid.exe', [], 'geogrid.log', 'Successful completion of geogrid')
        .then(() => null, error => error)
    await Promise.all([
        ...forecasts.map(forecast => exportNative(forecast, srcDir, dataDir)),
        ...forecasts.map(forecast => downloadPressure(forecast, dataDir)),
    ])
    writeStatus({ phase: 'pack', message: 'Packing the solver cube from the downloaded HRRR hour.' })
    const ground = await centerTerrain(path.join(srcDir, 'f00.npz'))
    await runStep(caseDir, python, [
        path.join(webnado, 'tools', 'weather', 'pack_hrrr.py'),
        ...forecasts.map(forecast => path.join(srcDir, `f${String(forecast).padStart(2, '0')}.npz`)),
        '--output', outDir,
        '--latitude', String(flags.latitude), '--longitude', String(flags.longitude),
        '--ground-msl', String(ground),
    ], 'pack.log', null)
    const url = solverUrl()
    writeStatus({ phase: 'solver', message: 'Solver cube is ready. WRF is starting from the same HRRR files.', url })
    console.log(`SOLVER_URL ${url}`)
    const browser = flags.browser ? launchBrowser(url) : null
    const geogridError = await geogrid
    if (geogridError) throw geogridError
    writeStatus({ phase: 'wps', message: 'WRF pre-processing is running (ungrib, metgrid, real).', url })
    linkGrib(dataDir, wpsDir, forecasts)
    await runStep(wpsDir, './ungrib.exe', [], 'ungrib.log', 'Successful completion of ungrib')
    await runStep(wpsDir, './metgrid.exe', [], 'metgrid.log', 'Successful completion of metgrid')
    prepareRun(runDir, wpsDir)
    await runStep(runDir, './real.exe', [], 'real.log', 'SUCCESS COMPLETE REAL')
    writeStatus({ phase: 'wrf', message: 'WRF is integrating. The red curves update as each model step is written.', url })
    const code = await runStep(runDir, './wrf.exe', [], 'wrf.log', 'SUCCESS COMPLETE WRF')
    writeStatus({ phase: 'done', message: `WRF finished (exit ${code}).`, url })
    if (browser) {
        const browserCode = await browser
        if (browserCode !== 0) throw new Error(`The solver runner exited ${browserCode}.`)
    }
}

function parseArgs(argv) {
    const out = { latitude: NaN, longitude: NaN, date: '', hour: NaN, hours: 1, port: 5176, browser: false }
    for (let index = 0; index < argv.length; index++) {
        const key = argv[index]
        const next = () => argv[++index]
        if (key === '--lat') out.latitude = Number(next())
        else if (key === '--lon') out.longitude = Number(next())
        else if (key === '--date') out.date = next().replaceAll('-', '')
        else if (key === '--hour') out.hour = Number(next())
        else if (key === '--hours') out.hours = Number(next())
        else if (key === '--port') out.port = Number(next())
        else if (key === '--browser') out.browser = true
        else throw new Error(`Unknown argument ${key}`)
    }
    if (!Number.isFinite(out.latitude) || !Number.isFinite(out.longitude) || !/^\d{8}$/.test(out.date)) {
        throw new Error('Need --lat, --lon, and --date YYYYMMDD.')
    }
    // pack_hrrr.py accepts one to five hourly frames. hours=1 packs f00 and f01.
    if (out.hour < 0 || out.hour > 23 || out.hours < 1 || out.hours > 4) {
        throw new Error('Hour must be 0–23 and duration 1–4 hours. The browser cube holds at most five hourly frames.')
    }
    return out
}

function writeStatus(patch) {
    const prior = existsSync(statusFile) ? JSON.parse(readFileSync(statusFile, 'utf8')) : {}
    const next = { ...prior, id, pid: process.pid, updated: new Date().toISOString(), ...patch }
    writeFileSync(statusFile, JSON.stringify(next, null, 2))
}

function exportNative(forecast, srcDir, dataDir) {
    const output = path.join(srcDir, `f${String(forecast).padStart(2, '0')}.npz`)
    const cache = path.join(dataDir, `nat-f${String(forecast).padStart(2, '0')}`)
    return runStep(caseDir, python, [
        path.join(webnado, 'tools', 'weather', 'export_hrrr.py'),
        '--date', flags.date, '--hour', String(flags.hour), '--forecast', String(forecast),
        '--latitude', String(flags.latitude), '--longitude', String(flags.longitude),
        '--width-km', '96', '--output', output, '--cache', cache,
    ], `export-f${String(forecast).padStart(2, '0')}.log`, null)
}

function downloadPressure(forecast, dataDir) {
    const hour = String(flags.hour).padStart(2, '0')
    const step = String(forecast).padStart(2, '0')
    const file = path.join(dataDir, `hrrr.t${hour}z.wrfprsf${step}.grib2`)
    if (existsSync(file) && statSync(file).size > 1_000_000) return Promise.resolve(0)
    const remote = `https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.${flags.date}/conus/hrrr.t${hour}z.wrfprsf${step}.grib2`
    return runStep(dataDir, 'curl', ['-fsSL', '--retry', '3', '-C', '-', '-o', file, remote], `${path.basename(file)}.log`, null)
}

async function centerTerrain(snapshot) {
    const text = await runCapture(python, ['-c', `
import numpy as np
data = np.load(${JSON.stringify(snapshot)})
distance = (data['latitude'] - ${flags.latitude}) ** 2 + (data['longitude'] - ${flags.longitude}) ** 2
print(float(data['terrain'].ravel()[int(distance.argmin())]))
`])
    return Number(text.trim())
}

function solverUrl() {
    const url = new URL(`http://127.0.0.1:${flags.port}/`)
    const query = {
        case: 'hrrr', weather: `/weather/${id}/manifest.json`,
        lat: flags.latitude, lon: flags.longitude,
        res: 'medium', domain: 'supercell', precision: '32', state: '32',
        projection: 'anelastic', tke: 'deardorff', terrain: 'flat',
    }
    for (const [key, value] of Object.entries(query)) url.searchParams.set(key, String(value))
    return url.href
}

function launchBrowser(url) {
    const minutes = Math.ceil(flags.hours * 28)
    const shot = path.join(webnado, 'forecasts', `${id}.png`)
    return runStep(webnado, process.execPath, [
        path.join(webnado, 'tools', 'run-iowa-forecast.mjs'), url, String(minutes), shot,
    ], path.join(caseDir, 'solver.log'), null)
}

function prepareWps(wpsDir) {
    mkdirSync(wpsDir, { recursive: true })
    const wpsRoot = path.join(frrr, 'WPS')
    link(executable(wpsRoot, 'geogrid'), path.join(wpsDir, 'geogrid.exe'))
    link(executable(wpsRoot, 'ungrib'), path.join(wpsDir, 'ungrib.exe'))
    link(executable(wpsRoot, 'metgrid'), path.join(wpsDir, 'metgrid.exe'))
    link(path.join(wpsRoot, 'ungrib', 'Variable_Tables', 'Vtable.RAP.pressure.ncep'), path.join(wpsDir, 'Vtable'))
    mkdirSync(path.join(wpsDir, 'geogrid'), { recursive: true })
    mkdirSync(path.join(wpsDir, 'metgrid'), { recursive: true })
    link(path.join(swexWps, 'geogrid', 'GEOGRID.TBL.ARW'), path.join(wpsDir, 'geogrid', 'GEOGRID.TBL'))
    link(path.join(swexWps, 'metgrid', 'METGRID.TBL.ARW'), path.join(wpsDir, 'metgrid', 'METGRID.TBL'))
    writeFileSync(path.join(wpsDir, 'namelist.wps'), wpsNamelist())
}

function prepareRun(runDir, wpsDir) {
    mkdirSync(runDir, { recursive: true })
    const main = path.join(frrr, 'main')
    link(path.join(main, 'real.exe'), path.join(runDir, 'real.exe'))
    link(path.join(main, 'wrf.exe'), path.join(runDir, 'wrf.exe'))
    for (const name of readdirSync(swexRun)) {
        if (/^(namelist|tslist|rsl|wrfout|wrfrst|wrfinput|wrfbdy|met_em|FILE|GRIB|PFILE|geo_em|README)/.test(name)) continue
        if (name.endsWith('.log') || name.endsWith('.exe')) continue
        link(path.join(swexRun, name), path.join(runDir, name))
    }
    for (const name of readdirSync(wpsDir)) {
        if (name.startsWith('met_em')) link(path.join(wpsDir, name), path.join(runDir, name))
    }
    writeFileSync(path.join(runDir, 'namelist.input'), wrfNamelist())
    writeFileSync(path.join(runDir, 'tslist'), tslist())
}

function linkGrib(dataDir, wpsDir, forecasts) {
    const hour = String(flags.hour).padStart(2, '0')
    forecasts.forEach((forecast, index) => {
        const step = String(forecast).padStart(2, '0')
        const source = path.join(dataDir, `hrrr.t${hour}z.wrfprsf${step}.grib2`)
        const name = `GRIBFILE.${String.fromCharCode(65, 65, 65 + index)}`
        const dest = path.join(wpsDir, name)
        if (existsSync(dest)) rmSync(dest)
        symlinkSync(source, dest)
    })
}

function link(target, dest) {
    if (existsSync(dest)) return
    symlinkSync(target, dest)
}

function executable(root, name) {
    const candidates = [path.join(root, `${name}.exe`), path.join(root, name, `${name}.exe`)]
    const found = candidates.find(candidate => existsSync(candidate))
    if (!found) throw new Error(`Could not find ${name}.exe under ${root}.`)
    return found
}

function stamp(hourShift) {
    const start = new Date(Date.UTC(
        Number(flags.date.slice(0, 4)), Number(flags.date.slice(4, 6)) - 1, Number(flags.date.slice(6, 8)),
        flags.hour + hourShift,
    ))
    const pad = value => String(value).padStart(2, '0')
    return {
        year: start.getUTCFullYear(),
        month: pad(start.getUTCMonth() + 1),
        day: pad(start.getUTCDate()),
        hour: pad(start.getUTCHours()),
        wps: `${start.getUTCFullYear()}-${pad(start.getUTCMonth() + 1)}-${pad(start.getUTCDate())}_${pad(start.getUTCHours())}:00:00`,
    }
}

function wpsNamelist() {
    const start = stamp(0)
    const end = stamp(flags.hours)
    return `&share
 wrf_core = 'ARW',
 max_dom = 1,
 start_date = '${start.wps}',
 end_date   = '${end.wps}',
 interval_seconds = 3600,
 io_form_geogrid = 2,
/

&geogrid
 parent_id         = 1,
 parent_grid_ratio = 1,
 i_parent_start    = 1,
 j_parent_start    = 1,
 e_we              = 35,
 e_sn              = 35,
 geog_data_res     = 'lowres',
 dx = 3000,
 dy = 3000,
 map_proj = 'lambert',
 ref_lat   = ${flags.latitude},
 ref_lon   = ${flags.longitude},
 truelat1  = ${flags.latitude},
 truelat2  = ${flags.latitude},
 stand_lon = ${flags.longitude},
 geog_data_path = '${path.join(frrr, 'WPS', 'geog')}/'
/

&ungrib
 out_format = 'WPS',
 prefix = 'FILE',
/

&metgrid
 fg_name = 'FILE',
 io_form_metgrid = 2,
/
`
}

// One hour, 20 s steps, Thompson microphysics copied from the SWEX setup.
// history_interval is 60 minutes, so wrfout is the hour, not a 3D frame at
// minute 15. The red graphs do not read wrfout. They read the tslist column,
// which ts_buf_size = 1 flushes every model step. max_ts_level is e_vert - 1.
function wrfNamelist() {
    const start = stamp(0)
    const end = stamp(flags.hours)
    return `&time_control
 run_days                            = 0,
 run_hours                           = ${flags.hours},
 run_minutes                         = 0,
 run_seconds                         = 0,
 start_year                          = ${start.year},
 start_month                         = ${start.month},
 start_day                           = ${start.day},
 start_hour                          = ${start.hour},
 start_minute                        = 00,
 end_year                            = ${end.year},
 end_month                           = ${end.month},
 end_day                             = ${end.day},
 end_hour                            = ${end.hour},
 end_minute                          = 00,
 interval_seconds                    = 3600,
 input_from_file                     = .true.,
 history_interval                    = 60,
 frames_per_outfile                  = 1,
 restart                             = .false.,
 io_form_history                     = 2,
 io_form_restart                     = 2,
 io_form_input                       = 2,
 io_form_boundary                    = 2,
/

&domains
 time_step                           = 20,
 time_step_fract_num                 = 0,
 time_step_fract_den                 = 1,
 max_dom                             = 1,
 e_we                                = 35,
 e_sn                                = 35,
 e_vert                              = 51,
 p_top_requested                     = 5000,
 num_metgrid_levels                  = 41,
 num_metgrid_soil_levels             = 9,
 dx                                  = 3000,
 dy                                  = 3000,
 grid_id                             = 1,
 parent_id                           = 0,
 i_parent_start                      = 1,
 j_parent_start                      = 1,
 parent_grid_ratio                   = 1,
 parent_time_step_ratio              = 1,
 feedback                            = 1,
 smooth_option                       = 0,
 max_ts_locs                         = 1,
 max_ts_level                        = 50,
 ts_buf_size                         = 1,
 tslist_unstagger_winds              = .true.,
 eta_levels                          = 1.0000, 0.9980, 0.9940, 0.9870, 0.9750, 0.9590,
                                       0.9390, 0.9160, 0.8920, 0.8650, 0.8350, 0.8020, 0.7660,
                                       0.7270, 0.6850, 0.6400, 0.5920, 0.5420, 0.4970, 0.4565,
                                       0.4205, 0.3877, 0.3582, 0.3317, 0.3078, 0.2863, 0.2670,
                                       0.2496, 0.2329, 0.2188, 0.2047, 0.1906, 0.1765, 0.1624,
                                       0.1483, 0.1342, 0.1201, 0.1060, 0.0919, 0.0778, 0.0657,
                                       0.0568, 0.0486, 0.0409, 0.0337, 0.0271, 0.0209, 0.0151,
                                       0.0097, 0.0047, 0.0000,
 use_adaptive_time_step              = .true.,
 step_to_output_time                 = .true.,
 target_cfl                          = 1.2,
 max_step_increase_pct               = 5,
 starting_time_step                  = 20,
 max_time_step                       = 20,
 min_time_step                       = 20,
/

&physics
 mp_physics                          = 8,
 ra_lw_physics                       = 4,
 ra_sw_physics                       = 4,
 radt                                = 15,
 sf_sfclay_physics                   = 5,
 sf_surface_physics                  = 3,
 bl_pbl_physics                      = 5,
 cu_physics                          = 0,
 isfflx                              = 1,
 num_soil_layers                     = 9,
 num_land_cat                        = 21,
/

&dynamics
 diff_opt                            = 2,
 km_opt                              = 4,
 damp_opt                            = 3,
 zdamp                               = 5000.,
 dampcoef                            = 0.2,
 non_hydrostatic                     = .true.,
 hybrid_opt                          = 2,
 time_step_sound                     = 4,
/

&bdy_control
 spec_bdy_width                      = 5,
 spec_zone                           = 1,
 relax_zone                          = 4,
 specified                           = .true.,
/

&namelist_quilt
 nio_tasks_per_group = 0,
 nio_groups = 1,
/
`
}

// WRF's tslist reader is fixed-width. The header is the one in README.tslist:
// 25 characters of station name, 5 of prefix, latitude F7.3, longitude F8.3.
// The prefix "cntr" is what read-wrf-profile.mjs opens as cntr.d01.*.
function tslist() {
    const name = 'Domain center'.padEnd(25, ' ').slice(0, 25)
    const prefix = 'cntr'.padEnd(5, ' ').slice(0, 5)
    const lat = flags.latitude.toFixed(3).padStart(7, ' ')
    const lon = flags.longitude.toFixed(3).padStart(8, ' ')
    return `#-----------------------------------------------#
# 24 characters for name | pfx |  LAT  |   LON  |
#-----------------------------------------------#
${name} ${prefix} ${lat} ${lon}
`
}

// The dev server can inherit HTTP_PROXY. NOAA's S3 bucket answers that proxy
// with 403, and a direct connection succeeds. Drop every proxy variable
// before spawn, matching trust_env = False in tools/weather/export_hrrr.py.
function directEnv() {
    const env = { ...process.env }
    for (const key of Object.keys(env)) {
        if (key.toLowerCase().includes('proxy')) delete env[key]
    }
    return env
}

function runStep(cwd, command, args, logName, expect) {
    mkdirSync(path.dirname(path.join(cwd, logName)), { recursive: true })
    return new Promise((resolve, reject) => {
        const log = createWriteStream(path.join(cwd, logName))
        const child = spawn(command, args, { cwd, env: directEnv() })
        let tail = ''
        const record = chunk => {
            log.write(chunk)
            tail = (tail + chunk).slice(-4000)
        }
        child.stdout?.on('data', record)
        child.stderr?.on('data', record)
        child.on('error', reject)
        child.on('exit', code => {
            log.end()
            if (code !== 0) {
                reject(new Error(`${path.basename(command)} exited ${code}.\n${tail.slice(-600)}`))
                return
            }
            if (expect && !tail.includes(expect)) {
                reject(new Error(`${path.basename(command)} did not report ${expect}.\n${tail.slice(-600)}`))
                return
            }
            resolve(code ?? 0)
        })
    })
}

function runCapture(command, args) {
    return new Promise((resolve, reject) => {
        const child = spawn(command, args)
        let out = ''
        let err = ''
        child.stdout.on('data', chunk => { out += chunk })
        child.stderr.on('data', chunk => { err += chunk })
        child.on('exit', code => {
            if (code !== 0) reject(new Error(err || `${command} exited ${code}`))
            else resolve(out)
        })
    })
}
