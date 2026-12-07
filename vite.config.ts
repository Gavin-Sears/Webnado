import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, type Plugin } from 'vite'
import { readWrfProfile } from './tools/read-wrf-profile.mjs'

// Dev-server routes for the comparison.
//   POST /api/solver-forecast   writes one solver state to forecasts/*.nc
//   GET  /api/wrf-profile       center column at lead time t (seconds).
//                               Omitting t returns the newest WRF step.
//   POST /api/custom-test       starts tools/custom-case-job.mjs for one hour
//   GET  /api/custom-test?id=   phase, message, and the solver url once packed

const root = fileURLToPath(new URL('.', import.meta.url))

function solverForecastPlugin(): Plugin {
    return {
        name: 'solver-forecast',
        configureServer(server) {
            server.middlewares.use('/api/solver-forecast', (request, response) => {
                if (request.method !== 'POST') {
                    response.statusCode = 405
                    response.end('POST only')
                    return
                }
                const chunks: Buffer[] = []
                request.on('data', chunk => chunks.push(Buffer.from(chunk)))
                request.on('end', () => {
                    const directory = path.join(root, 'forecasts')
                    mkdirSync(directory, { recursive: true })
                    const stamp = new Date().toISOString().replace(/[:.]/g, '-')
                    const raw = path.join(directory, `incoming-${stamp}.bin`)
                    const output = path.join(directory, `solver-forecast-${stamp}.nc`)
                    writeFileSync(raw, Buffer.concat(chunks))
                    const writer = spawn('/usr/local/bin/python3.12', [
                        path.join(root, 'tools/weather/write_solver_forecast.py'),
                        raw,
                        output,
                    ])
                    let error = ''
                    writer.stderr.on('data', chunk => { error += chunk })
                    writer.on('close', code => {
                        if (code !== 0) {
                            response.statusCode = 500
                            response.end(error || 'The forecast file was not written.')
                            return
                        }
                        writeFileSync(path.join(directory, 'latest-solver.txt'), `${output}\n`)
                        response.end(output)
                    })
                })
            })
            server.middlewares.use('/api/wrf-profile', (request, response) => {
                const id = caseId(request.url ?? '')
                if (!id) return reject(response, 400, 'Missing case id.')
                const directory = path.join(root, '..', 'FRRR', 'custom', id)
                const status = readStatus(directory)
                const rawTime = new URL(request.url ?? '', 'http://127.0.0.1').searchParams.get('t')
                const requested = rawTime == null || rawTime === '' ? Number.NaN : Number(rawTime)
                const profile = readWrfProfile(
                    path.join(directory, 'run'),
                    Number.isFinite(requested) ? requested : undefined,
                )
                send(response, {
                    phase: status?.phase ?? 'waiting',
                    message: status?.message ?? 'WRF has not written a profile yet.',
                    elapsed: profile?.elapsed ?? null,
                    heights: profile?.heights ?? [],
                    temperature: profile?.temperature ?? [],
                    wind: profile?.wind ?? [],
                })
            })
            server.middlewares.use('/api/custom-test', (request, response) => {
                if (request.method === 'GET') {
                    const id = caseId(request.url ?? '')
                    if (!id) return reject(response, 400, 'Missing case id.')
                    const status = readStatus(path.join(root, '..', 'FRRR', 'custom', id))
                    return send(response, status ?? { id, phase: 'waiting', message: 'No test run has been started.' })
                }
                if (request.method !== 'POST') return reject(response, 405, 'POST or GET only.')
                readBody(request).then(body => {
                    const date = String(body.date ?? '')
                    const hour = Number(body.hour)
                    const latitude = Number(body.latitude)
                    const longitude = Number(body.longitude)
                    if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || hour < 0 || hour > 23
                        || latitude < -90 || latitude > 90 || longitude < -180 || longitude > 180) {
                        return reject(response, 400, 'Enter a date, an hour from 0 to 23 UTC, and a latitude and longitude.')
                    }
                    const id = `custom-${date.replaceAll('-', '')}-${String(hour).padStart(2, '0')}z`
                    const directory = path.join(root, '..', 'FRRR', 'custom', id)
                    mkdirSync(directory, { recursive: true })
                    const current = readStatus(directory)
                    const fresh = current?.updated && Date.now() - Date.parse(current.updated) < 15000
                    if (current && current.phase !== 'done' && current.phase !== 'error' && (alive(current.pid) || fresh)) {
                        return send(response, current)
                    }
                    const status = {
                        id, pid: 0, phase: 'starting',
                        message: 'Starting the HRRR download, the solver pack, and WRF.',
                        updated: new Date().toISOString(),
                    }
                    writeFileSync(path.join(directory, 'status.json'), JSON.stringify(status, null, 2))
                    const address = server.httpServer?.address()
                    const port = typeof address === 'object' && address ? address.port : 5176
                    const child = spawn(process.execPath, [
                        path.join(root, 'tools', 'custom-case-job.mjs'),
                        '--lat', String(latitude), '--lon', String(longitude),
                        '--date', date, '--hour', String(hour), '--hours', '1',
                        '--port', String(port),
                    ], { detached: true, stdio: 'ignore' })
                    child.unref()
                    send(response, { ...status, pid: child.pid })
                }).catch(error => reject(response, 400, error instanceof Error ? error.message : 'Bad request.'))
            })
        }
    }
}

function caseId(url: string): string | null {
    const id = new URL(url, 'http://127.0.0.1').searchParams.get('id') ?? ''
    return /^custom-\d{8}-\d{2}z$/.test(id) ? id : null
}

function readStatus(directory: string): { phase?: string; message?: string; pid?: number; updated?: string; url?: string } | null {
    const file = path.join(directory, 'status.json')
    if (!existsSync(file)) return null
    return JSON.parse(readFileSync(file, 'utf8'))
}

function alive(pid: number | undefined): boolean {
    if (!pid) return false
    try {
        process.kill(pid, 0)
        return true
    } catch {
        return false
    }
}

function readBody(request: import('node:http').IncomingMessage): Promise<Record<string, unknown>> {
    return new Promise((resolve, reject) => {
        const chunks: Buffer[] = []
        request.on('data', chunk => chunks.push(Buffer.from(chunk)))
        request.on('end', () => {
            try {
                resolve(JSON.parse(Buffer.concat(chunks).toString() || '{}'))
            } catch (error) {
                reject(error)
            }
        })
    })
}

function send(response: import('node:http').ServerResponse, body: unknown) {
    response.setHeader('Content-Type', 'application/json')
    response.end(JSON.stringify(body))
}

function reject(response: import('node:http').ServerResponse, status: number, message: string) {
    response.statusCode = status
    send(response, { message })
}

export default defineConfig({
    plugins: [solverForecastPlugin()],
    build: {
        target: 'esnext'
    },
    base: process.env.GITHUB_ACTIONS_BASE || undefined
})
