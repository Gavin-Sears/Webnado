"""Prepare immutable, browser-ready HRRR cases for a worker or static deployment."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent

def validate(value):
    date = datetime.strptime(value['date'], '%Y-%m-%d').date()
    if date < datetime(2020, 12, 2).date() or date > datetime.now(timezone.utc).date():
        raise ValueError('Choose an HRRR v4 date from December 2020 through today.')
    result = dict(date=date.isoformat(), hour=int(value['hour']), forecast=int(value.get('forecast', 1)),
                  latitude=float(value['latitude']), longitude=float(value['longitude']))
    if not 0 <= result['hour'] <= 23 or not 1 <= result['forecast'] <= 16:
        raise ValueError('Cycle hour must be 0-23 UTC and first forecast hour 1-16.')
    if not 25 <= result['latitude'] <= 49 or not -124 <= result['longitude'] <= -67:
        raise ValueError('This importer supports the contiguous United States only.')
    if 'groundMsl' in value:
        result['groundMsl'] = float(value['groundMsl'])
        if not -500 <= result['groundMsl'] <= 9000:
            raise ValueError('Invalid comparison floor height')
    return result

def identifier(settings, *, frames=3):
    metadata = dict(settings, frames=1) if frames == 1 else settings
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:24]

def trim_raw_cache(raw, limit_bytes, keep):
    """Remove the least recently used forecast files until the raw cache fits its limit."""
    if not raw.exists():
        return
    entries = []
    for directory in raw.glob('*/*'):
        if directory.is_dir():
            size = sum(path.stat().st_size for path in directory.iterdir() if path.is_file())
            entries.append((directory.stat().st_mtime, size, directory))
    total = sum(size for _, size, _ in entries)
    for _, size, directory in sorted(entries):
        if total <= limit_bytes:
            break
        if directory.resolve() in keep:
            continue
        shutil.rmtree(directory, ignore_errors=True)
        total -= size


def run_export(command, report):
    """Run export_hrrr.py, forwarding its PROGRESS lines."""
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, bufsize=1)
    timer = threading.Timer(1800, process.kill)
    timer.start()
    try:
        for line in process.stdout:
            if line.startswith('PROGRESS '):
                report(json.loads(line.removeprefix('PROGRESS ')))
        if process.wait() != 0:
            raise RuntimeError('HRRR extraction failed; see the worker log for details.')
    finally:
        timer.cancel()
        if process.poll() is None:
            process.kill()


def describe(stage, lead, detail):
    """Human-readable progress plus the fields the browser draws its progress bar from."""
    total, done = detail.get('totalBytes') or 1, detail.get('bytes', 0)
    fields, total_fields = detail.get('fields', 0), detail.get('totalFields') or 1
    # Downloading dominates; decoding overlaps it and finishes just after.
    fraction = 0.85 * done / total + 0.1 * fields / total_fields
    if stage == 'download':
        message = f'Downloading NOAA HRRR forecast hour {lead} · {done / 1e6:.0f} / {total / 1e6:.0f} MB'
    else:
        message = f'Decoding HRRR fields · {fields} / {total_fields}'
    return message, dict(detail, stage=stage, fraction=min(fraction, 0.95))


def print_progress(message, detail=None):
    print(message, flush=True)


def prepare(settings, output, progress=print_progress, *, frames=3, raw_cache=None, raw_cache_bytes=4 * 1024**3):
    """raw_cache keeps full-CONUS GRIB messages between jobs; any area at the same hour reuses them."""
    import numpy as np
    settings = validate(settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / identifier(settings, frames=frames)
    if (target / 'manifest.json').exists():
        return target
    # One forecast hour downloads about 0.5 GB of full-CONUS fields; 2 GiB each leaves room for decoding.
    if shutil.disk_usage(output).free < 2 * frames * 1024**3:
        raise ValueError(f'Weather preparation needs at least {2 * frames} GiB free temporary storage.')
    # progress(message, detail): detail carries stage and fraction for the browser's progress bar.
    def report(message, detail=None):
        progress(message, detail)
    with tempfile.TemporaryDirectory(prefix='hrrr-', dir=output) as work:
        work = Path(work)
        raw = Path(raw_cache) if raw_cache else work / 'raw'
        snapshots = []
        used = set()
        for lead in range(settings['forecast'], settings['forecast'] + frames):
            report(f'Checking NOAA HRRR forecast hour {lead}', {'stage': 'download', 'fraction': 0})
            snapshot = work / f'forecast-{lead:02}.npz'
            date = settings['date'].replace('-', '')
            command = [sys.executable, str(ROOT / 'export_hrrr.py'), '--date', date,
                       '--hour', str(settings['hour']), '--forecast', str(lead),
                       '--latitude', str(settings['latitude']), '--longitude', str(settings['longitude']),
                       '--width-km', '256', '--output', str(snapshot), '--cache', str(raw)]
            directory = raw / date / f"hrrr.t{settings['hour']:02d}z.wrfnatf{lead:02d}.grib2"
            used.add(directory.resolve())
            if directory.exists():
                directory.touch()  # most recently used
            run_export(command, lambda detail, lead=lead: report(*describe(detail['stage'], lead, detail)))
            snapshots.append(snapshot)
        if raw_cache:
            trim_raw_cache(raw, raw_cache_bytes, used)
        with np.load(snapshots[0]) as data:
            distance = (data['latitude'] - settings['latitude'])**2 + (
                (data['longitude'] - settings['longitude']) * np.cos(np.deg2rad(settings['latitude'])))**2
            index = np.unravel_index(distance.argmin(), distance.shape)
            ground = settings.get('groundMsl', float(data['terrain'][index]))
        report('Packing browser data', {'stage': 'pack', 'fraction': 0.97})
        packed = work / 'packed'
        subprocess.run([sys.executable, str(ROOT / 'pack_hrrr.py'), *map(str, snapshots),
                        '--output', str(packed), '--ground-msl', str(ground),
                        '--latitude', str(settings['latitude']), '--longitude', str(settings['longitude'])],
                       check=True, timeout=300)
        (packed / 'request.json').write_text(json.dumps(settings, indent=2))
        packed.rename(target)
    return target

def add_initial_manifests(output):
    """Derive standalone initial snapshots from the prepared HRRR catalog."""
    output = Path(output)
    catalog_path = output / 'catalog.json'
    catalog = json.loads(catalog_path.read_text())
    for case in catalog:
        if case.get('model') == 'GFS' or case.get('initialManifest'):
            continue
        manifest_path = output / case['manifest']
        manifest = json.loads(manifest_path.read_text())
        width, levels, depth = manifest['shape']
        header_size = 128 if manifest['version'] >= 3 else 96
        volume_size = width * levels * depth * 64
        surface_size = width * depth * 32 if manifest['version'] >= 2 else 0
        with (manifest_path.parent / manifest['state']).open('rb') as stream:
            header = bytearray(stream.read(header_size))
            volume = stream.read(volume_size)
            stream.seek(header_size + volume_size * manifest['frames'])
            surface = stream.read(surface_size)
        if len(volume) != volume_size or len(surface) != surface_size:
            raise ValueError('Prepared weather package is incomplete.')
        struct.pack_into('<f', header, 12, 1)
        state = header + volume + surface
        (manifest_path.parent / 'initial.bin').write_bytes(state)
        initial = dict(manifest, state='initial.bin', bytes=len(state), frames=1,
                       sha256=hashlib.sha256(state).hexdigest(),
                       sources=manifest['sources'][:1], forecastHours=manifest['forecastHours'][:1],
                       limitations=manifest['limitations'][:2] + ['The solver starts from one archived snapshot.'])
        destination = manifest_path.with_name('initial-manifest.json')
        destination.write_text(json.dumps(initial, indent=2), encoding='utf-8')
        case['initialManifest'] = destination.relative_to(output).as_posix()
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding='utf-8')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=ROOT / 'cases.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-gfs', action='store_true')
    parser.add_argument('--snapshots-only', action='store_true')
    args = parser.parse_args()
    if args.snapshots_only:
        catalog = json.loads((args.output / 'catalog.json').read_text(encoding='utf-8-sig'))
    else:
        catalog = []
        for case in json.loads(args.cases.read_text()):
            target = prepare(case, args.output)
            entry = {'name': case['name'], 'manifest': f'{target.name}/manifest.json'}
            if 'initialForecast' in case:
                snapshot = prepare(dict(case, forecast=case['initialForecast']), args.output, frames=1)
                entry['initialManifest'] = f'{snapshot.name}/manifest.json'
            catalog.append(entry)
    if args.include_gfs:
        precursor = args.output / 'ian-precursor'
        if not (precursor / 'manifest.json').exists():
            with tempfile.TemporaryDirectory() as cache:
                subprocess.run([sys.executable, str(ROOT / 'prepare_ian.py'), '--pre-hurricane',
                                '--output', str(precursor), '--cache', cache], check=True, timeout=900)
        if not any(case.get('model') == 'GFS' for case in catalog):
            catalog.append({'name': 'Tropical Storm Ian · Sep 26, 2022 (GFS)',
                            'manifest': 'ian-precursor/manifest.json', 'model': 'GFS'})
    temporary = args.output / 'catalog.tmp'
    temporary.write_text(json.dumps(catalog, indent=2))
    temporary.replace(args.output / 'catalog.json')
    add_initial_manifests(args.output)

if __name__ == '__main__':
    main()
