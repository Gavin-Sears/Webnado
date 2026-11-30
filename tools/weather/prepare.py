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

def prepare(settings, output, progress=print, *, frames=3):
    import numpy as np
    settings = validate(settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / identifier(settings, frames=frames)
    if (target / 'manifest.json').exists():
        return target
    if shutil.disk_usage(output).free < 8 * 1024**3:
        raise ValueError('Weather preparation needs at least 8 GiB free temporary storage.')
    with tempfile.TemporaryDirectory(prefix='hrrr-', dir=output) as work:
        work = Path(work)
        snapshots = []
        for lead in range(settings['forecast'], settings['forecast'] + frames):
            progress(f'Extracting forecast hour {lead}; this can take several minutes')
            snapshot = work / f'forecast-{lead:02}.npz'
            command = [sys.executable, str(ROOT / 'export_hrrr.py'), '--date', settings['date'].replace('-', ''),
                       '--hour', str(settings['hour']), '--forecast', str(lead),
                       '--latitude', str(settings['latitude']), '--longitude', str(settings['longitude']),
                       '--width-km', '256', '--output', str(snapshot), '--cache', str(work / 'raw')]
            subprocess.run(command, check=True, timeout=1800)
            snapshots.append(snapshot)
        with np.load(snapshots[0]) as data:
            distance = (data['latitude'] - settings['latitude'])**2 + (
                (data['longitude'] - settings['longitude']) * np.cos(np.deg2rad(settings['latitude'])))**2
            index = np.unravel_index(distance.argmin(), distance.shape)
            ground = settings.get('groundMsl', float(data['terrain'][index]))
        progress('Packing browser data')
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
