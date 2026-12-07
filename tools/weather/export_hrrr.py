"""Extract an authentic regional HRRR state without downloading the whole model file.

A previous export is reused when the npz and its .source.json name the same
URL, forecast hour, and center. An empty cache directory is not a finished
export. Requests ignore HTTP_PROXY: the dev-server proxy answers NOAA's S3
host with 403, and a direct connection to the public AWS bucket succeeds.
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import requests

# Measured on a home connection: 16 keep-alive streams saturate it, 64 is slower.
DOWNLOAD_STREAMS = 16
DECODE_PROCESSES = max(1, min(6, (os.cpu_count() or 2) - 2))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', default='20240521')
    parser.add_argument('--hour', type=int, default=18)
    parser.add_argument('--forecast', type=int, default=0)
    parser.add_argument('--latitude', type=float, default=41.31)
    parser.add_argument('--longitude', type=float, default=-94.46)
    parser.add_argument('--width-km', type=float, default=256)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--python-packages', type=Path)
    parser.add_argument('--levels', type=int, nargs='+', default=list(range(1, 51)))
    return parser.parse_args()


def already_exported(args, url):
    meta_path = args.output.with_suffix('.source.json')
    if not args.output.exists() or args.output.stat().st_size == 0 or not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text())
    return (meta.get('source') == url and meta.get('forecastHours') == args.forecast
            and meta.get('center') == [args.latitude, args.longitude])


def inventory(text):
    records = []
    for index, line in enumerate(text.splitlines()):
        parts = line.split(':')
        records.append({'offset': int(parts[1]), 'variable': parts[3], 'level': parts[4], 'index': index})
    for current, following in zip(records, records[1:]):
        current['end'] = following['offset'] - 1
    return records


def message_path(cache, record):
    return cache / f"{record['offset']}.grib2"


def cached(cache, record):
    path = message_path(cache, record)
    return path.exists() and path.stat().st_size == record['end'] - record['offset'] + 1


def contiguous_runs(records):
    """Group records that sit back to back in the file, so one range request fetches each group."""
    runs = []
    for record in sorted(records, key=lambda item: item['offset']):
        if runs and runs[-1][-1]['index'] + 1 == record['index']:
            runs[-1].append(record)
        else:
            runs.append([record])
    return runs


_session = threading.local()


def session():
    if not hasattr(_session, 'value'):
        # Ignore HTTP_PROXY. The dev-server proxy answers NOAA's S3 host with
        # 403, while a direct connection to the public AWS bucket succeeds.
        # Same rule as directEnv() in tools/custom-case-job.mjs.
        value = requests.Session()
        value.trust_env = False
        value.headers['User-Agent'] = 'webnado-hrrr-export/1.0'
        _session.value = value
    return _session.value


def download_run(url, run, cache):
    """Fetch one contiguous run and store each GRIB message separately, keyed by its byte offset."""
    start, end = run[0]['offset'], run[-1]['end']
    for attempt in range(3):
        try:
            response = session().get(url, headers={'Range': f'bytes={start}-{end}'}, timeout=90)
            response.raise_for_status()
            content = response.content
            if response.status_code != 206 or len(content) != end - start + 1:
                raise ValueError('The archive did not return the requested GRIB byte range.')
            break
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    for record in run:
        path = message_path(cache, record)
        temporary = path.with_suffix('.partial')
        temporary.write_bytes(content[record['offset'] - start:record['end'] - start + 1])
        temporary.replace(path)
    return run


def message(url, record, cache):
    """One GRIB message as bytes, downloaded unless cached. prepare_ian.py fetches GFS fields this way."""
    if not cached(cache, record):
        download_run(url, [record], cache)
    return message_path(cache, record).read_bytes()


def report(**progress):
    print('PROGRESS ' + json.dumps(progress), flush=True)


def decoder_setup(packages):
    if packages:
        sys.path.append(packages)


def extract(path, record, ny, nx, lower, upper):
    """Decode one full-CONUS message and crop it. Runs in a worker process."""
    import eccodes as ec
    raw = Path(path).read_bytes()
    handle = ec.codes_new_from_message(raw)
    try:
        values = ec.codes_get_values(handle).reshape(ny, nx)
        crop = values[lower[1]:upper[1], lower[0]:upper[0]].astype(np.float32)
        if not np.isfinite(crop).all() or ec.codes_get(handle, 'numberOfMissing'):
            raise ValueError(f"Missing values in {record['variable']} {record['level']}")
        units = ec.codes_get(handle, 'units')
        # Older NCEP files use this parameter with a master table predating its ecCodes entry.
        identity = [ec.codes_get(handle, key) for key in
                    ['discipline', 'parameterCategory', 'parameterNumber']]
        if record['variable'] == 'CIMIXR' and units == 'unknown' and identity == [0, 1, 82]:
            units = 'kg kg**-1'
        return crop, units, hashlib.sha256(raw).hexdigest(), ec.codes_get(handle, 'stepType')
    finally:
        ec.codes_release(handle)


def earth_wind(u, v, convergence):
    cosine = np.cos(convergence)
    sine = np.sin(convergence)
    return u * cosine + v * sine, -u * sine + v * cosine


def main():
    args = arguments()
    if args.python_packages:
        sys.path.append(str(args.python_packages.resolve()))
    import eccodes as ec
    from pyproj import Proj

    name = f'hrrr.t{args.hour:02d}z.wrfnatf{args.forecast:02d}.grib2'
    url = f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{args.date}/conus/{name}'
    cache = args.cache / args.date / name
    cache.mkdir(parents=True, exist_ok=True)
    index_path = cache / 'inventory.idx'
    if already_exported(args, url):
        print(f'Reusing {args.output}', flush=True)
        return
    if not index_path.exists() or index_path.stat().st_size == 0:
        response = session().get(url + '.idx', timeout=30)
        response.raise_for_status()
        index_path.write_text(response.text)
    records = inventory(index_path.read_text())
    variables = ['PRES', 'HGT', 'TMP', 'SPFH', 'UGRD', 'VGRD', 'VVEL', 'TKE',
                 'CLMR', 'RWMR', 'CIMIXR', 'SNMR', 'GRLE']
    levels = sorted(set(args.levels))
    selected = [record for record in records if record['variable'] in variables
                and record['level'] in {f'{level} hybrid level' for level in levels}]
    surface_variables = ['HGT', 'SFCR', 'SHTFL', 'LHTFL', 'FRICV']
    selected += [next(record for record in records
                      if record['variable'] == variable and record['level'] == 'surface')
                 for variable in surface_variables]
    if len(selected) != len(levels) * len(variables) + len(surface_variables):
        raise ValueError('The archive inventory is missing a requested native-level field.')

    total_bytes = sum(record['end'] - record['offset'] + 1 for record in selected)
    missing = [run for run in contiguous_runs(selected) if not all(cached(cache, record) for record in run)]
    downloaded = total_bytes - sum(record['end'] - record['offset'] + 1 for run in missing for record in run)
    report(stage='download', bytes=downloaded, totalBytes=total_bytes, fields=0, totalFields=len(selected))
    # The grid description comes from the first message, so fetch its run before the rest.
    first_run = next((run for run in missing if selected[0] in run), None)
    if first_run:
        download_run(url, first_run, cache)
        missing.remove(first_run)
        downloaded += sum(record['end'] - record['offset'] + 1 for record in first_run)
    first = ec.codes_new_from_message(message_path(cache, selected[0]).read_bytes())
    def get(key):
        return ec.codes_get(first, key)
    if get('gridType') != 'lambert' or get('jScansPositively') != 1:
        raise ValueError('Unsupported HRRR grid orientation.')
    if get('iScansNegatively') or get('jPointsAreConsecutive') or get('alternativeRowScanning'):
        raise ValueError('Unsupported GRIB storage order.')
    nx, ny = get('Nx'), get('Ny')
    spacing = [get('DxInMetres'), get('DyInMetres')]
    projection = dict(proj='lcc', lat_1=get('Latin1InDegrees'), lat_2=get('Latin2InDegrees'),
                      lat_0=get('LaDInDegrees'), lon_0=get('LoVInDegrees') - 360,
                      R=get('radius'))
    project = Proj(**projection)
    origin = project(get('longitudeOfFirstGridPointInDegrees') - 360,
                     get('latitudeOfFirstGridPointInDegrees'))
    center = project(args.longitude, args.latitude)
    radius = args.width_km * 500
    lower = [int(np.floor((center[i] - radius - origin[i]) / spacing[i])) for i in range(2)]
    upper = [int(np.ceil((center[i] + radius - origin[i]) / spacing[i])) + 1 for i in range(2)]
    if lower[0] < 0 or lower[1] < 0 or upper[0] > nx or upper[1] > ny:
        raise ValueError('Requested region extends outside the HRRR grid.')
    x = origin[0] + np.arange(lower[0], upper[0]) * spacing[0]
    y = origin[1] + np.arange(lower[1], upper[1]) * spacing[1]
    longitude, latitude = project(*np.meshgrid(x, y), inverse=True)
    convergence = np.deg2rad(project.get_factors(longitude, latitude).meridian_convergence)
    relative = get('uvRelativeToGrid')
    ec.codes_release(first)

    # Download runs on threads and decode finished messages in worker processes at the same time.
    # ecCodes stays single-threaded per process; its Windows codec DLLs are not reentrant.
    results = {}
    order = {id(record): position for position, record in enumerate(selected)}
    downloads = ThreadPoolExecutor(max_workers=DOWNLOAD_STREAMS)
    decoders = ProcessPoolExecutor(max_workers=DECODE_PROCESSES, initializer=decoder_setup,
                                   initargs=(str(args.python_packages.resolve()) if args.python_packages else None,))
    try:
        def decode(records):
            return {decoders.submit(extract, str(message_path(cache, record)), record, ny, nx, lower, upper): record
                    for record in records}
        decoding = decode([record for record in selected
                           if not any(record in run for run in missing)])
        downloading = {downloads.submit(download_run, url, run, cache) for run in missing}
        last_report = 0.0
        while downloading or decoding:
            done, _ = wait([*downloading, *decoding], return_when=FIRST_COMPLETED)
            for future in done:
                if future in downloading:
                    downloading.remove(future)
                    run = future.result()
                    downloaded += sum(record['end'] - record['offset'] + 1 for record in run)
                    decoding.update(decode(run))
                else:
                    record = decoding.pop(future)
                    results[order[id(record)]] = (record, *future.result())
            now = time.monotonic()
            if now - last_report > 0.25 or not (downloading or decoding):
                last_report = now
                report(stage='download' if downloading else 'decode', bytes=downloaded,
                       totalBytes=total_bytes, fields=len(results), totalFields=len(selected))
    finally:
        downloads.shutdown(cancel_futures=True)
        decoders.shutdown(cancel_futures=True)

    provenance = []
    fields = {}
    # Same order as before, so manifests stay identical to a serial extraction.
    for position in range(len(selected)):
        record, crop, units, checksum, step_type = results[position]
        record = {key: value for key, value in record.items() if key != 'index'}
        fields[(record['variable'], record['level'])] = crop
        provenance.append({**record, 'units': units, 'sha256': checksum, 'stepType': step_type})

    def stack(variable):
        return np.stack([fields[(variable, f'{level} hybrid level')] for level in levels])

    expected_units = {'PRES': 'Pa', 'HGT': 'gpm', 'TMP': 'K', 'SPFH': 'kg kg**-1',
                      'UGRD': 'm s**-1', 'VGRD': 'm s**-1', 'VVEL': 'Pa s**-1',
                      'TKE': 'J kg**-1', 'SFCR': 'm', 'SHTFL': 'W m**-2',
                      'LHTFL': 'W m**-2', 'FRICV': 'm s**-1'}
    for record in provenance:
        expected = expected_units.get(record['variable'])
        if record['variable'] == 'HGT' and record['level'] == 'surface':
            expected = 'm'
        if expected and record['units'] != expected:
            raise ValueError(f"Unexpected units for {record['variable']}: {record['units']}")
        if record['variable'] in ['CLMR', 'RWMR', 'CIMIXR', 'SNMR', 'GRLE']:
            if record['units'] != 'kg kg**-1':
                raise ValueError(f"Unexpected hydrometeor units: {record['units']}")

    pressure, temperature, humidity = stack('PRES'), stack('TMP'), stack('SPFH')
    density = pressure / (287.05 * temperature * (1 + (461.5 / 287.05 - 1) * humidity))
    u, v = stack('UGRD'), stack('VGRD')
    if relative:
        u, v = earth_wind(u, v, convergence)
    geopotential_height = stack('HGT')
    geometric_height = projection['R'] * geopotential_height / (projection['R'] - geopotential_height)
    if len(levels) > 1 and (not np.all(np.diff(geometric_height, axis=0) > 0)
                            or not np.all(np.diff(pressure, axis=0) < 0)):
        raise ValueError('Native levels must rise monotonically while pressure decreases.')
    output = {
        'x': x, 'y': y, 'latitude': latitude, 'longitude': longitude,
        'terrain': fields[('HGT', 'surface')], 'height': geometric_height,
        'pressure': pressure, 'temperature': temperature, 'specific_humidity': humidity,
        'east_wind': u, 'north_wind': v, 'vertical_wind': -stack('VVEL') / (density * 9.80665),
        'cloud_water': stack('CLMR'), 'rain_water': stack('RWMR'),
        'cloud_ice': stack('CIMIXR'), 'snow': stack('SNMR'), 'graupel': stack('GRLE')
    }
    output['turbulent_energy'] = stack('TKE')
    for variable, name in [('SFCR', 'roughness'), ('SHTFL', 'sensible_heat_flux'),
                           ('LHTFL', 'latent_heat_flux'), ('FRICV', 'friction_velocity')]:
        output[name] = fields[(variable, 'surface')]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **output)
    metadata = {
        'source': url, 'initializationUtc': datetime.strptime(
            f'{args.date}{args.hour:02d}', '%Y%m%d%H').replace(tzinfo=timezone.utc).isoformat(),
        'forecastHours': args.forecast, 'nativeSpacingMeters': spacing,
        'projection': projection, 'nativeLevels': levels, 'center': [args.latitude, args.longitude],
        'arrayOrder': 'native level (bottom to top), south to north, west to east',
        'windConversion': 'grid-relative to true east/north using Lambert meridian convergence',
        'verticalWindConversion': 'w = -omega / (moist-air density * standard gravity)',
        'heightConversion': 'Native geopotential height H becomes geometric height R*H/(R-H). Surface orography is already in meters.',
        'syntheticPerturbations': False,
        'parameterDefinitions': 'https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-2-0-1.shtml',
        'limitations': ['Model analysis/forecast, not direct observations.',
                        'Interpolation cannot add spatial information below the 3 km source grid.',
                        'Retained ice fields require ice physics to evolve faithfully.'],
        'statistics': {key: {'min': float(value.min()), 'max': float(value.max())}
                       for key, value in output.items()},
        'messages': provenance
    }
    args.output.with_suffix('.source.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata['statistics'], indent=2), flush=True)


if __name__ == '__main__':
    main()
