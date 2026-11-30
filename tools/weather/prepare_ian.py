"""Prepare a six-hour Hurricane Ian case from archived NOAA GFS grids."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import eccodes as ec
import numpy as np
from pyproj import Proj
import requests

from export_hrrr import inventory, message


CENTER = (24.9, -83.0)
EARTH_RADIUS = 6371229
SPACING = 16000
CYCLE = '2022-09-28T00:00:00+00:00'
FORECASTS = (0, 3, 6)
PRESSURES = (1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)
LEVEL_FIELDS = ('HGT', 'TMP', 'SPFH', 'UGRD', 'VGRD', 'VVEL', 'CLWMR', 'RWMR', 'ICMR')
SURFACE_FIELDS = (
    ('HGT', 'surface'), ('PRES', 'surface'), ('TMP', 'surface'), ('LAND', 'surface'),
    ('SFCR', 'surface'), ('TMP', '2 m above ground'), ('SPFH', '2 m above ground'),
    ('UGRD', '10 m above ground'), ('VGRD', '10 m above ground'),
)


def source_url(cycle, hour):
    return (f'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/'
            f'gfs.t{cycle:%H}z.pgrb2.0p25.f{hour:03d}')


def regrid(values, lat, lon, first_lat, first_lon, step_lat, step_lon):
    row = np.clip((lat - first_lat) / step_lat, 0, values.shape[0] - 1)
    col = ((lon - first_lon) / step_lon) % values.shape[1]
    j, i = np.floor(row).astype(int), np.floor(col).astype(int)
    j_next = np.minimum(j + 1, values.shape[0] - 1)
    i_next = (i + 1) % values.shape[1]
    x, y = col - i, row - j
    return ((1 - y) * ((1 - x) * values[j, i] + x * values[j, i_next])
            + y * ((1 - x) * values[j_next, i] + x * values[j_next, i_next]))


def download(cycle, hour, cache, lat, lon):
    url = source_url(cycle, hour)
    directory = cache / f'{cycle:%Y%m%d%H}' / f'f{hour:03d}'
    directory.mkdir(parents=True, exist_ok=True)
    index = directory / 'inventory.idx'
    if not index.exists():
        response = requests.get(url + '.idx', timeout=30)
        response.raise_for_status()
        index.write_text(response.text)
    records = {(r['variable'], r['level']): r for r in inventory(index.read_text())}
    keys = [(field, f'{level} mb') for level in PRESSURES for field in LEVEL_FIELDS]
    keys.extend(SURFACE_FIELDS)
    result = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for start in range(0, len(keys), 24):
            batch = keys[start:start + 24]
            downloads = pool.map(lambda key: message(url, records[key], directory), batch)
            for key, raw in zip(batch, downloads):
                handle = ec.codes_new_from_message(raw)
                try:
                    if ec.codes_get(handle, 'gridType') != 'regular_ll':
                        raise ValueError(f'Unexpected grid for {key}')
                    shape = ec.codes_get(handle, 'Nj'), ec.codes_get(handle, 'Ni')
                    values = ec.codes_get_values(handle).reshape(shape)
                    if ec.codes_get(handle, 'jScansPositively') or ec.codes_get(handle, 'iScansNegatively'):
                        raise ValueError('Unsupported scanning order')
                    result[key] = regrid(values, lat, lon,
                                         ec.codes_get(handle, 'latitudeOfFirstGridPointInDegrees'),
                                         ec.codes_get(handle, 'longitudeOfFirstGridPointInDegrees'),
                                         -ec.codes_get(handle, 'jDirectionIncrementInDegrees'),
                                         ec.codes_get(handle, 'iDirectionIncrementInDegrees'))
                finally:
                    ec.codes_release(handle)
            print(f'f{hour:03d}: {min(start + 24, len(keys))}/{len(keys)} fields', flush=True)
    return result


def pack_frame(fields, heights):
    def stack(name):
        return np.stack([fields[name, f'{pressure} mb'] for pressure in PRESSURES])

    height = stack('HGT')
    height = EARTH_RADIUS * height / (EARTH_RADIUS - height)
    terrain = np.maximum(0, fields['HGT', 'surface'])
    pressure = np.broadcast_to(np.asarray(PRESSURES)[:, None, None] * 100, height.shape)
    temperature, vapor = stack('TMP'), stack('SPFH')
    density = pressure / (287.05 * temperature * (1 + 0.608 * vapor))
    profiles = np.stack([temperature, vapor, stack('UGRD'), -stack('VGRD'),
                         -stack('VVEL') / (9.80665 * density), stack('CLWMR'),
                         stack('RWMR'), pressure, stack('ICMR')], axis=-1)
    surface_pressure = fields['PRES', 'surface']
    surface = np.stack([
        fields['TMP', '2 m above ground'], fields['SPFH', '2 m above ground'],
        fields['UGRD', '10 m above ground'], -fields['VGRD', '10 m above ground'],
        np.zeros_like(terrain), np.zeros_like(terrain), np.zeros_like(terrain),
        surface_pressure * np.exp(-10 / 8500), np.zeros_like(terrain)
    ], axis=-1)
    depth, width = terrain.shape
    state = np.zeros((len(heights), depth, width, 16), dtype='<f4')
    for j, i in np.ndindex(terrain.shape):
        anchor = terrain[j, i] + 10
        valid = (height[:, j, i] > anchor) & (np.diff(height[:, j, i], prepend=-np.inf) > 0)
        z = np.r_[anchor, height[valid, j, i]]
        profile = np.vstack([surface[j, i], profiles[valid, j, i]])
        t, q, u, v, w, cloud, rain, p, ice = [
            np.interp(heights, z, vector) for vector in profile.T
        ]
        cell = state[:, j, i]
        cell[:, 0] = heights
        cell[:, 1] = t * (100000 / p) ** (287.05 / 1004)
        cell[:, 2] = 1000 * q / (1 - q)
        cell[:, 3:6] = np.stack([u, v, w], axis=-1)
        cell[:, 6:8] = 1000 * np.maximum(0, np.stack([cloud, rain], axis=-1))
        cell[:, 8:11] = np.stack([p, t, p / (287.05 * t * (1 + 0.608 * q))], axis=-1)
        cell[:, 11] = np.maximum(0, 1000 * ice)
        cell[:, 12] = terrain[j, i]
    boundary = np.zeros((depth, width, 8), dtype='<f4')
    land = fields['LAND', 'surface'] >= 0.5
    boundary[..., 0] = np.maximum(0, fields['SFCR', 'surface'])
    boundary[..., 2] = ~land
    boundary[..., 3] = np.where(land, 0, fields['TMP', 'surface'])
    if not np.isfinite(state).all() or not np.isfinite(boundary).all():
        raise ValueError('Non-finite GFS weather data')
    return state, boundary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--pre-hurricane', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    latitude, longitude = (17.3, -81.4) if args.pre_hurricane else CENTER
    cycle = (datetime(2022, 9, 26, tzinfo=timezone.utc) if args.pre_hurricane
             else datetime.fromisoformat(CYCLE))
    forecasts = (0,) if args.pre_hurricane else FORECASTS
    lat0 = np.deg2rad(latitude)
    n = np.sin(lat0)
    factor = np.cos(lat0) * np.tan(np.pi / 4 + lat0 / 2) ** n / n
    rho0 = EARTH_RADIUS * factor / np.tan(np.pi / 4 + lat0 / 2) ** n
    projection = Proj(proj='lcc', lat_1=latitude, lat_2=latitude, lat_0=latitude,
                      lon_0=longitude, R=EARTH_RADIUS)
    axis = np.arange(-17, 18) * SPACING
    lon, lat = projection(*np.meshgrid(axis, axis), inverse=True)
    heights = np.r_[10, np.arange(250, 19001, 500), 19500]
    grid = len(axis)
    header = np.zeros(32, dtype='<f4')
    header[:20] = [
        grid, grid, len(heights), len(forecasts), axis[0], axis[0], SPACING, SPACING,
        n, factor, rho0, EARTH_RADIUS, lat0, np.deg2rad(longitude), 0, np.deg2rad(longitude),
        0, 10800, 3, 4,
    ]
    surfaces = []
    path = args.output / 'state.bin'
    digest = hashlib.sha256()
    with path.open('wb') as stream:
        def write(values):
            data = values.tobytes()
            digest.update(data)
            stream.write(data)
        write(header)
        for hour in forecasts:
            state, surface = pack_frame(download(cycle, hour, args.cache, lat, lon), heights)
            write(state)
            surfaces.append(surface)
        for surface in surfaces:
            write(surface)
    manifest = {
        'version': 3, 'model': 'GFS', 'state': path.name, 'bytes': path.stat().st_size,
        'sha256': digest.hexdigest(), 'center': {'latitude': latitude, 'longitude': longitude},
        'groundMsl': 0, 'shape': [grid, len(heights), grid], 'frames': len(forecasts),
        'intervalSeconds': 10800, 'forecastHours': forecasts,
        'sources': [{'source': source_url(cycle, hour), 'initializationUtc': cycle.isoformat()} for hour in forecasts],
        'limitations': [
            ('One NOAA GFS quarter-degree analysis initializes Tropical Storm Ian.'
             if args.pre_hurricane else 'NOAA GFS analysis and its 3-hour and 6-hour forecasts drive the run.'),
            'GFS ocean skin temperature is the prescribed sea-surface temperature proxy.',
            'Flat lower boundary with a GFS land mask for ocean fluxes. No ocean coupling or ice microphysics.',
        ],
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
