"""Compare the Webnado Ian run with GOES-16 imagery and NHC best track."""

import argparse
from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
from xml.etree import ElementTree

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Proj
import requests
from scipy.ndimage import gaussian_filter


GOES = 'https://noaa-goes16.s3.amazonaws.com/'
TRACK = 'https://ftp.nhc.noaa.gov/atcf/archive/2022/bal092022.dat.gz'
SCAN_NAMESPACE = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}


def get(url):
    response = requests.get(url, timeout=35)
    response.raise_for_status()
    return response


def geographic(east, south, latitude, longitude, radius):
    lat, lon = np.deg2rad([latitude, longitude])
    radial = radius * np.cos(lat) + south * np.sin(lat)
    x = radial * np.cos(lon) - east * np.sin(lon)
    y = radial * np.sin(lon) + east * np.cos(lon)
    z = radius * np.sin(lat) - south * np.cos(lat)
    return np.rad2deg(np.arctan2(z, np.hypot(x, y))), np.rad2deg(np.arctan2(y, x))


def best_track(start, center, radius):
    def coordinate(value):
        sign = -1 if value[-1] in 'SW' else 1
        return sign * float(value[:-1]) / 10

    result = {}
    for line in gzip.decompress(get(TRACK).content).decode().splitlines():
        fields = [value.strip() for value in line.split(',')]
        if fields[4] != 'BEST' or not fields[6] or not fields[7]:
            continue
        time = datetime.strptime(fields[2], '%Y%m%d%H').replace(tzinfo=timezone.utc)
        seconds = (time - start).total_seconds()
        if not 0 <= seconds <= 21600 or seconds in result:
            continue
        lat, lon = coordinate(fields[6]), coordinate(fields[7])
        phi, phi0 = np.deg2rad([lat, center[0]])
        delta = np.deg2rad(lon - center[1])
        cosine = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(delta)
        east = radius * np.cos(phi) * np.sin(delta) / cosine
        north = radius * (np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(delta)) / cosine
        result[seconds] = {'latitude': lat, 'longitude': lon, 'east': east, 'north': north}
    return result


def satellite(time, cache, lat, lon):
    prefix = f'ABI-L2-CMIPC/{time:%Y/%j/%H}/OR_ABI-L2-CMIPC-M6C13'
    response = requests.get(GOES, params={'list-type': 2, 'prefix': prefix, 'max-keys': 1}, timeout=30)
    response.raise_for_status()
    key = ElementTree.fromstring(response.content).findtext('s3:Contents/s3:Key', namespaces=SCAN_NAMESPACE)
    if not key:
        raise ValueError(f'No GOES-16 IR scan for {time.isoformat()}')
    url = GOES + key
    filename = cache / Path(key).name
    if not filename.exists():
        filename.write_bytes(get(url).content)
    with h5py.File(filename) as f:
        attrs = f['goes_imager_projection'].attrs
        height = float(attrs['perspective_point_height'][0])
        project = Proj(proj='geos', h=height, sweep='x',
                       lon_0=float(attrs['longitude_of_projection_origin'][0]),
                       a=float(attrs['semi_major_axis'][0]), b=float(attrs['semi_minor_axis'][0]))
        sx, sy = project(lon, lat)
        x = f['x'][:] * f['x'].attrs['scale_factor'] + f['x'].attrs['add_offset']
        y = f['y'][:] * f['y'].attrs['scale_factor'] + f['y'].attrs['add_offset']
        i = np.rint(np.interp(sx / height, x, np.arange(x.size))).astype(int)
        j = np.rint(np.interp(sy / height, y[::-1], np.arange(y.size)[::-1])).astype(int)
        cmi = f['CMI']
        raw = cmi[:][j, i]
        temperature = raw * cmi.attrs['scale_factor'] + cmi.attrs['add_offset']
        return np.where(raw == cmi.attrs['_FillValue'], np.nan, temperature), url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    args = parser.parse_args()
    case = args.case
    cache = case / 'goes'
    cache.mkdir(exist_ok=True)
    manifest = json.loads((case / 'manifest.json').read_text())
    run = json.loads((case / 'simulation/run.json').read_text())
    radius = 6371229
    start = datetime.fromisoformat(manifest['sources'][0]['initializationUtc'])
    center = manifest['center']['latitude'], manifest['center']['longitude']
    observed = best_track(start, center, radius)
    nx, _, nz = run['grid']
    width, _, depth = run['domain']
    dx, dz = width / nx, depth / nz
    east, south = np.meshgrid((np.arange(nx) + 0.5) * dx - width / 2,
                              (np.arange(nz) + 0.5) * dz - depth / 2)
    lat, lon = geographic(east, south, *center, radius)
    previous = (0, 0)
    frames, points = {}, []
    for shot in run['shots']:
        seconds = shot['seconds']
        field = np.fromfile(case / 'simulation' / shot['name'], dtype='<f4').reshape(nz, nx, 4)
        if not np.isfinite(field).all():
            raise ValueError(f'Non-finite simulation output at {seconds} seconds')
        curl = np.gradient(field[..., 1], dz, axis=0) - np.gradient(field[..., 2], dx, axis=1)
        cyclone = gaussian_filter(curl, (15000 / dz, 15000 / dx))
        near = np.hypot(east - previous[0], south - previous[1]) <= (85000 if points else 105000)
        j, i = np.unravel_index(np.argmax(np.where(near, cyclone, -np.inf)), cyclone.shape)
        previous = east[j, i], south[j, i]
        point = {'seconds': seconds, 'east': previous[0], 'north': -previous[1],
                 'latitude': lat[j, i], 'longitude': lon[j, i], 'smoothedVorticityPerSecond': cyclone[j, i].item()}
        if seconds in observed:
            actual = observed[seconds]
            point['positionErrorKm'] = np.hypot(point['east'] - actual['east'], point['north'] - actual['north']) / 1000
        points.append(point)
        frames[seconds] = field

    extent = np.array([-width / 2, width / 2, -depth / 2, depth / 2]) / 1000
    fig, axes = plt.subplots(3, 2, figsize=(9, 11), layout='constrained')
    grid = (0, 10800, 21600)
    sources = []
    cap = max(np.quantile(np.concatenate([frames[time][..., 0].ravel() for time in grid]), 0.98), 1)
    for row, seconds in enumerate(grid):
        time = start + timedelta(seconds=seconds)
        ir, source = satellite(time, cache, lat, lon)
        sources.append(source)
        actual, simulation = axes[row]
        actual.imshow(ir, cmap='gray_r', vmin=190, vmax=295, extent=extent)
        scan = datetime.strptime(source.split('_s')[1][:13], '%Y%j%H%M%S')
        actual.set_title(f'GOES-16 infrared · {scan:%H:%M} UTC')
        if seconds in observed:
            point = observed[seconds]
            actual.scatter(point['east'] / 1000, point['north'] / 1000, marker='+', c='#00d9ff', s=130)
        simulation.imshow(frames[seconds][..., 0], cmap='Blues_r', vmin=0, vmax=cap, extent=extent)
        simulation.set_title(f'Webnado condensate · {time:%H:%M} UTC')
        point = next(item for item in points if item['seconds'] == seconds)
        simulation.scatter(point['east'] / 1000, point['north'] / 1000, marker='+', c='#ff5132', s=130)
        for axis in (actual, simulation):
            axis.set(xlabel='East from domain center (km)', ylabel='North (km)')
    fig.suptitle('Hurricane Ian · September 28, 2022\nGOES cloud-top temperature vs. simulated cloud and rain')
    fig.savefig(case / 'ian-side-by-side.png', dpi=165)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6), layout='constrained')
    series = [(points, 'Webnado smoothed rotation peak', '#d54b33'),
              (list(observed.values()), 'NHC best track', '#2378ae')]
    for samples, label, color in series:
        axis.plot([p['east'] / 1000 for p in samples], [p['north'] / 1000 for p in samples],
                  'o-', label=label, color=color)
    for point in points:
        axis.annotate(f"{int(point['seconds'] // 3600):02d}Z", (point['east'] / 1000, point['north'] / 1000),
                      xytext=(5, 5), textcoords='offset points', fontsize=9)
    axis.margins(x=0.3, y=0.08)
    axis.set(title='Hurricane Ian · track comparison',
             xlabel='East from domain center (km)', ylabel='North from domain center (km)', aspect='equal')
    axis.grid(alpha=0.25)
    fig.legend(loc='outside lower center', frameon=False)
    fig.savefig(case / 'ian-track.png', dpi=165)
    plt.close(fig)
    (case / 'comparison.json').write_text(json.dumps({
        'initializationUtc': start.isoformat(), 'simulation': points, 'nhcBestTrack': observed,
        'sourceTrack': TRACK, 'sourceSatellite': sources,
        'method': 'Peak of 15 km Gaussian-smoothed vertical vorticity near the last center, at roughly 900 m.',
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
