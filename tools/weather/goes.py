"""GOES-East visible top view of a prepared case, for comparing simulated clouds with the satellite.

Reads ABI L2 Cloud and Moisture Imagery, band 2 (0.64 um, 500 m at nadir), CONUS sector, from NOAA's public
AWS archive. The scan nearest the case's valid time plus an hourly offset is resampled onto the simulation's
east/north plane around the case center and saved next to the case as goes-hNN.json.

    python goes.py <case dir> --hours 0 1 2
"""
import argparse
import base64
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import struct
import tempfile
import xml.etree.ElementTree as ElementTree

import numpy as np
import requests

# GOES-19 replaced GOES-16 as GOES-East on 2025-04-07.
EAST_HANDOVER = datetime(2025, 4, 7, 15, tzinfo=timezone.utc)
FIRST_SCAN = datetime(2017, 12, 18, tzinfo=timezone.utc)
MAX_OFFSET_HOURS = 6
WIDTH_METERS = 64000     # covers storm-focus and supercell domains
SPACING_METERS = 500     # band 2 nadir resolution
NIGHT_ZENITH_DEG = 80
SCAN_NAME = re.compile(r'OR_ABI-L2-CMIPC-M\dC02_(G\d\d)_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})\d_e(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})\d_')


def frame_path(case, hour):
    return Path(case) / f'goes-h{hour:02d}.json'


def case_origin(case):
    """Valid time, center and sphere radius exactly as the browser maps the simulation onto the Earth."""
    case = Path(case)
    manifest = json.loads((case / 'manifest.json').read_text(encoding='utf-8'))
    source = manifest['sources'][0]
    valid = datetime.fromisoformat(source['initializationUtc']) + timedelta(hours=manifest['forecastHours'][0])
    with (case / manifest['state']).open('rb') as stream:
        header = struct.unpack('<16f', stream.read(64))
    return valid, header[12], header[13], header[11]


def east_north_to_lonlat(east, north, latitude, longitude, radius):
    """Inverse of SpatialWeather.gridCoordinate's tangent-plane step (latitude/longitude in radians)."""
    radial = radius * math.cos(latitude) - north * math.sin(latitude)
    x = radial * math.cos(longitude) - east * math.sin(longitude)
    y = radial * math.sin(longitude) + east * math.cos(longitude)
    z = radius * math.sin(latitude) + north * math.cos(latitude)
    return np.rad2deg(np.arctan2(y, x)), np.rad2deg(np.arctan2(z, np.hypot(x, y)))


def solar_zenith(when, latitude, longitude):
    """NOAA's low-precision solar position, plenty for deciding day or night and normalizing albedo."""
    day = when.timetuple().tm_yday
    hours = when.hour + when.minute / 60 + when.second / 3600
    gamma = 2 * math.pi / 365 * (day - 1 + (hours - 12) / 24)
    declination = (0.006918 - 0.399912 * math.cos(gamma) + 0.070257 * math.sin(gamma)
                   - 0.006758 * math.cos(2 * gamma) + 0.000907 * math.sin(2 * gamma)
                   - 0.002697 * math.cos(3 * gamma) + 0.00148 * math.sin(3 * gamma))
    equation = 229.18 * (0.000075 + 0.001868 * math.cos(gamma) - 0.032077 * math.sin(gamma)
                         - 0.014615 * math.cos(2 * gamma) - 0.040849 * math.sin(2 * gamma))
    solar_minutes = hours * 60 + equation + 4 * longitude
    angle = math.radians(solar_minutes / 4 - 180)
    lat = math.radians(latitude)
    cosine = math.sin(lat) * math.sin(declination) + math.cos(lat) * math.cos(declination) * math.cos(angle)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def list_scans(bucket, hour):
    prefix = f'ABI-L2-CMIPC/{hour:%Y}/{hour.timetuple().tm_yday:03d}/{hour:%H}/'
    response = requests.get(f'https://{bucket}.s3.amazonaws.com/',
                            params={'list-type': '2', 'prefix': prefix}, timeout=30)
    response.raise_for_status()
    namespace = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
    scans = []
    for item in ElementTree.fromstring(response.content).iterfind('s3:Contents', namespace):
        key = item.findtext('s3:Key', namespaces=namespace)
        match = SCAN_NAME.search(key)
        if not match:
            continue
        parts = list(map(int, match.groups()[1:]))
        def stamp(year, day, hh, mm, ss):
            return datetime(year, 1, 1, hh, mm, ss, tzinfo=timezone.utc) + timedelta(days=day - 1)
        start, end = stamp(*parts[:5]), stamp(*parts[5:])
        scans.append({'url': f'https://{bucket}.s3.amazonaws.com/{key}', 'satellite': f'GOES-{match.group(1)[1:]}',
                      'start': start, 'end': end})
    return scans


def nearest_scan(target):
    if target < FIRST_SCAN:
        raise ValueError('GOES-R visible imagery starts in December 2017.')
    buckets = ['noaa-goes19', 'noaa-goes16'] if target >= EAST_HANDOVER else ['noaa-goes16', 'noaa-goes19']
    for bucket in buckets:
        hour = target.replace(minute=0, second=0, microsecond=0)
        scans = [scan for start in [hour - timedelta(hours=1), hour] for scan in list_scans(bucket, start)]
        if scans:
            best = min(scans, key=lambda scan: abs(scan['start'] + (scan['end'] - scan['start']) / 2 - target))
            middle = best['start'] + (best['end'] - best['start']) / 2
            if abs(middle - target) <= timedelta(minutes=10):
                return best
    raise ValueError(f'No GOES-East visible scan within 10 minutes of {target:%Y-%m-%d %H:%M} UTC.')


def resample(path, longitude, latitude):
    """Bilinear sample of reflectance factor on the requested points; NaN outside the scan."""
    import h5py
    from pyproj import Proj
    with h5py.File(path, 'r') as data:
        projection = data['goes_imager_projection'].attrs
        height = float(projection['perspective_point_height'][0])
        project = Proj(proj='geos', h=height, lon_0=float(projection['longitude_of_projection_origin'][0]),
                       sweep=projection['sweep_angle_axis'].decode(),
                       a=float(projection['semi_major_axis'][0]), b=float(projection['semi_minor_axis'][0]))
        x, y = project(longitude, latitude)
        x, y = np.asarray(x) / height, np.asarray(y) / height
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError('The case lies outside the GOES-East disk.')
        xa, ya = data['x'].attrs, data['y'].attrs
        column = (x - float(xa['add_offset'][0])) / float(xa['scale_factor'][0])
        row = (y - float(ya['add_offset'][0])) / float(ya['scale_factor'][0])
        image = data['CMI']
        rows, columns = image.shape
        top, left = max(0, int(np.floor(row.min())) - 1), max(0, int(np.floor(column.min())) - 1)
        bottom, right = min(rows, int(np.ceil(row.max())) + 2), min(columns, int(np.ceil(column.max())) + 2)
        if bottom - top < 2 or right - left < 2:
            raise ValueError('The case lies outside the GOES CONUS sector.')
        # Reads only the compressed tiles under the case.
        window = image[top:bottom, left:right].view(np.uint16).astype(np.float64)
        scale = float(image.attrs['scale_factor'][0])
        window[window > image.attrs['valid_range'][1]] = np.nan
        window *= scale
    r, c = row - top, column - left
    r0 = np.clip(np.floor(r).astype(int), 0, window.shape[0] - 2)
    c0 = np.clip(np.floor(c).astype(int), 0, window.shape[1] - 2)
    fr, fc = np.clip(r - r0, 0, 1), np.clip(c - c0, 0, 1)
    return (window[r0, c0] * (1 - fr) * (1 - fc) + window[r0, c0 + 1] * (1 - fr) * fc
            + window[r0 + 1, c0] * fr * (1 - fc) + window[r0 + 1, c0 + 1] * fr * fc)


def view_zenith(longitude, latitude, sub_longitude):
    """Satellite viewing zenith at the case: parallax moves a cloud top by about tan(zenith) per unit height."""
    earth, orbit = 6378137.0, 42164160.0
    lat, dlon = math.radians(latitude), math.radians(longitude - sub_longitude)
    cos_gamma = math.cos(lat) * math.cos(dlon)
    distance = math.sqrt(earth ** 2 + orbit ** 2 - 2 * earth * orbit * cos_gamma)
    return math.degrees(math.asin(orbit * math.sqrt(1 - cos_gamma ** 2) / distance))


def goes_frame(case, hour):
    if not 0 <= hour <= MAX_OFFSET_HOURS:
        raise ValueError(f'Satellite frames are kept for the first {MAX_OFFSET_HOURS} hours.')
    valid, latitude, longitude, radius = case_origin(case)
    target = valid + timedelta(hours=hour)
    scan = nearest_scan(target)
    size = WIDTH_METERS // SPACING_METERS
    offsets = (np.arange(size) + 0.5) * SPACING_METERS - WIDTH_METERS / 2
    east, north = np.meshgrid(offsets, -offsets)   # rows north to south, columns west to east
    lon, lat = east_north_to_lonlat(east, north, latitude, longitude, radius)
    center_lat, center_lon = math.degrees(latitude), math.degrees(longitude)
    middle = scan['start'] + (scan['end'] - scan['start']) / 2
    zenith = solar_zenith(middle, center_lat, center_lon)
    with tempfile.TemporaryDirectory(prefix='goes-') as work:
        path = Path(work) / 'scan.nc'
        with requests.get(scan['url'], stream=True, timeout=60) as response:
            response.raise_for_status()
            with path.open('wb') as stream:
                for chunk in response.iter_content(1 << 20):
                    stream.write(chunk)
        reflectance = resample(path, lon, lat)
    # CMI is albedo times cos(solar zenith); dividing it out compares with the simulated cloud albedo.
    albedo = np.clip(reflectance / max(math.cos(math.radians(zenith)), 0.1), 0, 1)
    pixels = np.where(np.isfinite(albedo), np.round(albedo * 254), 255).astype(np.uint8)
    zenith_view = view_zenith(center_lon, center_lat, -75.2 if scan['satellite'] == 'GOES-19' else -75.0)
    frame = {
        'version': 1,
        'satellite': scan['satellite'],
        'product': 'ABI L2 Cloud and Moisture Imagery, band 2 (0.64 um), CONUS',
        'source': scan['url'],
        'hour': hour,
        'targetUtc': target.isoformat(),
        'scanStartUtc': scan['start'].isoformat(),
        'scanEndUtc': scan['end'].isoformat(),
        'widthMeters': WIDTH_METERS,
        'spacingMeters': SPACING_METERS,
        'size': size,
        'solarZenithDeg': round(zenith, 2),
        'night': zenith > NIGHT_ZENITH_DEG,
        'viewZenithDeg': round(zenith_view, 2),
        'encoding': 'uint8 albedo * 254, 255 = no data; rows north to south, columns west to east',
        'albedo': base64.b64encode(pixels.tobytes()).decode()
    }
    target_path = frame_path(case, hour)
    temporary = target_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(frame), encoding='utf-8')
    temporary.replace(target_path)
    return target_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('case', type=Path, help='Prepared case directory with manifest.json')
    parser.add_argument('--hours', type=int, nargs='+', default=[0, 1, 2])
    args = parser.parse_args()
    for hour in args.hours:
        path = goes_frame(args.case, hour)
        frame = json.loads(path.read_text(encoding='utf-8'))
        pixels = np.frombuffer(base64.b64decode(frame['albedo']), np.uint8)
        valid = pixels[pixels < 255] / 254
        print(f"{path.name}: {frame['satellite']} {frame['scanStartUtc']} · solar zenith {frame['solarZenithDeg']}° · "
              f"mean albedo {valid.mean():.3f} · bright (>0.3) {100 * (valid > 0.3).mean():.1f}%", flush=True)


if __name__ == '__main__':
    main()
