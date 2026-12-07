"""Report the clouds in a packed HRRR snapshot, inside the simulated box and across the extracted area.

Use it to tell an empty input (HRRR had no cloud there) from a problem in the simulator or renderer:
    python tools/weather/inspect_snapshot.py tools/weather/data/<id>
    python tools/weather/inspect_snapshot.py public/weather/<id>/manifest.json --box-km 64
"""
import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np

# Per-point layout written by pack_hrrr.py
HEIGHT, CLOUD, RAIN, ICE = 0, 6, 7, 11
BANDS_KM = [(0, 2), (2, 5), (5, 10), (10, 18)]
THRESHOLD = 0.01  # g/kg; thinner than this hardly renders


def load(path):
    path = Path(path)
    manifest_path = path / 'manifest.json' if path.is_dir() else path
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    east, levels, north = manifest['shape']
    header = 32 if manifest['version'] >= 3 else 24
    values = np.fromfile(manifest_path.parent / manifest['state'], dtype='<f4')
    first_frame = values[header:header + levels * north * east * 16].reshape(levels, north, east, 16)
    return manifest, first_frame


def describe(name, values):
    present = values > THRESHOLD
    if not present.any():
        return f'{name:22s} none'
    return f'{name:22s} max {values.max():6.3f} g/kg, {100 * present.mean():5.1f}% of points'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('snapshot', help='Case directory or manifest.json')
    parser.add_argument('--box-km', type=float, default=64, help='Simulated box width (demo HRRR runs use 64 km)')
    parser.add_argument('--top-km', type=float, default=18, help='Simulated box height')
    args = parser.parse_args()

    manifest, data = load(args.snapshot)
    source = manifest['sources'][0]
    valid = datetime.fromisoformat(source['initializationUtc']) + timedelta(hours=manifest['forecastHours'][0])
    center = manifest['center']
    spacing = source.get('nativeSpacingMeters', [3000, 3000])[0]
    print(f"HRRR valid {valid:%Y-%m-%d %H:%M} UTC at {center['latitude']:.4f}, {center['longitude']:.4f} "
          f"(run {source['initializationUtc'][:13]}Z + {manifest['forecastHours'][0]} h)")

    height = (data[..., HEIGHT] - manifest['groundMsl']) / 1000
    levels, north, east = height.shape
    half = int(round(args.box_km * 500 / spacing))
    rows = slice(north // 2 - half, north // 2 + half + 1)
    cols = slice(east // 2 - half, east // 2 + half + 1)
    box = data[:, rows, cols]
    box_height = height[:, rows, cols]

    print(f'\nInside the simulated box ({args.box_km:.0f} km wide, up to {args.top_km:.0f} km):')
    inside = (box_height >= 0) & (box_height < args.top_km)
    for name, index in [('Liquid cloud', CLOUD), ('Rain', RAIN), ('Ice, snow and graupel', ICE)]:
        print('  ' + describe(name, box[..., index][inside]))
    print('\n  By height       liquid cloud        ice, snow, graupel')
    for low, high in BANDS_KM:
        band = (box_height >= low) & (box_height < high)
        liquid, ice = box[..., CLOUD][band], box[..., ICE][band]
        print(f'  {low:>2}-{high:<2} km      max {liquid.max(initial=0):6.3f} g/kg     max {ice.max(initial=0):6.3f} g/kg')

    covered = lambda index: 100 * (data[..., index].max(axis=0) > THRESHOLD).mean()
    print(f'\nAcross the extracted area ({east * spacing / 1000:.0f} km): '
          f'{covered(CLOUD):.0f}% of columns have liquid cloud, {covered(ICE):.0f}% have ice')
    print('\nThe simulator starts from liquid cloud and rain only. Ice, snow and graupel are packed '
          'but not simulated or drawn yet.')


if __name__ == '__main__':
    main()
