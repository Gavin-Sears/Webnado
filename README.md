# Webnado

**Interactive, WebGPU implementation of the *Cyclogenesis* paper, with 3D tiles for terrain and buildings rendered using Three.js, and real weather data through Open-Meteo.**

### Try the live demo at [webnado.app](https://webnado.app/)

(Requires a browser with WebGPU. See [WebGPU browser support](https://caniuse.com/webgpu))

<!--
HERO MEDIA HERE
We should have a looping video of a supercell/tornado/hurricane as seen within the app.
A caption should also be underneath explaining what we are seeing
-->

<!--
VIDEO LINK
Demo video link in case we cannot do live demo or user does not have WebGPU.
Example shown below:
- [![Webnado demo video](img/video_thumbnail.png)](https://youtu.be/...)
-->

## Team

<!-- ADD SOCIALS HERE -->
* **S. Gavin Sears**: [GitHub](https://github.com/Gavin-Sears), [LinkedIn](https://www.linkedin.com/in/gavin-sears-536a1b285), [personal website](https://gavin-sears.github.io/sgavinsears/index.html)
* **Faris Rafie Syahzani**: [GitHub](https://github.com/farisyahz) 
* **Nikita Lopatenko**: [GitHub](https://github.com/NikitaLopatenko) 

<!-- ADD YOUR DEVICES HERE. I WILL ALSO BE ADDING A FEW MORE -->
Tested on:
* Windows 11, i9-14900HX @ 2.20GHz 32GB, RTX 4090 Laptop 16GB, Chrome

## Overview

Webnado is an interactive, browser-based implementation of [*Cyclogenesis: Simulating Hurricanes and Tornadoes*](https://dl.acm.org/doi/10.1145/3658149) in WebGPU. The solver evolves the atmosphere, including wind, heat, moisture, cloud and rain.

The weather comes from real data. Pick any place and hour, press "load sounding", and Webnado starts the simulation from that location's atmospheric sounding. You can also load prepared historical examples from NOAA's HRRR and GFS models. Terrain and buildings are used as obstacles for the solver.

The clouds are rendered with a volumetric raymarcher with multiple scattering and temporal reprojection. There are also debug views available to look at other solver grid parameters.

## Table of Contents

- [Overview](#overview)
- [Using Webnado](#using-webnado)
  - [Demo Mode](#demo-mode)
  - [Research Controls](#research-controls)
- [Features](#features)
  - [Atmospheric Simulation](#atmospheric-simulation)
  - [Tornadoes and Supercells](#tornadoes-and-supercells)
  - [Hurricanes](#hurricanes)
  - [Weather Data](#weather-data)
  - [Terrain, Buildings, and Imagery](#terrain-buildings-and-imagery)
  - [Dust](#dust)
  - [Volumetric Rendering](#volumetric-rendering)
  - [Diagnostic Views](#diagnostic-views)
  - [Platform Support](#platform-support)
- [Validation](#validation)
- [Performance Analysis](#performance-analysis)
- [Project Structure](#project-structure)
- [Limitations and Future Work](#limitations-and-future-work)
- [Bloopers](#bloopers)
- [Presentations](#presentations)
- [Credits](#credits)
- [License](#license)

---

## Using Webnado

Camera controls: drag to look around, WASD to move, Q/E to move vertically, Shift to move faster. <!-- TODO: touch controls -->

### Demo Mode

<!--
Explain how to use Demo panel, include screenshot
-->

### Research Controls

<!--
Explain how to use Research controls, with screenshots
-->

## Features

### Atmospheric Simulation

### Tornadoes and Supercells

### Hurricanes

### Weather Data

### Terrain, Buildings, and Imagery

### Dust

### Volumetric Rendering

### Diagnostic Views

### Platform Support

## Validation

## Performance Analysis

## Project Structure

To build Webnado yourself, set up a Cesium ion token, or use the URL parameters and profiler, see the [Developer Guide](DEVELOPMENT.md).

<!--
TODO: a short annotated tree, for example:
src/
  solver/      fluid solver, storm and hurricane experiments, dust
  renderers/   volumetric raymarcher
  shaders/     WGSL shared by the solver and renderer
  gis/         terrain, buildings, imagery, obstacles
  weather/     soundings and 3D weather loading
  ui/          demo panel and research controls
tools/weather/ Python pipeline that prepares HRRR and GFS cases
-->

<!-- I also might be including a "pipeline" of the process we take to get from weather data to screen (so solver and rendering pipelines) -->

## Limitations and Future Work

<!-- We should mention how the sounding data only has vertical slices, and maybe some accuracy issues for the cyclone solvers -->
<!-- It's okay if we are not satisfied with part of the project, because it can be future work -->

## Bloopers

<!-- Just add some bloopers/bugs. I will probably add platform specific debugging things, etc. If there are visual problems that you found solutions to, that is a good thing to add -->

## Presentations

- [Project Pitch](presentations/Intro.pdf)
- [Milestone 1](presentations/Milestone-1.pdf)
- [Milestone 2](presentations/Milestone-2.pdf)
- [Milestone 3](presentations/Milestone-3.pdf)
- (Final Presentation coming soon)

## Credits

<!-- Feel free to add credits freely here. -->

### Research

- Jorge Alejandro Amador Herrera, Jonathan Klein, Daoming Liu, Wojtek Pałubicki, Sören Pirk, and Dominik L. Michels. 2024. [Cyclogenesis: Simulating Hurricanes and Tornadoes](https://dl.acm.org/doi/10.1145/3658149). *ACM Transactions on Graphics* 43, 4 (SIGGRAPH 2024).

- Andrew Schneider. 2015. [The Real-time Volumetric Cloudscapes of *Horizon: Zero Dawn*](https://advances.realtimerendering.com/s2015/index.html). Advances in Real-Time Rendering, SIGGRAPH 2015.
- Andrew Schneider. 2017. [Nubis: Authoring Real-Time Volumetric Cloudscapes with the Decima Engine](https://advances.realtimerendering.com/s2017/index.html). Advances in Real-Time Rendering, SIGGRAPH 2017.
- Andrew Schneider. 2023. [Nubis Cubed: Methods (and Madness) to Model and Render Immersive Real-Time Voxel-Based Clouds](https://advances.realtimerendering.com/s2023/index.html). Advances in Real-Time Rendering, SIGGRAPH 2023.

### Libraries and Tools

- [WebGPU](https://www.w3.org/TR/webgpu/) and [WGSL](https://www.w3.org/TR/WGSL/) specifications
- [three.js](https://threejs.org/) for the scene and tile rendering
- [3DTilesRendererJS](https://github.com/NASA-AMMOS/3DTilesRendererJS) for streaming 3D tiles
- [lil-gui](https://lil-gui.georgealways.com/) for the research controls
- [Vite](https://vite.dev/) and [TypeScript](https://www.typescriptlang.org/)

### Data

- Terrain, buildings and imagery streamed from [Cesium ion](https://cesium.com/platform/cesium-ion/): Cesium World Terrain, [Cesium OSM Buildings](https://cesium.com/platform/cesium-ion/content/cesium-osm-buildings/) (© [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL), and Bing Maps Aerial imagery
- Soundings, elevation, geocoding and time zones from [Open-Meteo](https://open-meteo.com/), licensed under [CC BY 4.0](https://open-meteo.com/en/licence)
- 3D weather from NOAA's [High-Resolution Rapid Refresh (HRRR)](https://registry.opendata.aws/noaa-hrrr-pds/) and [Global Forecast System (GFS)](https://registry.opendata.aws/noaa-gfs-bdp-pds/), through the NOAA Open Data Dissemination program on AWS
- Hurricane Ian best track from the [National Hurricane Center](https://www.nhc.noaa.gov/data/)
- GOES-16 ABI cloud and moisture imagery (band 13, clean infrared) from NOAA's [GOES-16 archive](https://registry.opendata.aws/noaa-goes/) on AWS, for the Hurricane Ian comparison
- Ground elevation from the [Copernicus DEM GLO-90](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) through Open-Meteo's [elevation API](https://open-meteo.com/en/docs/elevation-api). © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA, all rights reserved

### Assets

- Blue noise texture by Christoph Peters, CC0. To learn more about blue noise, check out his excellent blog post [here](https://momentsingraphics.de/BlueNoise.html)

## License

<!-- TODO: add a LICENSE file (MIT suggested) once the team agrees, then replace this comment with:
Webnado's code is released under the [MIT License](LICENSE). Data and assets keep their own licenses, listed in [Credits](#credits).
Until then, the code is all rights reserved by default. -->
