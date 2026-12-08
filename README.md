# Webnado

**Interactive, WebGPU implementation of the *Cyclogenesis* paper, with 3D tiles for terrain and buildings rendered using Three.js, and real weather data through Open-Meteo.**

### Try the live demo at [webnado.app](https://webnado.app/)

(Requires a browser with WebGPU. See [WebGPU browser support](https://caniuse.com/webgpu))

<!--
HERO MEDIA HERE
We should have a looping video of a supercell/tornado/hurricane as seen within the app.
A caption should also be underneath explaining what we are seeing
-->

![alt text](image19.gif)

<!--
VIDEO LINK
Demo video link in case we cannot do live demo or user does not have WebGPU. This can wait for now since we have a GIF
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

## Overview

Webnado is an interactive, browser-based implementation of [*Cyclogenesis: Simulating Hurricanes and Tornadoes*](https://dl.acm.org/doi/10.1145/3658149) in WebGPU. The solver evolves the atmosphere, including wind, heat, moisture, cloud and rain.

The weather comes from real data. Pick any place and hour, press "load sounding", and Webnado starts the simulation from that location's atmospheric sounding. You can also load prepared historical examples from NOAA's HRRR and GFS models. Terrain and buildings are used as obstacles for the solver.

The clouds are rendered with a volumetric raymarcher with multiple scattering and temporal reprojection. There are also debug views available to look at other solver grid parameters.

## Using Webnado

Open [webnado.app](https://webnado.app/) in a browser with WebGPU. The page opens in **demo mode**, which is a simplified version of the UI. The full set of experiment controls, called the **research controls**, is accessed using the link at the bottom of the panel, or using URL parameters ([webnado.app/?lab](https://webnado.app/?lab)).

| Action | Mouse and keyboard | Touch |
|---|---|---|
| Look around | Drag | Drag |
| Move | WASD | <!-- TODO: touch movement --> |
| Move up/down | E / Q | |
| Move faster | Hold Shift | |

### Demo Mode

<table>
<tr>
<td width="320"><img src="img/demo_panel.png" alt="The demo panel" width="300"></td>
<td>

1. **Search for a location** Type the name of a place or use latitude/longitude. After pressing Find or Enter you will get autosuggestions you can choose from.
2. **Pick a time** After choosing a location, the date picker will be in the location's local time zone. You can pick an hour between March 23, 2021 and now and access the weather sounding from that time. 
3. **Load Sounding** Webnado fetches that hour's atmospheric profile and restarts the simulation with it. You can pause, start, and restart the simulation using the controls under the debug view dropdown. Note that these soundings are uniform vertical slices, and because of that you may not see clouds right away.
4. **Alternatively, load Historical Storms** The historical storms dropdown provides a list of curated examples that are more detailed than the live soundings. This replaces the live soundings and GIS when selected.
5. **View Menu** Allows you to switch between various debug views. Units are provided in the flavor text below.
6. **Compare with Ground Truth** Apart from the debug views, you can also view the simulated storm data alongside the actual historical data (Note that this feature is still in development, and may not be added at the time of reading this document).

A status line at the bottom displays information you might find useful, like the local time, surface temperature, moisture, and wind.

</td>
</tr>
</table>

Your last selections in the UI are saved in the browser, so you can resume right where you left off if you need to refresh or close the browser.

### Research Controls

<p align="center"><img src="img/research_controls.png" alt="The Run, Inspect and Advanced tabs of the research controls" width="900"></p>

The research controls consist of three main tabs:

- **Run** choose and run an experiment.
  - **Case:** choose an HRRR/GFS storm, specific curated examples, or sounding mode.
  - **Initial snapshot only:** Without this option selected, the simulation will feed live weather data into the edges of the simulation each hour. Otherwise the simulation just works with the initial data (hence the name).
  - **Simulation grid:** low (64×32×64), medium (128×64×128) or high (256×128×256).
  - **Location:** Input latitude, longitude, and datetime as UTC to get sounding.
  - The hurricane run will have some extra live measurements like peak wind, radius, and inflow.
- **Inspect** (simulation settings)
  - **Diagnostic view** This dropdown gives you two special buttons that can focus the camera when using HRRR visualizations. *Focus rotation* will snap the camera to the ground-level cell with the strongest swirl (how quickly the air is circling around a point, 1/s). *Focus under cloud* snaps the camera to the strongest swirl in a cell that also has rising cloud above it. These buttons were mostly used for debugging purposes. Lastly, there is also a dropdown for debug views (see demo mode).
  - **GPU timings** reloads with the built-in profiler.
  - **Scale (hurricanes):** changes the diagnostic view's color scale interactively
- **Advanced**
  - **Raymarcher:** quality, temporal accumulation, lighting and multiple scattering, noise jittering/functions.
  - **Grid and model:** grid resolution, domain size, 16 or 32 bit precision, and turbulence coefficients. These will restart the simulation.
  - **Weather:** the sounding location/time inputs. Also includes test atmospheres with no wind or a steady wind.
  - **GIS and collisions:** the terrain source and location (note that the UI will feel redundant since you also pick these things for weather), ground height, and baking the visible tiles into obstacles.
  - **Fluid solver:** time step, pressure solver, buoyancy, vorticity confinement, turbulent mixing and warm-rain microphysics, and some tests.
  - **Atmospheric storm:** buttons for starting the El Reno storm example. The readouts below are measured from the simulation once per simulated minute and only update while a storm case is running. There are also additional settings used during development here.
  - **Dust fluid** and **Dust tracers:** these are settings for visualizing the dust field. You can control seeding, grain size and density, and tracer display.

Loading a case restores the baseline settings. The [Developer Guide](DEVELOPMENT.md#url-parameters) lists the URL parameters behind these controls.

## Features

### Atmospheric Simulation

Webnado's solver is based on [*Cyclogenesis*](https://dl.acm.org/doi/10.1145/3658149), running entirely in WebGPU compute shaders on a staggered 3D grid. Each time step we do the following:

- Move wind, heat, moisture, cloud and rain through the grid with semi-Lagrangian advection and a correction pass
- Add buoyancy (measured against a background atmosphere from the sounding or weather data)
- Model turbulence with a turbulent kinetic energy field. You can choose between two coefficient sets (legacy or Deardorff)
- Turn vapor into cloud and cloud into rain with Kessler warm-rain microphysics. Condensation will release latent heat
- Remove divergence with either multigrid pressure solver, or Jacobi pressure projection

For reference, here are the scales we work with for each type of simulation:

| Size (x × height × z) | |
|---|---|
| 3.2 × 1.6 × 3.2 km | Sounding mode in research controls, thermals and shear tests |
| 12.8 × 6.4 × 12.8 km | Soundings in demo mode |
| 32 × 18 × 32 km | Prepared HRRR examples |
| 64 × 18 × 64 km | Prepared storms from a single snapshot |
| 384 × 18 × 384 km | Hurricanes |

### Tornadoes and Supercells

<p align="center"><img src="img/elreno.jpg" alt="The El Reno supercell developing in Webnado" width="800"></p>
<p align="center"><em>The El Reno supercell developing</e

- Storm examples
  - **El Reno, May 24, 2011** This starts from the storm environment that [Hutson and Weiss](https://doi.org/10.1175/MWR-D-22-0288.1) used to study the El Reno supercell. This is only one sounding, so the whole domain is uniform and we don't get a storm right away. To trigger a storm, an updraft about 10 km wide activates at 10 m/s for 20 minutes. From then on the storm keeps itself going, and the strong wind shear in the sounding turns its updraft into a rotating one.
  - **Historical HRRR storms** Iowa on May 21, 2024, and Andover, Kansas, on April 29, 2022, start from NOAA's 3 km HRRR model. Every column of the domain gets its own wind.
- Once a storm is running, the *Atmospheric storm* folder reports the peak updraft, the rotation near the ground, and the speed of the rotating wind once every simulated minute.

<p align="center"><img src="img/iowa_hrrr.jpg" alt="The Iowa HRRR case in Webnado" width="800"></p>
<p align="center"><em>The Iowa region historical example from NOAA's HRRR model</em></p>

### Hurricanes

<p align="center"><img src="img/hurricane.jpg" alt="An idealized hurricane in Webnado" width="800"></p>
<p align="center"><em>The "Low-level wind" view of the idealized hurricane (accessible via research controls)</em></p>

The hurricane experiments use a 384 km wide domain over the ocean. In the *run* section of the research controls, you get a few options:

- **Idealized hurricane.** User has the option to choose either a warm (30 °C) or cool (23 °C) ocean. When viewing these presets, the *run* section of research controls will gain a *hurricane measurements* section with stats collected every 5 simulated minutes like simulated time (s), ring wind (m/s), peak wind radius (km), and inflow (m/s).
- **Tropical Storm Ian, September 26, 2022.** A hindcast that starts from NOAA's GFS analysis, using the model's own ocean temperatures and the Coriolis force at Ian's latitude.

### Weather Data

| Source | What it is | Where |
|---|---|---|
| [Open-Meteo](https://open-meteo.com/) soundings | live or historical slices of temperature, humidity, and wind | Load sounding |
| NOAA [HRRR](https://registry.opendata.aws/noaa-hrrr-pds/) | High-resolution 3D storm data, with a lot more detail than the Open-Meteo soundings. Contains 50 levels of wind, temperature, moisture, cloud, rain, ice, turbulence, and surface fluxes | Prepared supercell cases |
| NOAA [GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds/) | A 3D tropical atmosphere with ocean temperatures. Larger in scale than HRRR | Tropical Storm Ian |
| Published sounding | The El Reno storm environment | El Reno |

A Python pipeline prepares the HRRR and GFS cases ahead of time using GitHub Actions. The process will download the pieces it needs from NOAA's archives, crop them, and pack them into a compact binary file that the browser checks and uploads straight to the GPU.

### Terrain, Buildings, and Imagery

When a weather sounding loads, Webnado also streams the location from [Cesium ion](https://cesium.com/platform/cesium-ion/) through three.js and [3DTilesRendererJS](https://github.com/NASA-AMMOS/3DTilesRendererJS), using Cesium World Terrain, Cesium OSM Buildings and Bing satellite imagery. The tiles are then lined up with the bottom of the simulation using Open-Meteo's elevation lookup feature, then turned into a voxel collision map for the solver.

<table>
<tr>
<td><img src="img/terrain.jpg" alt="Manhattan terrain, buildings and imagery in Webnado"></td>
<td><img src="img/obstacles.jpg" alt="The collision obstacles view of Manhattan"></td>
</tr>
<tr>
<td align="center"><em>A sounding over Manhattan</em></td>
<td align="center"><em>The same scene in the "Collision obstacles" view</em></td>
</tr>
</table>

Prepared storms cover a much larger area, so they use a flat floor at the model's ground height, with the tiles shown for context. Without a Cesium token, Webnado runs on a flat floor.

### Dust

On the desktop settings, Webnado simulates dust as part of the paper's two-fluid model. The dust moves with its own velocity and is coupled to the air by drag. How closely it follows the wind mostly depends on grain size and density. You can control the dust seeding using the research controls in the advanced section, under **Dust fluid** and **Dust tracers**.

<!-- MEDIA: a GIF of dust lifted into a vortex, and the "Dust density" view -->

### Volumetric Rendering

The clouds are raymarched through the simulation grid every frame, in four passes:

1. **Bricks** the densest rendered value in each 8×8×8 brick of cells is found. If this value is low enough, we can skip rendering that brick later on.
2. **Raymarch** multiple scattering raymarcher with blue noise jittering.
3. **Temporal** blends each frame with the reprojected previous frame to reduce noise.
4. **Composite** upsamples using depth (so that if two pixels are far away in world space, they are not blurred together), places the clouds in the three.js scene, fades the domain's edges into the sky, and tone maps the result.

| Quality preset | Resolution scale | Step (cells) | Max steps | Shadow steps |
|---|---|---|---|---|
| Minimum | 0.25 | 3 | 48 | 2 |
| Low | 0.35 | 2 | 96 | 4 |
| Medium | 0.5 | 1 | 192 | 6 |
| High | 0.75 | 0.75 | 384 | 8 |

<table>
<tr>
<td><img src="img/scattering_on.jpg" alt="El Reno storm rendered with three multiple scattering octaves"></td>
<td><img src="img/scattering_off.jpg" alt="The same storm rendered with single scattering"></td>
</tr>
<tr>
<td align="center"><em>Multiple scattering (3 octaves)</em></td>
<td align="center"><em>Single scattering (1 octave)</em></td>
</tr>
<tr>
<td><img src="img/temporal_on.jpg" alt="Close-up of a cloud with temporal accumulation"></td>
<td><img src="img/temporal_off.jpg" alt="The same close-up without temporal accumulation, showing grain"></td>
</tr>
<tr>
<td align="center"><em>Temporal accumulation on (zoomed)</em></td>
<td align="center"><em>Temporal accumulation off (noise is visible)</em></td>
</tr>
<tr>
<td><img src="img/scattering_on.jpg" alt="El Reno storm in the normal cloud view"></td>
<td><img src="img/bricks_view.jpg" alt="The same storm in the Occupied bricks view"></td>
</tr>
<tr>
<td align="center"><em>Cloud view</em></td>
<td align="center"><em>"Occupied bricks" view (orange/blue bricks are rendered)</em></td>
</tr>
</table>

### Diagnostic Views

| View | What it shows |
|---|---|
| Cloud water | Cloud water (g/kg) |
| Temperature anomaly | Potential temperature difference from the surroundings (K). Orange is warmer, blue is colder |
| Air velocity | Wind (m/s) |
| Vorticity magnitude | All rotation (1/s), including shear |
| Vertical rotation | Spin about the vertical axis (1/s) |
| Swirling strength | Rotation with shear removed (1/s) |
| Collision obstacles | Solid cells that the solver uses for collision |
| Occupied bricks | Regions that the renderer won't skip |
| Dust density | Dust (kg/m³), with tracers as dots |
| Dust velocity | Dust motion (m/s) |
| Low-level wind (hurricanes only) | Wind speed in the lowest layer. Gold is high, dark blue is low |

<p align="center"><img src="img/views_grid.jpg" alt="The same moment of the El Reno storm in four diagnostic views" width="900"></p>
<p align="center"><em>Viewing the El Reno example in four different ways: cloud water, vorticity magnitude, vertical rotation and swirling strength.</em></p>

### Platform Support

| Setting | Mobile | Computer |
|---|---|---|
| Grid | Low | Medium |
| Raymarch quality | Minimum | Medium |
| Maximum pixel ratio | 1 | 2 |
| Multiple scattering octaves | 1 | 3 |
| Dust | Off | On |
| GIS Imagery size | 1024 px | 2048 px |
| Tile detail | 32 | 8 |

Any device can try another profile using the URL parameter `platform`. For example, `?platform=phone` or `computer` will set the presets listed, and URL settings such as `?res` and `?quality` override the quality settings manually. There is also an unused `tablet` preset that currently functions the same as mobile.

## Validation

We take a real weather snapshot, lay it onto the solver's grid, and let the run go. Then we compare that forecast with something that was actually measured. The snapshot here is an hour from NOAA's HRRR model. It lives on a 3 km grid with 50 levels, so we interpolate it onto our cells and use that as the start. An hour later the center column can sit next to a radiosonde, a radar scan, or a surface report. Longer than an hour is a hard thing for this grid to hold, so the check below is one hour.

**Omaha, 18:00 UTC 21 May 2026.** The start is the 17:00 UTC HRRR hour at 41.32 N, 96.37 W. One simulated hour later we set the column against the Omaha Valley balloon, WMO 72558, released at 17:10 UTC. Temperature stays within about a degree from the ground up to the top of the grid. Between 500 m and 2 km it is off by about 0.4 °C, and under 500 m by about 0.8 °C. Wind speed is off by about 0.5 m/s near the ground, about 1 m/s up to 2 km, and about 2 m/s above that. Direction is off by about 18° in the lowest layer and about 6° above 5 km. Only a few balloon points fall under 500 m, so that lowest bit is a thin sample.

<!-- TODO: Add performance analysis -->

## Project Structure

To build Webnado yourself, set up a Cesium ion token, or use the URL parameters and profiler, see the [Developer Guide](DEVELOPMENT.md).

```mermaid
flowchart TB
    subgraph EXT["External data (third-party services)"]
        NOAA[("NOAA weather models<br/>HRRR and GFS")]
        OM[("Open-Meteo<br/>weather soundings")]
        ION[("Cesium ion<br/>terrain and buildings")]
    end

    subgraph PY["Weather preparation (Python)"]
        CI["Deploy workflow<br/>prepares the historical storms"]
        WORKER["Weather worker<br/>prepares any place and time"]
    end

    subgraph WEB["In the browser (WebGPU)"]
        UI["Demo panel<br/>pick a storm or a place"]

        subgraph START["Startup"]
            SHADERS["Build shaders<br/>for the chosen domain and grid"]
            WEATHER["Upload weather<br/>to the GPU"]
            TERRAIN["Stream the map<br/>terrain, buildings, imagery"]
            COLLIDE["GIS collisions<br/>terrain and buildings become solid cells"]
            TERRAIN --> COLLIDE
        end

        subgraph SOLVER["Fluid solver (every time step)"]
            BOUND["Boundaries<br/>weather flows in at the edges"]
            FORCES["Forces<br/>buoyancy, turbulence, drag"]
            ADVECT["Advection<br/>wind carries heat and moisture"]
            MICRO["Microphysics<br/>clouds and rain form"]
            PRESSURE["Pressure solve<br/>keeps the airflow balanced"]
            BOUND --> FORCES --> ADVECT --> MICRO --> PRESSURE
        end

        subgraph RENDER["Renderer (every frame)"]
            MARCH["Raymarch<br/>light the clouds and rain"]
            TEMPORAL["Temporal<br/>smooth noise across frames"]
            COMPOSITE["Composite<br/>place clouds over the map and sky"]
            MARCH --> TEMPORAL --> COMPOSITE
        end

        SCREEN(["Screen"])
    end

    NOAA --> CI
    NOAA --> WORKER
    UI -->|"place and time"| WORKER
    UI --> SHADERS
    CI -->|"3D weather"| WEATHER
    WORKER -->|"3D weather"| WEATHER
    OM -->|"one column"| WEATHER
    ION --> TERRAIN
    SHADERS --> BOUND
    WEATHER --> BOUND
    COLLIDE -->|"obstacles"| BOUND
    PRESSURE -->|"cloud and rain fields"| MARCH
    TERRAIN -->|"map color and depth"| COMPOSITE
    COMPOSITE --> SCREEN

    style EXT stroke-dasharray: 6 4
```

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

<!-- TODO: Add bloopers -->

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
- El Reno (May 24, 2011) control sounding from [Hutson and Weiss](https://doi.org/10.1175/MWR-D-22-0288.1), published in their [study repository](https://github.com/abkenyon/HutsonWeiss2022)
- Hurricane Ian best track from the [National Hurricane Center](https://www.nhc.noaa.gov/data/)
- GOES-16 ABI cloud and moisture imagery (band 13, clean infrared) from NOAA's [GOES-16 archive](https://registry.opendata.aws/noaa-goes/) on AWS, for the Hurricane Ian comparison
- Ground elevation from the [Copernicus DEM GLO-90](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) through Open-Meteo's [elevation API](https://open-meteo.com/en/docs/elevation-api). © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA, all rights reserved

### Assets

- Blue noise texture by Christoph Peters, CC0. To learn more about blue noise, check out his excellent blog post [here](https://momentsingraphics.de/BlueNoise.html)
