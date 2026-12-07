# Webnado Developer Guide

How to build Webnado, configure it, and profile it. For an overview of the project, see the [README](README.md). The live site is at [webnado.app](https://webnado.app/).

## Contents

- [Building Locally](#building-locally)
  - [Cesium ion Token](#cesium-ion-token)
- [URL Parameters](#url-parameters)
  - [General](#general)
  - [Profiling](#profiling)
- [Weather Data Pipeline](#weather-data-pipeline)

## Building Locally

Requires Node.js 20.19+ or 22.12+ and a browser with WebGPU support.

```bash
npm install
npm run dev         # start the dev server and open it in the browser
npm run build       # typecheck and build into dist/
npm run preview     # serve the production build
npm run typecheck   # typecheck without building
```

### Cesium ion Token

1. Create a free account at [ion.cesium.com](https://ion.cesium.com/).
2. Under **Access Tokens**, create a new token:
   - **Scopes:** `assets:read` only. Webnado never writes to your account, so leave the other scopes off.
   - **Resources:** all assets, or just Cesium World Terrain (asset 1), Bing Maps Aerial (asset 2) and Cesium OSM Buildings (asset 96188). These come with every ion account, so you don't need to add anything to My Assets.
   - **Allowed URLs:** your dev server's address, such as `http://localhost:5173`. Add the domain you deploy to as well, if any.
3. Copy `.env.example` to `.env` and set `VITE_CESIUM_ION_TOKEN` to the token.

Always make sure .env is never committed. Vite builds `VITE_` variables into the JavaScript bundle, so anyone can read the token on a deployed site. Restricting its scopes and allowed urls like in step 2 keeps it safe. The GitHub Pages build reads the token from the `VITE_CESIUM_ION_TOKEN` repository secret.

## URL Parameters

These work on the live site and on a local server.

### General

- `lab`: shows the full research controls instead of the demo panel
    - ex: [webnado.app/?lab](https://webnado.app/?lab)
- `platform`: applies a platform profile (`phone`, `tablet` or `computer`). Demo mode picks one automatically. The research controls use one only with this parameter
    - ex: [webnado.app/?lab&platform=phone](https://webnado.app/?lab&platform=phone)
- `res`: simulation grid size. Without it, the platform profile decides
    - `low` (64×32×64)
    - `medium` (128×64×128)
    - `high` (256×128×256)
    - ex: [webnado.app/?res=high](https://webnado.app/?res=high)
- `quality`: raymarcher preset (`minimum`, `low`, `medium` or `high`). Without it, the platform profile decides
    - ex: [webnado.app/?quality=low](https://webnado.app/?quality=low)

<!-- TODO: document the experiment parameters (case, weather, domain, lat, lon, date, hour), or link to the Experiment panel in the research controls instead -->

### Profiling

- `profile`: turns on the profiler. It shows a live readout of CPU and total frame time. When the capture finishes, the console prints a JSON object with timing and device stats, also stored in `window.profileResult`
- `warmup`: frames to skip before capture starts. The default is 120
- `frames`: frames to capture. The default is 600, and the maximum is 4096
- ex: [webnado.app/?res=high&profile&warmup=60&frames=2000](https://webnado.app/?res=high&profile&warmup=60&frames=2000) profiles the high resolution grid, skipping 60 frames and then capturing 2000

For accurate numbers, launch Chrome without vsync or a frame rate limit. Developer features are only needed if the capture warns that GPU times look rounded. In Git Bash:

```bash
start "" chrome --disable-gpu-vsync --disable-frame-rate-limit --enable-webgpu-developer-features &
```

## Weather Data Pipeline

<!--
TODO: how the prepared HRRR and GFS cases are made (tools/weather/), what the manifest and state.bin hold, and how to add a case to cases.json.
-->

The Python tools that prepare HRRR and GFS cases, and the optional weather service, are documented in [tools/weather/DEPLOYMENT.md](tools/weather/DEPLOYMENT.md).
