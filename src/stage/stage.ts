import { GisTerrain } from "../gis/gis_terrain";
import { FluidSolver } from "../solver/fluid_solver";
import { WeatherData } from "../weather/noaa_loader";
import { Camera } from "./camera";
import { Fields } from "./fields";
import { Debris } from "../gis/debris";
import { constants } from '../shaders/shaders';
import { labMode } from '../mode';
import { setLoadingMessage } from '../ui/loading';

// The center of the simulated box on Earth, shared by weather and tiles
export interface Site {
    latitude: number;
    longitude: number;
    elevation?: number;
}

// Iowa storm region. The default sounding is 21 May 2024, 20:00 UTC.
const DEFAULT_SITE: Site = { latitude: 40.93, longitude: -95.01 };

// CHECKITOUT: holds everything that outlives a renderer and connects the four sections
export class Stage {
    private constructor(
        readonly site: Site,
        readonly camera: Camera,
        readonly fields: Fields,
        readonly weather: WeatherData,
        readonly gis: GisTerrain,
        readonly solver: FluidSolver,
        readonly debris: Debris
    ) {}

    static async create(): Promise<Stage> {
        const site = DEFAULT_SITE;
        const camera = new Camera();
        const query = new URLSearchParams(location.search);
        const atmosphericCase = constants.spatialWeather || constants.hurricane || query.get('case') === 'elreno';
        const fields = new Fields(!atmosphericCase);

        const weather = new WeatherData(site);
        const latitude = Number(query.get('lat')), longitude = Number(query.get('lon'));
        if (query.has('lat') && query.has('lon') && Math.abs(latitude) <= 90 && Math.abs(longitude) <= 180) {
            site.latitude = latitude;
            site.longitude = longitude;
        }
        if (/^\d{4}-\d{2}-\d{2}$/.test(query.get('date') ?? '')) weather.date = query.get('date')!;
        const hour = Number(query.get('hour'));
        if (query.has('hour') && Number.isInteger(hour) && hour >= 0 && hour <= 23) weather.hour = hour;
        if (constants.spatialWeather) {
            const input = query.get('weather');
            if (!input) {
                throw new Error('This experiment needs a spatial weather manifest URL (?weather=...).');
            }
            setLoadingMessage('Loading the 3D weather snapshot');
            await weather.loadSpatial(input);
            if (constants.hurricane && weather.spatial?.manifest.model !== 'GFS') {
                throw new Error('Hurricane hindcasts need a GFS weather manifest with ocean temperatures.');
            }
        }

        setLoadingMessage('Preparing terrain');
        const gis = await GisTerrain.create(site);
        await gis.connect(fields);
        if (weather.spatial && !weather.spatialFlat) {
            gis.useSpatialTerrain(weather.spatial);
        } else if (weather.spatial && weather.spatialFlat) {
            gis.status = 'Flat comparison terrain for the weather window';
            gis.showWeatherSite(weather.spatial.manifest.groundMsl, query.get('scene') === 'cesium');
        } else if (!labMode && !atmosphericCase) {
            gis.showLocation(site.latitude, site.longitude);
        }

        setLoadingMessage('Starting the fluid solver');
        const solver = await FluidSolver.create(fields, weather, name => setLoadingMessage(`Compiling fluid solver · ${name}`));
        gis.windowOffset = () => [solver.storm.windowEast, solver.storm.windowNorth];
        weather.onApplied = () => solver.reset();
        if (constants.spatialWeather) {
            solver.startSpatialExperiment();
        } else if (constants.hurricane) {
            solver.startHurricaneExperiment();
        } else if (atmosphericCase) {
            solver.startElRenoExperiment();
        } else {
            void weather.load();
        }
        const debris = new Debris(fields, camera, position => {
            if (position) {
                solver.dust.seedNear(position);
            } else {
                solver.dust.seed();
            }
        });

        return new Stage(site, camera, fields, weather, gis, solver, debris);
    }
}
