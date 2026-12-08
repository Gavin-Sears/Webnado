import { initWebGPU, showFatalError } from './renderer';
import { VolumetricRenderer } from './renderers/volumetric';
import { Stage } from './stage/stage';
import { buildControls } from './ui/controls';
import { buildDemoControls } from './ui/demo';
import { labMode } from './mode';
import { hideLoadingWhenReady, setLoadingMessage } from './ui/loading';
import { platform, settings, usesPlatformProfile } from './platform';
import { resumeLastSounding } from './ui/demo_state';

async function start() {
    console.log(`Platform: ${usesPlatformProfile ? platform : 'lab'}`, settings);
    resumeLastSounding();
    await initWebGPU();
    setLoadingMessage('Preparing the weather');
    const stage = await Stage.create();
    setLoadingMessage('Creating the renderer');
    const renderer = new VolumetricRenderer(stage);
    hideLoadingWhenReady(stage, renderer);
    if (labMode) {
        buildControls(stage, renderer);
    } else {
        buildDemoControls(stage, renderer);
    }
}

start().catch((error) => {
    console.error(error);
    showFatalError(`Webnado couldn't start: ${error}`, error);
});
