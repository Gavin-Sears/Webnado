import type { Renderer } from '../renderer';
import type { Stage } from '../stage/stage';

// Waits a few frames past settling for the temporal filter
const FRAMES_AFTER_SETTLED = 8;
const GIVE_UP_MS = 12000;

const screen = document.getElementById('loading');

export function setLoadingMessage(message: string) {
    const line = screen?.querySelector('span');
    if (line) {
        line.textContent = message;
    }
}

export function hideLoadingWhenReady(stage: Stage, renderer: Renderer) {
    if (!screen) {
        return;
    }
    setLoadingMessage('Loading terrain and buildings');
    const started = performance.now();
    let settledAt: number | undefined;
    const check = () => {
        if (!screen.isConnected) {
            return;
        }
        if (settledAt === undefined && stage.gis.settled) {
            settledAt = renderer.framesDrawn;
        }
        const timedOut = performance.now() - started > GIVE_UP_MS;
        if (timedOut || (settledAt !== undefined && renderer.framesDrawn - settledAt >= FRAMES_AFTER_SETTLED)) {
            screen.classList.add('done');
            screen.addEventListener('transitionend', () => screen.remove(), { once: true });
            return;
        }
        requestAnimationFrame(check);
    };
    requestAnimationFrame(check);
}
