import './styles/main.css';
import { Application } from 'pixi.js';
import { GazeTracker } from './engine/GazeTracker';
import { IdleMotion } from './engine/IdleMotion';
import { Interaction } from './engine/Interaction';
import { ModelRig } from './engine/ModelRig';
import type { RuntimeTuning } from './engine/types';
import { DebugPanel } from './ui/DebugPanel';

async function bootstrap(): Promise<void> {
  const container = document.getElementById('app');
  if (!container) {
    throw new Error('#app container not found');
  }

  const app = new Application();
  await app.init({
    resizeTo: window,
    resolution: Math.min(window.devicePixelRatio || 1, 2),
    autoDensity: true,
    antialias: true,
    backgroundColor: 0xffffff,
  });
  container.appendChild(app.canvas);

  const rig = await ModelRig.load(app, '/models/gemini');

  const tuning: RuntimeTuning = {
    stiffnessScale: 1.0,
    dampingScale: 1.0,
    windScale: 1.0,
    tailSpeedScale: 1.0,
    gazeStrength: 1.0,
    showDebugOverlay: false,
    showRefOverlay: false,
    refOverlayAlpha: 0.4,
    freezePose: false,
  };

  const gaze = new GazeTracker(rig);
  const idle = new IdleMotion(rig);
  const interaction = new Interaction(rig);
  new DebugPanel(rig, tuning, idle, interaction);

  let latestBreathY = 0;
  let latestIsBlinking = false;
  let latestPatLevel = 0;
  let latestPatSquishY = 0;

  app.ticker.add((ticker) => {
    const dt = Math.min(ticker.deltaMS / 1000, 0.05);

    if (tuning.freezePose) {
      rig.resetPoseToRest();
    } else {
      const patState = interaction.update(dt, latestIsBlinking);
      latestPatLevel = patState.patLevel;
      latestPatSquishY = patState.patSquishY;

      const gazeState = gaze.update(dt, tuning, latestBreathY, latestPatSquishY);

      const idleState = idle.update(dt, gazeState, latestPatLevel, tuning);
      latestBreathY = idleState.breathY;
      latestIsBlinking = idleState.isBlinking;
    }

    rig.setRefOverlay(tuning.showRefOverlay, tuning.refOverlayAlpha);
    rig.redrawDebugOverlay(tuning.showDebugOverlay, tuning.freezePose ? 0 : latestPatLevel);
  });

  window.addEventListener('resize', () => {
    rig.resize(app.screen.width, app.screen.height);
  });
}

bootstrap().catch((err) => {
  console.error('Failed to initialize Gemini 2.5D stage:', err);
});
