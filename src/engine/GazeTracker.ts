import { ModelRig } from './ModelRig';
import type { RuntimeTuning } from './types';

export interface GazeState {
  x: number;
  y: number;
  headVelX: number;
  headVelY: number;
  headAccelX: number;
  headAccelY: number;
}

export class GazeTracker {
  private readonly rig: ModelRig;
  private targetX = 0;
  private targetY = 0;
  private smoothX = 0;
  private smoothY = 0;
  private prevHeadX = 0;
  private prevHeadY = 0;
  private prevVelX = 0;
  private prevVelY = 0;

  private readonly onPointerMove = (e: PointerEvent): void => {
    const eyeScreen = this.rig.designToScreen(
      this.rig.config.headCenter[0],
      this.rig.config.headCenter[1] - 12,
    );
    const halfW = Math.max(240, window.innerWidth * 0.42);
    const halfH = Math.max(200, window.innerHeight * 0.45);
    const nx = (e.clientX - eyeScreen.x) / halfW;
    const ny = (e.clientY - eyeScreen.y) / halfH;
    this.targetX = Math.max(-1, Math.min(1, nx));
    this.targetY = Math.max(-1, Math.min(1, ny));
  };

  private readonly onPointerReset = (): void => {
    this.targetX = 0;
    this.targetY = 0;
  };

  constructor(rig: ModelRig) {
    this.rig = rig;
    window.addEventListener('pointermove', this.onPointerMove, { passive: true });
    window.addEventListener('pointerleave', this.onPointerReset, { passive: true });
    window.addEventListener('blur', this.onPointerReset);
  }

  public destroy(): void {
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerleave', this.onPointerReset);
    window.removeEventListener('blur', this.onPointerReset);
  }

  public update(
    dt: number,
    tuning: RuntimeTuning,
    breathY: number,
    patSquishY: number,
  ): GazeState {
    const followRate = 1 - Math.exp(-9.5 * dt);
    this.smoothX += (this.targetX - this.smoothX) * followRate;
    this.smoothY += (this.targetY - this.smoothY) * followRate;

    const gx = this.smoothX * tuning.gazeStrength;
    const gy = this.smoothY * tuning.gazeStrength;

    // 1. Eye irises inside sclera mask (match sclera base parallax + iris gaze offset)
    const { maxOffsetX, maxOffsetY } = this.rig.config.eyeBounds;
    for (const side of ['l', 'r'] as const) {
      const iris = this.rig.sprites.get(`eye_${side}_iris`);
      const cfg = this.rig.config.layers[`eye_${side}_iris`];
      const scleraCfg = this.rig.config.layers[`eye_${side}_sclera`] ?? cfg;
      if (iris && cfg && scleraCfg) {
        const basePx = scleraCfg.parallax[0] * gx * 18;
        const basePy = scleraCfg.parallax[1] * gy * 12;
        iris.position.set(
          cfg.x + basePx + gx * maxOffsetX,
          cfg.y + basePy + gy * maxOffsetY,
        );
      }
    }

    // 2. Head group + headBackGroup synchronized translation + tilt
    const [hcX, hcY] = this.rig.config.headCenter;
    const headOffX = gx * 28;
    const headOffY = gy * 18 + breathY + patSquishY;
    this.rig.headBackGroup.position.set(hcX + headOffX, hcY + headOffY);
    this.rig.headBackGroup.rotation = gx * 0.048;
    this.rig.headGroup.position.set(hcX + headOffX, hcY + headOffY);
    this.rig.headGroup.rotation = gx * 0.048;

    // 3. Per-layer 2.5D parallax
    for (const [id, ref] of this.rig.nodes) {
      if (id === 'eye_l_iris' || id === 'eye_r_iris') continue;
      if (id === 'floating_star_l' || id === 'floating_star_r') continue;
      if (id === 'body' || id === 'hand_l' || id === 'hand_r') continue;

      const px = ref.config.parallax[0] * gx * (ref.inHead ? 18 : 26);
      const py = ref.config.parallax[1] * gy * (ref.inHead ? 12 : 16);
      ref.node.position.set(ref.config.x + px, ref.config.y + py);

      if (id === 'eye_l_sclera' || id === 'eye_r_sclera') {
        const side = id === 'eye_l_sclera' ? 'l' : 'r';
        const mask = this.rig.sprites.get(`eye_${side}_mask`);
        if (mask) {
          mask.position.set(ref.config.x + px, ref.config.y + py);
        }
      }
    }

    // 4. Compute head velocity & acceleration for hair/ear/ahoge inertia
    const safeDt = Math.max(dt, 1e-4);
    const velX = (headOffX - this.prevHeadX) / safeDt;
    const velY = (headOffY - this.prevHeadY) / safeDt;
    const accelX = (velX - this.prevVelX) / safeDt;
    const accelY = (velY - this.prevVelY) / safeDt;

    this.prevHeadX = headOffX;
    this.prevHeadY = headOffY;
    this.prevVelX = velX;
    this.prevVelY = velY;

    return {
      x: gx,
      y: gy,
      headVelX: velX,
      headVelY: velY,
      headAccelX: Math.max(-1800, Math.min(1800, accelX)),
      headAccelY: Math.max(-1200, Math.min(1200, accelY)),
    };
  }
}
