import type { GazeState } from './GazeTracker';
import { ModelRig } from './ModelRig';
import type { RuntimeTuning } from './types';

export class IdleMotion {
  private readonly rig: ModelRig;
  private time = 0;
  private nextBlinkIn = 2.8;
  private blinkElapsed = -1;
  private doubleBlinkPending = false;

  constructor(rig: ModelRig) {
    this.rig = rig;
  }

  public triggerBlink(): void {
    this.blinkElapsed = 0;
  }

  public update(
    dt: number,
    gaze: GazeState,
    patLevel: number,
    tuning: RuntimeTuning,
  ): { breathY: number; isBlinking: boolean } {
    this.time += dt;

    // 1. Gentle breathing on body & sympathetic hand follow
    const breathPhase = this.time * 1.65;
    const breathY = Math.sin(breathPhase) * 6.5;

    const body = this.rig.sprites.get('body');
    const bodyCfg = this.rig.config.layers.body;
    if (body && bodyCfg) {
      body.position.set(
        bodyCfg.x + gaze.x * 8,
        bodyCfg.y + breathY * 0.7 + patLevel * 10,
      );
      const bsx = bodyCfg.scaleX ?? bodyCfg.scale;
      const bsy = bodyCfg.scaleY ?? bodyCfg.scale;
      body.scale.set(
        bsx * (1 + Math.sin(breathPhase) * 0.004),
        bsy * (1 - Math.sin(breathPhase) * 0.006),
      );
    }

    for (const hid of ['hand_l', 'hand_r'] as const) {
      const hand = this.rig.sprites.get(hid);
      const hCfg = this.rig.config.layers[hid];
      if (hand && hCfg) {
        hand.position.set(
          hCfg.x + gaze.x * 3,
          hCfg.y + breathY * 0.14 + patLevel * 4,
        );
      }
    }

    // 2. Floating Gemini stars
    const starConfigs: Array<[string, number, number]> = [
      ['floating_star_l', 0.0, 1.0],
      ['floating_star_r', 1.9, -1.0],
    ];
    for (const [sid, phase, rotSign] of starConfigs) {
      const star = this.rig.sprites.get(sid);
      const sCfg = this.rig.config.layers[sid];
      if (star && sCfg) {
        const floatY = Math.sin(this.time * 1.4 + phase) * 22;
        const floatX = Math.cos(this.time * 0.9 + phase) * 8;
        star.position.set(
          sCfg.x + floatX + sCfg.parallax[0] * gaze.x * 26,
          sCfg.y + floatY + sCfg.parallax[1] * gaze.y * 16,
        );
        star.rotation = Math.sin(this.time * 1.1 + phase) * 0.1 * rotSign;
        const pulse = 1 + Math.sin(this.time * 2.2 + phase) * 0.04;
        star.scale.set(sCfg.scale * pulse);
      }
    }

    // 3. Cat tail sinusoidal sway (accelerates during headpat!)
    const tail = this.rig.springs.get('cat_tail');
    if (tail) {
      const freq = (1.6 + patLevel * 3.2) * tuning.tailSpeedScale;
      const amp = 46 + patLevel * 62;
      const tailBendX = Math.sin(this.time * freq) * amp;
      const tailBendY = Math.cos(this.time * freq * 2) * (8 + patLevel * 12);
      tail.update(
        dt,
        gaze.headAccelX * 0.08,
        gaze.headAccelY * 0.05,
        tailBendX,
        tailBendY,
        this.time,
        tuning,
        0.5,
      );
    }

    // 4. Hair, ears & ahoge spring physics
    const springWeights: Array<[string, number, number, number]> = [
      ['back_hair_l', 0.35, 0.22, 0.2],
      ['back_hair_r', 0.35, 0.22, 1.1],
      ['side_hair_l', 0.28, 0.18, 0.6],
      ['side_hair_r', 0.28, 0.18, 1.6],
      ['front_side_hair_l', 0.28, 0.18, 0.6],
      ['front_side_hair_r', 0.28, 0.18, 1.6],
      ['front_hair', 0.18, 0.14, 2.3],
      ['ear_l', 0.16, 0.14, 0.9],
      ['ear_r', 0.16, 0.14, 1.4],
      ['ahoge', 0.42, 0.28, 2.8],
    ];
    for (const [id, axMul, ayMul, phase] of springWeights) {
      const spring = this.rig.springs.get(id);
      if (!spring) continue;
      let extraX = 0;
      let extraY = 0;
      if (id === 'ear_l' || id === 'ear_r') {
        const earSign = id === 'ear_l' ? -1 : 1;
        extraY = patLevel * 18;
        extraX = patLevel * earSign * 14;
      }
      spring.update(
        dt,
        gaze.headAccelX * axMul,
        gaze.headAccelY * ayMul,
        extraX,
        extraY,
        this.time,
        tuning,
        phase,
      );
    }

    // 5. Automatic blinking timer
    let isBlinking = false;
    if (this.blinkElapsed >= 0) {
      this.blinkElapsed += dt;
      if (this.blinkElapsed < 0.13) {
        isBlinking = true;
      } else {
        this.blinkElapsed = -1;
        if (this.doubleBlinkPending) {
          this.doubleBlinkPending = false;
          this.nextBlinkIn = 0.16;
        } else {
          this.nextBlinkIn = 2.6 + Math.random() * 2.8;
          this.doubleBlinkPending = Math.random() < 0.22;
        }
      }
    } else {
      this.nextBlinkIn -= dt;
      if (this.nextBlinkIn <= 0) {
        this.blinkElapsed = 0;
        isBlinking = true;
      }
    }

    return { breathY, isBlinking };
  }
}
