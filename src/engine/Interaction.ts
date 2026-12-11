import { Graphics } from 'pixi.js';
import { ModelRig } from './ModelRig';

interface FxParticle {
  gfx: Graphics;
  vx: number;
  vy: number;
  life: number;
  maxLife: number;
  wobblePhase: number;
  rotSpeed: number;
}

export class Interaction {
  private readonly rig: ModelRig;
  private readonly particles: FxParticle[] = [];

  private insideZone = false;
  private lastDesignX = 0;
  private hasLastPos = false;
  private strokeDir: -1 | 0 | 1 = 0;
  private strokeTravel = 0;
  private rubEnergy = 0;
  private patLevel = 0;
  private simulateTimer = 0;
  private spawnCooldown = 0;
  private earTwitchCooldown = 0;

  private readonly onPointerMove = (e: PointerEvent): void => {
    const pt = this.rig.screenToDesign(e.clientX, e.clientY);
    const hz = this.rig.config.headpatZone;
    const inZone =
      pt.x >= hz.x && pt.x <= hz.x + hz.width && pt.y >= hz.y && pt.y <= hz.y + hz.height;

    this.insideZone = inZone;
    if (inZone) {
      if (this.hasLastPos) {
        const deltaX = pt.x - this.lastDesignX;
        const dx = Math.min(Math.abs(deltaX), 85);
        if (dx > 2.0) {
          this.rubEnergy = Math.min(1.3, this.rubEnergy + dx * 0.00105);
          const dir: -1 | 1 = deltaX > 0 ? 1 : -1;
          if (dir === this.strokeDir) {
            this.strokeTravel += dx;
          } else {
            if (this.strokeDir !== 0 && this.strokeTravel >= 45) {
              this.rubEnergy = Math.min(1.3, this.rubEnergy + 0.085);
              if (this.earTwitchCooldown <= 0) {
                this.earTwitchCooldown = 0.32;
                this.rig.springs.get('ear_l')?.addImpulse(-110, 45);
                this.rig.springs.get('ear_r')?.addImpulse(110, 45);
              }
            }
            this.strokeDir = dir;
            this.strokeTravel = dx;
          }
        }
      }
      this.lastDesignX = pt.x;
      this.hasLastPos = true;
    } else {
      this.hasLastPos = false;
      this.strokeDir = 0;
      this.strokeTravel = 0;
    }

    document.body.style.cursor = inZone ? (this.patLevel > 0.25 ? 'grabbing' : 'grab') : 'default';
  };

  private readonly onPointerLeave = (): void => {
    this.insideZone = false;
    this.hasLastPos = false;
    this.strokeDir = 0;
    this.strokeTravel = 0;
    document.body.style.cursor = 'default';
  };

  constructor(rig: ModelRig) {
    this.rig = rig;
    window.addEventListener('pointermove', this.onPointerMove, { passive: true });
    window.addEventListener('pointerleave', this.onPointerLeave, { passive: true });
  }

  public destroy(): void {
    window.removeEventListener('pointermove', this.onPointerMove);
    window.removeEventListener('pointerleave', this.onPointerLeave);
    document.body.style.cursor = 'default';
    for (const p of this.particles) {
      p.gfx.destroy();
    }
    this.particles.length = 0;
  }

  public triggerSimulateHeadpat(durationSec = 3.0): void {
    this.simulateTimer = Math.max(this.simulateTimer, durationSec);
    this.rubEnergy = 1.25;
    this.rig.springs.get('ear_l')?.addImpulse(-140, 60);
    this.rig.springs.get('ear_r')?.addImpulse(140, 60);
  }

  private spawnParticle(): void {
    const [hx, hy] = this.rig.config.headCenter;
    const isHeart = Math.random() < 0.45;
    const gfx = new Graphics();

    if (isHeart) {
      gfx.moveTo(0, -9);
      gfx.bezierCurveTo(6, -23, 26, -21, 24, -2);
      gfx.bezierCurveTo(23, 10, 10, 16, 0, 22);
      gfx.bezierCurveTo(-10, 16, -23, 10, -24, -2);
      gfx.bezierCurveTo(-26, -21, -6, -23, 0, -9);
      gfx.closePath();
      gfx.fill({ color: 0xff7eb6, alpha: 0.95 });
      gfx.stroke({ width: 2.5, color: 0x2c2042, join: 'round' });
    } else {
      const r = 24;
      const ir = 6;
      gfx.poly([
        0, -r,
        ir, -ir,
        r, 0,
        ir, ir,
        0, r,
        -ir, ir,
        -r, 0,
        -ir, -ir,
      ]);
      gfx.fill({ color: Math.random() < 0.5 ? 0x99d8ff : 0xe49cff, alpha: 0.95 });
      gfx.stroke({ width: 2.5, color: 0x2c2042 });
    }

    gfx.position.set(hx + (Math.random() - 0.5) * 440, hy - 340 + (Math.random() - 0.5) * 90);
    gfx.scale.set(0.75 + Math.random() * 0.55);
    this.rig.fxLayer.addChild(gfx);

    this.particles.push({
      gfx,
      vx: (Math.random() - 0.5) * 65,
      vy: -(130 + Math.random() * 90),
      life: 0,
      maxLife: 1.15 + Math.random() * 0.55,
      wobblePhase: Math.random() * Math.PI * 2,
      rotSpeed: (Math.random() - 0.5) * 2.4,
    });
  }

  public update(dt: number, isBlinking: boolean): { patLevel: number; patSquishY: number } {
    this.earTwitchCooldown = Math.max(0, this.earTwitchCooldown - dt);

    if (this.simulateTimer > 0) {
      this.simulateTimer = Math.max(0, this.simulateTimer - dt);
      this.rubEnergy = 1.25;
    } else {
      const decay = this.insideZone ? 0.36 : 0.78;
      this.rubEnergy = Math.max(0, this.rubEnergy - decay * dt);
    }

    const targetPat = Math.min(1, Math.max(0, (this.rubEnergy - 0.42) / 0.72));
    const smoothRate = 1 - Math.exp(-8.5 * dt);
    this.patLevel += (targetPat - this.patLevel) * smoothRate;

    // Expression & blush
    const isHappy = this.patLevel > 0.45;
    if (isHappy) {
      this.rig.setExpression('happy');
    } else if (isBlinking) {
      this.rig.setExpression('blink');
    } else {
      this.rig.setExpression('open');
    }
    this.rig.setBlushAlpha(Math.min(1, this.patLevel * 1.25));

    // Subtle happy head squish & dip
    const squishScale = 1 - this.patLevel * 0.022;
    this.rig.headGroup.scale.set(1 + this.patLevel * 0.015, squishScale);
    const patSquishY = this.patLevel * 18;

    // Headpat particles
    if (isHappy) {
      this.spawnCooldown -= dt;
      if (this.spawnCooldown <= 0) {
        this.spawnCooldown = 0.16;
        this.spawnParticle();
      }
    } else {
      this.spawnCooldown = 0;
    }

    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.life += dt;
      if (p.life >= p.maxLife) {
        p.gfx.destroy();
        this.particles.splice(i, 1);
        continue;
      }
      const progress = p.life / p.maxLife;
      p.gfx.x += (p.vx + Math.sin(p.life * 5 + p.wobblePhase) * 36) * dt;
      p.gfx.y += p.vy * dt;
      p.gfx.rotation += p.rotSpeed * dt;
      p.gfx.alpha = progress < 0.2 ? progress / 0.2 : 1 - (progress - 0.2) / 0.8;
    }

    return { patLevel: this.patLevel, patSquishY };
  }
}
