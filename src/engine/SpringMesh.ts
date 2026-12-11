import { MeshPlane, Texture } from 'pixi.js';
import type { LayerConfig, RuntimeTuning, SpringConfig } from './types';

export class SpringMesh {
  public readonly plane: MeshPlane;
  public readonly config: LayerConfig;
  private readonly spring: SpringConfig;
  private readonly restData: Float32Array;
  private readonly cols: number;
  private readonly rows: number;

  private posX = 0;
  private posY = 0;
  private velX = 0;
  private velY = 0;

  constructor(texture: Texture, config: LayerConfig) {
    this.config = config;
    if (!config.spring) {
      throw new Error(`Layer "${config.id}" is missing spring configuration`);
    }
    this.spring = config.spring;
    this.cols = this.spring.cols;
    this.rows = this.spring.rows;

    this.plane = new MeshPlane({
      texture,
      verticesX: this.cols,
      verticesY: this.rows,
    });

    const attr = this.plane.geometry.getAttribute('aPosition');
    this.restData = new Float32Array(attr.buffer.data);

    this.syncBaseTransform();
  }

  public syncBaseTransform(): void {
    const texW = this.plane.texture.width;
    const texH = this.plane.texture.height;
    this.plane.pivot.set(texW * this.config.anchor[0], texH * this.config.anchor[1]);
    this.plane.position.set(this.config.x, this.config.y);
    this.plane.scale.set(this.config.scaleX ?? this.config.scale, this.config.scaleY ?? this.config.scale);
  }

  public addImpulse(ix: number, iy: number): void {
    this.velX += ix;
    this.velY += iy;
  }

  public reset(): void {
    this.posX = 0;
    this.posY = 0;
    this.velX = 0;
    this.velY = 0;
    const { buffer } = this.plane.geometry.getAttribute('aPosition');
    buffer.data.set(this.restData);
    buffer.update();
  }

  public update(
    dt: number,
    accelX: number,
    accelY: number,
    extraBendX: number,
    extraBendY: number,
    time: number,
    tuning: RuntimeTuning,
    phaseOffset = 0,
  ): void {
    const k = this.spring.stiffness * tuning.stiffnessScale;
    const c = this.spring.damping * tuning.dampingScale;
    const windAmp = this.spring.wind * tuning.windScale;

    const gust = 0.65 + 0.35 * Math.sin(time * 0.55 + phaseOffset * 0.7);
    const windTargetX =
      (Math.sin(time * 1.45 + phaseOffset) * 0.68 +
        Math.sin(time * 2.85 + phaseOffset * 1.7) * 0.32) *
      windAmp *
      gust;
    const windTargetY = Math.cos(time * 1.2 + phaseOffset) * windAmp * 0.22 * gust;

    const forceX = -k * (this.posX - windTargetX) - c * this.velX - accelX;
    const forceY = -k * (this.posY - windTargetY) - c * this.velY - accelY;

    this.velX += forceX * dt;
    this.velY += forceY * dt;
    this.posX += this.velX * dt;
    this.posY += this.velY * dt;

    const maxOff = this.spring.maxOffset;
    const baseTotalX = this.posX + extraBendX;
    const baseTotalY = this.posY + extraBendY;

    const { buffer } = this.plane.geometry.getAttribute('aPosition');
    const data = buffer.data;
    const denomY = Math.max(1, this.rows - 1);
    const denomX = Math.max(1, this.cols - 1);

    const rigid = this.spring.rigidRegion;
    let cMin = 0;
    let cMax = -1;
    let rMin = 0;
    let rMax = -1;
    let hu0 = 0;
    let hu1 = 0;
    let hv0 = 0;
    let hv1 = 0;
    let feather = 0.15;
    let rigidDx = 0;
    let rigidDy = 0;

    if (rigid) {
      cMin = Math.max(0, Math.floor(rigid.u0 * denomX));
      cMax = Math.min(this.cols - 1, Math.ceil(rigid.u1 * denomX));
      rMin = Math.max(0, Math.floor(rigid.v0 * denomY));
      rMax = Math.min(this.rows - 1, Math.ceil(rigid.v1 * denomY));
      hu0 = cMin / denomX;
      hu1 = cMax / denomX;
      hv0 = rMin / denomY;
      hv1 = rMax / denomY;
      const sway = rigid.sway ?? 0.05;
      feather = Math.max(1e-4, rigid.feather ?? 0.15);
      rigidDx = Math.max(-maxOff, Math.min(maxOff, baseTotalX)) * sway;
      rigidDy = Math.max(-maxOff, Math.min(maxOff, baseTotalY)) * sway;
    }

    for (let r = 0; r < this.rows; r++) {
      const t = this.spring.pin === 'top' ? r / denomY : 1 - r / denomY;
      const weight = t * t;
      const v = this.rows > 1 ? r / denomY : 0.5;
      for (let col = 0; col < this.cols; col++) {
        const u = this.cols > 1 ? col / denomX : 0.5;
        const rippleX = Math.sin(time * 2.3 + phaseOffset + u * 2.4) * windAmp * 0.28 * gust;
        const rippleY = Math.cos(time * 1.9 + phaseOffset + u * 2.1) * windAmp * 0.12 * gust;
        const clampedX = Math.max(-maxOff, Math.min(maxOff, baseTotalX + rippleX));
        const clampedY = Math.max(-maxOff, Math.min(maxOff, baseTotalY + rippleY));

        const softDx = clampedX * weight;
        const softDy = clampedY * weight;

        let dx = softDx;
        let dy = softDy;

        if (rigid) {
          if (col >= cMin && col <= cMax && r >= rMin && r <= rMax) {
            dx = rigidDx;
            dy = rigidDy;
          } else {
            const du = u < hu0 ? hu0 - u : u > hu1 ? u - hu1 : 0;
            const dv = v < hv0 ? hv0 - v : v > hv1 ? v - hv1 : 0;
            const d = Math.hypot(du, dv);
            const s = Math.max(0, Math.min(1, d / feather));
            const blend = s * s * (3 - 2 * s);
            dx = rigidDx + (softDx - rigidDx) * blend;
            dy = rigidDy + (softDy - rigidDy) * blend;
          }
        }

        const idx = (r * this.cols + col) * 2;
        data[idx] = this.restData[idx] + dx;
        data[idx + 1] = this.restData[idx + 1] + dy;
      }
    }
    buffer.update();
  }
}
