import type { IdleMotion } from '../engine/IdleMotion';
import type { Interaction } from '../engine/Interaction';
import type { ModelRig } from '../engine/ModelRig';
import type { RigConfig, RuntimeTuning } from '../engine/types';

const LAYER_PAIRS: Record<string, { partner: string; centerMode: 'head' | 'world' }> = {
  side_hair_l: { partner: 'side_hair_r', centerMode: 'head' },
  side_hair_r: { partner: 'side_hair_l', centerMode: 'head' },
  front_side_hair_l: { partner: 'front_side_hair_r', centerMode: 'head' },
  front_side_hair_r: { partner: 'front_side_hair_l', centerMode: 'head' },
  ear_l: { partner: 'ear_r', centerMode: 'head' },
  ear_r: { partner: 'ear_l', centerMode: 'head' },
  eye_l_sclera: { partner: 'eye_r_sclera', centerMode: 'head' },
  eye_r_sclera: { partner: 'eye_l_sclera', centerMode: 'head' },
  eye_l_iris: { partner: 'eye_r_iris', centerMode: 'head' },
  eye_r_iris: { partner: 'eye_l_iris', centerMode: 'head' },
  back_hair_l: { partner: 'back_hair_r', centerMode: 'world' },
  back_hair_r: { partner: 'back_hair_l', centerMode: 'world' },
  hand_l: { partner: 'hand_r', centerMode: 'world' },
  hand_r: { partner: 'hand_l', centerMode: 'world' },
};

export class DebugPanel {
  private readonly rig: ModelRig;
  private readonly tuning: RuntimeTuning;
  private readonly idle: IdleMotion;
  private readonly interaction: Interaction;

  private readonly toggleBtn: HTMLButtonElement;
  private readonly panel: HTMLDivElement;
  private selectedLayerId: string;
  private mirrorPairs = true;

  private refOverlayChk!: HTMLInputElement;
  private layerXInput!: HTMLInputElement;
  private layerYInput!: HTMLInputElement;
  private layerScaleInput!: HTMLInputElement;
  private layerScaleXInput!: HTMLInputElement;
  private layerScaleYInput!: HTMLInputElement;
  private layerXNum!: HTMLInputElement;
  private layerYNum!: HTMLInputElement;
  private layerScaleNum!: HTMLInputElement;
  private layerScaleXNum!: HTMLInputElement;
  private layerScaleYNum!: HTMLInputElement;
  private modelScaleInput!: HTMLInputElement;
  private modelScaleNum!: HTMLInputElement;

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const tag = (e.target as HTMLElement | null)?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

    const key = e.key.toLowerCase();
    if (key === 'd') {
      this.toggle();
    } else if (key === 'r') {
      this.tuning.showRefOverlay = !this.tuning.showRefOverlay;
      this.refOverlayChk.checked = this.tuning.showRefOverlay;
    }
  };

  constructor(
    rig: ModelRig,
    tuning: RuntimeTuning,
    idle: IdleMotion,
    interaction: Interaction,
  ) {
    this.rig = rig;
    this.tuning = tuning;
    this.idle = idle;
    this.interaction = interaction;
    this.selectedLayerId = Object.keys(rig.config.layers)[0] ?? 'front_hair';

    this.toggleBtn = document.createElement('button');
    this.toggleBtn.className = 'debug-toggle';
    this.toggleBtn.textContent = '调试 (D)';
    this.toggleBtn.addEventListener('click', () => this.toggle());

    this.panel = document.createElement('div');
    this.panel.className = 'debug-panel open';
    this.buildContent();

    document.body.appendChild(this.toggleBtn);
    document.body.appendChild(this.panel);
    window.addEventListener('keydown', this.onKeyDown);
  }

  public destroy(): void {
    window.removeEventListener('keydown', this.onKeyDown);
    this.toggleBtn.remove();
    this.panel.remove();
  }

  public toggle(): void {
    this.panel.classList.toggle('open');
  }

  private createSection(title: string): HTMLDivElement {
    const sec = document.createElement('div');
    sec.className = 'debug-section';
    const heading = document.createElement('div');
    heading.className = 'debug-title';
    heading.textContent = title;
    sec.appendChild(heading);
    this.panel.appendChild(sec);
    return sec;
  }

  private createCheckbox(
    parent: HTMLElement,
    label: string,
    checked: boolean,
    onChange: (checked: boolean) => void,
  ): HTMLInputElement {
    const row = document.createElement('div');
    row.className = 'debug-row';
    const lbl = document.createElement('label');
    lbl.textContent = label;
    const chk = document.createElement('input');
    chk.type = 'checkbox';
    chk.checked = checked;
    chk.addEventListener('change', () => onChange(chk.checked));
    row.append(lbl, chk);
    parent.appendChild(row);
    return chk;
  }

  private createSlider(
    parent: HTMLElement,
    label: string,
    min: number,
    max: number,
    step: number,
    value: number,
    format: (v: number) => string,
    onChange: (v: number) => void,
  ): { input: HTMLInputElement; numInput: HTMLInputElement } {
    const row = document.createElement('div');
    row.className = 'debug-row';

    const lbl = document.createElement('label');
    lbl.textContent = label;

    const input = document.createElement('input');
    input.type = 'range';
    input.min = String(min);
    input.max = String(max);
    input.step = String(step);
    input.value = String(value);

    const numInput = document.createElement('input');
    numInput.type = 'number';
    numInput.className = 'debug-num';
    numInput.min = String(min);
    numInput.max = String(max);
    numInput.step = String(step);
    numInput.value = format(value);

    const clamp = (v: number): number => Math.max(min, Math.min(max, v));

    input.addEventListener('input', () => {
      const num = clamp(parseFloat(input.value));
      numInput.value = format(num);
      onChange(num);
    });

    numInput.addEventListener('input', () => {
      const parsed = parseFloat(numInput.value);
      if (!Number.isFinite(parsed)) return;
      const clamped = clamp(parsed);
      input.value = String(clamped);
      onChange(clamped);
    });

    const commitNumeric = (): void => {
      const parsed = parseFloat(numInput.value);
      const fallback = parseFloat(input.value);
      const finalVal = clamp(Number.isFinite(parsed) ? parsed : fallback);
      input.value = String(finalVal);
      numInput.value = format(finalVal);
      onChange(finalVal);
    };
    numInput.addEventListener('change', commitNumeric);
    numInput.addEventListener('blur', commitNumeric);

    row.append(lbl, input, numInput);
    parent.appendChild(row);
    return { input, numInput };
  }

  private mirrorPartnerTransform(sourceId: string): void {
    if (!this.mirrorPairs) return;
    const pair = LAYER_PAIRS[sourceId];
    if (!pair) return;
    const src = this.rig.config.layers[sourceId];
    const dst = this.rig.config.layers[pair.partner];
    if (!src || !dst) return;

    const mirrorCenter = pair.centerMode === 'world' ? this.rig.config.designWidth * 0.5 : 0;
    dst.x = Number((mirrorCenter * 2 - src.x).toFixed(1));
    dst.y = src.y;
    dst.scale = src.scale;
    if (src.scaleX !== undefined) {
      dst.scaleX = src.scaleX;
    } else {
      delete dst.scaleX;
    }
    if (src.scaleY !== undefined) {
      dst.scaleY = src.scaleY;
    } else {
      delete dst.scaleY;
    }
    this.rig.syncLayerTransform(pair.partner);
  }

  private syncLayerSliders(): void {
    const cfg = this.rig.config.layers[this.selectedLayerId];
    if (!cfg) return;
    const sx = cfg.scaleX ?? cfg.scale;
    const sy = cfg.scaleY ?? cfg.scale;
    const active = document.activeElement;
    this.layerXInput.value = String(cfg.x);
    this.layerYInput.value = String(cfg.y);
    this.layerScaleInput.value = String(cfg.scale);
    this.layerScaleXInput.value = String(sx);
    this.layerScaleYInput.value = String(sy);
    if (active !== this.layerXNum) this.layerXNum.value = String(Math.round(cfg.x));
    if (active !== this.layerYNum) this.layerYNum.value = String(Math.round(cfg.y));
    if (active !== this.layerScaleNum) this.layerScaleNum.value = cfg.scale.toFixed(3);
    if (active !== this.layerScaleXNum) this.layerScaleXNum.value = sx.toFixed(3);
    if (active !== this.layerScaleYNum) this.layerScaleYNum.value = sy.toFixed(3);
  }

  private buildContent(): void {
    // 0. Reference overlay controls
    const refSec = this.createSection('参考图叠层 (bust_ref)');
    this.refOverlayChk = this.createCheckbox(
      refSec,
      '显示参考图 (R)',
      this.tuning.showRefOverlay,
      (checked) => {
        this.tuning.showRefOverlay = checked;
      },
    );
    this.createSlider(
      refSec,
      '参考图透明度',
      0,
      1,
      0.02,
      this.tuning.refOverlayAlpha,
      (v) => v.toFixed(2),
      (v) => {
        this.tuning.refOverlayAlpha = v;
      },
    );
    this.createCheckbox(refSec, '静止姿态 (对齐)', this.tuning.freezePose, (checked) => {
      this.tuning.freezePose = checked;
    });

    // 1. Actions & overlay
    const actSec = this.createSection('交互与调试视图');
    this.createCheckbox(actSec, '热区线框', this.tuning.showDebugOverlay, (checked) => {
      this.tuning.showDebugOverlay = checked;
    });

    const btnGrid = document.createElement('div');
    btnGrid.className = 'debug-actions';

    const blinkBtn = document.createElement('button');
    blinkBtn.className = 'debug-btn';
    blinkBtn.textContent = '眨眼测试';
    blinkBtn.addEventListener('click', () => this.idle.triggerBlink());

    const patBtn = document.createElement('button');
    patBtn.className = 'debug-btn';
    patBtn.textContent = '模拟摸头 (3s)';
    patBtn.addEventListener('click', () => this.interaction.triggerSimulateHeadpat(3.0));

    const resetBtn = document.createElement('button');
    resetBtn.className = 'debug-btn';
    resetBtn.textContent = '重置 rig 参数';
    resetBtn.addEventListener('click', () => {
      const snap = JSON.parse(this.rig.initialConfigSnapshot) as RigConfig;
      this.rig.config.modelScale = snap.modelScale;
      this.rig.config.bottomBar = snap.bottomBar;
      this.rig.config.headpatZone = snap.headpatZone;
      for (const [id, layer] of Object.entries(snap.layers)) {
        const target = this.rig.config.layers[id];
        if (target) {
          delete target.scaleX;
          delete target.scaleY;
          Object.assign(target, layer);
          this.rig.syncLayerTransform(id);
        }
      }
      this.rig.resize(window.innerWidth, window.innerHeight);
      this.syncLayerSliders();
      this.modelScaleInput.value = String(this.rig.config.modelScale);
      this.modelScaleNum.value = this.rig.config.modelScale.toFixed(2);
    });

    const copyBtn = document.createElement('button');
    copyBtn.className = 'debug-btn primary';
    copyBtn.textContent = '复制 rig.json 到剪贴板';
    copyBtn.addEventListener('click', async () => {
      const json = JSON.stringify(this.rig.config, null, 2);
      try {
        await navigator.clipboard.writeText(json);
        copyBtn.textContent = '已复制 rig.json!';
      } catch {
        console.log(json);
        copyBtn.textContent = '已输出到控制台';
      }
      window.setTimeout(() => {
        copyBtn.textContent = '复制 rig.json 到剪贴板';
      }, 1800);
    });

    btnGrid.append(blinkBtn, patBtn, resetBtn, copyBtn);
    actSec.appendChild(btnGrid);

    // 2. Layer alignment
    const layerSec = this.createSection('拆件对齐微调');
    const selRow = document.createElement('div');
    selRow.className = 'debug-row';
    const selLbl = document.createElement('label');
    selLbl.textContent = '目标图层';
    const select = document.createElement('select');
    for (const id of Object.keys(this.rig.config.layers)) {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = id;
      select.appendChild(opt);
    }
    select.value = this.selectedLayerId;
    select.addEventListener('change', () => {
      this.selectedLayerId = select.value;
      this.syncLayerSliders();
    });
    selRow.append(selLbl, select);
    layerSec.appendChild(selRow);

    this.createCheckbox(layerSec, '镜像同步左右件', this.mirrorPairs, (checked) => {
      this.mirrorPairs = checked;
    });

    const cur = this.rig.config.layers[this.selectedLayerId];
    const sx = this.createSlider(layerSec, 'X 坐标', -1200, 3840, 1, cur.x, (v) => `${Math.round(v)}`, (v) => {
      this.rig.config.layers[this.selectedLayerId].x = v;
      this.rig.syncLayerTransform(this.selectedLayerId);
      this.mirrorPartnerTransform(this.selectedLayerId);
    });
    const sy = this.createSlider(layerSec, 'Y 坐标', -1000, 2400, 1, cur.y, (v) => `${Math.round(v)}`, (v) => {
      this.rig.config.layers[this.selectedLayerId].y = v;
      this.rig.syncLayerTransform(this.selectedLayerId);
      this.mirrorPartnerTransform(this.selectedLayerId);
    });
    const ss = this.createSlider(layerSec, '等比缩放', 0.2, 2.5, 0.005, cur.scale, (v) => v.toFixed(3), (v) => {
      const layer = this.rig.config.layers[this.selectedLayerId];
      const ratio = v / Math.max(1e-4, layer.scale);
      layer.scale = v;
      if (layer.scaleX !== undefined) {
        layer.scaleX = Number((layer.scaleX * ratio).toFixed(4));
      }
      if (layer.scaleY !== undefined) {
        layer.scaleY = Number((layer.scaleY * ratio).toFixed(4));
      }
      this.rig.syncLayerTransform(this.selectedLayerId);
      this.mirrorPartnerTransform(this.selectedLayerId);
      this.syncLayerSliders();
    });
    const ssx = this.createSlider(
      layerSec,
      'X 缩放',
      0.2,
      2.5,
      0.005,
      cur.scaleX ?? cur.scale,
      (v) => v.toFixed(3),
      (v) => {
        const layer = this.rig.config.layers[this.selectedLayerId];
        const syVal = layer.scaleY ?? layer.scale;
        layer.scaleX = Number(v.toFixed(4));
        if (layer.scaleY === undefined) {
          layer.scaleY = Number(syVal.toFixed(4));
        }
        layer.scale = Number(((layer.scaleX + layer.scaleY) * 0.5).toFixed(4));
        this.rig.syncLayerTransform(this.selectedLayerId);
        this.mirrorPartnerTransform(this.selectedLayerId);
        this.syncLayerSliders();
      },
    );
    const ssy = this.createSlider(
      layerSec,
      'Y 缩放',
      0.2,
      2.5,
      0.005,
      cur.scaleY ?? cur.scale,
      (v) => v.toFixed(3),
      (v) => {
        const layer = this.rig.config.layers[this.selectedLayerId];
        const sxVal = layer.scaleX ?? layer.scale;
        layer.scaleY = Number(v.toFixed(4));
        if (layer.scaleX === undefined) {
          layer.scaleX = Number(sxVal.toFixed(4));
        }
        layer.scale = Number(((layer.scaleX + layer.scaleY) * 0.5).toFixed(4));
        this.rig.syncLayerTransform(this.selectedLayerId);
        this.mirrorPartnerTransform(this.selectedLayerId);
        this.syncLayerSliders();
      },
    );
    this.layerXInput = sx.input;
    this.layerYInput = sy.input;
    this.layerScaleInput = ss.input;
    this.layerScaleXInput = ssx.input;
    this.layerScaleYInput = ssy.input;
    this.layerXNum = sx.numInput;
    this.layerYNum = sy.numInput;
    this.layerScaleNum = ss.numInput;
    this.layerScaleXNum = ssx.numInput;
    this.layerScaleYNum = ssy.numInput;

    // 3. Physics tuning
    const physSec = this.createSection('物理与视线参数');
    this.createSlider(physSec, '弹簧刚度', 0.3, 2.5, 0.05, this.tuning.stiffnessScale, (v) => v.toFixed(2), (v) => {
      this.tuning.stiffnessScale = v;
    });
    this.createSlider(physSec, '阻尼系数', 0.3, 2.5, 0.05, this.tuning.dampingScale, (v) => v.toFixed(2), (v) => {
      this.tuning.dampingScale = v;
    });
    this.createSlider(physSec, '微风强度', 0, 3.0, 0.05, this.tuning.windScale, (v) => v.toFixed(2), (v) => {
      this.tuning.windScale = v;
    });
    this.createSlider(physSec, '摇尾速度', 0.2, 2.5, 0.05, this.tuning.tailSpeedScale, (v) => v.toFixed(2), (v) => {
      this.tuning.tailSpeedScale = v;
    });
    this.createSlider(physSec, '视线跟随', 0, 1.8, 0.05, this.tuning.gazeStrength, (v) => v.toFixed(2), (v) => {
      this.tuning.gazeStrength = v;
    });

    // 4. Screen scale & bottom blue bar
    const barSec = this.createSection('画面与边缘栏');
    const ms = this.createSlider(
      barSec,
      '角色整体缩放',
      0.6,
      1.6,
      0.01,
      this.rig.config.modelScale ?? 1.0,
      (v) => v.toFixed(2),
      (v) => {
        this.rig.config.modelScale = v;
        this.rig.resize(window.innerWidth, window.innerHeight);
      },
    );
    this.modelScaleInput = ms.input;
    this.modelScaleNum = ms.numInput;
    const colorRow = document.createElement('div');
    colorRow.className = 'debug-row';
    const colorLbl = document.createElement('label');
    colorLbl.textContent = '边缘颜色';
    const colorInput = document.createElement('input');
    colorInput.type = 'color';
    colorInput.value = this.rig.config.bottomBar.color;
    colorInput.addEventListener('input', () => {
      this.rig.config.bottomBar.color = colorInput.value;
      this.rig.redrawBottomBar();
    });
    colorRow.append(colorLbl, colorInput);
    barSec.appendChild(colorRow);

    this.createSlider(
      barSec,
      '边缘高度',
      0.04,
      0.18,
      0.002,
      this.rig.config.bottomBar.heightRatio,
      (v) => v.toFixed(3),
      (v) => {
        this.rig.config.bottomBar.heightRatio = v;
        this.rig.resize(window.innerWidth, window.innerHeight);
      },
    );
  }
}
