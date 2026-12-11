import { Application, Assets, Container, Graphics, Sprite, Texture } from 'pixi.js';
import { SpringMesh } from './SpringMesh';
import type { ExpressionMode, LayerConfig, RigConfig } from './types';

export interface DisplayNodeRef {
  config: LayerConfig;
  node: Container;
  inHead: boolean;
}

export class ModelRig {
  public readonly config: RigConfig;
  public readonly initialConfigSnapshot: string;

  public readonly backGroup = new Container();
  public readonly headBackGroup = new Container();
  public readonly headGroup = new Container();
  public readonly openEyesGroup = new Container();
  public readonly bottomBar = new Graphics();
  public readonly frontGroup = new Container();
  public readonly fxLayer = new Container();
  public readonly debugOverlay = new Graphics();
  public refOverlay: Sprite | null = null;

  public readonly sprites = new Map<string, Sprite>();
  public readonly springs = new Map<string, SpringMesh>();
  public readonly nodes = new Map<string, DisplayNodeRef>();

  private screenW = 1280;
  private screenH = 720;
  private currentScale = 1;
  private expression: ExpressionMode = 'open';

  private constructor(
    config: RigConfig,
    textures: Map<string, Texture>,
    refTexture: Texture | null,
  ) {
    this.config = config;
    this.initialConfigSnapshot = JSON.stringify(config);
    this.buildScene(textures, refTexture);
  }

  public static async load(app: Application, basePath = '/models/gemini'): Promise<ModelRig> {
    const resp = await fetch(`${basePath}/rig.json`);
    if (!resp.ok) {
      throw new Error(`Failed to load rig.json (${resp.status})`);
    }
    const config = (await resp.json()) as RigConfig;

    const entries = Object.values(config.layers);
    const urls = entries.map((layer) => `${basePath}/${layer.file}`);
    const loaded = await Assets.load<Texture>(urls);

    const textures = new Map<string, Texture>();
    for (const layer of entries) {
      const tex = loaded[`${basePath}/${layer.file}`];
      if (!tex) {
        throw new Error(`Missing loaded texture for layer: ${layer.id}`);
      }
      textures.set(layer.id, tex);
    }

    let refTexture: Texture | null = null;
    try {
      refTexture = await Assets.load<Texture>(`${basePath}/bust_ref.png`);
    } catch {
      refTexture = null;
    }

    const rig = new ModelRig(config, textures, refTexture);
    app.stage.addChild(rig.backGroup);
    app.stage.addChild(rig.bottomBar);
    app.stage.addChild(rig.frontGroup);
    rig.resize(app.screen.width, app.screen.height);
    return rig;
  }

  private createSprite(layer: LayerConfig, tex: Texture, inHead: boolean): Sprite {
    const sprite = new Sprite(tex);
    sprite.anchor.set(layer.anchor[0], layer.anchor[1]);
    sprite.position.set(layer.x, layer.y);
    sprite.scale.set(layer.scaleX ?? layer.scale, layer.scaleY ?? layer.scale);
    this.sprites.set(layer.id, sprite);
    this.nodes.set(layer.id, { config: layer, node: sprite, inHead });
    return sprite;
  }

  private createSpring(layer: LayerConfig, tex: Texture, inHead: boolean): Container {
    const mesh = new SpringMesh(tex, layer);
    this.springs.set(layer.id, mesh);
    this.nodes.set(layer.id, { config: layer, node: mesh.plane, inHead });
    return mesh.plane;
  }

  private buildScene(textures: Map<string, Texture>, refTexture: Texture | null): void {
    const getLayer = (id: string): [LayerConfig, Texture] => {
      const cfg = this.config.layers[id];
      const tex = textures.get(id);
      if (!cfg || !tex) {
        throw new Error(`Missing layer or texture: ${id}`);
      }
      return [cfg, tex];
    };

    // 1. Back group: floating stars, cat tail, back hair, headBackGroup (side hair behind body), body, headGroup
    for (const id of ['floating_star_l', 'floating_star_r']) {
      const [cfg, tex] = getLayer(id);
      this.backGroup.addChild(this.createSprite(cfg, tex, false));
    }

    for (const id of ['cat_tail', 'back_hair_l', 'back_hair_r']) {
      const [cfg, tex] = getLayer(id);
      this.backGroup.addChild(this.createSpring(cfg, tex, false));
    }

    this.headBackGroup.position.set(this.config.headCenter[0], this.config.headCenter[1]);
    this.backGroup.addChild(this.headBackGroup);
    for (const id of ['side_hair_l', 'side_hair_r']) {
      const [cfg, tex] = getLayer(id);
      this.headBackGroup.addChild(this.createSpring(cfg, tex, true));
    }

    {
      const [cfg, tex] = getLayer('body');
      this.backGroup.addChild(this.createSprite(cfg, tex, false));
    }

    this.headGroup.position.set(this.config.headCenter[0], this.config.headCenter[1]);
    this.backGroup.addChild(this.headGroup);

    // 2. Inside headGroup
    {
      const [cfg, tex] = getLayer('face_base');
      this.headGroup.addChild(this.createSprite(cfg, tex, true));
    }
    {
      const [cfg, tex] = getLayer('blush');
      const blush = this.createSprite(cfg, tex, true);
      blush.alpha = 0;
      this.headGroup.addChild(blush);
    }

    // Eyes: sclera background + masked irises + hollow lash frame
    this.headGroup.addChild(this.openEyesGroup);
    for (const side of ['l', 'r'] as const) {
      const [scleraCfg, scleraTex] = getLayer(`eye_${side}_sclera`);
      const [irisCfg, irisTex] = getLayer(`eye_${side}_iris`);

      const sclera = this.createSprite(scleraCfg, scleraTex, true);
      const maskSprite = new Sprite(scleraTex);
      maskSprite.anchor.set(scleraCfg.anchor[0], scleraCfg.anchor[1]);
      maskSprite.position.set(scleraCfg.x, scleraCfg.y);
      maskSprite.scale.set(scleraCfg.scaleX ?? scleraCfg.scale, scleraCfg.scaleY ?? scleraCfg.scale);

      const iris = this.createSprite(irisCfg, irisTex, true);
      iris.setMask({ mask: maskSprite, channel: 'alpha' });

      this.openEyesGroup.addChild(sclera);
      this.openEyesGroup.addChild(maskSprite);
      this.openEyesGroup.addChild(iris);
      this.sprites.set(`eye_${side}_mask`, maskSprite);
    }

    {
      const [cfg, tex] = getLayer('eyes_open_frame');
      this.openEyesGroup.addChild(this.createSprite(cfg, tex, true));
    }
    {
      const [cfg, tex] = getLayer('eyes_closed');
      const sp = this.createSprite(cfg, tex, true);
      sp.visible = false;
      this.headGroup.addChild(sp);
    }
    {
      const [cfg, tex] = getLayer('eyes_happy');
      const sp = this.createSprite(cfg, tex, true);
      sp.visible = false;
      this.headGroup.addChild(sp);
    }

    {
      const [cfg, tex] = getLayer('mouth_default');
      this.headGroup.addChild(this.createSprite(cfg, tex, true));
    }
    {
      const [cfg, tex] = getLayer('mouth_happy');
      const sp = this.createSprite(cfg, tex, true);
      sp.visible = false;
      this.headGroup.addChild(sp);
    }

    for (const id of ['front_side_hair_l', 'front_side_hair_r', 'ear_l', 'ear_r', 'front_hair', 'ahoge']) {
      if (!this.config.layers[id]) continue;
      const [cfg, tex] = getLayer(id);
      this.headGroup.addChild(this.createSpring(cfg, tex, true));
    }

    // 3. Front group (above blue bottomBar): gripping hands, fx particles, debug overlay
    for (const id of ['hand_l', 'hand_r']) {
      const [cfg, tex] = getLayer(id);
      this.frontGroup.addChild(this.createSprite(cfg, tex, false));
    }
    this.frontGroup.addChild(this.fxLayer);
    if (refTexture) {
      this.refOverlay = new Sprite(refTexture);
      this.refOverlay.width = this.config.designWidth;
      this.refOverlay.height = this.config.designHeight;
      this.refOverlay.position.set(-16, 0);
      this.refOverlay.alpha = 0.4;
      this.refOverlay.visible = false;
      this.refOverlay.eventMode = 'none';
      this.frontGroup.addChild(this.refOverlay);
    }
    this.frontGroup.addChild(this.debugOverlay);
  }

  public resize(screenW: number, screenH: number): void {
    this.screenW = screenW;
    this.screenH = screenH;

    const fitScale = Math.min(screenW / this.config.designWidth, screenH / this.config.designHeight);
    const scale = fitScale * (this.config.modelScale ?? 1.0);
    this.currentScale = scale;

    const ledgeScreenY = screenH * (1 - this.config.bottomBar.heightRatio);
    const originX = screenW * 0.5 - this.config.designWidth * 0.5 * scale;
    const originY = ledgeScreenY - this.config.ledgeY * scale;

    this.backGroup.scale.set(scale);
    this.backGroup.position.set(originX, originY);

    this.frontGroup.scale.set(scale);
    this.frontGroup.position.set(originX, originY);

    this.redrawBottomBar();
  }

  public redrawBottomBar(): void {
    const ledgeScreenY = this.screenH * (1 - this.config.bottomBar.heightRatio);
    const barH = Math.max(0, this.screenH - ledgeScreenY + 2);
    const colorNum = parseInt(this.config.bottomBar.color.replace('#', ''), 16) || 0xdde1e6;

    this.bottomBar.clear();
    this.bottomBar.rect(0, ledgeScreenY, this.screenW, barH);
    this.bottomBar.fill(colorNum);
    // Subtle top edge highlight for visual crispness
    this.bottomBar.rect(0, ledgeScreenY, this.screenW, 2);
    this.bottomBar.fill({ color: 0x000000, alpha: 0.08 });
  }

  public setExpression(mode: ExpressionMode): void {
    if (this.expression === mode) return;
    this.expression = mode;

    this.openEyesGroup.visible = mode === 'open';
    const eyesClosed = this.sprites.get('eyes_closed');
    const eyesHappy = this.sprites.get('eyes_happy');
    const mouthDefault = this.sprites.get('mouth_default');
    const mouthHappy = this.sprites.get('mouth_happy');

    if (eyesClosed) eyesClosed.visible = mode === 'blink';
    if (eyesHappy) eyesHappy.visible = mode === 'happy';
    if (mouthDefault) mouthDefault.visible = mode !== 'happy';
    if (mouthHappy) mouthHappy.visible = mode === 'happy';
  }

  public setBlushAlpha(alpha: number): void {
    const blush = this.sprites.get('blush');
    if (blush) {
      blush.alpha = Math.max(0, Math.min(1, alpha));
    }
  }

  public screenToDesign(sx: number, sy: number): { x: number; y: number } {
    return {
      x: (sx - this.backGroup.x) / this.currentScale,
      y: (sy - this.backGroup.y) / this.currentScale,
    };
  }

  public designToScreen(dx: number, dy: number): { x: number; y: number } {
    return {
      x: this.backGroup.x + dx * this.currentScale,
      y: this.backGroup.y + dy * this.currentScale,
    };
  }

  public syncLayerTransform(id: string): void {
    const ref = this.nodes.get(id);
    if (!ref) return;
    const spring = this.springs.get(id);
    if (spring) {
      spring.syncBaseTransform();
    } else {
      ref.node.position.set(ref.config.x, ref.config.y);
      ref.node.scale.set(ref.config.scaleX ?? ref.config.scale, ref.config.scaleY ?? ref.config.scale);
    }

    if (id === 'eye_l_sclera' || id === 'eye_r_sclera') {
      const side = id === 'eye_l_sclera' ? 'l' : 'r';
      const mask = this.sprites.get(`eye_${side}_mask`);
      if (mask) {
        mask.position.set(ref.config.x, ref.config.y);
        mask.scale.set(ref.config.scaleX ?? ref.config.scale, ref.config.scaleY ?? ref.config.scale);
      }
    }
  }

  public setRefOverlay(visible: boolean, alpha: number): void {
    if (!this.refOverlay) return;
    this.refOverlay.visible = visible;
    this.refOverlay.alpha = Math.max(0, Math.min(1, alpha));
  }

  public resetPoseToRest(): void {
    this.headBackGroup.position.set(this.config.headCenter[0], this.config.headCenter[1]);
    this.headBackGroup.rotation = 0;
    this.headGroup.position.set(this.config.headCenter[0], this.config.headCenter[1]);
    this.headGroup.rotation = 0;
    for (const id of this.nodes.keys()) {
      this.syncLayerTransform(id);
    }
    for (const sid of ['floating_star_l', 'floating_star_r']) {
      const star = this.sprites.get(sid);
      if (star) star.rotation = 0;
    }
    for (const spring of this.springs.values()) {
      spring.reset();
    }
    this.setExpression('open');
    this.setBlushAlpha(0);
  }

  public redrawDebugOverlay(visible: boolean, patLevel: number): void {
    this.debugOverlay.clear();
    if (!visible) return;

    const hz = this.config.headpatZone;
    this.debugOverlay.rect(hz.x, hz.y, hz.width, hz.height);
    this.debugOverlay.stroke({
      width: 4,
      color: patLevel > 0.35 ? 0xff4f9a : 0x6b72f0,
      alpha: 0.85,
    });
    this.debugOverlay.fill({
      color: patLevel > 0.35 ? 0xff4f9a : 0x6b72f0,
      alpha: 0.08 + patLevel * 0.12,
    });

    const [hx, hy] = this.config.headCenter;
    this.debugOverlay.moveTo(hx - 40, hy).lineTo(hx + 40, hy);
    this.debugOverlay.moveTo(hx, hy - 40).lineTo(hx, hy + 40);
    this.debugOverlay.stroke({ width: 3, color: 0x00a2e8, alpha: 0.9 });
  }
}
