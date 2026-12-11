export type PinEdge = 'top' | 'bottom';

export interface RigidRegionConfig {
  u0: number;
  v0: number;
  u1: number;
  v1: number;
  sway?: number;
  feather?: number;
}

export interface SpringConfig {
  cols: number;
  rows: number;
  pin: PinEdge;
  stiffness: number;
  damping: number;
  maxOffset: number;
  wind: number;
  rigidRegion?: RigidRegionConfig;
}

export interface LayerConfig {
  id: string;
  file: string;
  width: number;
  height: number;
  x: number;
  y: number;
  scale: number;
  scaleX?: number;
  scaleY?: number;
  anchor: [number, number];
  parallax: [number, number];
  spring?: SpringConfig;
}

export interface BottomBarConfig {
  color: string;
  heightRatio: number;
}

export interface EyeBoundsConfig {
  maxOffsetX: number;
  maxOffsetY: number;
}

export interface HeadpatZoneConfig {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface RigConfig {
  modelName: string;
  designWidth: number;
  designHeight: number;
  modelScale: number;
  ledgeY: number;
  headCenter: [number, number];
  bottomBar: BottomBarConfig;
  eyeBounds: EyeBoundsConfig;
  headpatZone: HeadpatZoneConfig;
  layers: Record<string, LayerConfig>;
}

export interface RuntimeTuning {
  stiffnessScale: number;
  dampingScale: number;
  windScale: number;
  tailSpeedScale: number;
  gazeStrength: number;
  showDebugOverlay: boolean;
  showRefOverlay: boolean;
  refOverlayAlpha: number;
  freezePose: boolean;
}

export type ExpressionMode = 'open' | 'blink' | 'happy';
