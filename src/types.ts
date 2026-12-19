export type ModelId = 'srcnn' | 'finetuned_srcnn' | 'residual_srcnn';

export type ComparisonMethod = 'bicubic' | ModelId;

export interface ModelMeta {
  id: ModelId;
  label: string;
  shortLabel: string;
  weightsUrl: string;
  outputDir: string;
  architecture: string;
  epochsLabel: string;
  isResidual: boolean;
  description: string;
  avgPsnr: number;
  avgSsim: number;
  color: string;
}

export const MODELS: Record<ModelId, ModelMeta> = {
  srcnn: {
    id: 'srcnn',
    label: 'Basic SRCNN',
    shortLabel: 'SRCNN',
    weightsUrl: '/weights/srcnn.bin',
    outputDir: '/outputs/srcnn',
    architecture: 'Conv(3→64, 9×9) · Conv(64→32, 1×1) · Conv(32→3, 5×5)',
    epochsLabel: '20 epochs',
    isResidual: false,
    description:
      'Three-layer convolutional network trained directly to reconstruct HR RGB pixels from LR inputs using MSE loss.',
    avgPsnr: 23.34510440826416,
    avgSsim: 0.5973882347345352,
    color: '#64748b',
  },
  finetuned_srcnn: {
    id: 'finetuned_srcnn',
    label: 'Fine-tuned SRCNN',
    shortLabel: 'Fine-tuned',
    weightsUrl: '/weights/finetuned_srcnn.bin',
    outputDir: '/outputs/finetuned_srcnn',
    architecture: 'Basic SRCNN checkpoint continued with Adam (lr=1e-4)',
    epochsLabel: '20 + 30 epochs',
    isResidual: false,
    description:
      'Initialized from the best Basic SRCNN checkpoint and trained for 30 additional epochs, selecting weights by lowest validation MSE.',
    avgPsnr: 23.668775749206542,
    avgSsim: 0.6139841556549073,
    color: '#0284c7',
  },
  residual_srcnn: {
    id: 'residual_srcnn',
    label: 'Residual SRCNN',
    shortLabel: 'Residual',
    weightsUrl: '/weights/residual_srcnn.bin',
    outputDir: '/outputs/residual_srcnn',
    architecture: 'Output = Input + F(Input), zero-initialized final conv3 layer',
    epochsLabel: '20 epochs',
    isResidual: true,
    description:
      'Global residual learning adds the predicted correction map directly to the input image, stabilizing gradients and achieving the best PSNR and SSIM.',
    avgPsnr: 23.92692928314209,
    avgSsim: 0.6302206575870514,
    color: '#2563eb',
  },
};

export const MODEL_LIST: ModelMeta[] = [
  MODELS.srcnn,
  MODELS.finetuned_srcnn,
  MODELS.residual_srcnn,
];

export const BASELINE_METRICS = {
  label: 'Provided LR Baseline',
  shortLabel: 'Provided LR',
  avgPsnr: 23.132992362976076,
  avgSsim: 0.592673522233963,
  color: '#94a3b8',
};

export interface SplitData {
  seed: number;
  train: string[];
  validation: string[];
}

export interface TrainingHistoryPoint {
  epoch: number;
  train_loss: number;
  validation_loss: number;
  validation_psnr?: number;
}

export interface FinalComparisonEntry {
  PSNR: number;
  SSIM: number;
}

export type FinalComparisonMap = Record<string, FinalComparisonEntry>;

export interface ImageMetrics {
  psnr: number;
  ssim: number;
  mse: number;
}

export interface InferenceResult {
  modelId: ModelId;
  width: number;
  height: number;
  elapsedMs: number;
  enhancedRgba: Uint8ClampedArray;
  residualRgba: Uint8ClampedArray;
  meanAbsResidual: number;
  maxAbsResidual: number;
  metricsVsInput: ImageMetrics;
  metricsVsHr: ImageMetrics | null;
}

export type ActiveTab = 'enhancer' | 'validation' | 'benchmarks' | 'architecture' | 'report';
