import { MODELS, type InferenceResult, type ModelId } from '../types';
import { computeImageMetrics } from './imageMetrics';

const weightBytesCache = new Map<ModelId, ArrayBuffer>();
const workerLoadedModels = new Set<ModelId>();

let sharedWorker: Worker | null = null;
let nextRequestId = 1;

function getWorker(): Worker {
  if (!sharedWorker) {
    sharedWorker = new Worker(new URL('../workers/srcnnWorker.ts', import.meta.url), {
      type: 'module',
    });
  }
  return sharedWorker;
}

async function fetchWeights(modelId: ModelId): Promise<ArrayBuffer> {
  const cached = weightBytesCache.get(modelId);
  if (cached) return cached;

  const res = await fetch(MODELS[modelId].weightsUrl);
  if (!res.ok) {
    throw new Error(`Failed to fetch weights for ${MODELS[modelId].label} (${res.status})`);
  }
  const buf = await res.arrayBuffer();
  weightBytesCache.set(modelId, buf);
  return buf;
}

export async function runModelInference(params: {
  modelId: ModelId;
  inputRgba: Uint8ClampedArray;
  width: number;
  height: number;
  hrRgba?: Uint8ClampedArray | null;
  onProgress?: (ratio: number) => void;
}): Promise<InferenceResult> {
  const { modelId, inputRgba, width, height, hrRgba, onProgress } = params;
  const meta = MODELS[modelId];
  const worker = getWorker();
  const id = nextRequestId++;

  // Send a copy of the weights only the first time this worker sees this model
  let weightsBuffer: ArrayBuffer;
  if (workerLoadedModels.has(modelId)) {
    weightsBuffer = new ArrayBuffer(0);
  } else {
    const raw = await fetchWeights(modelId);
    weightsBuffer = raw.slice(0);
    workerLoadedModels.add(modelId);
  }

  const inputCopy = new Uint8ClampedArray(inputRgba);

  const workerResult = await new Promise<{
    elapsedMs: number;
    enhancedRgba: Uint8ClampedArray;
    residualRgba: Uint8ClampedArray;
    meanAbsResidual: number;
    maxAbsResidual: number;
  }>((resolve, reject) => {
    const handleMessage = (event: MessageEvent) => {
      const msg = event.data;
      if (!msg || msg.id !== id) return;
      if (msg.type === 'progress') {
        onProgress?.(msg.progress);
      } else if (msg.type === 'done') {
        worker.removeEventListener('message', handleMessage);
        worker.removeEventListener('error', handleError);
        resolve({
          elapsedMs: msg.elapsedMs,
          enhancedRgba: msg.enhancedRgba,
          residualRgba: msg.residualRgba,
          meanAbsResidual: msg.meanAbsResidual,
          maxAbsResidual: msg.maxAbsResidual,
        });
      } else if (msg.type === 'error') {
        worker.removeEventListener('message', handleMessage);
        worker.removeEventListener('error', handleError);
        reject(new Error(msg.error || 'Inference failed'));
      }
    };

    const handleError = (err: ErrorEvent) => {
      worker.removeEventListener('message', handleMessage);
      worker.removeEventListener('error', handleError);
      reject(new Error(err.message || 'Worker error'));
    };

    worker.addEventListener('message', handleMessage);
    worker.addEventListener('error', handleError);

    worker.postMessage(
      {
        id,
        modelId,
        weightsBuffer,
        isResidual: meta.isResidual,
        width,
        height,
        inputRgba: inputCopy,
      },
      [weightsBuffer, inputCopy.buffer]
    );
  });

  const metricsVsInput = computeImageMetrics(
    inputRgba,
    workerResult.enhancedRgba,
    width,
    height
  );

  const metricsVsHr =
    hrRgba && hrRgba.length === inputRgba.length
      ? computeImageMetrics(hrRgba, workerResult.enhancedRgba, width, height)
      : null;

  return {
    modelId,
    width,
    height,
    elapsedMs: workerResult.elapsedMs,
    enhancedRgba: workerResult.enhancedRgba,
    residualRgba: workerResult.residualRgba,
    meanAbsResidual: workerResult.meanAbsResidual,
    maxAbsResidual: workerResult.maxAbsResidual,
    metricsVsInput,
    metricsVsHr,
  };
}
