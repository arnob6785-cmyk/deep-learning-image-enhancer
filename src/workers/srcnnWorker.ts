/// <reference lib="webworker" />

interface LayerWeights {
  conv1W: Float32Array; // [64, 3, 9, 9]
  conv1B: Float32Array; // [64]
  conv2W: Float32Array; // [32, 64]
  conv2B: Float32Array; // [32]
  conv3W: Float32Array; // [3, 32, 5, 5]
  conv3B: Float32Array; // [3]
}

interface InferRequest {
  id: number;
  modelId: string;
  weightsBuffer: ArrayBuffer;
  isResidual: boolean;
  width: number;
  height: number;
  inputRgba: Uint8ClampedArray;
}

const TOTAL_FLOATS = 64 * 3 * 9 * 9 + 64 + 32 * 64 + 32 + 3 * 32 * 5 * 5 + 3; // 20099

function parseWeights(buffer: ArrayBuffer): LayerWeights {
  const arr = new Float32Array(buffer);
  if (arr.length !== TOTAL_FLOATS) {
    throw new Error(`Unexpected weight count: got ${arr.length}, expected ${TOTAL_FLOATS}`);
  }
  let off = 0;
  const take = (len: number) => {
    const view = arr.subarray(off, off + len);
    off += len;
    return view;
  };
  return {
    conv1W: take(64 * 3 * 9 * 9),
    conv1B: take(64),
    conv2W: take(32 * 64),
    conv2B: take(32),
    conv3W: take(3 * 32 * 5 * 5),
    conv3B: take(3),
  };
}

function runSrcnnTiled(
  weights: LayerWeights,
  inputRgba: Uint8ClampedArray,
  width: number,
  height: number,
  isResidual: boolean,
  onProgress: (ratio: number) => void
): {
  enhancedRgba: Uint8ClampedArray;
  residualRgba: Uint8ClampedArray;
  meanAbsResidual: number;
  maxAbsResidual: number;
} {
  const { conv1W, conv1B, conv2W, conv2B, conv3W, conv3B } = weights;

  // Convert input RGBA [H, W, 4] -> normalized CHW planes [3, H, W]
  const planeSize = width * height;
  const inp = new Float32Array(3 * planeSize);
  for (let i = 0; i < planeSize; i++) {
    const base = i * 4;
    inp[i] = inputRgba[base] / 255;
    inp[planeSize + i] = inputRgba[base + 1] / 255;
    inp[planeSize * 2 + i] = inputRgba[base + 2] / 255;
  }

  // Output float RGB planes [3, H, W]
  const out = new Float32Array(3 * planeSize);

  // Tile size balances cache locality and progress updates
  const TILE_H = 24;
  const PAD1 = 4; // 9x9 kernel
  const PAD3 = 2; // 5x5 kernel

  // Pre-allocate max tile intermediate buffers (h2 is [32, extH, width])
  // We stream h1 directly per-pixel into h2, saving a huge buffer & keeping L1 cache hot!
  const maxExtH = TILE_H + 2 * PAD3;
  const h2Tile = new Float32Array(32 * maxExtH * width);
  const h1Vec = new Float32Array(64);

  const numTiles = Math.ceil(height / TILE_H);
  let tileIdx = 0;

  for (let yStart = 0; yStart < height; yStart += TILE_H) {
    const yEnd = Math.min(height, yStart + TILE_H);
    const outTileH = yEnd - yStart;

    // conv3 needs h2 for [y0Ext, y1Ext) clamped to [0, height)
    const y0Ext = Math.max(0, yStart - PAD3);
    const y1Ext = Math.min(height, yEnd + PAD3);
    const extH = y1Ext - y0Ext;
    const extPlane = extH * width;

    // Step 1 + 2 fused per pixel: conv1 (9x9 + ReLU) -> conv2 (1x1 + ReLU)
    for (let y = y0Ext; y < y1Ext; y++) {
      const localY = y - y0Ext;
      const kyStart = Math.max(0, PAD1 - y);
      const kyEnd = Math.min(9, height - y + PAD1);

      for (let x = 0; x < width; x++) {
        const kxStart = Math.max(0, PAD1 - x);
        const kxEnd = Math.min(9, width - x + PAD1);

        // Compute 64 conv1 activations + ReLU for pixel (y, x)
        if (kyStart === 0 && kyEnd === 9 && kxStart === 0 && kxEnd === 9) {
          // Fast interior path (no bounds checks)
          for (let oc = 0; oc < 64; oc++) {
            let sum = conv1B[oc];
            const wBase = oc * 243;
            for (let ic = 0; ic < 3; ic++) {
              const inpC = ic * planeSize;
              const wC = wBase + ic * 81;
              for (let ky = 0; ky < 9; ky++) {
                const rowOff = inpC + (y + ky - PAD1) * width + (x - PAD1);
                const wRow = wC + ky * 9;
                sum +=
                  conv1W[wRow] * inp[rowOff] +
                  conv1W[wRow + 1] * inp[rowOff + 1] +
                  conv1W[wRow + 2] * inp[rowOff + 2] +
                  conv1W[wRow + 3] * inp[rowOff + 3] +
                  conv1W[wRow + 4] * inp[rowOff + 4] +
                  conv1W[wRow + 5] * inp[rowOff + 5] +
                  conv1W[wRow + 6] * inp[rowOff + 6] +
                  conv1W[wRow + 7] * inp[rowOff + 7] +
                  conv1W[wRow + 8] * inp[rowOff + 8];
              }
            }
            h1Vec[oc] = sum > 0 ? sum : 0;
          }
        } else {
          // Border path with zero padding
          for (let oc = 0; oc < 64; oc++) {
            let sum = conv1B[oc];
            const wBase = oc * 243;
            for (let ic = 0; ic < 3; ic++) {
              const inpC = ic * planeSize;
              const wC = wBase + ic * 81;
              for (let ky = kyStart; ky < kyEnd; ky++) {
                const rowOff = inpC + (y + ky - PAD1) * width + (x - PAD1);
                const wRow = wC + ky * 9;
                for (let kx = kxStart; kx < kxEnd; kx++) {
                  sum += conv1W[wRow + kx] * inp[rowOff + kx];
                }
              }
            }
            h1Vec[oc] = sum > 0 ? sum : 0;
          }
        }

        // Compute 32 conv2 activations + ReLU and store in h2Tile [32, extH, width]
        const pxOffset = localY * width + x;
        for (let oc = 0; oc < 32; oc++) {
          let sum = conv2B[oc];
          const wRow = oc * 64;
          for (let ic = 0; ic < 64; ic += 8) {
            sum +=
              conv2W[wRow + ic] * h1Vec[ic] +
              conv2W[wRow + ic + 1] * h1Vec[ic + 1] +
              conv2W[wRow + ic + 2] * h1Vec[ic + 2] +
              conv2W[wRow + ic + 3] * h1Vec[ic + 3] +
              conv2W[wRow + ic + 4] * h1Vec[ic + 4] +
              conv2W[wRow + ic + 5] * h1Vec[ic + 5] +
              conv2W[wRow + ic + 6] * h1Vec[ic + 6] +
              conv2W[wRow + ic + 7] * h1Vec[ic + 7];
          }
          h2Tile[oc * extPlane + pxOffset] = sum > 0 ? sum : 0;
        }
      }
    }

    // Step 3: conv3 (5x5, pad=2) producing exact rows [yStart, yEnd)
    for (let dy = 0; dy < outTileH; dy++) {
      const y = yStart + dy;
      const localCenterY = y - y0Ext;

      for (let x = 0; x < width; x++) {
        const outIdx = y * width + x;

        for (let oc = 0; oc < 3; oc++) {
          let sum = conv3B[oc];
          const wBase = oc * 800; // 32 * 25

          for (let ic = 0; ic < 32; ic++) {
            const h2Base = ic * extPlane;
            const wC = wBase + ic * 25;

            for (let ky = 0; ky < 5; ky++) {
              const sy = y + ky - PAD3;
              if (sy < 0 || sy >= height) continue;
              const hRow = h2Base + (localCenterY + ky - PAD3) * width + (x - PAD3);
              const wRow = wC + ky * 5;

              if (x >= 2 && x < width - 2) {
                sum +=
                  conv3W[wRow] * h2Tile[hRow] +
                  conv3W[wRow + 1] * h2Tile[hRow + 1] +
                  conv3W[wRow + 2] * h2Tile[hRow + 2] +
                  conv3W[wRow + 3] * h2Tile[hRow + 3] +
                  conv3W[wRow + 4] * h2Tile[hRow + 4];
              } else {
                for (let kx = 0; kx < 5; kx++) {
                  const sx = x + kx - PAD3;
                  if (sx < 0 || sx >= width) continue;
                  sum += conv3W[wRow + kx] * h2Tile[hRow + kx];
                }
              }
            }
          }

          out[oc * planeSize + outIdx] = sum;
        }
      }
    }

    tileIdx++;
    onProgress(tileIdx / numTiles);
  }

  // Combine (if residual), clamp to [0, 1], build enhanced + amplified residual visualization
  const enhancedRgba = new Uint8ClampedArray(planeSize * 4);
  const residualRgba = new Uint8ClampedArray(planeSize * 4);
  let sumAbsRes = 0;
  let maxAbsRes = 0;

  for (let i = 0; i < planeSize; i++) {
    const base = i * 4;
    for (let ch = 0; ch < 3; ch++) {
      const orig = inp[ch * planeSize + i];
      const pred = out[ch * planeSize + i];
      const val = isResidual ? orig + pred : pred;
      const clamped = val < 0 ? 0 : val > 1 ? 1 : val;
      enhancedRgba[base + ch] = Math.min(255, Math.max(0, Math.floor(clamped * 255)));

      const diff = clamped - orig;
      const absDiff = Math.abs(diff);
      sumAbsRes += absDiff;
      if (absDiff > maxAbsRes) maxAbsRes = absDiff;

      // Signed residual map centered at mid-gray (128), amplified 8x for visibility
      const vis = 128 + diff * 255 * 8;
      residualRgba[base + ch] = Math.min(255, Math.max(0, Math.round(vis)));
    }
    enhancedRgba[base + 3] = 255;
    residualRgba[base + 3] = 255;
  }

  return {
    enhancedRgba,
    residualRgba,
    meanAbsResidual: sumAbsRes / (planeSize * 3),
    maxAbsResidual: maxAbsRes,
  };
}

const weightsCache = new Map<string, LayerWeights>();

self.onmessage = (event: MessageEvent<InferRequest>) => {
  const { id, modelId, weightsBuffer, isResidual, width, height, inputRgba } = event.data;

  try {
    const start = performance.now();
    let weights = weightsCache.get(modelId);
    if (!weights) {
      weights = parseWeights(weightsBuffer);
      weightsCache.set(modelId, weights);
    } else if (weightsBuffer.byteLength > 0) {
      // keep existing cached weights
    }

    const res = runSrcnnTiled(weights, inputRgba, width, height, isResidual, (ratio) => {
      self.postMessage({ type: 'progress', id, progress: ratio });
    });

    const elapsedMs = performance.now() - start;

    self.postMessage(
      {
        type: 'done',
        id,
        elapsedMs,
        enhancedRgba: res.enhancedRgba,
        residualRgba: res.residualRgba,
        meanAbsResidual: res.meanAbsResidual,
        maxAbsResidual: res.maxAbsResidual,
      },
      [res.enhancedRgba.buffer, res.residualRgba.buffer]
    );
  } catch (err) {
    self.postMessage({
      type: 'error',
      id,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
