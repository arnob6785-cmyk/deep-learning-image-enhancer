import type { ImageMetrics } from '../types';

/**
 * Computes MSE and PSNR on normalized [0, 1] RGB channels from two RGBA byte arrays.
 * Matches src/evaluate_*.py: np.mean((hr - sr) ** 2) and 10 * log10(1.0 / mse).
 */
export function computePsnrFromRgba(
  refRgba: Uint8ClampedArray,
  testRgba: Uint8ClampedArray
): { psnr: number; mse: number } {
  const pixelCount = refRgba.length / 4;
  let sumSq = 0;

  for (let i = 0; i < refRgba.length; i += 4) {
    const dr = (refRgba[i] - testRgba[i]) / 255;
    const dg = (refRgba[i + 1] - testRgba[i + 1]) / 255;
    const db = (refRgba[i + 2] - testRgba[i + 2]) / 255;
    sumSq += dr * dr + dg * dg + db * db;
  }

  const mse = sumSq / (pixelCount * 3);
  const psnr = mse === 0 ? Infinity : 10 * Math.log10(1.0 / mse);
  return { psnr, mse };
}

/**
 * Builds the 1D Gaussian kernel (size=11, sigma=1.5) used by evaluate_*.py.
 */
function buildGaussian1D(size = 11, sigma = 1.5): Float32Array {
  const k = new Float32Array(size);
  const half = Math.floor(size / 2);
  let sum = 0;
  for (let i = 0; i < size; i++) {
    const d = i - half;
    const v = Math.exp(-(d * d) / (2 * sigma * sigma));
    k[i] = v;
    sum += v;
  }
  for (let i = 0; i < size; i++) {
    k[i] /= sum;
  }
  return k;
}

const GAUSS_11 = buildGaussian1D(11, 1.5);

function reflectIndex(idx: number, len: number): number {
  if (len <= 1) return 0;
  if (idx < 0) return -idx;
  if (idx >= len) return 2 * (len - 1) - idx;
  return idx;
}

/**
 * Separable Gaussian blur with reflect padding — exact mathematical equivalent
 * of the 2D outer-product window in src/evaluate_*.py.
 */
function separableGaussianBlur(
  src: Float32Array,
  tmp: Float32Array,
  dst: Float32Array,
  width: number,
  height: number
): void {
  const half = 5;

  // Horizontal pass into padded-height tmp (only rows needed)
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -half; k <= half; k++) {
        const sx = reflectIndex(x + k, width);
        sum += src[rowOff + sx] * GAUSS_11[k + half];
      }
      tmp[rowOff + x] = sum;
    }
  }

  // Vertical pass into dst
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let sum = 0;
      for (let k = -half; k <= half; k++) {
        const sy = reflectIndex(y + k, height);
        sum += tmp[sy * width + x] * GAUSS_11[k + half];
      }
      dst[rowOff + x] = sum;
    }
  }
}

/**
 * Computes average RGB SSIM across the image matching src/evaluate_*.py:
 * 11×11 Gaussian window (sigma=1.5), reflect padding, C1=0.01², C2=0.03².
 */
export function computeSsimFromRgba(
  refRgba: Uint8ClampedArray,
  testRgba: Uint8ClampedArray,
  width: number,
  height: number
): number {
  const n = width * height;
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const x2 = new Float32Array(n);
  const y2 = new Float32Array(n);
  const xy = new Float32Array(n);
  const tmp = new Float32Array(n);
  const muX = new Float32Array(n);
  const muY = new Float32Array(n);
  const sigX = new Float32Array(n);
  const sigY = new Float32Array(n);
  const sigXY = new Float32Array(n);

  const c1 = 0.01 * 0.01;
  const c2 = 0.03 * 0.03;

  let totalSsim = 0;

  for (let ch = 0; ch < 3; ch++) {
    for (let i = 0; i < n; i++) {
      const xv = refRgba[i * 4 + ch] / 255;
      const yv = testRgba[i * 4 + ch] / 255;
      x[i] = xv;
      y[i] = yv;
      x2[i] = xv * xv;
      y2[i] = yv * yv;
      xy[i] = xv * yv;
    }

    separableGaussianBlur(x, tmp, muX, width, height);
    separableGaussianBlur(y, tmp, muY, width, height);
    separableGaussianBlur(x2, tmp, sigX, width, height);
    separableGaussianBlur(y2, tmp, sigY, width, height);
    separableGaussianBlur(xy, tmp, sigXY, width, height);

    let chSum = 0;
    for (let i = 0; i < n; i++) {
      const mx = muX[i];
      const my = muY[i];
      const mxSq = mx * mx;
      const mySq = my * my;
      const mxy = mx * my;
      const sxSq = sigX[i] - mxSq;
      const sySq = sigY[i] - mySq;
      const sxy = sigXY[i] - mxy;

      chSum +=
        ((2 * mxy + c1) * (2 * sxy + c2)) /
        ((mxSq + mySq + c1) * (sxSq + sySq + c2));
    }
    totalSsim += chSum / n;
  }

  return totalSsim / 3;
}

export function computeImageMetrics(
  refRgba: Uint8ClampedArray,
  testRgba: Uint8ClampedArray,
  width: number,
  height: number
): ImageMetrics {
  const { psnr, mse } = computePsnrFromRgba(refRgba, testRgba);
  const ssim = computeSsimFromRgba(refRgba, testRgba, width, height);
  return { psnr, ssim, mse };
}

export function formatPsnr(psnr: number): string {
  if (!Number.isFinite(psnr)) return '∞';
  return psnr.toFixed(4);
}

export function formatSsim(ssim: number): string {
  return ssim.toFixed(4);
}

/**
 * Loads an image URL and returns its ImageData scaled to optional maxEdge.
 */
export async function loadImageData(
  src: string,
  maxEdge?: number
): Promise<{ data: Uint8ClampedArray; width: number; height: number; origWidth: number; origHeight: number }> {
  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error(`Failed to load image: ${src}`));
    el.src = src;
  });

  const origWidth = img.naturalWidth;
  const origHeight = img.naturalHeight;
  let width = origWidth;
  let height = origHeight;

  if (maxEdge && Math.max(origWidth, origHeight) > maxEdge) {
    const scale = maxEdge / Math.max(origWidth, origHeight);
    width = Math.max(16, Math.round(origWidth * scale));
    height = Math.max(16, Math.round(origHeight * scale));
  }

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Could not initialize 2D canvas context');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, width, height);
  const imageData = ctx.getImageData(0, 0, width, height);
  return {
    data: new Uint8ClampedArray(imageData.data),
    width,
    height,
    origWidth,
    origHeight,
  };
}

/**
 * Optional synthetic degradation helper (downscale -> upscale with blur/bicubic-like smoothing)
 * for testing the model on crisp custom user uploads.
 */
export function simulateLowResolution(
  srcRgba: Uint8ClampedArray,
  width: number,
  height: number,
  factor: number
): Uint8ClampedArray {
  if (factor <= 1) return new Uint8ClampedArray(srcRgba);

  const srcCanvas = document.createElement('canvas');
  srcCanvas.width = width;
  srcCanvas.height = height;
  const sCtx = srcCanvas.getContext('2d')!;
  sCtx.putImageData(new ImageData(new Uint8ClampedArray(srcRgba), width, height), 0, 0);

  const lowW = Math.max(16, Math.round(width / factor));
  const lowH = Math.max(16, Math.round(height / factor));

  const lowCanvas = document.createElement('canvas');
  lowCanvas.width = lowW;
  lowCanvas.height = lowH;
  const lCtx = lowCanvas.getContext('2d')!;
  lCtx.imageSmoothingEnabled = true;
  lCtx.imageSmoothingQuality = 'high';
  lCtx.drawImage(srcCanvas, 0, 0, lowW, lowH);

  const upCanvas = document.createElement('canvas');
  upCanvas.width = width;
  upCanvas.height = height;
  const uCtx = upCanvas.getContext('2d')!;
  uCtx.imageSmoothingEnabled = true;
  uCtx.imageSmoothingQuality = 'high';
  uCtx.drawImage(lowCanvas, 0, 0, width, height);

  return new Uint8ClampedArray(uCtx.getImageData(0, 0, width, height).data);
}

export function rgbaToDataUrl(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): string {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  return canvas.toDataURL('image/png');
}
