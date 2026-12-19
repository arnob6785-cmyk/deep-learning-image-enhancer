import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Download, Play, RotateCcw, Upload, ZoomIn, ZoomOut } from 'lucide-react';
import {
  MODEL_LIST,
  MODELS,
  type InferenceResult,
  type ModelId,
  type SplitData,
} from '../types';
import {
  computeImageMetrics,
  formatPsnr,
  formatSsim,
  loadImageData,
  rgbaToDataUrl,
  simulateLowResolution,
} from '../lib/imageMetrics';
import { runModelInference } from '../lib/srcnnEngine';
import { ImageCompareSlider } from './ImageCompareSlider';

type ViewMode = 'split' | 'side-by-side' | 'enhanced' | 'residual' | 'hr';
type MaxEdgeOption = 256 | 384 | 512 | 0; // 0 = original resolution

interface EnhancerViewProps {
  splitData: SplitData | null;
  selectedFilename: string | null;
  onSelectFilename: (filename: string) => void;
  externalUploadTrigger: number;
}

interface SourceInfo {
  label: string;
  lrSrc: string;
  hrSrc: string | null;
  isDataset: boolean;
  datasetSplit?: 'validation' | 'train';
}

export const EnhancerView: React.FC<EnhancerViewProps> = ({
  splitData,
  selectedFilename,
  onSelectFilename,
  externalUploadTrigger,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const uploadObjectUrlRef = useRef<string | null>(null);

  const [source, setSource] = useState<SourceInfo>({
    label: '000000000285.jpg',
    lrSrc: '/dataset/LR/000000000285.jpg',
    hrSrc: '/dataset/HR/000000000285.jpg',
    isDataset: true,
    datasetSplit: 'validation',
  });

  const [selectedModel, setSelectedModel] = useState<ModelId>('residual_srcnn');
  const [maxEdge, setMaxEdge] = useState<MaxEdgeOption>(384);
  const [degradeFactor, setDegradeFactor] = useState<1 | 2 | 3>(1);
  const [viewMode, setViewMode] = useState<ViewMode>('split');
  const [zoom, setZoom] = useState<number>(1);
  const [isDragOver, setIsDragOver] = useState(false);

  const [inputPreviewUrl, setInputPreviewUrl] = useState<string>('/dataset/LR/000000000285.jpg');
  const [hrPreviewUrl, setHrPreviewUrl] = useState<string | null>('/dataset/HR/000000000285.jpg');
  const [origDims, setOrigDims] = useState<{ w: number; h: number } | null>(null);
  const [procDims, setProcDims] = useState<{ w: number; h: number } | null>(null);

  const [inputRgba, setInputRgba] = useState<Uint8ClampedArray | null>(null);
  const [hrRgba, setHrRgba] = useState<Uint8ClampedArray | null>(null);
  const [baselineMetricsVsHr, setBaselineMetricsVsHr] = useState<{
    psnr: number;
    ssim: number;
    mse: number;
  } | null>(null);

  const [results, setResults] = useState<Partial<Record<ModelId, InferenceResult>>>({});
  const [enhancedUrls, setEnhancedUrls] = useState<Partial<Record<ModelId, string>>>({});
  const [residualUrls, setResidualUrls] = useState<Partial<Record<ModelId, string>>>({});

  const [isRunning, setIsRunning] = useState(false);
  const [runningLabel, setRunningLabel] = useState('');
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);

  // Allow header "Upload Image" button to open the file picker
  useEffect(() => {
    if (externalUploadTrigger > 0) {
      fileInputRef.current?.click();
    }
  }, [externalUploadTrigger]);

  // Sync external validation selection into enhancer source
  useEffect(() => {
    if (!selectedFilename) return;
    const isVal = splitData?.validation.includes(selectedFilename) ?? true;
    setSource({
      label: selectedFilename,
      lrSrc: `/dataset/LR/${selectedFilename}`,
      hrSrc: `/dataset/HR/${selectedFilename}`,
      isDataset: true,
      datasetSplit: isVal ? 'validation' : 'train',
    });
    setDegradeFactor(1);
  }, [selectedFilename, splitData]);

  // Clean up object URLs on unmount
  useEffect(() => {
    return () => {
      if (uploadObjectUrlRef.current) {
        URL.revokeObjectURL(uploadObjectUrlRef.current);
      }
    };
  }, []);

  // Load and prepare image pixel arrays whenever source, maxEdge, or degradeFactor changes
  useEffect(() => {
    let cancelled = false;
    setError(null);
    setResults({});
    setEnhancedUrls({});
    setResidualUrls({});

    async function prepare() {
      try {
        const edgeLimit = maxEdge === 0 ? undefined : maxEdge;
        const lrLoaded = await loadImageData(source.lrSrc, edgeLimit);
        if (cancelled) return;

        let workingInput = lrLoaded.data;
        let hrData: Uint8ClampedArray | null = null;
        let hrUrl: string | null = null;

        if (source.hrSrc) {
          const hrLoaded = await loadImageData(source.hrSrc, edgeLimit);
          if (cancelled) return;
          if (hrLoaded.width === lrLoaded.width && hrLoaded.height === lrLoaded.height) {
            hrData = hrLoaded.data;
            hrUrl = rgbaToDataUrl(hrLoaded.data, hrLoaded.width, hrLoaded.height);
          }
        } else if (degradeFactor > 1) {
          // For custom uploads with synthetic degradation, original upload is the reference HR
          hrData = lrLoaded.data;
          hrUrl = rgbaToDataUrl(lrLoaded.data, lrLoaded.width, lrLoaded.height);
          workingInput = simulateLowResolution(
            lrLoaded.data,
            lrLoaded.width,
            lrLoaded.height,
            degradeFactor
          );
        }

        if (source.isDataset && degradeFactor > 1) {
          workingInput = simulateLowResolution(
            lrLoaded.data,
            lrLoaded.width,
            lrLoaded.height,
            degradeFactor
          );
        }

        setOrigDims({ w: lrLoaded.origWidth, h: lrLoaded.origHeight });
        setProcDims({ w: lrLoaded.width, h: lrLoaded.height });
        setInputRgba(workingInput);
        setInputPreviewUrl(rgbaToDataUrl(workingInput, lrLoaded.width, lrLoaded.height));
        setHrRgba(hrData);
        setHrPreviewUrl(hrUrl);

        if (hrData) {
          const base = computeImageMetrics(hrData, workingInput, lrLoaded.width, lrLoaded.height);
          setBaselineMetricsVsHr(base);
        } else {
          setBaselineMetricsVsHr(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Unable to load selected image.');
        }
      }
    }

    prepare();
    return () => {
      cancelled = true;
    };
  }, [source, maxEdge, degradeFactor]);

  const handleFileSelected = useCallback((file: File | undefined) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please select a valid image file (JPEG, PNG, or WebP).');
      return;
    }
    if (uploadObjectUrlRef.current) {
      URL.revokeObjectURL(uploadObjectUrlRef.current);
    }
    const url = URL.createObjectURL(file);
    uploadObjectUrlRef.current = url;
    setSource({
      label: file.name,
      lrSrc: url,
      hrSrc: null,
      isDataset: false,
    });
    setDegradeFactor(1);
    setViewMode('split');
  }, []);

  const handleRunSingle = useCallback(
    async (modelId: ModelId) => {
      if (!inputRgba || !procDims || isRunning) return;
      setIsRunning(true);
      setError(null);
      setProgress(0);
      setRunningLabel(MODELS[modelId].label);

      try {
        const res = await runModelInference({
          modelId,
          inputRgba,
          width: procDims.w,
          height: procDims.h,
          hrRgba,
          onProgress: (ratio) => setProgress(ratio),
        });
        const eUrl = rgbaToDataUrl(res.enhancedRgba, res.width, res.height);
        const rUrl = rgbaToDataUrl(res.residualRgba, res.width, res.height);
        setResults((prev) => ({ ...prev, [modelId]: res }));
        setEnhancedUrls((prev) => ({ ...prev, [modelId]: eUrl }));
        setResidualUrls((prev) => ({ ...prev, [modelId]: rUrl }));
        setSelectedModel(modelId);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Model inference failed.');
      } finally {
        setIsRunning(false);
        setRunningLabel('');
        setProgress(0);
      }
    },
    [inputRgba, procDims, hrRgba, isRunning]
  );

  const handleRunAll = useCallback(async () => {
    if (!inputRgba || !procDims || isRunning) return;
    setIsRunning(true);
    setError(null);

    try {
      for (let i = 0; i < MODEL_LIST.length; i++) {
        const m = MODEL_LIST[i];
        setRunningLabel(`${m.label} (${i + 1}/3)`);
        setProgress(i / 3);
        const res = await runModelInference({
          modelId: m.id,
          inputRgba,
          width: procDims.w,
          height: procDims.h,
          hrRgba,
          onProgress: (ratio) => setProgress((i + ratio) / 3),
        });
        const eUrl = rgbaToDataUrl(res.enhancedRgba, res.width, res.height);
        const rUrl = rgbaToDataUrl(res.residualRgba, res.width, res.height);
        setResults((prev) => ({ ...prev, [m.id]: res }));
        setEnhancedUrls((prev) => ({ ...prev, [m.id]: eUrl }));
        setResidualUrls((prev) => ({ ...prev, [m.id]: rUrl }));
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model comparison run failed.');
    } finally {
      setIsRunning(false);
      setRunningLabel('');
      setProgress(0);
    }
  }, [inputRgba, procDims, hrRgba, isRunning]);

  const activeResult = results[selectedModel] ?? null;
  const activeEnhancedUrl = enhancedUrls[selectedModel] ?? null;
  const activeResidualUrl = residualUrls[selectedModel] ?? null;

  // Fallback for instant comparison before user runs live inference on a validation image
  const precomputedFallbackUrl =
    source.isDataset && source.datasetSplit === 'validation' && degradeFactor === 1
      ? `${MODELS[selectedModel].outputDir}/${source.label}`
      : null;

  const displayEnhancedUrl = activeEnhancedUrl ?? precomputedFallbackUrl;
  const isShowingPrecomputed = !activeEnhancedUrl && Boolean(precomputedFallbackUrl);

  const handleDownload = () => {
    const url = activeEnhancedUrl ?? displayEnhancedUrl;
    if (!url) return;
    const link = document.createElement('a');
    link.href = url;
    const baseName = source.label.replace(/\.[^.]+$/, '');
    link.download = `${baseName}_${selectedModel}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const aspectRatio = useMemo(() => {
    if (procDims && procDims.h > 0) return procDims.w / procDims.h;
    return 4 / 3;
  }, [procDims]);

  const validationFiles = splitData?.validation ?? [
    '000000000785.jpg',
    '000000002923.jpg',
    '000000000802.jpg',
    '000000000885.jpg',
    '000000001490.jpg',
    '000000001503.jpg',
    '000000001584.jpg',
    '000000000285.jpg',
    '000000000872.jpg',
    '000000003845.jpg',
  ];

  const completedModelsCount = Object.keys(results).length;

  return (
    <div className="space-y-6">
      {/* Intro heading */}
      <div className="flex flex-col gap-2 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="text-balance text-2xl font-semibold tracking-tight text-slate-900 md:text-3xl">
            Interactive SRCNN Image Enhancer
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-600">
            Run the trained PyTorch checkpoints directly in your browser using exact exported float32 weights on any uploaded photo or validation pair.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <span className="font-mono tabular-nums">3 models</span>
          <span aria-hidden="true">·</span>
          <span className="font-mono tabular-nums">20,099 params each</span>
          <span aria-hidden="true">·</span>
          <span>Local browser execution</span>
        </div>
      </div>

      {/* Asymmetric Split Console */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[340px_1fr] lg:items-start">
        {/* Left Control Column */}
        <aside className="rounded-lg border border-slate-200 bg-white p-5 space-y-5">
          {/* Input Image Dropzone */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-700">Input Source</span>
              <span className="font-mono text-[11px] text-slate-500 truncate max-w-[170px]">
                {source.label}
              </span>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragOver(true);
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragOver(false);
                handleFileSelected(e.dataTransfer.files[0]);
              }}
              className={`rounded-lg border border-dashed p-3.5 text-center transition-colors ${
                isDragOver
                  ? 'border-blue-600 bg-blue-50/60'
                  : 'border-slate-300 bg-slate-50 hover:border-slate-400'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => handleFileSelected(e.target.files?.[0])}
              />
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center justify-center gap-2 rounded-md border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-50"
              >
                <Upload className="h-3.5 w-3.5" />
                Upload Custom Image
              </button>
              <p className="mt-2 text-[11px] text-slate-500">
                Or drop JPEG / PNG / WebP here
              </p>
            </div>

            {/* Quick sample selector */}
            <div className="space-y-1.5">
              <label
                htmlFor="sample-select"
                className="block text-[11px] font-medium text-slate-600"
              >
                Validation Dataset Pair (seed 42)
              </label>
              <select
                id="sample-select"
                value={source.isDataset ? source.label : ''}
                onChange={(e) => {
                  const fn = e.target.value;
                  if (!fn) return;
                  onSelectFilename(fn);
                }}
                className="w-full rounded-md border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-800 focus:border-blue-600 focus:outline-none focus:ring-1 focus:ring-blue-600"
              >
                {!source.isDataset && (
                  <option value="">Custom upload ({source.label})</option>
                )}
                {validationFiles.map((fn) => (
                  <option key={fn} value={fn}>
                    {fn}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <hr className="border-slate-200" />

          {/* Model Selection */}
          <div className="space-y-2.5">
            <span className="block text-xs font-semibold text-slate-700">Model Checkpoint</span>
            <div className="space-y-1.5">
              {MODEL_LIST.map((m) => {
                const isSelected = selectedModel === m.id;
                const res = results[m.id];
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setSelectedModel(m.id)}
                    className={`w-full rounded-md border px-3 py-2.5 text-left transition-colors ${
                      isSelected
                        ? 'border-blue-600 bg-blue-50/70 text-slate-900'
                        : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold">{m.label}</span>
                      <span className="font-mono text-[11px] tabular-nums text-slate-500">
                        {res
                          ? `${res.elapsedMs.toFixed(0)} ms`
                          : `${m.avgPsnr.toFixed(2)} dB`}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-slate-500">
                      {m.epochsLabel}
                      {m.isResidual ? ' · Skip connection' : ' · Direct mapping'}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          <hr className="border-slate-200" />

          {/* Resolution & Optional Degradation */}
          <div className="space-y-4">
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-700">Processing Max Edge</span>
                {procDims && (
                  <span className="font-mono text-[11px] tabular-nums text-slate-500">
                    {procDims.w}×{procDims.h}
                  </span>
                )}
              </div>
              <div className="grid grid-cols-4 gap-1 rounded-md bg-slate-100 p-1">
                {([256, 384, 512, 0] as MaxEdgeOption[]).map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    onClick={() => setMaxEdge(opt)}
                    className={`rounded px-2 py-1.5 font-mono text-[11px] font-medium transition-colors whitespace-nowrap ${
                      maxEdge === opt
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt === 0 ? 'Full' : `${opt}`}
                  </button>
                ))}
              </div>
              <p className="text-[11px] text-slate-500">
                {maxEdge === 0 && origDims
                  ? `Runs at full ${origDims.w}×${origDims.h} resolution (takes a few seconds in JS).`
                  : 'Lower resolution runs faster in browser while preserving exact network weights.'}
              </p>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-700">Input Degradation Test</span>
                <span className="font-mono text-[11px] text-slate-500">
                  {degradeFactor === 1 ? 'None' : `${degradeFactor}× blur`}
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1 rounded-md bg-slate-100 p-1">
                {([1, 2, 3] as const).map((factor) => (
                  <button
                    key={factor}
                    type="button"
                    onClick={() => setDegradeFactor(factor)}
                    className={`rounded px-2 py-1.5 text-[11px] font-medium transition-colors whitespace-nowrap ${
                      degradeFactor === factor
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {factor === 1 ? 'Original' : `${factor}× LR`}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <hr className="border-slate-200" />

          {/* Action Buttons */}
          <div className="space-y-2.5">
            <button
              type="button"
              disabled={isRunning || !inputRgba}
              onClick={() => handleRunSingle(selectedModel)}
              className="flex w-full items-center justify-center gap-2 rounded-md bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60"
            >
              <Play className="h-4 w-4 fill-current" />
              {isRunning
                ? `Running ${runningLabel}...`
                : `Enhance with ${MODELS[selectedModel].shortLabel}`}
            </button>

            <button
              type="button"
              disabled={isRunning || !inputRgba}
              onClick={handleRunAll}
              className="flex w-full items-center justify-center gap-2 rounded-md border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
            >
              Run & Compare All 3 Models
            </button>

            {isRunning && (
              <div className="space-y-1 pt-1">
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                  <div
                    className="h-full bg-blue-600 transition-all duration-150"
                    style={{ width: `${Math.round(progress * 100)}%` }}
                  />
                </div>
                <div className="flex justify-between font-mono text-[11px] text-slate-500">
                  <span>{runningLabel}</span>
                  <span className="tabular-nums">{Math.round(progress * 100)}%</span>
                </div>
              </div>
            )}

            {error && (
              <p className="rounded-md border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
                {error}
              </p>
            )}
          </div>
        </aside>

        {/* Main Viewport Stage */}
        <section className="space-y-4 min-w-0">
          {/* Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white px-4 py-2.5">
            <div className="flex flex-wrap items-center gap-1 rounded-md bg-slate-100 p-1">
              {(
                [
                  { id: 'split', label: 'Split Compare' },
                  { id: 'side-by-side', label: 'Side by Side' },
                  { id: 'enhanced', label: 'Enhanced' },
                  { id: 'residual', label: 'Residual Map' },
                  ...(hrPreviewUrl ? [{ id: 'hr' as ViewMode, label: 'Ground Truth' }] : []),
                ] as { id: ViewMode; label: string }[]
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setViewMode(tab.id)}
                  className={`rounded px-2.5 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                    viewMode === tab.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-2">
              <div className="flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 p-0.5">
                <button
                  type="button"
                  aria-label="Zoom out"
                  onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
                  className="rounded p-1.5 text-slate-600 hover:bg-white hover:text-slate-900"
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <span className="min-w-[42px] text-center font-mono text-[11px] tabular-nums text-slate-700">
                  {zoom.toFixed(1)}×
                </span>
                <button
                  type="button"
                  aria-label="Zoom in"
                  onClick={() => setZoom((z) => Math.min(3, Number((z + 0.5).toFixed(1))))}
                  className="rounded p-1.5 text-slate-600 hover:bg-white hover:text-slate-900"
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
                {zoom > 1 && (
                  <button
                    type="button"
                    aria-label="Reset zoom"
                    onClick={() => setZoom(1)}
                    className="rounded p-1.5 text-slate-600 hover:bg-white hover:text-slate-900"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>

              <button
                type="button"
                disabled={!displayEnhancedUrl}
                onClick={handleDownload}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50 whitespace-nowrap shrink-0"
              >
                <Download className="h-3.5 w-3.5" />
                Download PNG
              </button>
            </div>
          </div>

          {/* Canvas Frame */}
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            {isShowingPrecomputed && (
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
                <span>
                  Previewing pre-saved PyTorch output for <span className="font-mono text-slate-800">{source.label}</span>. Click Enhance to execute live browser inference and compute the residual map.
                </span>
              </div>
            )}

            {viewMode === 'split' && displayEnhancedUrl ? (
              <ImageCompareSlider
                leftSrc={inputPreviewUrl}
                rightSrc={displayEnhancedUrl}
                leftLabel={degradeFactor > 1 ? `Degraded ${degradeFactor}×` : 'Input LR'}
                rightLabel={MODELS[selectedModel].shortLabel}
                aspectRatio={aspectRatio}
                zoom={zoom}
                alt={source.label}
              />
            ) : viewMode === 'split' && !displayEnhancedUrl ? (
              <div className="flex aspect-[4/3] max-h-[520px] w-full flex-col items-center justify-center overflow-hidden rounded-lg border border-slate-200 bg-slate-900 relative">
                <img
                  src={inputPreviewUrl}
                  alt={source.label}
                  referrerPolicy="no-referrer"
                  className="h-full w-full object-contain"
                />
                <div className="absolute bottom-3 left-1/2 -translate-x-1/2 rounded bg-slate-950/80 px-3 py-1.5 text-xs text-white">
                  Click Enhance to run {MODELS[selectedModel].label}
                </div>
              </div>
            ) : null}

            {viewMode === 'side-by-side' && (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <figure className="space-y-1.5">
                  <div className="aspect-[4/3] overflow-hidden rounded-lg border border-slate-200 bg-slate-900">
                    <img
                      src={inputPreviewUrl}
                      alt="Input LR"
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-contain"
                      style={zoom > 1 ? { transform: `scale(${zoom})` } : undefined}
                    />
                  </div>
                  <figcaption className="flex items-center justify-between text-xs text-slate-600">
                    <span className="font-medium">Input LR</span>
                    {baselineMetricsVsHr && (
                      <span className="font-mono tabular-nums text-slate-500">
                        {formatPsnr(baselineMetricsVsHr.psnr)} dB · {formatSsim(baselineMetricsVsHr.ssim)}
                      </span>
                    )}
                  </figcaption>
                </figure>
                <figure className="space-y-1.5">
                  <div className="aspect-[4/3] overflow-hidden rounded-lg border border-slate-200 bg-slate-900">
                    {displayEnhancedUrl ? (
                      <img
                        src={displayEnhancedUrl}
                        alt={MODELS[selectedModel].label}
                        referrerPolicy="no-referrer"
                        className="h-full w-full object-contain"
                        style={zoom > 1 ? { transform: `scale(${zoom})` } : undefined}
                      />
                    ) : (
                      <div className="flex h-full items-center justify-center text-xs text-slate-400">
                        Run inference to view enhanced output
                      </div>
                    )}
                  </div>
                  <figcaption className="flex items-center justify-between text-xs text-slate-600">
                    <span className="font-medium">{MODELS[selectedModel].label}</span>
                    {activeResult?.metricsVsHr && (
                      <span className="font-mono tabular-nums text-blue-700">
                        {formatPsnr(activeResult.metricsVsHr.psnr)} dB ·{' '}
                        {formatSsim(activeResult.metricsVsHr.ssim)}
                      </span>
                    )}
                  </figcaption>
                </figure>
              </div>
            )}

            {viewMode === 'enhanced' && (
              <div className="aspect-[4/3] max-h-[560px] w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-900">
                {displayEnhancedUrl ? (
                  <img
                    src={displayEnhancedUrl}
                    alt={MODELS[selectedModel].label}
                    referrerPolicy="no-referrer"
                    className="h-full w-full object-contain"
                    style={zoom > 1 ? { transform: `scale(${zoom})` } : undefined}
                  />
                ) : (
                  <div className="flex h-full items-center justify-center text-xs text-slate-400">
                    Run inference to view enhanced output
                  </div>
                )}
              </div>
            )}

            {viewMode === 'residual' && (
              <div className="space-y-2">
                <div className="aspect-[4/3] max-h-[560px] w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-500">
                  {activeResidualUrl ? (
                    <img
                      src={activeResidualUrl}
                      alt="Residual difference map amplified 8x"
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-contain"
                      style={zoom > 1 ? { transform: `scale(${zoom})` } : undefined}
                    />
                  ) : (
                    <div className="flex h-full flex-col items-center justify-center gap-2 bg-slate-900 p-6 text-center text-xs text-slate-300">
                      <span>Residual map is generated during live browser inference.</span>
                      <button
                        type="button"
                        disabled={isRunning || !inputRgba}
                        onClick={() => handleRunSingle(selectedModel)}
                        className="rounded-md bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700 disabled:opacity-60"
                      >
                        Run {MODELS[selectedModel].shortLabel} Now
                      </button>
                    </div>
                  )}
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                  <span>Signed difference (Enhanced − Input), centered at mid-gray and amplified 8×.</span>
                  {activeResult && (
                    <span className="font-mono tabular-nums text-slate-700">
                      Mean |Δ|: {(activeResult.meanAbsResidual * 255).toFixed(2)}/255 · Max |Δ|:{' '}
                      {(activeResult.maxAbsResidual * 255).toFixed(1)}/255
                    </span>
                  )}
                </div>
              </div>
            )}

            {viewMode === 'hr' && hrPreviewUrl && (
              <div className="aspect-[4/3] max-h-[560px] w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-900">
                <img
                  src={hrPreviewUrl}
                  alt="Ground Truth HR"
                  referrerPolicy="no-referrer"
                  className="h-full w-full object-contain"
                  style={zoom > 1 ? { transform: `scale(${zoom})` } : undefined}
                />
              </div>
            )}
          </div>

          {/* Live Evaluation Metrics Readout Strip */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="text-[11px] font-medium text-slate-500">
                {activeResult?.metricsVsHr ? 'PSNR vs HR' : 'PSNR (Active vs Input)'}
              </div>
              <div className="mt-1 flex items-baseline gap-1 font-mono text-xl font-semibold tabular-nums text-slate-900">
                {activeResult
                  ? formatPsnr(
                      activeResult.metricsVsHr
                        ? activeResult.metricsVsHr.psnr
                        : activeResult.metricsVsInput.psnr
                    )
                  : baselineMetricsVsHr
                    ? formatPsnr(baselineMetricsVsHr.psnr)
                    : '—'}
                <span className="text-xs font-normal text-slate-400">dB</span>
              </div>
              <div className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
                {activeResult?.metricsVsHr && baselineMetricsVsHr
                  ? `${activeResult.metricsVsHr.psnr - baselineMetricsVsHr.psnr >= 0 ? '+' : ''}${(activeResult.metricsVsHr.psnr - baselineMetricsVsHr.psnr).toFixed(4)} vs input`
                  : baselineMetricsVsHr
                    ? 'Baseline input score'
                    : 'No HR reference'}
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="text-[11px] font-medium text-slate-500">
                {activeResult?.metricsVsHr ? 'SSIM vs HR' : 'SSIM (Active vs Input)'}
              </div>
              <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-900">
                {activeResult
                  ? formatSsim(
                      activeResult.metricsVsHr
                        ? activeResult.metricsVsHr.ssim
                        : activeResult.metricsVsInput.ssim
                    )
                  : baselineMetricsVsHr
                    ? formatSsim(baselineMetricsVsHr.ssim)
                    : '—'}
              </div>
              <div className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
                {activeResult?.metricsVsHr && baselineMetricsVsHr
                  ? `${activeResult.metricsVsHr.ssim - baselineMetricsVsHr.ssim >= 0 ? '+' : ''}${(activeResult.metricsVsHr.ssim - baselineMetricsVsHr.ssim).toFixed(4)} vs input`
                  : '11×11 Gaussian window'}
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="text-[11px] font-medium text-slate-500">Mean Squared Error</div>
              <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-slate-900">
                {activeResult
                  ? (activeResult.metricsVsHr
                      ? activeResult.metricsVsHr.mse
                      : activeResult.metricsVsInput.mse
                    ).toFixed(5)
                  : baselineMetricsVsHr
                    ? baselineMetricsVsHr.mse.toFixed(5)
                    : '—'}
              </div>
              <div className="mt-1 font-mono text-[11px] text-slate-500">
                Normalized [0, 1] RGB
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="text-[11px] font-medium text-slate-500">Browser Inference</div>
              <div className="mt-1 flex items-baseline gap-1 font-mono text-xl font-semibold tabular-nums text-slate-900">
                {activeResult ? (activeResult.elapsedMs / 1000).toFixed(2) : '—'}
                {activeResult && <span className="text-xs font-normal text-slate-400">s</span>}
              </div>
              <div className="mt-1 font-mono text-[11px] tabular-nums text-slate-500">
                {procDims ? `${procDims.w}×${procDims.h} px` : 'Ready'}
              </div>
            </div>
          </div>

          {/* Live All-Models Comparison Matrix (shows when ≥ 1 model was executed) */}
          {completedModelsCount > 0 && (
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-sm font-semibold text-slate-900">
                  Live Run Comparison · {source.label}
                </h2>
                <span className="font-mono text-[11px] text-slate-500">
                  {completedModelsCount}/3 models executed
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 pr-4 font-medium">Method</th>
                      <th className="py-2 px-3 font-medium text-right">
                        {hrRgba ? 'PSNR vs HR' : 'PSNR vs Input'}
                      </th>
                      <th className="py-2 px-3 font-medium text-right">
                        {hrRgba ? 'SSIM vs HR' : 'SSIM vs Input'}
                      </th>
                      <th className="py-2 px-3 font-medium text-right">Mean |Δ|</th>
                      <th className="py-2 pl-3 font-medium text-right">Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {baselineMetricsVsHr && (
                      <tr className="text-slate-600">
                        <td className="py-2 pr-4 font-sans font-medium text-slate-700">
                          Input Baseline
                        </td>
                        <td className="py-2 px-3 text-right">
                          {formatPsnr(baselineMetricsVsHr.psnr)} dB
                        </td>
                        <td className="py-2 px-3 text-right">
                          {formatSsim(baselineMetricsVsHr.ssim)}
                        </td>
                        <td className="py-2 px-3 text-right">0.00</td>
                        <td className="py-2 pl-3 text-right">—</td>
                      </tr>
                    )}
                    {MODEL_LIST.map((m) => {
                      const r = results[m.id];
                      if (!r) return null;
                      const met = r.metricsVsHr ?? r.metricsVsInput;
                      const isBest =
                        hrRgba &&
                        MODEL_LIST.every((other) => {
                          const or = results[other.id];
                          if (!or?.metricsVsHr) return true;
                          return met.psnr >= or.metricsVsHr.psnr;
                        });
                      return (
                        <tr
                          key={m.id}
                          onClick={() => setSelectedModel(m.id)}
                          className={`cursor-pointer transition-colors hover:bg-slate-50 ${
                            selectedModel === m.id ? 'bg-blue-50/50' : ''
                          }`}
                        >
                          <td className="py-2 pr-4 font-sans font-medium text-slate-900">
                            {m.label}
                            {isBest ? (
                              <span className="ml-2 text-[11px] font-medium text-blue-700">
                                Best
                              </span>
                            ) : null}
                          </td>
                          <td className="py-2 px-3 text-right text-slate-900">
                            {formatPsnr(met.psnr)} dB
                          </td>
                          <td className="py-2 px-3 text-right text-slate-900">
                            {formatSsim(met.ssim)}
                          </td>
                          <td className="py-2 px-3 text-right text-slate-600">
                            {(r.meanAbsResidual * 255).toFixed(2)}
                          </td>
                          <td className="py-2 pl-3 text-right text-slate-500">
                            {(r.elapsedMs / 1000).toFixed(2)} s
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
