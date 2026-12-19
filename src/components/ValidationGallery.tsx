import React, { useEffect, useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import type { ComparisonMethod, SplitData } from '../types';
import {
  computeImageMetrics,
  formatPsnr,
  formatSsim,
  loadImageData,
} from '../lib/imageMetrics';
import { ImageCompareSlider } from './ImageCompareSlider';

interface ValidationGalleryProps {
  splitData: SplitData | null;
  onOpenInEnhancer: (filename: string) => void;
}

interface RowMetrics {
  psnr: number;
  ssim: number;
}

type FullMethodMetrics = Record<ComparisonMethod, RowMetrics | null>;

const METHOD_META: {
  id: ComparisonMethod;
  label: string;
  folder: string;
}[] = [
  { id: 'bicubic', label: 'Provided LR', folder: '/outputs/bicubic' },
  { id: 'srcnn', label: 'Basic SRCNN', folder: '/outputs/srcnn' },
  { id: 'finetuned_srcnn', label: 'Fine-tuned SRCNN', folder: '/outputs/finetuned_srcnn' },
  { id: 'residual_srcnn', label: 'Residual SRCNN', folder: '/outputs/residual_srcnn' },
];

export const ValidationGallery: React.FC<ValidationGalleryProps> = ({
  splitData,
  onOpenInEnhancer,
}) => {
  const files = splitData?.validation ?? [];
  const [activeFile, setActiveFile] = useState<string>('');
  const [compareRight, setCompareRight] = useState<ComparisonMethod>('residual_srcnn');
  const [compareLeft, setCompareLeft] = useState<ComparisonMethod>('bicubic');
  const [activeMetrics, setActiveMetrics] = useState<FullMethodMetrics>({
    bicubic: null,
    srcnn: null,
    finetuned_srcnn: null,
    residual_srcnn: null,
  });
  const [metricsLoading, setMetricsLoading] = useState(false);

  useEffect(() => {
    if (!activeFile && files.length > 0) {
      setActiveFile(files[0]);
    }
  }, [files, activeFile]);

  // Compute real PSNR/SSIM directly from the pre-saved PyTorch output images vs HR
  useEffect(() => {
    if (!activeFile) return;
    let cancelled = false;
    setMetricsLoading(true);
    setActiveMetrics({
      bicubic: null,
      srcnn: null,
      finetuned_srcnn: null,
      residual_srcnn: null,
    });

    async function computeAll() {
      try {
        const hr = await loadImageData(`/dataset/HR/${activeFile}`);
        if (cancelled) return;
        const next: FullMethodMetrics = {
          bicubic: null,
          srcnn: null,
          finetuned_srcnn: null,
          residual_srcnn: null,
        };
        await Promise.all(
          METHOD_META.map(async (m) => {
            const loaded = await loadImageData(`${m.folder}/${activeFile}`);
            if (loaded.width === hr.width && loaded.height === hr.height) {
              const res = computeImageMetrics(hr.data, loaded.data, hr.width, hr.height);
              next[m.id] = { psnr: res.psnr, ssim: res.ssim };
            }
          })
        );
        if (!cancelled) {
          setActiveMetrics(next);
          setMetricsLoading(false);
        }
      } catch {
        if (!cancelled) setMetricsLoading(false);
      }
    }

    computeAll();
    return () => {
      cancelled = true;
    };
  }, [activeFile]);

  const leftMeta = METHOD_META.find((m) => m.id === compareLeft)!;
  const rightMeta = METHOD_META.find((m) => m.id === compareRight)!;

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-2 md:flex-row md:items-end md:justify-between">
        <div>
          <h1 className="text-balance text-2xl font-semibold tracking-tight text-slate-900 md:text-3xl">
            Validation Set Gallery
          </h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-600">
            Inspect the 10 held-out validation pairs (random seed 42) across the pre-computed PyTorch evaluation outputs and ground truth HR targets.
          </p>
        </div>
        <div className="text-xs text-slate-500">
          <span className="font-mono tabular-nums">{files.length} validation pairs</span>
          <span aria-hidden="true"> · </span>
          <span className="font-mono tabular-nums">40 training pairs</span>
        </div>
      </div>

      {/* Thumbnail strip selector */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5 lg:grid-cols-10">
        {files.map((fn) => {
          const isSelected = fn === activeFile;
          return (
            <button
              key={fn}
              type="button"
              onClick={() => setActiveFile(fn)}
              className={`group overflow-hidden rounded-lg border bg-white text-left transition-colors ${
                isSelected
                  ? 'border-blue-600 ring-1 ring-blue-600'
                  : 'border-slate-200 hover:border-slate-400'
              }`}
            >
              <div className="aspect-square overflow-hidden bg-slate-100">
                <img
                  src={`/dataset/HR/${fn}`}
                  alt={fn}
                  referrerPolicy="no-referrer"
                  loading="lazy"
                  className="h-full w-full object-cover transition-transform duration-150 group-hover:scale-105"
                />
              </div>
              <div className="px-1.5 py-1 font-mono text-[10px] tabular-nums text-slate-600 truncate">
                {fn.replace(/^0+/, '').replace('.jpg', '')}
              </div>
            </button>
          );
        })}
      </div>

      {activeFile && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1fr_360px] lg:items-start">
          {/* Interactive Split Comparison */}
          <div className="rounded-lg border border-slate-200 bg-white p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-3 text-xs">
                <label className="flex items-center gap-2 text-slate-600">
                  <span>Left</span>
                  <select
                    value={compareLeft}
                    onChange={(e) => setCompareLeft(e.target.value as ComparisonMethod)}
                    className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-800"
                  >
                    {METHOD_META.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="flex items-center gap-2 text-slate-600">
                  <span>Right</span>
                  <select
                    value={compareRight}
                    onChange={(e) => setCompareRight(e.target.value as ComparisonMethod)}
                    className="rounded-md border border-slate-300 bg-white px-2 py-1 text-xs font-medium text-slate-800"
                  >
                    {METHOD_META.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <button
                type="button"
                onClick={() => onOpenInEnhancer(activeFile)}
                className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-50 whitespace-nowrap shrink-0"
              >
                Open in Live Enhancer
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            </div>

            <ImageCompareSlider
              leftSrc={`${leftMeta.folder}/${activeFile}`}
              rightSrc={`${rightMeta.folder}/${activeFile}`}
              leftLabel={leftMeta.label}
              rightLabel={rightMeta.label}
              alt={activeFile}
            />
          </div>

          {/* Per-Image Evaluation Table */}
          <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-4">
            <div>
              <div className="text-xs font-medium text-slate-500">Selected Image</div>
              <div className="font-mono text-base font-semibold text-slate-900">{activeFile}</div>
            </div>

            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-2 font-medium">Method</th>
                  <th className="py-2 px-2 font-medium text-right">PSNR (dB)</th>
                  <th className="py-2 pl-2 font-medium text-right">SSIM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {METHOD_META.map((m) => {
                  const row = activeMetrics[m.id];
                  const base = activeMetrics.bicubic;
                  const delta = row && base && m.id !== 'bicubic' ? row.psnr - base.psnr : null;
                  return (
                    <tr
                      key={m.id}
                      onClick={() => setCompareRight(m.id)}
                      className={`cursor-pointer transition-colors hover:bg-slate-50 ${
                        compareRight === m.id ? 'bg-blue-50/50' : ''
                      }`}
                    >
                      <td className="py-2.5 pr-2 font-sans font-medium text-slate-800">
                        {m.label}
                        {delta !== null && (
                          <div className="font-mono text-[10px] text-blue-700">
                            {delta >= 0 ? '+' : ''}
                            {delta.toFixed(3)} dB
                          </div>
                        )}
                      </td>
                      <td className="py-2.5 px-2 text-right text-slate-900">
                        {metricsLoading && !row ? '…' : row ? formatPsnr(row.psnr) : '—'}
                      </td>
                      <td className="py-2.5 pl-2 text-right text-slate-900">
                        {metricsLoading && !row ? '…' : row ? formatSsim(row.ssim) : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            <p className="text-[11px] leading-relaxed text-slate-500">
              Scores above are recomputed directly in your browser from the saved JPEG outputs against <span className="font-mono">/dataset/HR/{activeFile}</span>, so slight JPEG quantization differences (~0.05 dB) versus floating-point tensor logs may appear.
            </p>
          </div>
        </div>
      )}

      {/* Full 5-Panel Strip for Active Image */}
      {activeFile && (
        <div className="rounded-lg border border-slate-200 bg-white p-4">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            All Methods Side by Side · {activeFile}
          </h2>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {[
              ...METHOD_META.map((m) => ({
                label: m.label,
                src: `${m.folder}/${activeFile}`,
                psnr: activeMetrics[m.id]?.psnr ?? null,
              })),
              {
                label: 'Ground Truth HR',
                src: `/dataset/HR/${activeFile}`,
                psnr: null,
              },
            ].map((panel) => (
              <figure key={panel.label} className="space-y-1.5">
                <div className="aspect-[4/3] overflow-hidden rounded-md border border-slate-200 bg-slate-900">
                  <img
                    src={panel.src}
                    alt={`${panel.label} for ${activeFile}`}
                    referrerPolicy="no-referrer"
                    className="h-full w-full object-cover"
                  />
                </div>
                <figcaption className="flex items-center justify-between text-[11px]">
                  <span className="font-medium text-slate-800">{panel.label}</span>
                  {panel.psnr !== null && (
                    <span className="font-mono tabular-nums text-slate-500">
                      {panel.psnr.toFixed(2)} dB
                    </span>
                  )}
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
