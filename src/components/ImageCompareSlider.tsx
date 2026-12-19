import React, { useCallback, useRef, useState } from 'react';

interface ImageCompareSliderProps {
  leftSrc: string;
  rightSrc: string;
  leftLabel: string;
  rightLabel: string;
  aspectRatio?: number;
  zoom?: number;
  alt?: string;
}

export const ImageCompareSlider: React.FC<ImageCompareSliderProps> = ({
  leftSrc,
  rightSrc,
  leftLabel,
  rightLabel,
  aspectRatio,
  zoom = 1,
  alt = 'Image comparison',
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState(50);
  const [isDragging, setIsDragging] = useState(false);

  const updateFromClientX = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPosition(Math.min(100, Math.max(0, pct)));
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = () => {
    setIsDragging(false);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setPosition((p) => Math.max(0, p - 2));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setPosition((p) => Math.min(100, p + 2));
    }
  };

  const imgStyle: React.CSSProperties =
    zoom > 1
      ? {
          transform: `scale(${zoom})`,
          transformOrigin: 'center center',
        }
      : {};

  return (
    <div className="space-y-2">
      <div
        ref={containerRef}
        role="slider"
        tabIndex={0}
        aria-label="Before and after comparison position"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(position)}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onKeyDown={handleKeyDown}
        className="relative w-full overflow-hidden rounded-lg border border-slate-200 bg-slate-900 select-none touch-none cursor-ew-resize focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2"
        style={{
          aspectRatio: aspectRatio ? `${aspectRatio}` : '4 / 3',
          maxHeight: '560px',
        }}
      >
        {/* Right / Enhanced base layer */}
        <img
          src={rightSrc}
          alt={`${alt} — ${rightLabel}`}
          referrerPolicy="no-referrer"
          draggable={false}
          className="absolute inset-0 h-full w-full object-contain pointer-events-none transition-transform duration-150"
          style={imgStyle}
        />

        {/* Left / Baseline clipped layer */}
        <div
          className="absolute inset-0 overflow-hidden pointer-events-none"
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
        >
          <img
            src={leftSrc}
            alt={`${alt} — ${leftLabel}`}
            referrerPolicy="no-referrer"
            draggable={false}
            className="absolute inset-0 h-full w-full object-contain pointer-events-none transition-transform duration-150"
            style={imgStyle}
          />
        </div>

        {/* Measured scrim labels */}
        <div className="pointer-events-none absolute top-3 left-3 rounded bg-slate-950/75 px-2 py-1 font-mono text-[11px] font-medium text-white backdrop-blur-sm">
          {leftLabel}
        </div>
        <div className="pointer-events-none absolute top-3 right-3 rounded bg-blue-600/90 px-2 py-1 font-mono text-[11px] font-medium text-white backdrop-blur-sm">
          {rightLabel}
        </div>

        {/* Hairline split divider & handle */}
        <div
          className="pointer-events-none absolute inset-y-0 w-px bg-white shadow-[0_0_6px_rgba(0,0,0,0.65)]"
          style={{ left: `${position}%` }}
        >
          <div className="absolute top-1/2 left-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/80 bg-slate-950/85 text-white shadow-md">
            <svg
              width="16"
              height="16"
              viewBox="0 0 16 16"
              fill="none"
              aria-hidden="true"
            >
              <path
                d="M5.5 4.5L2 8L5.5 11.5M10.5 4.5L14 8L10.5 11.5"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
        </div>
      </div>

      <div className="flex items-center justify-between text-xs text-slate-500">
        <span>Drag handle or use arrow keys to compare</span>
        <span className="font-mono tabular-nums text-slate-700">
          Split {Math.round(position)}%
        </span>
      </div>
    </div>
  );
};
