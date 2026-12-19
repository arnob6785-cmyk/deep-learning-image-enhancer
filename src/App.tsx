import React, { useEffect, useState } from 'react';
import type {
  ActiveTab,
  FinalComparisonMap,
  SplitData,
  TrainingHistoryPoint,
} from './types';
import { EnhancerView } from './components/EnhancerView';
import { ValidationGallery } from './components/ValidationGallery';
import { BenchmarksView } from './components/BenchmarksView';
import { ArchitectureView } from './components/ArchitectureView';
import { ReportView } from './components/ReportView';

const NAV_ITEMS: { id: ActiveTab; label: string }[] = [
  { id: 'enhancer', label: 'Enhancer' },
  { id: 'validation', label: 'Validation' },
  { id: 'benchmarks', label: 'Benchmarks' },
  { id: 'architecture', label: 'Architecture' },
  { id: 'report', label: 'Report' },
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>('enhancer');
  const [splitData, setSplitData] = useState<SplitData | null>(null);
  const [finalComparison, setFinalComparison] = useState<FinalComparisonMap | null>(null);
  const [srcnnHistory, setSrcnnHistory] = useState<TrainingHistoryPoint[]>([]);
  const [finetuneHistory, setFinetuneHistory] = useState<TrainingHistoryPoint[]>([]);
  const [residualHistory, setResidualHistory] = useState<TrainingHistoryPoint[]>([]);
  const [selectedFilename, setSelectedFilename] = useState<string>('000000000285.jpg');
  const [uploadTrigger, setUploadTrigger] = useState(0);

  useEffect(() => {
    let cancelled = false;
    async function loadData() {
      try {
        const [splitRes, compRes, srcnnRes, ftRes, resRes] = await Promise.all([
          fetch('/data/split.json'),
          fetch('/data/final_comparison.json'),
          fetch('/data/training_history.json'),
          fetch('/data/finetuning_history.json'),
          fetch('/data/residual_training_history.json'),
        ]);
        if (cancelled) return;

        if (splitRes.ok) setSplitData(await splitRes.json());
        if (compRes.ok) setFinalComparison(await compRes.json());
        if (srcnnRes.ok) setSrcnnHistory(await srcnnRes.json());
        if (ftRes.ok) setFinetuneHistory(await ftRes.json());
        if (resRes.ok) setResidualHistory(await resRes.json());
      } catch (err) {
        console.error('Failed to load benchmark datasets:', err);
      }
    }
    loadData();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleOpenInEnhancer = (filename: string) => {
    setSelectedFilename(filename);
    setActiveTab('enhancer');
  };

  const handleHeaderUpload = () => {
    setActiveTab('enhancer');
    setUploadTrigger((n) => n + 1);
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
      {/* Strict 3-zone Top Bar Contract */}
      <header className="print:hidden sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex max-w-[1320px] items-center justify-between gap-8 px-4 py-3.5 sm:px-6">
          {/* Zone 1: Single wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('enhancer')}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            SRCNN Enhancer
          </button>

          {/* Zone 2: 4 concise single-line nav links */}
          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-6 text-sm font-medium"
          >
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative py-1 transition-colors whitespace-nowrap shrink-0 ${
                    active
                      ? 'text-slate-900'
                      : 'text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                  {active && (
                    <span className="absolute inset-x-0 -bottom-[15px] h-0.5 bg-blue-600" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary action */}
          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleHeaderUpload}
              className="rounded-md bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white transition-colors hover:bg-slate-800 whitespace-nowrap shrink-0"
            >
              Upload Image
            </button>
          </div>
        </div>

        {/* Mobile single-row navigation */}
        <nav
          aria-label="Mobile navigation"
          className="flex md:hidden items-center gap-1 overflow-x-auto border-t border-slate-100 px-4 py-1.5"
        >
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`rounded-md px-3 py-1.5 text-xs font-medium whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-[1320px] flex-1 px-4 py-6 sm:px-6 sm:py-8">
        {activeTab === 'enhancer' && (
          <EnhancerView
            splitData={splitData}
            selectedFilename={selectedFilename}
            onSelectFilename={setSelectedFilename}
            externalUploadTrigger={uploadTrigger}
          />
        )}
        {activeTab === 'validation' && (
          <ValidationGallery
            splitData={splitData}
            onOpenInEnhancer={handleOpenInEnhancer}
          />
        )}
        {activeTab === 'benchmarks' && (
          <BenchmarksView
            finalComparison={finalComparison}
            srcnnHistory={srcnnHistory}
            finetuneHistory={finetuneHistory}
            residualHistory={residualHistory}
          />
        )}
        {activeTab === 'architecture' && <ArchitectureView />}
        {activeTab === 'report' && (
          <ReportView
            splitData={splitData}
            finalComparison={finalComparison}
            onOpenInEnhancer={handleOpenInEnhancer}
          />
        )}
      </main>

      {/* Quiet minimal footer */}
      <footer className="print:hidden border-t border-slate-200 bg-white">
        <div className="mx-auto flex max-w-[1320px] flex-col items-start justify-between gap-2 px-4 py-4 text-xs text-slate-500 sm:flex-row sm:items-center sm:px-6">
          <span>
            Image Enhancement Using SRCNN, Fine-tuned SRCNN &amp; Residual SRCNN
          </span>
          <span className="font-mono tabular-nums">
            50 pairs (40 train / 10 val) · Seed 42 · Browser Float32 inference
          </span>
        </div>
      </footer>
    </div>
  );
};

export default App;
