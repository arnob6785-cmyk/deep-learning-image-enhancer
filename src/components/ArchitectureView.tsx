import React from 'react';

const LAYER_ROWS = [
  {
    name: 'conv1',
    type: 'Conv2d + ReLU',
    shape: '3 → 64 ch, 9×9, pad=4',
    weights: '15,552',
    bias: '64',
    total: '15,616',
    role: 'Patch extraction & representation',
  },
  {
    name: 'conv2',
    type: 'Conv2d + ReLU',
    shape: '64 → 32 ch, 1×1, pad=0',
    weights: '2,048',
    bias: '32',
    total: '2,080',
    role: 'Non-linear feature mapping',
  },
  {
    name: 'conv3',
    type: 'Conv2d (linear)',
    shape: '32 → 3 ch, 5×5, pad=2',
    weights: '2,400',
    bias: '3',
    total: '2,403',
    role: 'RGB reconstruction (zero-init in Residual SRCNN)',
  },
];

const HYPERPARAMS = [
  { label: 'Optimizer', value: 'Adam' },
  { label: 'Learning Rate', value: '0.0001 (1e-4)' },
  { label: 'Loss Function', value: 'Mean Squared Error (MSE)' },
  { label: 'Patch Size', value: '64 × 64 px' },
  { label: 'Batch Size', value: '8' },
  { label: 'Basic / Residual Epochs', value: '20' },
  { label: 'Fine-tuning Epochs', value: '+30 (from best SRCNN)' },
  { label: 'Dataset Split', value: '40 train / 10 val (seed 42)' },
];

export const ArchitectureView: React.FC = () => {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-balance text-2xl font-semibold tracking-tight text-slate-900 md:text-3xl">
          Model Architecture & Methodology
        </h1>
        <p className="mt-1 max-w-2xl text-sm text-slate-600">
          Structural comparison between Basic SRCNN, Fine-tuned SRCNN, and Residual SRCNN as implemented in the repository.
        </p>
      </div>

      {/* Inline SVG Architecture Diagram */}
      <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Residual SRCNN Forward Pass
          </h2>
          <span className="font-mono text-xs text-slate-500">
            Output = clamp(Input + conv3(relu(conv2(relu(conv1(Input))))), 0, 1)
          </span>
        </div>

        <div className="overflow-x-auto pb-2">
          <svg
            viewBox="0 0 920 220"
            className="w-full min-w-[680px] h-auto"
            role="img"
            aria-label="Residual SRCNN architecture diagram showing skip connection from input to output summation"
          >
            <defs>
              <marker
                id="arrow-slate"
                markerWidth="8"
                markerHeight="8"
                refX="7"
                refY="4"
                orient="auto"
              >
                <path d="M0,1 L7,4 L0,7 Z" fill="#475569" />
              </marker>
              <marker
                id="arrow-blue"
                markerWidth="8"
                markerHeight="8"
                refX="7"
                refY="4"
                orient="auto"
              >
                <path d="M0,1 L7,4 L0,7 Z" fill="#2563eb" />
              </marker>
            </defs>

            {/* Global Residual Skip Path */}
            <path
              d="M 110 115 L 110 38 L 760 38 L 760 95"
              fill="none"
              stroke="#2563eb"
              strokeWidth="2"
              strokeDasharray="6 4"
              markerEnd="url(#arrow-blue)"
            />
            <rect x="330" y="22" width="215" height="28" rx="4" fill="#eff6ff" stroke="#bfdbfe" />
            <text
              x="437"
              y="40"
              textAnchor="middle"
              fontSize="11"
              fontFamily="IBM Plex Mono, monospace"
              fill="#1d4ed8"
              fontWeight="500"
            >
              Identity Skip Connection (x)
            </text>

            {/* Input Box */}
            <rect x="20" y="95" width="110" height="72" rx="6" fill="#f8fafc" stroke="#cbd5e1" strokeWidth="1.5" />
            <text x="75" y="126" textAnchor="middle" fontSize="12" fontWeight="600" fill="#0f172a">
              Input LR
            </text>
            <text x="75" y="145" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#64748b">
              3 × H × W
            </text>

            <line x1="130" y1="131" x2="178" y2="131" stroke="#475569" strokeWidth="1.5" markerEnd="url(#arrow-slate)" />

            {/* Conv1 */}
            <rect x="180" y="95" width="145" height="72" rx="6" fill="#f1f5f9" stroke="#94a3b8" strokeWidth="1.5" />
            <text x="252" y="120" textAnchor="middle" fontSize="12" fontWeight="600" fill="#0f172a">
              conv1 + ReLU
            </text>
            <text x="252" y="138" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#334155">
              3→64 · 9×9 · pad 4
            </text>
            <text x="252" y="153" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#64748b">
              15,616 params
            </text>

            <line x1="325" y1="131" x2="373" y2="131" stroke="#475569" strokeWidth="1.5" markerEnd="url(#arrow-slate)" />

            {/* Conv2 */}
            <rect x="375" y="95" width="145" height="72" rx="6" fill="#f1f5f9" stroke="#94a3b8" strokeWidth="1.5" />
            <text x="447" y="120" textAnchor="middle" fontSize="12" fontWeight="600" fill="#0f172a">
              conv2 + ReLU
            </text>
            <text x="447" y="138" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#334155">
              64→32 · 1×1 · pad 0
            </text>
            <text x="447" y="153" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#64748b">
              2,080 params
            </text>

            <line x1="520" y1="131" x2="568" y2="131" stroke="#475569" strokeWidth="1.5" markerEnd="url(#arrow-slate)" />

            {/* Conv3 */}
            <rect x="570" y="95" width="145" height="72" rx="6" fill="#eff6ff" stroke="#2563eb" strokeWidth="1.5" />
            <text x="642" y="120" textAnchor="middle" fontSize="12" fontWeight="600" fill="#0f172a">
              conv3 (Residual)
            </text>
            <text x="642" y="138" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#1e40af">
              32→3 · 5×5 · pad 2
            </text>
            <text x="642" y="153" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#64748b">
              2,403 params (0-init)
            </text>

            <line x1="715" y1="131" x2="738" y2="131" stroke="#475569" strokeWidth="1.5" markerEnd="url(#arrow-slate)" />

            {/* Add node */}
            <circle cx="760" cy="131" r="20" fill="#2563eb" />
            <text x="760" y="137" textAnchor="middle" fontSize="20" fontWeight="600" fill="#ffffff">
              +
            </text>

            <line x1="780" y1="131" x2="808" y2="131" stroke="#475569" strokeWidth="1.5" markerEnd="url(#arrow-slate)" />

            {/* Output Box */}
            <rect x="810" y="95" width="95" height="72" rx="6" fill="#f8fafc" stroke="#0f172a" strokeWidth="1.5" />
            <text x="857" y="126" textAnchor="middle" fontSize="12" fontWeight="600" fill="#0f172a">
              Enhanced
            </text>
            <text x="857" y="145" textAnchor="middle" fontSize="10" fontFamily="IBM Plex Mono, monospace" fill="#64748b">
              clamp [0, 1]
            </text>

            {/* Caption */}
            <text x="447" y="198" textAnchor="middle" fontSize="11" fill="#64748b">
              Basic SRCNN and Fine-tuned SRCNN share the identical 3-layer stack without the blue identity skip connection.
            </text>
          </svg>
        </div>
      </div>

      {/* Parameter Table & Hyperparameters */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1.4fr_1fr]">
        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Layer & Parameter Breakdown
          </h2>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2 pr-3 font-medium">Layer</th>
                  <th className="py-2 px-2 font-medium">Shape</th>
                  <th className="py-2 px-2 font-medium text-right">Weights</th>
                  <th className="py-2 px-2 font-medium text-right">Bias</th>
                  <th className="py-2 pl-2 font-medium text-right">Total</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {LAYER_ROWS.map((layer) => (
                  <tr key={layer.name}>
                    <td className="py-2.5 pr-3">
                      <div className="font-mono font-semibold text-slate-900">{layer.name}</div>
                      <div className="text-[11px] text-slate-500">{layer.role}</div>
                    </td>
                    <td className="py-2.5 px-2 font-mono text-[11px] text-slate-700 whitespace-nowrap">
                      {layer.shape}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-600">
                      {layer.weights}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-600">
                      {layer.bias}
                    </td>
                    <td className="py-2.5 pl-2 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {layer.total}
                    </td>
                  </tr>
                ))}
                <tr className="bg-slate-50 font-semibold">
                  <td className="py-2.5 pr-3 text-slate-900" colSpan={2}>
                    Total Trainable Parameters (80,396 bytes float32)
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700">
                    20,000
                  </td>
                  <td className="py-2.5 px-2 text-right font-mono tabular-nums text-slate-700">
                    99
                  </td>
                  <td className="py-2.5 pl-2 text-right font-mono tabular-nums text-blue-700">
                    20,099
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-lg border border-slate-200 bg-white p-5">
          <h2 className="mb-3 text-sm font-semibold text-slate-900">
            Training Configuration
          </h2>
          <dl className="divide-y divide-slate-100 text-xs">
            {HYPERPARAMS.map((item) => (
              <div key={item.label} className="flex items-center justify-between gap-4 py-2.5">
                <dt className="text-slate-600">{item.label}</dt>
                <dd className="font-mono font-medium text-slate-900 text-right tabular-nums">
                  {item.value}
                </dd>
              </div>
            ))}
          </dl>
        </div>
      </div>

      {/* Methodology Notes & Limitations from README */}
      <div className="rounded-lg border border-slate-200 bg-white p-5 space-y-3">
        <h2 className="text-sm font-semibold text-slate-900">
          Experimental Notes & Limitations
        </h2>
        <div className="grid grid-cols-1 gap-4 text-xs leading-relaxed text-slate-600 md:grid-cols-2">
          <ul className="space-y-1.5 list-disc pl-4">
            <li>The dataset contains 50 RGB JPEG image pairs (40 training, 10 validation, fixed seed 42).</li>
            <li>The supplied LR and HR images share identical dimensions; the reported baseline is the provided LR input itself rather than a separately downscaled bicubic baseline.</li>
            <li>Original model training and checkpoint evaluation were executed on CPU in PyTorch.</li>
          </ul>
          <ul className="space-y-1.5 list-disc pl-4">
            <li>This web app extracts the exact raw float32 weights from all three <span className="font-mono">.pth</span> checkpoints (<span className="font-mono">80.4 KB</span> each) and executes the identical 3-layer convolution stack in a browser Web Worker.</li>
            <li>No Python backend or GPU is required at runtime; training scripts are not executed in the browser.</li>
          </ul>
        </div>
      </div>
    </div>
  );
};
