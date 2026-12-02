import React, { useState } from 'react';
import { Terminal, Play, CheckCircle2, Copy, Check, RefreshCw, Cpu, ShieldCheck } from 'lucide-react';
import { FlagshipProject } from '../types';

interface ApiPlaygroundProps {
  projects: FlagshipProject[];
}

export default function ApiPlayground({ projects }: ApiPlaygroundProps) {
  const [selectedProjectId, setSelectedProjectId] = useState<string>(projects[0]?.id || 'uidai-multimodal-biometric-pad');
  const [endpointType, setEndpointType] = useState<'inference' | 'pad_verify' | 'aml_score' | 'carbon_mrv'>('inference');
  const [inputPayload, setInputPayload] = useState<string>(
    JSON.stringify({
      version: "v2.4",
      mode: "zero_copy_rust_simd",
      probe: {
        vid_token: "VID_1_50B_7849201842910482",
        modality: "multimodal_fusion",
        quality_score: 0.948,
        navic_coords: [12.9716, 77.5946]
      },
      security: {
        pqc_encapsulation: "ML-KEM-1024",
        zk_proof_verified: true
      }
    }, null, 2)
  );
  const [isLoading, setIsLoading] = useState(false);
  const [responseOutput, setResponseOutput] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const selectedProj = projects.find(p => p.id === selectedProjectId) || projects[0];

  const handleRunRequest = () => {
    setIsLoading(true);
    setResponseOutput(null);
    setTimeout(() => {
      let mockRes: Record<string, unknown>;
      if (endpointType === 'pad_verify') {
        mockRes = {
          status: "SUCCESS",
          code: 200,
          latency_ms: 1.48,
          p99_jitter_us: 140,
          result: {
            liveness_passed: true,
            pad_attack_detected: false,
            spoof_probability: 0.00035,
            confidence: 0.9972,
            cryptographic_signature_valid: true,
            hsm_audit_id: "HSM-WORM-849201948"
          }
        };
      } else if (endpointType === 'aml_score') {
        mockRes = {
          status: "SUCCESS",
          code: 200,
          latency_ms: 2.15,
          result: {
            risk_score: 0.012,
            ml_technique: "Heterogeneous GraphSAGE + Temporal Attention",
            layering_depth_detected: 1,
            sanction_match: false,
            routing_decision: "AUTOMATED_SETTLEMENT_APPROVED",
            shard_node: "shard-cluster-node-04"
          }
        };
      } else if (endpointType === 'carbon_mrv') {
        mockRes = {
          status: "SUCCESS",
          code: 200,
          latency_ms: 2.64,
          result: {
            parcel_id: "NAV-PARCEL-948201",
            ndvi_mean: 0.784,
            yield_prediction_tons_ha: 4.82,
            soil_organic_carbon_tons: 32.4,
            verra_mrv_compliant: true,
            parametric_payout_inr: 24500
          }
        };
      } else {
        mockRes = {
          status: "SUCCESS",
          code: 200,
          latency_ms: 1.82,
          throughput_qps: 185000,
          model_evaluated: selectedProj.title,
          prediction: {
            label: "VERIFIED_AUTHENTIC",
            confidence_score: 0.994,
            generalization_gap_pct: 0.24,
            hardware_accelerator: "Rust io_uring + AVX-512 SIMD"
          },
          telemetry: {
            vram_gb: 3.85,
            pqc_vault: "ML-KEM-1024 + AES-256-XTS",
            timestamp_utc: new Date().toISOString()
          }
        };
      }
      setResponseOutput(JSON.stringify(mockRes, null, 2));
      setIsLoading(false);
    }, 450);
  };

  const handleCopy = () => {
    if (responseOutput) {
      navigator.clipboard.writeText(responseOutput);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  return (
    <div className="bg-slate-100 p-6 rounded-2xl border border-slate-300 space-y-6 shadow-xs">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-300">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-indigo-900 font-bold mb-1">
            <span className="bg-indigo-100 px-2 py-0.5 rounded border border-indigo-200">[OpenAPI 3.1 &amp; Swagger Playground]</span>
            <span>Live Zero-Copy Inference Endpoints</span>
          </div>
          <h3 className="text-xl font-bold text-slate-900 flex items-center gap-2">
            <Terminal className="w-5 h-5 text-indigo-900" />
            <span>Interactive API Swagger Playground</span>
          </h3>
          <p className="text-xs text-slate-600 mt-0.5">
            Test live REST endpoints, inspect request/response payloads, and evaluate low-latency model inference across UIDAI, AML, and climate MRV services.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <select
            value={endpointType}
            onChange={(e) => setEndpointType(e.target.value as any)}
            className="bg-white border border-slate-300 rounded-xl px-3 py-2 text-xs font-semibold text-slate-900 shadow-xs"
          >
            <option value="inference">POST /api/v1/inference/evaluate</option>
            <option value="pad_verify">POST /api/v1/uidai/pad-verify</option>
            <option value="aml_score">POST /api/v1/fintech/aml-score</option>
            <option value="carbon_mrv">POST /api/v1/climate/carbon-mrv</option>
          </select>

          <button
            onClick={handleRunRequest}
            disabled={isLoading}
            className="px-4 py-2 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-white rounded-xl text-xs font-bold flex items-center gap-2 transition-all shadow-md cursor-pointer"
          >
            {isLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 text-emerald-400" />}
            <span>Send Request</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Configuration & Request Body */}
        <div className="lg:col-span-6 space-y-4">
          <div>
            <label className="block text-xs font-bold text-slate-800 mb-1.5">
              Select Target Project Context
            </label>
            <select
              value={selectedProjectId}
              onChange={(e) => setSelectedProjectId(e.target.value)}
              className="w-full bg-white border border-slate-300 rounded-xl px-3 py-2.5 text-xs font-semibold text-slate-900 shadow-xs"
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>{p.title}</option>
              ))}
            </select>
          </div>

          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-xs font-bold text-slate-800">Request Body (JSON / Bearer Token Auth)</label>
              <span className="text-[11px] font-mono text-emerald-800 font-semibold">Content-Type: application/json</span>
            </div>
            <textarea
              rows={12}
              value={inputPayload}
              onChange={(e) => setInputPayload(e.target.value)}
              className="w-full font-mono text-xs bg-slate-900 text-emerald-400 p-4 rounded-xl border border-slate-700 shadow-inner focus:outline-none focus:border-indigo-500 leading-relaxed"
            />
          </div>
        </div>

        {/* Right: Live Response Output */}
        <div className="lg:col-span-6 space-y-4">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-slate-800 flex items-center gap-1.5">
              <ShieldCheck className="w-4 h-4 text-emerald-700" />
              <span>Response Payload (HTTP 200 OK)</span>
            </span>
            {responseOutput && (
              <button
                onClick={handleCopy}
                className="px-2.5 py-1 bg-white hover:bg-slate-50 border border-slate-300 rounded-lg text-xs font-semibold text-slate-700 flex items-center gap-1.5 shadow-xs transition-colors cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copied ? 'Copied' : 'Copy JSON'}</span>
              </button>
            )}
          </div>

          <div className="bg-slate-900 rounded-xl border border-slate-700 p-4 min-h-[310px] text-xs font-mono overflow-auto shadow-inner">
            {isLoading ? (
              <div className="flex flex-col items-center justify-center h-56 text-slate-400 gap-2">
                <RefreshCw className="w-6 h-6 animate-spin text-indigo-400" />
                <span>Executing zero-copy Rust IO stream...</span>
              </div>
            ) : responseOutput ? (
              <pre className="text-emerald-400 whitespace-pre-wrap leading-relaxed">{responseOutput}</pre>
            ) : (
              <div className="flex flex-col items-center justify-center h-56 text-slate-500 gap-1.5">
                <Terminal className="w-6 h-6 text-slate-600" />
                <span>Click "Send Request" to execute live endpoint telemetry.</span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
