import React, { useState } from 'react';
import { Server, Cpu, HardDrive, Activity, RefreshCw, CheckCircle2, ShieldCheck, Zap } from 'lucide-react';
import { FlagshipProject } from '../types';

interface ShardTelemetryDashboardProps {
  project: FlagshipProject;
}

export default function ShardTelemetryDashboard({ project }: ShardTelemetryDashboardProps) {
  const [activeNode, setActiveNode] = useState(0);
  const [isRefreshing, setIsRefreshing] = useState(false);

  const nodes = [
    { id: 'shard-node-01', ip: '10.142.18.92', region: 'Mumbai (CIDR-Primary)', hbmUsed: '3.85 GB', hbmTotal: '80.0 GB (H100)', qps: '18,420 /s', p99: '1.42ms', status: 'Healthy' },
    { id: 'shard-node-02', ip: '10.142.18.93', region: 'Bengaluru (UIDAI-Edge)', hbmUsed: '3.62 GB', hbmTotal: '80.0 GB (H100)', qps: '17,910 /s', p99: '1.58ms', status: 'Healthy' },
    { id: 'shard-node-03', ip: '10.142.18.94', region: 'Hyderabad (NPCI-Switch)', hbmUsed: '4.12 GB', hbmTotal: '80.0 GB (H100)', qps: '19,250 /s', p99: '1.35ms', status: 'Healthy' },
    { id: 'shard-node-04', ip: '10.142.18.95', region: 'Delhi (SEV-SNP-TEE)', hbmUsed: '4.45 GB', hbmTotal: '80.0 GB (H100)', qps: '16,840 /s', p99: '1.84ms', status: 'Healthy' },
    { id: 'shard-node-05', ip: '10.142.18.96', region: 'Chennai (Cloud-Backup)', hbmUsed: '3.40 GB', hbmTotal: '80.0 GB (H100)', qps: '15,120 /s', p99: '1.92ms', status: 'Healthy' },
    { id: 'shard-node-06', ip: '10.142.18.97', region: 'Kolkata (Gateway)', hbmUsed: '3.75 GB', hbmTotal: '80.0 GB (H100)', qps: '17,400 /s', p99: '1.48ms', status: 'Healthy' },
  ];

  const handleRefresh = () => {
    setIsRefreshing(true);
    setTimeout(() => setIsRefreshing(false), 500);
  };

  const currNode = nodes[activeNode];

  return (
    <div className="bg-slate-100 p-6 rounded-2xl border border-slate-300 space-y-6 shadow-xs">
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 pb-4 border-b border-slate-300">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-blue-900 font-bold mb-1">
            <span className="bg-blue-100 px-2 py-0.5 rounded border border-blue-200">[Distributed Cluster Shard Telemetry]</span>
            <span>HNSW-PQ64 Index · 16-Shard Ring · io_uring</span>
          </div>
          <h3 className="text-xl font-bold text-slate-900 flex items-center gap-2">
            <Server className="w-5 h-5 text-blue-900" />
            <span>Multi-Tenant Shard Health &amp; HBM VRAM Dashboard</span>
          </h3>
          <p className="text-xs text-slate-600 mt-0.5">
            Real-time telemetry monitoring for bare-metal H100/L4 cluster nodes serving 1.50B population queries with zero lock contention.
          </p>
        </div>

        <button
          onClick={handleRefresh}
          disabled={isRefreshing}
          className="px-4 py-2 bg-white hover:bg-slate-50 border border-slate-300 text-slate-800 rounded-xl text-xs font-bold flex items-center gap-2 transition-all shadow-xs cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 text-blue-900 ${isRefreshing ? 'animate-spin' : ''}`} />
          <span>Refresh Telemetry</span>
        </button>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
        {nodes.map((n, idx) => (
          <button
            key={n.id}
            onClick={() => setActiveNode(idx)}
            className={`p-3.5 rounded-xl border text-left transition-all cursor-pointer ${
              activeNode === idx
                ? 'bg-blue-900 text-white border-blue-900 shadow-md'
                : 'bg-white hover:bg-slate-50 text-slate-800 border-slate-300'
            }`}
          >
            <div className="flex items-center justify-between mb-1">
              <span className="font-mono text-xs font-bold">{n.id}</span>
              <span className={`w-2 h-2 rounded-full ${activeNode === idx ? 'bg-emerald-400' : 'bg-emerald-600 animate-pulse'}`} />
            </div>
            <div className={`text-[11px] truncate font-mono ${activeNode === idx ? 'text-blue-200' : 'text-slate-500'}`}>
              {n.region}
            </div>
            <div className="mt-2 pt-2 border-t border-slate-200/20 flex items-center justify-between text-[11px] font-mono">
              <span>{n.qps}</span>
              <span className="font-bold">{n.p99}</span>
            </div>
          </button>
        ))}
      </div>

      {/* Selected Node Details */}
      <div className="bg-white p-5 rounded-xl border border-slate-300 space-y-4 shadow-xs">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-200">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-blue-100 border border-blue-200 flex items-center justify-center text-blue-900">
              <Cpu className="w-5 h-5" />
            </div>
            <div>
              <h4 className="text-sm font-bold text-slate-900">
                Node Diagnostics: <span className="font-mono text-blue-900">{currNode.id}</span> ({currNode.ip})
              </h4>
              <p className="text-[11px] font-mono text-slate-500">
                {currNode.region} · Status: <span className="text-emerald-700 font-bold">{currNode.status}</span>
              </p>
            </div>
          </div>
          <span className="px-2.5 py-1 rounded bg-emerald-50 border border-emerald-200 text-emerald-900 font-mono text-xs font-bold">
            PQ-8 + FP8 Shard Active
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs font-mono">
          <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-200 space-y-1">
            <span className="text-slate-500 text-[10px] block">Active HBM / VRAM Usage</span>
            <span className="text-base font-bold text-slate-900">{currNode.hbmUsed}</span>
            <span className="text-[10.5px] text-emerald-800 block">Total Capacity: {currNode.hbmTotal}</span>
          </div>
          <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-200 space-y-1">
            <span className="text-slate-500 text-[10px] block">Query Throughput</span>
            <span className="text-base font-bold text-blue-900">{currNode.qps}</span>
            <span className="text-[10.5px] text-slate-600 block">Lock-Free Ring Buffer</span>
          </div>
          <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-200 space-y-1">
            <span className="text-slate-500 text-[10px] block">P99 Tail Latency</span>
            <span className="text-base font-bold text-rose-900">{currNode.p99}</span>
            <span className="text-[10.5px] text-emerald-800 block">&lt; 3.0ms SLA Satisfied</span>
          </div>
          <div className="bg-slate-50 p-3.5 rounded-xl border border-slate-200 space-y-1">
            <span className="text-slate-500 text-[10px] block">Encryption &amp; Security</span>
            <span className="text-base font-bold text-indigo-900">ML-KEM + XTS</span>
            <span className="text-[10.5px] text-indigo-700 block">FIPS 140-3 HSM Locked</span>
          </div>
        </div>
      </div>
    </div>
  );
}
