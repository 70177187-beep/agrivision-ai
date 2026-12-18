import axios from 'axios'
import { useQuery } from '@tanstack/react-query'

export type Lang = 'en' | 'ur'
export type Status = 'healthy' | 'diseased' | 'uncertain' | 'unsupported'
export type CropClass = { crop: string; disease: string; label: string; status: 'healthy' | 'diseased' }
export type Candidate = CropClass & { confidence: number }
export type Scan = {
  id: string; name: string; notes: string; field: string; created: string;
  status: Status; candidates: Candidate[]; prediction: Candidate | null; warnings: string[];
  model_version: string; duration_ms: number; explained: boolean; calibrated?: boolean
}
export type Knowledge = {
  name: string; description: string; symptoms: string; causes: string; risk: string;
  prevention: string; management: string; scientific: string | null; sources: string[]; reviewed: string
}
export type Model = { ready: boolean; version?: string; architecture?: string; dataset?: string; threshold?: number; classes: CropClass[]; evaluation?: {
  accuracy: number; top3_accuracy?: number; examples: number; macro_f1?: number; weighted_f1?: number;
  ece_equal_frequency?: number; score_gate_coverage?: number; accepted_accuracy?: number | null
}; external_evaluation?: { accuracy: number; examples: number; accepted: number; source: string } }
export type Settings = { language: Lang; theme: 'light' | 'dark' | 'system'; threshold: number | null }
export type Analytics = {
  total: number; status: Partial<Record<Status, number>>; crops: Record<string, number>;
  diseases: Record<string, number>; activity: Record<string, number>; confidence: Record<string, number>; average_ms: number | null
}

const apiOrigin = import.meta.env.VITE_API_ORIGIN?.trim().replace(/\/+$/, '') ?? ''
export const base = apiOrigin + '/api/v1'
export const hostedBackend = apiOrigin !== '' || import.meta.env.VITE_HOSTED === '1'
export const api = axios.create({ baseURL: base, timeout: 90000 })
export const useApi = <T,>(path: string, enabled = true) =>
  useQuery({ queryKey: [path], enabled, queryFn: async () => (await api.get<T>(path)).data })

export const params = (filters: Record<string, string | number>) =>
  new URLSearchParams(Object.entries(filters).filter(([, value]) => value !== '').map(([key, value]) => [key, String(value)])).toString()

export const percent = (value: number) => new Intl.NumberFormat('en', { style: 'percent', maximumFractionDigits: 1 }).format(value)
export const scorePercent = (value: number) => value >= 0.9995 ? '<100%' : percent(value)
export const scanImage = (id: string, heat = false) => base + '/scans/' + id + '/image' + (heat ? '?heat=true' : '')

