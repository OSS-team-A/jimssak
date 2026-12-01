import { apiRequest } from './client';
import type { AnalysisItem } from '../types/move';

export type ComparisonItem = {
  item_id: string; label_ko: string; quantity: number;
  dimensions_cm: AnalysisItem['dimensions_cm'];
  disassembly_possible: boolean | null;
  result: 'ok' | 'changed' | 'missing'; reasons: string[];
  before_photos: { time_ms: number; image_url: string | null }[];
  after_photos: { time_ms: number; image_url: string | null }[];
  needs_check: boolean; user_check: 'confirmed' | 'not_found' | null;
};
export type Comparison = {
  status: 'not_started' | 'queued' | 'running' | 'completed' | 'failed';
  comparison_id: string | null; progress: number; demo: boolean;
  error: { code?: string; message?: string; retryable?: boolean } | null;
  items: ComparisonItem[];
  summary: { ok: number; changed: number; missing: number; unchecked: number; confirmed: number; needs_attention: number };
  reviewed_at: string | null;
};
const path = (moveId: string) => `/api/v1/moves/${encodeURIComponent(moveId)}/comparison`;
const headers = (guestToken: string) => ({ 'Content-Type': 'application/json', ...(guestToken ? { 'X-Guest-Token': guestToken } : {}) });
export const getComparison = (moveId: string, guestToken: string) => apiRequest<Comparison>(path(moveId), { headers: guestToken ? { 'X-Guest-Token': guestToken } : undefined });
export const checkComparisonItem = (moveId: string, guestToken: string, comparisonId: string, itemId: string, userCheck: 'confirmed' | 'not_found') => apiRequest<Comparison>(`${path(moveId)}/items/${encodeURIComponent(itemId)}`, { method: 'PATCH', headers: headers(guestToken), body: JSON.stringify({ comparison_id: comparisonId, user_check: userCheck }) });
export const completeComparison = (moveId: string, guestToken: string, comparisonId: string) => apiRequest<Comparison>(`${path(moveId)}/complete`, { method: 'POST', headers: headers(guestToken), body: JSON.stringify({ comparison_id: comparisonId }) });
export const retryComparison = (moveId: string, guestToken: string, comparisonId: string) => apiRequest<Comparison>(`${path(moveId)}/retry`, { method: 'POST', headers: headers(guestToken), body: JSON.stringify({ comparison_id: comparisonId }) });
