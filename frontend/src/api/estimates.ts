import { apiRequest } from './client';

export type EstimateCards = { general: number; semi_pack: number; full_pack: number };
export type MoveEstimate = { ajd: EstimateCards; yes2404: EstimateCards; assumptions: string[] };

export const createMoveEstimate = (moveId: string, guestToken: string) =>
  apiRequest<MoveEstimate>(`/api/v1/moves/${encodeURIComponent(moveId)}/estimate`, {
    method: 'POST',
    headers: guestToken ? { 'X-Guest-Token': guestToken } : undefined,
  });
