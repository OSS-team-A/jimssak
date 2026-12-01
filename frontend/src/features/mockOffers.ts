/** SC-11 시연용 업체 제안. 실제 업체 응답이 아니며 API 연결 전까지 구분해서 표시한다. */
export type MovingOffer = {
  id: string;
  companyName: string;
  amountKrw: number;
  moveType: 'standard' | 'semi' | 'full';
  includedWork: string;
  customerWork: string;
  extraCheck: string;
  isDemo: true;
};

export const mockOffers: MovingOffer[] = [
  { id: 'demo-a', companyName: 'A업체', amountKrw: 850000, moveType: 'semi', includedWork: '큰 짐 포장·운반·배치', customerWork: '잔짐 포장·정리', extraCheck: '사다리차 비용 포함 여부', isDemo: true },
  { id: 'demo-b', companyName: 'B업체', amountKrw: 850000, moveType: 'semi', includedWork: '큰 짐 포장·운반·배치', customerWork: '잔짐 포장·정리', extraCheck: '사다리차 비용 포함 여부', isDemo: true },
  { id: 'demo-c', companyName: 'C업체', amountKrw: 850000, moveType: 'semi', includedWork: '큰 짐 포장·운반·배치', customerWork: '잔짐 포장·정리', extraCheck: '사다리차 비용 포함 여부', isDemo: true },
];
