import { drawPdfLogo, encodePdf, loadPdfLogo, PDF_SCALE } from './reviewPdf';
import type { ContractDraft } from '../api/offers';

const width = 595;
const height = 842;
const ink = '#1a2630';
const border = '#d8dee4';
const pale = '#f0f7f5';
const mint = '#8ef0df';

function cell(ctx: CanvasRenderingContext2D, value: string, x: number, y: number, w: number, h: number, label = false, center = false) {
  ctx.fillStyle = label ? pale : '#fff';
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = border;
  ctx.lineWidth = .8;
  ctx.strokeRect(x + .4, y + .4, w - .8, h - .8);
  ctx.save();
  ctx.beginPath();
  const inset = center ? 2 : 6;
  ctx.rect(x + inset, y, w - inset * 2, h);
  ctx.clip();
  ctx.fillStyle = ink;
  ctx.font = `${label ? 600 : 400} 8px Pretendard, sans-serif`;
  ctx.textAlign = center ? 'center' : 'left';
  ctx.fillText(value, center ? x + w / 2 : x + 7, y + h / 2 + 3);
  ctx.restore();
}
function band(ctx: CanvasRenderingContext2D, value: string, y: number) {
  ctx.fillStyle = mint;
  ctx.fillRect(40, y, 515, 22);
  ctx.fillStyle = ink;
  ctx.font = '600 8px Pretendard, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(value, 297.5, y + 14);
  ctx.textAlign = 'left';
}
function row(ctx: CanvasRenderingContext2D, y: number, leftLabel: string, left: string, rightLabel?: string, right?: string) {
  cell(ctx, leftLabel, 40, y, 84, 22, true);
  if (rightLabel) {
    cell(ctx, left, 124, y, 174, 22);
    cell(ctx, rightLabel, 298, y, 84, 22, true);
    cell(ctx, right ?? '', 382, y, 173, 22);
  } else cell(ctx, left, 124, y, 431, 22);
}
function dateValue(value: string | null) {
  return value ? value.replaceAll('-', '. ') : '확인 필요';
}

/** 서버가 고정한 업체 제안·이삿짐 스냅샷으로 PDF를 그린다. */
export async function downloadContractPdf(draft: ContractDraft) {
  if (!draft.items.length) throw new Error('계약서 초안에 이삿짐 목록이 없어요.');
  await document.fonts.ready;
  const logo = await loadPdfLogo();
  const entries = draft.items;
  // 물품이 4개를 넘으면 표 아래로 줄을 이어 쓰고, 그만큼 페이지를 길게 만든다(여러 장으로 나누지 않는다).
  const rowCount = Math.max(4, entries.length);
  const extra = (rowCount - 4) * 22;
  const pageHeight = height + extra;
  // 모바일 Safari 캔버스 한도(약 1,600만 화소)를 넘지 않도록, 물품이 아주 많으면 배율을 낮춘다.
  const scale = Math.min(PDF_SCALE, Math.sqrt(16_000_000 / (width * pageHeight)));
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(pageHeight * scale);
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('계약서 PDF를 만들 수 없어요.');
  ctx.scale(scale, scale);
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, width, pageHeight);
  drawPdfLogo(ctx, logo, 40, 32, 40, 20);
  ctx.fillStyle = mint;
  ctx.beginPath();
  ctx.roundRect(425, 34, 50, 18, 9);
  ctx.fill();
  ctx.fillStyle = ink;
  ctx.font = '600 8px Pretendard, sans-serif';
  ctx.fillText('계약 초안', 432, 47);
  ctx.font = '400 7px Pretendard, sans-serif';
  ctx.fillText(`문서번호  ${draft.draft_id.slice(0, 12)}`, 480, 47);
  ctx.textAlign = 'center';
  ctx.font = '700 20px Pretendard, sans-serif';
  ctx.fillText('이사화물 표준계약서', 297.5, 88);
  ctx.textAlign = 'left';
  row(ctx, 115, '인수일시', `${dateValue(draft.move.pickup_date)} ${draft.move.start_time ?? ''}`, '인도일시', dateValue(draft.move.delivery_date));
  row(ctx, 137, '발송지', draft.move.origin ?? '확인 필요');
  row(ctx, 159, '배송지', draft.move.destination ?? '확인 필요');
  band(ctx, '이사화물의 주요내역', 181);
  cell(ctx, '번호', 40, 203, 26, 22, true, true);
  cell(ctx, '품목명 및 주요내역', 66, 203, 186, 22, true);
  cell(ctx, '수량/무게/부피', 252, 203, 132, 22, true);
  cell(ctx, '운임단가', 384, 203, 86, 22, true);
  cell(ctx, '금액', 470, 203, 85, 22, true);
  for (let index = 0; index < rowCount; index++) {
    const item = entries[index];
    const y = 225 + index * 22;
    cell(ctx, item ? String(index + 1) : '', 40, y, 26, 22, false, true);
    cell(ctx, item?.label_ko ?? '', 66, y, 186, 22);
    const dimensions = item?.dimensions_cm;
    const size = dimensions && ['width', 'depth', 'height'].every(key => dimensions[key] != null)
      ? `${dimensions.width}×${dimensions.depth}×${dimensions.height}` : '확인 필요';
    cell(ctx, item ? `${item.quantity}개 / ${size}` : '', 252, y, 132, 22);
    cell(ctx, item ? '업체 확인' : '', 384, y, 86, 22);
    cell(ctx, item ? '업체 확인' : '', 470, y, 85, 22);
  }
  ctx.save();
  ctx.translate(0, extra);
  band(ctx, '운 임', 313);
  row(ctx, 335, '운송차량', draft.work.vehicles ?? '확인 필요');
  row(ctx, 357, '작업인원', draft.work.workers ? `${draft.work.workers}명` : '확인 필요', '장비사용내역', draft.work.extra_checks.join(' · ') || '확인 필요');
  row(ctx, 379, '포장 및 정리여부', `${draft.work.included_work.join(' · ') || '확인 필요'} / 고객: ${draft.work.customer_work.join(' · ') || '확인 필요'}`);
  row(ctx, 401, '보관이사 여부 및 장소', draft.charges.storage == null ? '확인 필요' : '업체 확인', '보관기간', '확인 필요');
  row(ctx, 423, '운송상의 주의사항', '물품 상태 및 현장 조건은 업체와 최종 확인');
  band(ctx, '운송내역 및 합계액', 445);
  const won = (value: number | null) => value == null ? '확인 필요' : `${value.toLocaleString('ko-KR')}원`;
  row(ctx, 467, '운임', won(draft.charges.freight), '포장료', won(draft.charges.packing));
  row(ctx, 489, '정리비', won(draft.charges.arrangement), '보관료', won(draft.charges.storage));
  row(ctx, 511, '합계액', `${won(draft.charges.total)}${draft.demo ? ' (시연용)' : ''}`);
  row(ctx, 533, '계약금', won(draft.deposit), '잔금', won(draft.balance));
  row(ctx, 555, '기타특약사항', draft.special_terms ?? '확인 필요');
  ctx.fillStyle = ink;
  ctx.font = '400 8px Pretendard, sans-serif';
  ctx.fillText('이 계약서는 이사화물 운송 합의 내용을 검토하기 위한 초안입니다.', 48, 594);
  ctx.fillText('업체와 고객이 내용·금액을 확인한 뒤 정식 계약을 체결해 주세요.', 48, 608);
  ctx.fillText('계약일  ______년 ____월 ____일', 240, 632);
  band(ctx, '계약 당사자', 646);
  row(ctx, 668, '사업자 상호', `${draft.vendor.name ?? '확인 필요'}${draft.demo ? ' (시연용)' : ''}`, '전화번호', draft.vendor.phone ?? '확인 필요');
  row(ctx, 690, '사업자 주소', draft.vendor.address ?? '확인 필요');
  row(ctx, 712, '사업자등록번호', draft.vendor.business_number ?? '확인 필요', '대표자', draft.vendor.representative ?? '확인 필요');
  row(ctx, 734, '고객 주소', draft.customer.address ?? '확인 필요');
  row(ctx, 756, '고객 연락처', draft.customer.phone ?? '확인 필요', '성명', draft.customer.name ?? '확인 필요');
  ctx.fillStyle = ink;
  ctx.font = '400 7px Pretendard, sans-serif';
  ctx.fillText(`짐싹 · 이사화물 계약서 / ${draft.demo ? '시연용 검토 초안' : '검토 초안'}`, 40, 815);
  ctx.fillText('1 / 1', 530, 815);
  ctx.restore();
  const binary = atob(canvas.toDataURL('image/jpeg', .92).split(',')[1]);
  const image = Uint8Array.from(binary, char => char.charCodeAt(0));
  const url = URL.createObjectURL(encodePdf([image], [pageHeight], [scale]));
  const link = document.createElement('a');
  link.href = url;
  link.download = `짐싹_이사화물_계약서${draft.demo ? '_시연용' : ''}_${draft.draft_id}.pdf`;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
