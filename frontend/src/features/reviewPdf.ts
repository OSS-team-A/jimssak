import { getMove } from '../api/moves';
import type { ReviewDraft } from './review';
import type { InventoryItem, MoveSnapshot } from '../types/move';
import { inventorySize } from './inventoryMeasurements';
import logoUrl from '../assets/logo.png';

type PdfInput = {
  moveId: string;
  guestToken: string;
  draft: ReviewDraft;
  items: InventoryItem[];
  added: { label: string; quantity: number }[];
};

const W = 595;
const H = 842;
/** PDF 한 장을 그리는 캔버스 배율. 3이면 약 216dpi로, 로고와 글자가 확대해도 덜 깨진다. */
export const PDF_SCALE = 3;
const ink = '#1a2630';
const line = '#d8dee4';
const pale = '#f0f7f5';
const mint = '#8ef0df';

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, radius: number, fill: string) {
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, radius);
  ctx.fill();
}

function text(ctx: CanvasRenderingContext2D, value: string, x: number, y: number, size = 9, weight = 400, color = ink) {
  ctx.fillStyle = color;
  ctx.font = `${weight} ${size}px Pretendard, sans-serif`;
  ctx.fillText(value, x, y);
}

function cell(ctx: CanvasRenderingContext2D, value: string, x: number, y: number, width: number, height: number, label = false) {
  ctx.fillStyle = label ? pale : '#fff';
  ctx.fillRect(x, y, width, height);
  ctx.strokeStyle = line;
  ctx.lineWidth = .8;
  ctx.strokeRect(x + .4, y + .4, width - .8, height - .8);
  ctx.save();
  ctx.beginPath();
  ctx.rect(x + 6, y, width - 12, height);
  ctx.clip();
  text(ctx, value, x + 7, y + height / 2 + 3, 8, label ? 600 : 400);
  ctx.restore();
}

/** 칸 너비에 맞춰 글자 단위로 줄을 나눈다(한글은 띄어쓰기가 없어도 넘치지 않게). 줄바꿈 문자도 지킨다. */
function wrapText(ctx: CanvasRenderingContext2D, value: string, width: number, size = 8, weight = 400) {
  ctx.font = `${weight} ${size}px Pretendard, sans-serif`;
  const lines: string[] = [];
  for (const paragraph of value.split('\n')) {
    let current = '';
    for (const char of paragraph) {
      if (current && ctx.measureText(current + char).width > width) { lines.push(current.trimEnd()); current = char.trimStart(); }
      else current += char;
    }
    lines.push(current);
  }
  return lines;
}

const ROW_LINE = 11;
/** 여러 줄 칸. 줄 수가 많으면 행 높이가 늘어나고, 글자는 세로 가운데에 둔다. */
function multiCell(ctx: CanvasRenderingContext2D, lines: string[], x: number, y: number, width: number, height: number) {
  cell(ctx, '', x, y, width, height);
  const top = y + (height - lines.length * ROW_LINE) / 2 + 8;
  lines.forEach((lineText, index) => text(ctx, lineText, x + 7, top + index * ROW_LINE, 8));
}

function sectionTitle(ctx: CanvasRenderingContext2D, number: number, title: string, y: number) {
  roundRect(ctx, 40, y, 18, 18, 9, '#40d9c2');
  text(ctx, String(number), 46, y + 12, 9, 700);
  text(ctx, title, 65, y + 13, 11, 700);
}

function place(record: MoveSnapshot | null, side: 'origin' | 'destination') {
  const value = record?.data[side].value;
  if (!value) return '입력되지 않음';
  const floor = value.floor == null ? '' : value.floor === -1 ? ' · 지하' : ` · ${value.floor}층`;
  return `${value.road_address}${value.detail_address ? ` ${value.detail_address}` : ''}${floor}`;
}

function building(record: MoveSnapshot | null, side: 'origin' | 'destination') {
  const value = record?.data[side].value;
  if (!value) return '확인 필요';
  const floor = value.floor == null ? '층수 확인 필요' : value.floor === -1 ? '지하' : `${value.floor}층`;
  const elevator = value.elevator === 'available' ? '엘리베이터 있음' : value.elevator === 'unavailable' ? '엘리베이터 없음' : '엘리베이터 확인 필요';
  return `${floor} · ${elevator}`;
}

/** 페이지마다 높이가 다를 수 있다(계약서는 물품 수만큼 길어진다). 높이를 주지 않으면 A4. */
export function encodePdf(images: Uint8Array[], heights: number[] = [], scales: number[] = []) {
  const encoder = new TextEncoder();
  const chunks: Uint8Array[] = [];
  let offset = 0;
  const offsets = [0];
  const add = (data: string | Uint8Array) => {
    const bytes = typeof data === 'string' ? encoder.encode(data) : data;
    chunks.push(bytes);
    offset += bytes.length;
  };
  const object = (id: number, content: string | Uint8Array, tail = '') => {
    offsets[id] = offset;
    add(`${id} 0 obj\n`);
    add(content);
    add(`${tail}\nendobj\n`);
  };
  add('%PDF-1.4\n');
  const pageIds = images.map((_, index) => 3 + index * 3);
  object(1, '<< /Type /Catalog /Pages 2 0 R >>');
  object(2, `<< /Type /Pages /Kids [${pageIds.map(id => `${id} 0 R`).join(' ')}] /Count ${images.length} >>`);
  images.forEach((jpeg, index) => {
    const page = pageIds[index];
    const pageHeight = heights[index] ?? H;
    const scale = scales[index] ?? PDF_SCALE;
    object(page, `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${W} ${pageHeight}] /Resources << /XObject << /Im${index} ${page + 1} 0 R >> >> /Contents ${page + 2} 0 R >>`);
    offsets[page + 1] = offset;
    add(`${page + 1} 0 obj\n<< /Type /XObject /Subtype /Image /Width ${Math.round(W * scale)} /Height ${Math.round(pageHeight * scale)} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpeg.length} >>\nstream\n`);
    add(jpeg);
    add('\nendstream\nendobj\n');
    const draw = `q ${W} 0 0 ${pageHeight} 0 0 cm /Im${index} Do Q`;
    object(page + 2, `<< /Length ${encoder.encode(draw).length} >>\nstream\n${draw}\nendstream`);
  });
  const xref = offset;
  add(`xref\n0 ${offsets.length}\n0000000000 65535 f \n`);
  for (let id = 1; id < offsets.length; id++) add(`${String(offsets[id]).padStart(10, '0')} 00000 n \n`);
  add(`trailer\n<< /Size ${offsets.length} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`);
  return new Blob(chunks as BlobPart[], { type: 'application/pdf' });
}

export async function loadPdfLogo() {
  const image = new Image();
  image.src = logoUrl;
  await image.decode();
  return image;
}

/** 화면 상단 로고(.brand-logo, object-fit: cover)와 같은 영역을 원본 해상도에서 잘라 그린다. */
export function drawPdfLogo(ctx: CanvasRenderingContext2D, logo: HTMLImageElement, x: number, y: number, w: number, h: number) {
  const scale = Math.max(w / logo.naturalWidth, h / logo.naturalHeight);
  const sw = w / scale;
  const sh = h / scale;
  ctx.drawImage(logo, (logo.naturalWidth - sw) / 2, (logo.naturalHeight - sh) / 2, sw, sh, x, y, w, h);
}

export async function downloadReviewPdf({ moveId, guestToken, draft, items, added }: PdfInput) {
  if (!items.some(item => item.quantity > 0) && !added.some(item => item.quantity > 0)) throw new Error('명세서에 담을 물품이 없어요.');
  const record = await getMove(moveId, guestToken);
  if (record.data.origin.status !== 'filled' || record.data.destination.status !== 'filled' || record.data.schedule.status !== 'filled') {
    throw new Error('출발지, 도착지와 이사 일정을 먼저 입력해주세요.');
  }
  await document.fonts.ready;
  const logo = await loadPdfLogo();
  const entries = [
    ...items.filter(item => item.quantity > 0).map(item => ({ label: item.label_ko, quantity: item.quantity, size: inventorySize(item), disassembly: item.disassembly_required == null ? '확인 필요' : item.disassembly_required ? '분리 필요' : '해당 없음', note: item.notes || item.review_reasons.join(', ') || '해당 없음' })),
    ...added.filter(item => item.quantity > 0).map(item => ({ label: item.label, quantity: item.quantity, size: '확인 필요', disassembly: '확인 필요', note: '직접 추가' })),
  ];
  // 이사 후 다른 탭·기기에서 받으면 이사 유형을 알 수 없어 '확인 필요'로 적는다(이사 전 채팅은 유형을 고른 뒤에만 받을 수 있다).
  const moveType = draft.selectedMoveType ? { standard: '일반 이사', semi: '반포장 이사', full: '포장 이사' }[draft.selectedMoveType] : '확인 필요';
  const schedule = record?.data.schedule.value;
  const date = schedule ? `${schedule.move_date} · ${schedule.start_time.slice(0, 5)}` : '입력되지 않음';
  // 물품이 9개를 넘으면 물품 표 아래로 줄을 이어 쓰고 그만큼 페이지를 길게 만든다(2쪽에 1~3번 항목을 다시 그리지 않는다).
  let image = new Uint8Array();
  // 예상 무게는 명세서에서 뺐다(팀 결정). 그 폭은 특이사항 칸에 준다.
  const widths = [28, 48, 68, 34, 95, 70, 172];
  const headers = ['No.', '공간', '물품', '수량', '예상 크기(cm)', '분리 여부', '특이사항'];
  // 긴 물품 이름·특이사항은 줄을 바꿔 다 보여주고, 그만큼 행을 높인다.
  const measure = document.createElement('canvas').getContext('2d');
  if (!measure) throw new Error('PDF 문서를 만들 수 없어요.');
  const rows = entries.map((entry, index) => {
    const cells = [String(index + 1), '미분류', entry.label, `${entry.quantity}개`, entry.size, entry.disassembly, entry.note]
      .map((value, column) => wrapText(measure, value, widths[column] - 14));
    return { cells, height: Math.max(26, Math.max(...cells.map(lines => lines.length)) * ROW_LINE + 10) };
  });
  const rowsHeight = rows.reduce((sum, row) => sum + row.height, 0);
  const note = draft.notes.map(entry => entry.text).join(' · ') || '업체와 실제 작업 조건을 확인해주세요.';
  const memoLines = wrapText(measure, note, 425);
  const memoHeight = Math.max(48, memoLines.length * 13 + 10);
  const pageHeight = H + Math.max(0, rowsHeight - 9 * 26) + (memoHeight - 48);
  // 모바일 Safari 캔버스 한도(약 1,600만 화소)를 넘지 않도록, 물품이 아주 많으면 배율을 낮춘다.
  const scale = Math.min(PDF_SCALE, Math.sqrt(16_000_000 / (W * pageHeight)));
  {
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(W * scale);
    canvas.height = Math.round(pageHeight * scale);
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('PDF 문서를 만들 수 없어요.');
    ctx.scale(scale, scale);
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, W, pageHeight);
    drawPdfLogo(ctx, logo, 40, 32, 40, 20);
    roundRect(ctx, 421, 35, 50, 18, 9, mint);
    text(ctx, '확인 완료', 428, 47, 8, 600);
    text(ctx, `문서번호  JS-${moveId.slice(0, 8).toUpperCase()}`, 478, 47, 7);
    ctx.textAlign = 'center';
    text(ctx, '이삿짐 명세서', W / 2, 88, 20, 700);
    text(ctx, '촬영 영상과 사용자가 확인한 내용을 기준으로 작성했어요.', W / 2, 105, 8);
    ctx.textAlign = 'left';
    sectionTitle(ctx, 1, '이사 기본 정보', 125);
    const origin = place(record, 'origin');
    const destination = place(record, 'destination');
    const fields: [string, string, string, string][] = [
      ['고객명', '미입력', '연락처', '미입력'],
      ['출발지', origin, '', ''],
      ['도착지', destination, '', ''],
      ['이사 예정일', date, '이사 유형', moveType],
    ];
    fields.forEach(([a, b, c, d], index) => {
      const y = 151 + index * 26;
      cell(ctx, a, 40, y, 70, 26, true);
      if (c) {
        cell(ctx, b, 110, y, 188, 26);
        cell(ctx, c, 298, y, 70, 26, true);
        cell(ctx, d, 368, y, 187, 26);
      } else cell(ctx, b, 110, y, 445, 26);
    });
    sectionTitle(ctx, 2, '물품 내역', 272);
    let x = 40;
    headers.forEach((header, index) => { cell(ctx, header, x, 299, widths[index], 26, true); ctx.fillStyle = mint; ctx.fillRect(x + 1, 300, widths[index] - 2, 24); text(ctx, header, x + 5, 316, 7.5, 600); x += widths[index]; });
    let rowY = 325;
    rows.forEach(row => {
      let left = 40;
      row.cells.forEach((lines, column) => {
        multiCell(ctx, lines, left, rowY, widths[column], row.height);
        left += widths[column];
      });
      rowY += row.height;
    });
    const total = entries.reduce((sum, entry) => sum + entry.quantity, 0);
    const totalY = rowY + 12;
    roundRect(ctx, 40, totalY, 515, 27, 0, pale);
    text(ctx, `총 ${entries.length}종 · ${total}개`, 50, totalY + 17, 9, 700);
    const conditionsY = totalY + 38;
    sectionTitle(ctx, 3, '운반 및 현장 조건', conditionsY);
    const buildingY = conditionsY + 26;
    cell(ctx, '출발지', 40, buildingY, 70, 26, true);
    cell(ctx, building(record, 'origin'), 110, buildingY, 188, 26);
    cell(ctx, '도착지', 298, buildingY, 70, 26, true);
    cell(ctx, building(record, 'destination'), 368, buildingY, 187, 26);
    cell(ctx, '주차', 40, buildingY + 26, 70, 26, true);
    cell(ctx, '업체 확인 필요', 110, buildingY + 26, 188, 26);
    cell(ctx, '사다리차', 298, buildingY + 26, 70, 26, true);
    cell(ctx, '필요 여부 업체 확인', 368, buildingY + 26, 187, 26);
    const memoY = buildingY + 52;
    cell(ctx, '확인 메모', 40, memoY, 70, memoHeight, true);
    cell(ctx, '', 110, memoY, 445, memoHeight);
    memoLines.forEach((lineText, index) => text(ctx, lineText, 117, memoY + 14 + index * 13, 8));
    text(ctx, '크기는 촬영 영상으로 분석한 추정값이에요. 실제 작업 조건과 최종 비용은 이사업체와 확인해주세요.', 42, memoY + memoHeight + 14, 7.5);
    text(ctx, '짐싹 · 촬영으로 정리하는 이사 준비', 40, pageHeight - 27, 7);
    text(ctx, '1 / 1', 530, pageHeight - 27, 7);
    const binary = atob(canvas.toDataURL('image/jpeg', .92).split(',')[1]);
    image = Uint8Array.from(binary, char => char.charCodeAt(0));
  }
  const url = URL.createObjectURL(encodePdf([image], [pageHeight], [scale]));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `짐싹_이삿짐_명세서_${moveId.slice(0, 8)}.pdf`;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
