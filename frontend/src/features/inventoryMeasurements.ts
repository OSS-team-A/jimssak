import type { InventoryItem } from '../types/move';

type MeasuredItem = Pick<InventoryItem, 'dimensions_cm' | 'notes'>;

const asCentimeters = (value: string, unit: string) => {
  const amount = Number(value);
  const centimeters = unit.toLowerCase() === 'mm' ? amount / 10
    : /^(인치|inch)$/i.test(unit) ? amount * 2.54 : amount;
  return Number(centimeters.toFixed(2));
};

// The chat API keeps measurements without a known axis in notes. Show the
// original measurement instead of assigning it to width, depth, or height.
export function inventorySize(item: MeasuredItem, includeUnit = false): string {
  const { width, depth, height } = item.dimensions_cm;
  if (width != null && depth != null && height != null) {
    return `${width} × ${depth} × ${height}${includeUnit ? ' cm' : ''}`;
  }
  const known = ([['가로', width], ['깊이', depth], ['높이', height]] as const)
    .map(([axis, value]) => value == null ? null : `${axis} ${value}cm`)
    .filter((value): value is string => value !== null);
  if (known.length) return known.join(' · ');
  const notes = item.notes ?? '';
  const raw = notes.match(/(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)(?:\s*[x×*]\s*(\d+(?:\.\d+)?))?\s*(mm|cm|인치|inch)/i);
  if (raw) {
    const values = [raw[1], raw[2], raw[3]].filter((value): value is string => value !== undefined);
    const result = values.map(value => asCentimeters(value, raw[4])).join(' × ');
    return `${result}${includeUnit ? ' cm' : ''}`;
  }
  const single = notes.match(/(?:(가로|세로|깊이|높이)\s*[:：]?\s*)?(\d+(?:\.\d+)?)\s*(mm|cm|인치|inch)/i);
  if (single) {
    const result = `${single[1] ? `${single[1]} ` : ''}${asCentimeters(single[2], single[3])}`;
    return `${result}${includeUnit ? ' cm' : ''}`;
  }
  return '확인 필요';
}

export function inventoryWeight(item: MeasuredItem): string {
  const notes = item.notes ?? '';
  const weight = notes.match(/(?:약\s*)?\d+(?:\.\d+)?(?:\s*[~–-]\s*\d+(?:\.\d+)?)?\s*(?:kg|㎏|킬로그램|g|그램)(?![a-z])/i);
  return weight?.[0].trim() ?? '확인 필요';
}
