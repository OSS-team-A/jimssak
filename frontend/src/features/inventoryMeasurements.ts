import type { InventoryItem } from '../types/move';

type MeasuredItem = Pick<InventoryItem, 'dimensions_cm' | 'notes'>;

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
  const raw = notes.match(/\d+(?:\.\d+)?\s*[x×*]\s*\d+(?:\.\d+)?(?:\s*[x×*]\s*\d+(?:\.\d+)?)?\s*(?:mm|cm|인치|inch)/i)
    ?? notes.match(/\d+(?:\.\d+)?\s*(?:mm|cm|인치|inch)/i);
  return raw?.[0].replace(/\s*[x×*]\s*/g, ' × ').trim() ?? '확인 필요';
}

export function inventoryWeight(item: MeasuredItem): string {
  const notes = item.notes ?? '';
  const weight = notes.match(/(?:약\s*)?\d+(?:\.\d+)?(?:\s*[~–-]\s*\d+(?:\.\d+)?)?\s*(?:kg|㎏|킬로그램|g|그램)(?![a-z])/i);
  return weight?.[0].trim() ?? '확인 필요';
}
