import type { MoveSnapshot, PlaceInput } from '../types/move';

export type MoveSide = 'origin' | 'destination';
export type ConditionField = 'elevator' | 'ladder';
export type ConditionAnswer = { side: MoveSide; field: ConditionField; value: string };

const sides: MoveSide[] = ['origin', 'destination'];

export function nextMoveCondition(snapshot: MoveSnapshot, answers: ConditionAnswer[]) {
  for (const side of sides) {
    const place = snapshot.data[side].value;
    if (place?.elevator === 'unknown' && !answers.some(answer => answer.side === side && answer.field === 'elevator')) {
      return { side, field: 'elevator' as const };
    }
  }
  for (const side of sides) {
    const place = snapshot.data[side].value;
    if (place && place.ladder_source !== 'user' && !answers.some(answer => answer.side === side && answer.field === 'ladder')) {
      return { side, field: 'ladder' as const };
    }
  }
  return null;
}

export function placeForConditionPatch(snapshot: MoveSnapshot, side: MoveSide, field: ConditionField, value: string): PlaceInput {
  const place = snapshot.data[side].value;
  if (!place) throw new Error('주소 정보를 찾을 수 없어요.');
  const input: PlaceInput = {
    road_address: place.road_address,
    detail_address: place.detail_address,
    floor: place.floor,
    ...(place.building_name ? { building_name: place.building_name } : {}),
    ...(place.adm_cd && place.lot_main != null ? {
      adm_cd: place.adm_cd,
      mountain: place.mountain,
      lot_main: place.lot_main,
      lot_sub: place.lot_sub,
    } : {}),
  };
  if (field === 'elevator') input.elevator = value as PlaceInput['elevator'];
  if (field === 'ladder') input.ladder = value as PlaceInput['ladder'];
  return input;
}
