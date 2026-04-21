export type StoredPhysicsController = {
  version: 1;
  controllerId?: string;
  rootId: string;
  hingeIds: string[];
  maxMotorSpeed: number;
  baseMotorForce: number;
  step: number;
  bestReward?: number;
  network: {
    sizes: number[];
    layers: number[][];
  };
  savedAt: number;
};

export type SavedControllerEntry = {
  id: string;
  name: string;
  performanceScore?: number;
  iterations?: number;
  metadata?: Record<string, unknown>;
  updatedAt: number;
};

export type PhysicsBlueprint = {
  id: string;
  name: string;
  templates?: Array<Record<string, unknown>>;
  parts?: Array<Record<string, unknown>>;
  hinges?: Array<Record<string, unknown>>;
  bodyPlan?: Array<Record<string, unknown>>;
  settings?: Record<string, unknown>;
  notes?: string;
  createdAt: number;
  updatedAt: number;
};

export type SavedBlueprintEntry = {
  id: string;
  name: string;
  updatedAt: number;
  createdAt: number;
  partCount: number;
  hasBodyPlan: boolean;
  hasLayout: boolean;
  settings?: Record<string, unknown>;
};

type ControllerRecord = SavedControllerEntry & {
  controller: StoredPhysicsController;
};

export type MiniShapeStorageSnapshot = {
  version: 1;
  source: 'MiniShapeAgent';
  exportedAt: number;
  blueprints: Record<string, PhysicsBlueprint>;
  controllers: Record<string, ControllerRecord>;
};

export type ImportMiniShapeSnapshotMode = 'merge' | 'replace';

const CONTROLLERS_KEY = 'mini-shape-controllers-v1';
const BLUEPRINTS_KEY = 'mini-shape-blueprints-v1';
const STORAGE_EVENT = 'mini-shape-storage-changed';

function canUseStorage() {
  return typeof window !== 'undefined' && typeof window.localStorage !== 'undefined';
}

function readJson<T>(key: string, fallback: T): T {
  if (!canUseStorage()) return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function readControllerRecords() {
  return readJson<Record<string, ControllerRecord>>(CONTROLLERS_KEY, {});
}

function readBlueprintRecords() {
  return readJson<Record<string, PhysicsBlueprint>>(BLUEPRINTS_KEY, {});
}

function writeJson(key: string, value: unknown) {
  if (!canUseStorage()) return;
  window.localStorage.setItem(key, JSON.stringify(value));
}

function emitChange(kind: 'controllers' | 'blueprints') {
  if (typeof window === 'undefined') return;
  window.dispatchEvent(new CustomEvent(STORAGE_EVENT, { detail: { kind } }));
}

export function subscribeMiniShapeStorage(onChange: (kind: 'controllers' | 'blueprints') => void) {
  if (typeof window === 'undefined') return () => {};
  const handler = (event: Event) => {
    const detail = (event as CustomEvent<{ kind?: 'controllers' | 'blueprints' }>).detail;
    if (detail?.kind === 'controllers' || detail?.kind === 'blueprints') {
      onChange(detail.kind);
    }
  };
  window.addEventListener(STORAGE_EVENT, handler as EventListener);
  window.addEventListener('storage', handler as EventListener);
  return () => {
    window.removeEventListener(STORAGE_EVENT, handler as EventListener);
    window.removeEventListener('storage', handler as EventListener);
  };
}

export function listStoredControllers(): SavedControllerEntry[] {
  const records = readControllerRecords();
  return Object.values(records)
    .map((record) => ({
      id: record.id,
      name: record.name,
      performanceScore: record.performanceScore,
      iterations: record.iterations,
      metadata: record.metadata,
      updatedAt: record.updatedAt,
    }))
    .sort((left, right) => right.updatedAt - left.updatedAt);
}

export function getStoredController(controllerId: string): StoredPhysicsController | null {
  const records = readControllerRecords();
  return records[controllerId]?.controller ?? null;
}

export function saveStoredController(input: {
  controllerId: string;
  controller: StoredPhysicsController;
  performanceScore?: number;
  iterations?: number;
  metadata?: Record<string, unknown>;
}) {
  const records = readControllerRecords();
  const now = Date.now();
  records[input.controllerId] = {
    id: input.controllerId,
    name: input.controllerId,
    performanceScore: input.performanceScore,
    iterations: input.iterations,
    metadata: input.metadata ?? {},
    updatedAt: now,
    controller: {
      ...input.controller,
      controllerId: input.controllerId,
      savedAt: now,
    },
  };
  writeJson(CONTROLLERS_KEY, records);
  emitChange('controllers');
  return records[input.controllerId];
}

export function deleteStoredController(controllerId: string) {
  const records = readControllerRecords();
  if (!records[controllerId]) return false;
  delete records[controllerId];
  writeJson(CONTROLLERS_KEY, records);
  emitChange('controllers');
  return true;
}

function sanitizeId(value: string, fallbackPrefix: string) {
  return value.trim().replace(/[^a-zA-Z0-9_-]/g, '-').replace(/-+/g, '-').replace(/^-|-$/g, '') || `${fallbackPrefix}-${Date.now()}`;
}

export function listStoredBlueprints(): SavedBlueprintEntry[] {
  const records = readBlueprintRecords();
  return Object.values(records)
    .map((blueprint) => ({
      id: blueprint.id,
      name: blueprint.name,
      updatedAt: blueprint.updatedAt,
      createdAt: blueprint.createdAt,
      partCount: Array.isArray(blueprint.parts) ? blueprint.parts.length : Array.isArray(blueprint.bodyPlan) ? blueprint.bodyPlan.length : 0,
      hasBodyPlan: Array.isArray(blueprint.bodyPlan) && blueprint.bodyPlan.length > 0,
      hasLayout: Array.isArray(blueprint.parts) && blueprint.parts.length > 0,
      settings: blueprint.settings ?? {},
    }))
    .sort((left, right) => right.updatedAt - left.updatedAt);
}

export function getStoredBlueprint(blueprintId: string): PhysicsBlueprint | null {
  const records = readBlueprintRecords();
  return records[blueprintId] ?? null;
}

export function saveStoredBlueprint(input: {
  id?: string;
  name?: string;
  templates?: Array<Record<string, unknown>>;
  parts?: Array<Record<string, unknown>>;
  hinges?: Array<Record<string, unknown>>;
  bodyPlan?: Array<Record<string, unknown>>;
  settings?: Record<string, unknown>;
  notes?: string;
}) {
  const records = readBlueprintRecords();
  const id = sanitizeId(input.id || input.name || 'blueprint', 'blueprint');
  const existing = records[id];
  const now = Date.now();
  const blueprint: PhysicsBlueprint = {
    id,
    name: input.name?.trim() || existing?.name || id,
    templates: input.templates ?? existing?.templates ?? [],
    parts: input.parts ?? existing?.parts ?? [],
    hinges: input.hinges ?? existing?.hinges ?? [],
    bodyPlan: input.bodyPlan ?? existing?.bodyPlan ?? [],
    settings: input.settings ?? existing?.settings ?? {},
    notes: input.notes ?? existing?.notes,
    createdAt: existing?.createdAt ?? now,
    updatedAt: now,
  };
  records[id] = blueprint;
  writeJson(BLUEPRINTS_KEY, records);
  emitChange('blueprints');
  return blueprint;
}

export function deleteStoredBlueprint(blueprintId: string) {
  const records = readBlueprintRecords();
  if (!records[blueprintId]) return false;
  delete records[blueprintId];
  writeJson(BLUEPRINTS_KEY, records);
  emitChange('blueprints');
  return true;
}

export function exportMiniShapeSnapshot(): MiniShapeStorageSnapshot {
  return {
    version: 1,
    source: 'MiniShapeAgent',
    exportedAt: Date.now(),
    blueprints: readBlueprintRecords(),
    controllers: readControllerRecords(),
  };
}

function isValidSnapshot(snapshot: unknown): snapshot is MiniShapeStorageSnapshot {
  if (!snapshot || typeof snapshot !== 'object') return false;
  const candidate = snapshot as Partial<MiniShapeStorageSnapshot>;
  return candidate.version === 1
    && candidate.source === 'MiniShapeAgent'
    && Boolean(candidate.blueprints && typeof candidate.blueprints === 'object')
    && Boolean(candidate.controllers && typeof candidate.controllers === 'object');
}

export function importMiniShapeSnapshot(snapshot: unknown, mode: ImportMiniShapeSnapshotMode = 'merge') {
  if (!isValidSnapshot(snapshot)) {
    throw new Error('Invalid MiniShapeAgent snapshot file.');
  }

  const nextBlueprints = mode === 'replace'
    ? { ...snapshot.blueprints }
    : { ...readBlueprintRecords(), ...snapshot.blueprints };
  const nextControllers = mode === 'replace'
    ? { ...snapshot.controllers }
    : { ...readControllerRecords(), ...snapshot.controllers };

  writeJson(BLUEPRINTS_KEY, nextBlueprints);
  writeJson(CONTROLLERS_KEY, nextControllers);
  emitChange('blueprints');
  emitChange('controllers');

  return {
    blueprintCount: Object.keys(snapshot.blueprints).length,
    controllerCount: Object.keys(snapshot.controllers).length,
    mode,
  };
}