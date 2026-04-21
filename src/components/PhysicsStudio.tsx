"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import {
  deleteStoredController,
  deleteStoredBlueprint,
  exportMiniShapeSnapshot,
  getStoredBlueprint,
  importMiniShapeSnapshot,
  listStoredBlueprints,
  listStoredControllers,
  saveStoredBlueprint,
  subscribeMiniShapeStorage,
  type ImportMiniShapeSnapshotMode,
  type SavedBlueprintEntry,
  type SavedControllerEntry,
} from '@/lib/mini-shape-storage';
import type { PhysicsCmd } from '@/lib/physics-types';

import PhysicsSimulator from './PhysicsSimulator';

type StudioTab = 'builder' | 'arena' | 'learn';

type ComponentTemplate = {
  id: string;
  name: string;
  description: string;
  shape: NonNullable<PhysicsCmd['shape']>;
  size?: [number, number, number];
  radius?: number;
  mass: number;
  color: string;
  role?: string;
  contactDamage?: number;
};

type PlacedPart = {
  id: string;
  templateId: string;
  label: string;
  x: number;
  y: number;
};

type HingeLink = {
  id: string;
  parentId: string;
  childId: string;
  axis: [number, number, number];
  anchorA: [number, number, number];
  anchorB: [number, number, number];
};

type TrainingPreset = {
  label: string;
  summary: string;
  rewardFn: string;
  generations: number;
  populationSize: number;
  simSteps: number;
  mutationRate: number;
  deployHealth: number;
  deployDamage: number;
  deployAggression: number;
  groundProfile: 'flat' | 'hills';
  groundAmplitude: number;
  groundFrequency: number;
  controllerSuffix: string;
};

type TrainingPresetId = 'bruiser' | 'rover' | 'scorpion';

type StarterAssembly = {
  label: string;
  summary: string;
  preset: TrainingPresetId;
  parts: PlacedPart[];
  hinges: HingeLink[];
};

type ArenaCombatantState = {
  rootId: string;
  team: string;
  health: number;
  maxHealth: number;
  aggression: number;
  contactDamage: number;
  hingeIds: string[];
  partIds: string[];
  eliminated: boolean;
};

type ArenaState = {
  combatants?: Record<string, ArenaCombatantState>;
  rules?: {
    arenaHalfExtent?: number;
    groundFriction?: number;
    impactDamageThreshold?: number;
    contactDamageScale?: number;
    groundProfile?: 'flat' | 'hills';
    groundAmplitude?: number;
    groundFrequency?: number;
  };
  trainingLog?: string[];
  activeController?: {
    controllerId?: string | null;
    combatantId?: string | null;
    rootId: string;
    hingeIds: string[];
    step: number;
    maxMotorSpeed: number;
    baseMotorForce: number;
    bestReward?: number | null;
    networkSizes: number[];
  } | null;
  objectCount?: number;
  hingeCount?: number;
  sensorCount?: number;
  combatantCount?: number;
  timestamp?: number;
};

const BOARD_WIDTH = 360;
const BOARD_HEIGHT = 360;
const STUDIO_STORAGE_KEY = 'physics-studio-layout-v1';

const PREBUILT_COMPONENTS: ComponentTemplate[] = [
  { id: 'torso-core', name: 'Torso Core', description: 'Stable chassis block for walkers and duelists.', shape: 'box', size: [1.4, 0.5, 0.75], mass: 2.2, color: '#8ec5ff', role: 'core', contactDamage: 0.7 },
  { id: 'brawler-leg', name: 'Brawler Leg', description: 'Heavy capsule limb tuned for close-range bots.', shape: 'capsule', size: [0.36, 1.1, 0.36], radius: 0.16, mass: 0.95, color: '#f3722c', role: 'leg', contactDamage: 0.9 },
  { id: 'striker-arm', name: 'Striker Arm', description: 'Fast swinging arm for impact damage.', shape: 'capsule', size: [0.24, 0.95, 0.24], radius: 0.12, mass: 0.6, color: '#f94144', role: 'weapon', contactDamage: 1.6 },
  { id: 'shield-plate', name: 'Shield Plate', description: 'Wide defensive slab to absorb hits.', shape: 'box', size: [0.9, 0.18, 0.75], mass: 0.9, color: '#577590', role: 'shield', contactDamage: 0.4 },
  { id: 'wheel-drive', name: 'Wheel Drive', description: 'Torus wheel for rovers and spinning attacks.', shape: 'torus', radius: 0.32, mass: 0.6, color: '#43aa8b', role: 'wheel', contactDamage: 1.2 },
  { id: 'sensor-orb', name: 'Sensor Orb', description: 'Lightweight sphere for heads, sensors, and scouts.', shape: 'sphere', radius: 0.28, mass: 0.28, color: '#ffd166', role: 'sensor', contactDamage: 0.25 },
  { id: 'blade-fin', name: 'Blade Fin', description: 'Sharp box fin for slash-focused bots.', shape: 'box', size: [1.15, 0.16, 0.3], mass: 0.45, color: '#ef476f', role: 'blade', contactDamage: 2.1 },
  { id: 'tail-link', name: 'Tail Link', description: 'Flexible rear link for balance and whip attacks.', shape: 'capsule', size: [0.2, 0.72, 0.2], radius: 0.1, mass: 0.35, color: '#06d6a0', role: 'tail', contactDamage: 0.75 },
];

const TRAINING_PRESETS: Record<TrainingPresetId, TrainingPreset> = {
  bruiser: {
    label: 'Bruiser Duel',
    summary: 'Stable close-quarters preset that rewards staying upright and grinding down nearby opponents.',
    rewardFn: '(c) => 3.2 * ((c.ownMaxHealth ?? 100) - (c.opponentHealth ?? 100)) + (c.enemy ? -0.85 * Math.hypot(c.enemy.pos[0] - c.pos[0], c.enemy.pos[2] - c.pos[2]) : 0) + Math.hypot(c.vel[0] ?? 0, c.vel[2] ?? 0) * 0.35 - (c.fallen ? 18 : 0)',
    generations: 22,
    populationSize: 18,
    simSteps: 260,
    mutationRate: 0.13,
    deployHealth: 150,
    deployDamage: 1.45,
    deployAggression: 1.18,
    groundProfile: 'flat',
    groundAmplitude: 0,
    groundFrequency: 0.18,
    controllerSuffix: 'duelist',
  },
  rover: {
    label: 'Rover Sprint',
    summary: 'Fast flat-ground preset for wheel bots that need speed, contact, and clean forward pressure.',
    rewardFn: '(c) => Math.hypot(c.vel[0] ?? 0, c.vel[2] ?? 0) * 1.2 + (c.contacts?.length ?? 0) * 0.25 + ((c.ownMaxHealth ?? 100) - (c.opponentHealth ?? 100)) * 2.4 + (c.enemy ? -0.45 * Math.hypot(c.enemy.pos[0] - c.pos[0], c.enemy.pos[2] - c.pos[2]) : 0) - (c.fallen ? 14 : 0)',
    generations: 20,
    populationSize: 16,
    simSteps: 240,
    mutationRate: 0.11,
    deployHealth: 120,
    deployDamage: 1.7,
    deployAggression: 1.28,
    groundProfile: 'flat',
    groundAmplitude: 0,
    groundFrequency: 0.18,
    controllerSuffix: 'sprint',
  },
  scorpion: {
    label: 'Scorpion Strike',
    summary: 'Aggressive hill-capable preset that favors closing, tail articulation, and burst damage without tipping over.',
    rewardFn: '(c) => 2.8 * ((c.ownMaxHealth ?? 100) - (c.opponentHealth ?? 100)) + (c.enemy ? -0.9 * Math.hypot(c.enemy.pos[0] - c.pos[0], c.enemy.pos[2] - c.pos[2]) : 0) + Math.abs(c.hingeAngles?.[Math.max(0, (c.hingeAngles?.length ?? 1) - 1)] ?? 0) * 0.45 - (c.fallen ? 20 : 0)',
    generations: 24,
    populationSize: 18,
    simSteps: 280,
    mutationRate: 0.14,
    deployHealth: 132,
    deployDamage: 1.9,
    deployAggression: 1.32,
    groundProfile: 'hills',
    groundAmplitude: 0.9,
    groundFrequency: 0.21,
    controllerSuffix: 'stinger',
  },
};

const STARTER_ASSEMBLIES: Record<TrainingPresetId, StarterAssembly> = {
  bruiser: {
    label: 'Bruiser',
    summary: 'Balanced torso-and-leg brawler with a hammer arm and enough stability for first-pass training.',
    preset: 'bruiser',
    parts: [
      { id: 'torso', templateId: 'torso-core', label: 'Torso', x: 164, y: 122 },
      { id: 'left-leg', templateId: 'brawler-leg', label: 'Left Leg', x: 122, y: 216 },
      { id: 'right-leg', templateId: 'brawler-leg', label: 'Right Leg', x: 214, y: 216 },
      { id: 'arm', templateId: 'striker-arm', label: 'Hammer Arm', x: 272, y: 142 },
      { id: 'sensor', templateId: 'sensor-orb', label: 'Head', x: 176, y: 58 },
    ],
    hinges: [
      { id: 'h-left-leg', parentId: 'torso', childId: 'left-leg', axis: [0, 0, 1], anchorA: [-0.28, -0.22, 0], anchorB: [0, 0.44, 0] },
      { id: 'h-right-leg', parentId: 'torso', childId: 'right-leg', axis: [0, 0, 1], anchorA: [0.28, -0.22, 0], anchorB: [0, 0.44, 0] },
      { id: 'h-arm', parentId: 'torso', childId: 'arm', axis: [0, 0, 1], anchorA: [0.55, -0.02, 0], anchorB: [-0.08, 0.3, 0] },
      { id: 'h-head', parentId: 'torso', childId: 'sensor', axis: [0, 0, 1], anchorA: [0, 0.28, 0], anchorB: [0, -0.08, 0] },
    ],
  },
  rover: {
    label: 'Rover',
    summary: 'Wheel-forward ram bot that learns quickly on flat ground and converts speed into contact damage.',
    preset: 'rover',
    parts: [
      { id: 'chassis', templateId: 'torso-core', label: 'Chassis', x: 164, y: 138 },
      { id: 'front-wheel', templateId: 'wheel-drive', label: 'Front Wheel', x: 120, y: 236 },
      { id: 'rear-wheel', templateId: 'wheel-drive', label: 'Rear Wheel', x: 218, y: 236 },
      { id: 'blade', templateId: 'blade-fin', label: 'Ram Blade', x: 162, y: 54 },
    ],
    hinges: [
      { id: 'h-front', parentId: 'chassis', childId: 'front-wheel', axis: [0, 0, 1], anchorA: [-0.36, -0.18, 0], anchorB: [0, 0, 0] },
      { id: 'h-rear', parentId: 'chassis', childId: 'rear-wheel', axis: [0, 0, 1], anchorA: [0.36, -0.18, 0], anchorB: [0, 0, 0] },
      { id: 'h-blade', parentId: 'chassis', childId: 'blade', axis: [0, 0, 1], anchorA: [0, 0.22, 0], anchorB: [0, -0.08, 0] },
    ],
  },
  scorpion: {
    label: 'Scorpion',
    summary: 'Pincer-and-tail build for more expressive hinge motion and higher-upside duel behavior.',
    preset: 'scorpion',
    parts: [
      { id: 'body', templateId: 'torso-core', label: 'Body', x: 158, y: 146 },
      { id: 'left-pincer', templateId: 'striker-arm', label: 'Left Pincer', x: 86, y: 138 },
      { id: 'right-pincer', templateId: 'striker-arm', label: 'Right Pincer', x: 274, y: 138 },
      { id: 'tail-1', templateId: 'tail-link', label: 'Tail 1', x: 158, y: 72 },
      { id: 'tail-2', templateId: 'blade-fin', label: 'Stinger', x: 202, y: 24 },
      { id: 'sensor', templateId: 'sensor-orb', label: 'Sensor', x: 158, y: 214 },
    ],
    hinges: [
      { id: 'h-pincer-l', parentId: 'body', childId: 'left-pincer', axis: [0, 0, 1], anchorA: [-0.58, 0, 0], anchorB: [0.12, 0.14, 0] },
      { id: 'h-pincer-r', parentId: 'body', childId: 'right-pincer', axis: [0, 0, 1], anchorA: [0.58, 0, 0], anchorB: [-0.12, 0.14, 0] },
      { id: 'h-tail-1', parentId: 'body', childId: 'tail-1', axis: [0, 0, 1], anchorA: [0, -0.24, 0], anchorB: [0, 0.24, 0] },
      { id: 'h-tail-2', parentId: 'tail-1', childId: 'tail-2', axis: [0, 0, 1], anchorA: [0, -0.22, 0], anchorB: [-0.18, 0.04, 0] },
      { id: 'h-sensor', parentId: 'body', childId: 'sensor', axis: [0, 0, 1], anchorA: [0, 0.2, 0], anchorB: [0, -0.08, 0] },
    ],
  },
};

function cmdId(prefix: string) {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function parseVec(value: string | undefined, fallback: [number, number, number]): [number, number, number] {
  if (!value) return fallback;
  const parts = value.split(',').map((entry) => Number(entry.trim()));
  return parts.length === 3 && parts.every((entry) => Number.isFinite(entry))
    ? [parts[0], parts[1], parts[2]]
    : fallback;
}

function parseSize(value: string | undefined, fallback?: [number, number, number]) {
  if (!value) return fallback;
  const parsed = parseVec(value, fallback ?? [0.6, 0.6, 0.6]);
  return parsed;
}

function parseKvPairs(line: string) {
  const matches = line.match(/([a-zA-Z_][a-zA-Z0-9_-]*)=([^\s]+)/g) ?? [];
  const out: Record<string, string> = {};
  for (const entry of matches) {
    const idx = entry.indexOf('=');
    out[entry.slice(0, idx)] = entry.slice(idx + 1);
  }
  return out;
}

function inferHalfExtents(template: ComponentTemplate): [number, number, number] {
  if (template.size) return [template.size[0] * 0.5, template.size[1] * 0.5, template.size[2] * 0.5];
  const r = template.radius ?? 0.3;
  return [r, r, r];
}

type BodyPlan = NonNullable<PhysicsCmd['bodyPlan']>;

export default function PhysicsStudio() {
  const boardRef = useRef<HTMLDivElement | null>(null);
  const simulatorPaneRef = useRef<HTMLDivElement | null>(null);
  const snapshotInputRef = useRef<HTMLInputElement | null>(null);
  const [tab, setTab] = useState<StudioTab>('builder');
  const [commands, setCommands] = useState<PhysicsCmd[]>([]);
  const [simSize, setSimSize] = useState({ width: 960, height: 720 });
  const [isNarrow, setIsNarrow] = useState(false);
  const [customTemplates, setCustomTemplates] = useState<ComponentTemplate[]>([]);
  const [parts, setParts] = useState<PlacedPart[]>([]);
  const [hinges, setHinges] = useState<HingeLink[]>([]);
  const [selectedParts, setSelectedParts] = useState<string[]>([]);
  const [draggingPartId, setDraggingPartId] = useState<string | null>(null);
  const [dsl, setDsl] = useState('');
  const [builderName, setBuilderName] = useState('walker-alpha');
  const [deployTeam, setDeployTeam] = useState('blue');
  const [deployHealth, setDeployHealth] = useState(130);
  const [deployDamage, setDeployDamage] = useState(1.2);
  const [deployAggression, setDeployAggression] = useState(1.1);
  const [arenaState, setArenaState] = useState<ArenaState | null>(null);
  const [savedControllers, setSavedControllers] = useState<SavedControllerEntry[]>([]);
  const [savedBlueprints, setSavedBlueprints] = useState<SavedBlueprintEntry[]>([]);
  const [rewardFn, setRewardFn] = useState(TRAINING_PRESETS.bruiser.rewardFn);
  const [generations, setGenerations] = useState(TRAINING_PRESETS.bruiser.generations);
  const [populationSize, setPopulationSize] = useState(TRAINING_PRESETS.bruiser.populationSize);
  const [simSteps, setSimSteps] = useState(TRAINING_PRESETS.bruiser.simSteps);
  const [mutationRate, setMutationRate] = useState(TRAINING_PRESETS.bruiser.mutationRate);
  const [controllerId, setControllerId] = useState('walker-alpha-v1');
  const [selectedCombatant, setSelectedCombatant] = useState('');
  const [selectedController, setSelectedController] = useState('');
  const [snapshotImportMode, setSnapshotImportMode] = useState<ImportMiniShapeSnapshotMode>('merge');
  const [groundProfile, setGroundProfile] = useState<'flat' | 'hills'>('flat');
  const [groundAmplitude, setGroundAmplitude] = useState(0);
  const [groundFrequency, setGroundFrequency] = useState(0.18);
  const [primitiveShape, setPrimitiveShape] = useState<NonNullable<PhysicsCmd['shape']>>('box');
  const [primitiveColor, setPrimitiveColor] = useState('#7ee0c3');
  const [status, setStatus] = useState('Physics lab ready: build an automaton, deploy it into the arena, then train a controller.');

  const templates = useMemo(() => [...PREBUILT_COMPONENTS, ...customTemplates], [customTemplates]);
  const templateMap = useMemo(() => new Map(templates.map((template) => [template.id, template])), [templates]);
  const selectedCombatantState = selectedCombatant ? arenaState?.combatants?.[selectedCombatant] : null;
  const liveCombatants = arenaState?.combatants ? Object.entries(arenaState.combatants) : [];
  const selectedPartLabels = useMemo(
    () => selectedParts
      .map((id) => parts.find((entry) => entry.id === id)?.label)
      .filter((label): label is string => Boolean(label)),
    [parts, selectedParts],
  );
  const buildStage = parts.length === 0 ? 'draft' : hinges.length === 0 ? 'assembled' : 'articulated';
  const studioPulse = liveCombatants.length === 0 ? 'idle' : arenaState?.activeController ? 'training' : 'sparring';

  const applyTrainingPreset = useCallback((presetId: TrainingPresetId, options?: { builderAlias?: string; announce?: boolean }) => {
    const preset = TRAINING_PRESETS[presetId];
    const builderAlias = options?.builderAlias?.trim();
    setRewardFn(preset.rewardFn);
    setGenerations(preset.generations);
    setPopulationSize(preset.populationSize);
    setSimSteps(preset.simSteps);
    setMutationRate(preset.mutationRate);
    setDeployHealth(preset.deployHealth);
    setDeployDamage(preset.deployDamage);
    setDeployAggression(preset.deployAggression);
    setGroundProfile(preset.groundProfile);
    setGroundAmplitude(preset.groundAmplitude);
    setGroundFrequency(preset.groundFrequency);
    if (builderAlias) {
      setControllerId(`${builderAlias}-${preset.controllerSuffix}-v1`);
    }
    if (options?.announce !== false) {
      setStatus(`Applied ${preset.label.toLowerCase()} preset.`);
    }
  }, []);

  const queuePhysicsCmd = useCallback((type: PhysicsCmd['type'], payload: Partial<PhysicsCmd> = {}) => {
    setCommands((prev) => [
      ...prev.slice(-600),
      {
        id: cmdId(type),
        type,
        ...payload,
      },
    ]);
  }, []);

  const refreshSavedControllers = useCallback(() => {
    setSavedControllers(listStoredControllers());
  }, []);

  const refreshBlueprints = useCallback(() => {
    setSavedBlueprints(listStoredBlueprints());
  }, []);

  const refreshArenaState = useCallback(() => {
    queuePhysicsCmd('get_state');
    setStatus('Requested a fresh arena snapshot from the simulator.');
  }, [queuePhysicsCmd]);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(STUDIO_STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as { customTemplates?: ComponentTemplate[]; parts?: PlacedPart[]; hinges?: HingeLink[]; builderName?: string };
      if (Array.isArray(parsed.customTemplates)) setCustomTemplates(parsed.customTemplates);
      if (Array.isArray(parsed.parts)) setParts(parsed.parts);
      if (Array.isArray(parsed.hinges)) setHinges(parsed.hinges);
      if (typeof parsed.builderName === 'string') setBuilderName(parsed.builderName);
    } catch {
      // ignore local persistence errors
    }
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(STUDIO_STORAGE_KEY, JSON.stringify({ customTemplates, parts, hinges, builderName }));
    } catch {
      // ignore local persistence errors
    }
  }, [builderName, customTemplates, hinges, parts]);

  useEffect(() => {
    const syncLayout = () => {
      setIsNarrow(window.innerWidth < 1120);
    };
    syncLayout();

    const observer = new ResizeObserver((entries) => {
      const next = entries[0]?.contentRect;
      if (!next) return;
      setSimSize({
        width: Math.max(320, Math.floor(next.width)),
        height: Math.max(360, Math.floor(next.height)),
      });
    });

    if (simulatorPaneRef.current) {
      observer.observe(simulatorPaneRef.current);
    }

    window.addEventListener('resize', syncLayout);
    return () => {
      observer.disconnect();
      window.removeEventListener('resize', syncLayout);
    };
  }, []);

  useEffect(() => {
    refreshSavedControllers();
    refreshBlueprints();
    const unsubscribe = subscribeMiniShapeStorage((kind) => {
      if (kind === 'controllers') refreshSavedControllers();
      if (kind === 'blueprints') refreshBlueprints();
    });
    queuePhysicsCmd('get_state');
    return unsubscribe;
  }, [queuePhysicsCmd, refreshBlueprints, refreshSavedControllers]);

  useEffect(() => {
    const combatants = arenaState?.combatants ? Object.keys(arenaState.combatants) : [];
    if (combatants.length === 0) return;
    if (!selectedCombatant || !combatants.includes(selectedCombatant)) {
      setSelectedCombatant(combatants[0]);
    }
  }, [arenaState, selectedCombatant]);

  useEffect(() => {
    const rules = arenaState?.rules;
    if (!rules) return;
    setGroundProfile(rules.groundProfile === 'hills' ? 'hills' : 'flat');
    setGroundAmplitude(typeof rules.groundAmplitude === 'number' ? rules.groundAmplitude : 0);
    setGroundFrequency(typeof rules.groundFrequency === 'number' ? rules.groundFrequency : 0.18);
  }, [arenaState?.rules]);

  const addPartFromTemplate = useCallback((templateId: string, x = BOARD_WIDTH / 2, y = BOARD_HEIGHT / 2) => {
    const template = templateMap.get(templateId);
    if (!template) return;
    const nextPart: PlacedPart = {
      id: cmdId('part'),
      templateId,
      label: template.name,
      x: clamp(x, 24, BOARD_WIDTH - 24),
      y: clamp(y, 24, BOARD_HEIGHT - 24),
    };
    setParts((prev) => [...prev, nextPart]);
    setSelectedParts([nextPart.id]);
    setStatus(`Added ${template.name}.`);
  }, [templateMap]);

  const onDropTemplate = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const templateId = event.dataTransfer.getData('text/plain');
    if (!templateId || !boardRef.current) return;
    const rect = boardRef.current.getBoundingClientRect();
    addPartFromTemplate(templateId, event.clientX - rect.left, event.clientY - rect.top);
  }, [addPartFromTemplate]);

  const beginPartDrag = useCallback((partId: string, startX: number, startY: number) => {
    setDraggingPartId(partId);
    const part = parts.find((entry) => entry.id === partId);
    const boardRect = boardRef.current?.getBoundingClientRect();
    if (!part || !boardRect) return;
    const offsetX = startX - boardRect.left - part.x;
    const offsetY = startY - boardRect.top - part.y;
    const onMove = (event: PointerEvent) => {
      setParts((prev) => prev.map((entry) => entry.id === partId
        ? {
            ...entry,
            x: clamp(event.clientX - boardRect.left - offsetX, 24, BOARD_WIDTH - 24),
            y: clamp(event.clientY - boardRect.top - offsetY, 24, BOARD_HEIGHT - 24),
          }
        : entry));
    };
    const onUp = () => {
      setDraggingPartId(null);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  }, [parts]);

  const removeSelected = useCallback(() => {
    if (selectedParts.length === 0) return;
    setParts((prev) => prev.filter((part) => !selectedParts.includes(part.id)));
    setHinges((prev) => prev.filter((hinge) => !selectedParts.includes(hinge.parentId) && !selectedParts.includes(hinge.childId)));
    setSelectedParts([]);
    setStatus('Removed selected components.');
  }, [selectedParts]);

  const clearBuilder = useCallback(() => {
    setParts([]);
    setHinges([]);
    setSelectedParts([]);
    setStatus('Cleared builder layout.');
  }, []);

  const attachSelectedWithHinge = useCallback(() => {
    if (selectedParts.length !== 2) {
      setStatus('Select exactly two parts to attach a hinge.');
      return;
    }
    const [parentId, childId] = selectedParts;
    const parent = parts.find((entry) => entry.id === parentId);
    const child = parts.find((entry) => entry.id === childId);
    if (!parent || !child) return;
    const dx = (child.x - parent.x) / 70;
    const dy = (child.y - parent.y) / 70;
    setHinges((prev) => [...prev, {
      id: cmdId('hinge'),
      parentId,
      childId,
      axis: [0, 0, 1],
      anchorA: [clamp(dx, -0.5, 0.5), clamp(dy, -0.5, 0.5), 0],
      anchorB: [clamp(-dx, -0.5, 0.5), clamp(-dy, -0.5, 0.5), 0],
    }]);
    setStatus(`Attached ${child.label} to ${parent.label}.`);
  }, [parts, selectedParts]);

  const loadAssembly = useCallback((assemblyId: string) => {
    const assembly = STARTER_ASSEMBLIES[assemblyId as TrainingPresetId];
    if (!assembly) return;
    const aliasMap = new Map<string, string>();
    const nextParts = assembly.parts.map((part) => {
      const nextId = cmdId(part.id);
      aliasMap.set(part.id, nextId);
      return { ...part, id: nextId };
    });
    const nextHinges = assembly.hinges.map((hinge) => ({
      ...hinge,
      id: cmdId(hinge.id),
      parentId: aliasMap.get(hinge.parentId) ?? hinge.parentId,
      childId: aliasMap.get(hinge.childId) ?? hinge.childId,
    }));
    setParts(nextParts);
    setHinges(nextHinges);
    setSelectedParts([]);
    setBuilderName(assemblyId);
    setDeployTeam('blue');
    applyTrainingPreset(assembly.preset, { builderAlias: assemblyId, announce: false });
    setStatus(`Loaded ${assembly.label.toLowerCase()} starter assembly with ${TRAINING_PRESETS[assembly.preset].label.toLowerCase()} defaults.`);
  }, [applyTrainingPreset]);

  const buildBodyPlan = useCallback(() => {
    const partMap = new Map(parts.map((part) => [part.id, part]));
    return parts.map((part) => {
      const template = templateMap.get(part.templateId)!;
      const position: [number, number, number] = [
        Number((((part.x / BOARD_WIDTH) - 0.5) * 8).toFixed(3)),
        Number(((BOARD_HEIGHT - part.y) / BOARD_HEIGHT * 4.4 + 0.8).toFixed(3)),
        0,
      ];
      return {
        id: part.id,
        shape: template.shape,
        position,
        size: template.size,
        radius: template.radius,
        color: template.color,
        mass: template.mass,
        role: template.role,
        contactDamage: template.contactDamage,
        hinges: hinges.filter((hinge) => hinge.childId === part.id).map((hinge) => {
          const parent = partMap.get(hinge.parentId)!;
          const child = partMap.get(hinge.childId)!;
          const parentTemplate = templateMap.get(parent.templateId)!;
          const childTemplate = templateMap.get(child.templateId)!;
          const parentHalf = inferHalfExtents(parentTemplate);
          const childHalf = inferHalfExtents(childTemplate);
          const dx = ((child.x - parent.x) / BOARD_WIDTH) * 8;
          const dy = ((parent.y - child.y) / BOARD_HEIGHT) * 4.4;
          return {
            parentId: hinge.parentId,
            axis: hinge.axis,
            anchorA: [clamp(dx * 0.5, -parentHalf[0], parentHalf[0]), clamp(dy * 0.5, -parentHalf[1], parentHalf[1]), 0] as [number, number, number],
            anchorB: [clamp(-dx * 0.5, -childHalf[0], childHalf[0]), clamp(-dy * 0.5, -childHalf[1], childHalf[1]), 0] as [number, number, number],
          };
        }),
      };
    });
  }, [hinges, parts, templateMap]);

  const deployCurrentDesign = useCallback((team = deployTeam, creatureId = builderName) => {
    if (parts.length === 0) {
      setStatus('Add components before deploying a bot.');
      return;
    }
    queuePhysicsCmd('spawn_creature', {
      creatureId,
      bodyPlan: buildBodyPlan(),
      team,
      health: deployHealth,
      contactDamage: deployDamage,
      aggression: deployAggression,
    });
    queuePhysicsCmd('get_state');
    setSelectedCombatant(creatureId);
    setControllerId(`${creatureId}-v1`);
    setStatus(`Deployed ${creatureId} for team ${team}.`);
  }, [buildBodyPlan, builderName, deployAggression, deployDamage, deployHealth, deployTeam, parts.length, queuePhysicsCmd]);

  const saveBlueprint = useCallback(async () => {
    if (parts.length === 0) {
      setStatus('Add components before saving a bot blueprint.');
      return;
    }
    const bodyPlan = buildBodyPlan();
    saveStoredBlueprint({
      id: builderName,
      name: builderName,
      templates: customTemplates as Array<Record<string, unknown>>,
      parts: parts as Array<Record<string, unknown>>,
      hinges: hinges as Array<Record<string, unknown>>,
      bodyPlan,
      settings: {
        team: deployTeam,
        health: deployHealth,
        contactDamage: deployDamage,
        aggression: deployAggression,
        rewardFn,
        generations,
        populationSize,
        simSteps,
        mutationRate,
        controllerId,
      },
    });
    refreshBlueprints();
    setStatus(`Saved ${builderName} to the browser bot library.`);
  }, [buildBodyPlan, builderName, controllerId, customTemplates, deployAggression, deployDamage, deployHealth, deployTeam, generations, hinges, mutationRate, parts, populationSize, refreshBlueprints, rewardFn, simSteps]);

  const loadBlueprintIntoStudio = useCallback(async (blueprintId: string) => {
    const blueprint = getStoredBlueprint(blueprintId);
    if (!blueprint) {
      setStatus(`Blueprint ${blueprintId} is unavailable.`);
      return null;
    }
    setBuilderName(blueprint.name ?? blueprint.id ?? blueprintId);
    setCustomTemplates(Array.isArray(blueprint.templates) ? blueprint.templates as ComponentTemplate[] : []);
    setParts(Array.isArray(blueprint.parts) ? blueprint.parts as PlacedPart[] : []);
    setHinges(Array.isArray(blueprint.hinges) ? blueprint.hinges as HingeLink[] : []);
    const settings = blueprint.settings ?? {};
    if (typeof settings.team === 'string') setDeployTeam(settings.team);
    if (typeof settings.health === 'number') setDeployHealth(settings.health);
    if (typeof settings.contactDamage === 'number') setDeployDamage(settings.contactDamage);
    if (typeof settings.aggression === 'number') setDeployAggression(settings.aggression);
    if (typeof settings.rewardFn === 'string') setRewardFn(settings.rewardFn);
    if (typeof settings.generations === 'number') setGenerations(settings.generations);
    if (typeof settings.populationSize === 'number') setPopulationSize(settings.populationSize);
    if (typeof settings.simSteps === 'number') setSimSteps(settings.simSteps);
    if (typeof settings.mutationRate === 'number') setMutationRate(settings.mutationRate);
    if (typeof settings.controllerId === 'string') setControllerId(settings.controllerId);
    setStatus(`Loaded ${blueprint.name ?? blueprintId} from the bot library.`);
    return blueprint;
  }, []);

  const deployBlueprint = useCallback(async (blueprintId: string) => {
    const blueprint = await loadBlueprintIntoStudio(blueprintId);
    if (!blueprint) return;
    if (Array.isArray(blueprint.bodyPlan) && blueprint.bodyPlan.length > 0) {
      const settings = blueprint.settings ?? {};
      const creatureId = String(blueprint.name ?? blueprint.id ?? blueprintId);
      queuePhysicsCmd('spawn_creature', {
        creatureId,
        bodyPlan: blueprint.bodyPlan as BodyPlan,
        team: typeof settings.team === 'string' ? settings.team : deployTeam,
        health: typeof settings.health === 'number' ? settings.health : deployHealth,
        contactDamage: typeof settings.contactDamage === 'number' ? settings.contactDamage : deployDamage,
        aggression: typeof settings.aggression === 'number' ? settings.aggression : deployAggression,
      });
      queuePhysicsCmd('get_state');
      setSelectedCombatant(creatureId);
      setStatus(`Deployed stored bot ${creatureId}.`);
    }
  }, [deployAggression, deployDamage, deployHealth, deployTeam, loadBlueprintIntoStudio, queuePhysicsCmd]);

  const deleteBlueprint = useCallback(async (blueprintId: string) => {
    deleteStoredBlueprint(blueprintId);
    refreshBlueprints();
    setStatus(`Removed ${blueprintId} from the bot library.`);
  }, [refreshBlueprints]);

  const deleteController = useCallback((controllerEntryId: string) => {
    deleteStoredController(controllerEntryId);
    refreshSavedControllers();
    if (selectedController === controllerEntryId) setSelectedController('');
    setStatus(`Removed controller ${controllerEntryId}.`);
  }, [refreshSavedControllers, selectedController]);

  const exportLibrarySnapshot = useCallback(() => {
    const snapshot = exportMiniShapeSnapshot();
    const stamp = new Date(snapshot.exportedAt).toISOString().replace(/[:.]/g, '-');
    const blob = new Blob([JSON.stringify(snapshot, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `minishapeagent-snapshot-${stamp}.json`;
    link.click();
    URL.revokeObjectURL(url);
    setStatus(`Exported ${Object.keys(snapshot.blueprints).length} blueprints and ${Object.keys(snapshot.controllers).length} controllers.`);
  }, []);

  const openSnapshotPicker = useCallback((mode: ImportMiniShapeSnapshotMode) => {
    if (mode === 'replace' && !window.confirm('Replace the current browser library with the snapshot contents?')) {
      return;
    }
    setSnapshotImportMode(mode);
    snapshotInputRef.current?.click();
  }, []);

  const importLibrarySnapshot = useCallback(async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text()) as unknown;
      const result = importMiniShapeSnapshot(parsed, snapshotImportMode);
      refreshBlueprints();
      refreshSavedControllers();
      setStatus(`Imported snapshot in ${result.mode} mode: ${result.blueprintCount} blueprints and ${result.controllerCount} controllers.`);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : 'Failed to import snapshot.');
    }
  }, [refreshBlueprints, refreshSavedControllers, snapshotImportMode]);

  const applyGroundProfile = useCallback(() => {
    queuePhysicsCmd('set_rules', {
      groundProfile,
      groundAmplitude,
      groundFrequency,
    });
    queuePhysicsCmd('get_state');
    setStatus(groundProfile === 'hills'
      ? `Applied rolling hills (amp ${groundAmplitude.toFixed(2)}, freq ${groundFrequency.toFixed(2)}).`
      : 'Applied flat ground.');
  }, [groundAmplitude, groundFrequency, groundProfile, queuePhysicsCmd]);

  const applyDsl = useCallback(() => {
    const nextTemplates = [...customTemplates];
    const nextParts = [...parts];
    const nextHinges = [...hinges];
    const partAliases = new Map(nextParts.map((part) => [part.label.toLowerCase(), part.id]));

    for (const rawLine of dsl.split(/\r?\n/)) {
      const line = rawLine.trim();
      if (!line || line.startsWith('#')) continue;
      const [kind, name] = line.split(/\s+/, 2);
      const pairs = parseKvPairs(line);
      if (kind === 'component' && name) {
        nextTemplates.push({
          id: pairs.id || name.toLowerCase().replace(/[^a-z0-9_-]/g, '-'),
          name,
          description: pairs.description?.replace(/_/g, ' ') || 'User-defined component.',
          shape: (pairs.shape as NonNullable<PhysicsCmd['shape']>) || 'box',
          size: parseSize(pairs.size, [0.7, 0.7, 0.7]),
          radius: pairs.radius ? Number(pairs.radius) : undefined,
          mass: Number(pairs.mass ?? 0.8),
          color: pairs.color ?? '#c9d6ea',
          role: pairs.role,
          contactDamage: Number(pairs.contactDamage ?? 1),
        });
      } else if (kind === 'part' && name) {
        const templateId = pairs.component || pairs.template;
        if (!templateId) continue;
        const part: PlacedPart = {
          id: cmdId(name),
          templateId,
          label: name,
          x: Number(pairs.x ?? BOARD_WIDTH / 2),
          y: Number(pairs.y ?? BOARD_HEIGHT / 2),
        };
        nextParts.push(part);
        partAliases.set(name.toLowerCase(), part.id);
      } else if (kind === 'hinge' && name) {
        const childId = partAliases.get(name.toLowerCase()) ?? name;
        const parentRef = pairs.parent ?? pairs.parentId;
        if (!parentRef) continue;
        const parentId = partAliases.get(parentRef.toLowerCase()) ?? parentRef;
        nextHinges.push({
          id: cmdId('hinge'),
          parentId,
          childId,
          axis: parseVec(pairs.axis, [0, 0, 1]),
          anchorA: parseVec(pairs.anchorA, [0, 0, 0]),
          anchorB: parseVec(pairs.anchorB, [0, 0, 0]),
        });
      }
    }

    setCustomTemplates(nextTemplates);
    setParts(nextParts);
    setHinges(nextHinges);
    setStatus('Applied component language to the current builder.');
  }, [customTemplates, dsl, hinges, parts]);

  const trainSelected = useCallback(() => {
    const combatantId = selectedCombatant || builderName;
    queuePhysicsCmd('run_training_loop', {
      combatantId,
      rewardFn,
      generations,
      populationSize,
      simSteps,
      mutationRate,
      controllerId,
    });
    setStatus(`Training ${combatantId} with controller ${controllerId}.`);
  }, [builderName, controllerId, generations, mutationRate, populationSize, queuePhysicsCmd, rewardFn, selectedCombatant, simSteps]);

  const saveSelectedController = useCallback(() => {
    queuePhysicsCmd('save_controller', { combatantId: selectedCombatant || builderName, controllerId });
    setStatus(`Saving controller ${controllerId} to browser storage.`);
  }, [builderName, controllerId, queuePhysicsCmd, selectedCombatant]);

  const loadSelectedController = useCallback(() => {
    if (!selectedController) {
      setStatus('Choose a saved controller first.');
      return;
    }
    queuePhysicsCmd('load_controller', { combatantId: selectedCombatant || builderName, controllerId: selectedController });
    setStatus(`Loading ${selectedController}.`);
  }, [builderName, queuePhysicsCmd, selectedCombatant, selectedController]);

  const loadControllerEntry = useCallback((controllerEntryId: string) => {
    setSelectedController(controllerEntryId);
    queuePhysicsCmd('load_controller', { combatantId: selectedCombatant || builderName, controllerId: controllerEntryId });
    setStatus(`Loading ${controllerEntryId}.`);
  }, [builderName, queuePhysicsCmd, selectedCombatant]);

  const evaluateSelectedController = useCallback(() => {
    queuePhysicsCmd('evaluate_controller', { combatantId: selectedCombatant || builderName, rewardFn, simSteps });
    setStatus(`Evaluating ${(selectedCombatant || builderName)}.`);
  }, [builderName, queuePhysicsCmd, rewardFn, selectedCombatant, simSteps]);

  const spawnPrimitive = useCallback(() => {
    queuePhysicsCmd('spawn', {
      objId: cmdId(primitiveShape),
      shape: primitiveShape,
      position: [0, 4.5, 0],
      size: primitiveShape === 'box' ? [1.2, 1.2, 1.2] : primitiveShape === 'capsule' ? [0.7, 1.4, 0.7] : [1, 1, 1],
      radius: primitiveShape === 'sphere' || primitiveShape === 'torus' ? 0.55 : primitiveShape === 'capsule' ? 0.3 : undefined,
      mass: 1.2,
      color: primitiveColor,
      restitution: 0.45,
      friction: 0.55,
    });
    queuePhysicsCmd('get_state');
    setStatus(`Spawned a ${primitiveShape} into the arena.`);
  }, [primitiveColor, primitiveShape, queuePhysicsCmd]);

  const resetArena = useCallback(() => {
    queuePhysicsCmd('reset');
    queuePhysicsCmd('get_state');
    setSelectedCombatant('');
    setStatus('Arena reset.');
  }, [queuePhysicsCmd]);

  const loadBlueprintForSparring = useCallback(async (blueprintId: string, team: string) => {
    const blueprint = getStoredBlueprint(blueprintId);
    if (!blueprint || !Array.isArray(blueprint.bodyPlan) || blueprint.bodyPlan.length === 0) {
      setStatus(`Blueprint ${blueprintId} does not contain a deployable body plan.`);
      return;
    }
    const settings = blueprint.settings ?? {};
    const creatureId = `${String(blueprint.name ?? blueprint.id)}-${team}`;
    queuePhysicsCmd('spawn_creature', {
      creatureId,
      bodyPlan: blueprint.bodyPlan as BodyPlan,
      team,
      health: typeof settings.health === 'number' ? settings.health : deployHealth,
      contactDamage: typeof settings.contactDamage === 'number' ? settings.contactDamage : deployDamage,
      aggression: typeof settings.aggression === 'number' ? settings.aggression : deployAggression,
    });
    queuePhysicsCmd('get_state');
    setSelectedCombatant(creatureId);
    setStatus(`Spawned ${creatureId} as a ${team} sparring bot.`);
  }, [deployAggression, deployDamage, deployHealth, queuePhysicsCmd]);

  return (
    <div style={{ minHeight: '100vh', display: 'grid', gridTemplateRows: 'auto 1fr', color: 'var(--app-fg)' }}>
      <header style={{ padding: isNarrow ? '18px 16px 14px' : '24px 24px 18px', borderBottom: '1px solid var(--app-border)' }}>
        <div style={{ display: 'grid', gap: 16 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 16, flexWrap: 'wrap', alignItems: 'flex-end' }}>
            <div>
            <div style={{ fontSize: 11, fontWeight: 800, letterSpacing: '0.18em', textTransform: 'uppercase', color: 'var(--app-accent)' }}>MiniShapeAgent</div>
            <h1 style={{ margin: '8px 0 6px', fontSize: isNarrow ? 28 : 34, lineHeight: 1, fontWeight: 800 }}>Physics automata studio</h1>
            <p style={{ margin: 0, maxWidth: 760, fontSize: 13, lineHeight: 1.55, color: 'var(--app-fg-muted)' }}>
              A stripped-down workspace for spawning physics bodies, assembling articulated creatures, and training neural controllers directly in the browser.
            </p>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <MetricPill label="objects" value={String(arenaState?.objectCount ?? 0)} />
              <MetricPill label="hinges" value={String(arenaState?.hingeCount ?? 0)} />
              <MetricPill label="combatants" value={String(arenaState?.combatantCount ?? 0)} />
              <MetricPill label="controllers" value={String(savedControllers.length)} />
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: isNarrow ? '1fr' : 'minmax(0, 1.5fr) minmax(280px, 0.9fr)', gap: 12 }}>
            <div style={{ display: 'grid', gap: 10, padding: isNarrow ? 14 : 16, borderRadius: 22, border: '1px solid rgba(255,255,255,0.08)', background: 'linear-gradient(135deg, rgba(126,224,195,0.12), rgba(8,15,20,0.62) 42%, rgba(255,191,105,0.08))', boxShadow: 'inset 0 1px 0 rgba(255,255,255,0.04)' }}>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <WorkflowChip label="build" active={tab === 'builder'} tone="mint" />
                <WorkflowChip label="arena" active={tab === 'arena'} tone="amber" />
                <WorkflowChip label="learn" active={tab === 'learn'} tone="slate" />
                <WorkflowChip label={studioPulse} active tone={studioPulse === 'training' ? 'amber' : studioPulse === 'sparring' ? 'mint' : 'slate'} />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: isNarrow ? '1fr' : 'repeat(3, minmax(0, 1fr))', gap: 10 }}>
                <ActionCard
                  title="Load bruiser"
                  body="Start from a stable articulated frame instead of an empty board."
                  accent="#7ee0c3"
                  onClick={() => {
                    loadAssembly('bruiser');
                    setTab('builder');
                  }}
                />
                <ActionCard
                  title="Drop into arena"
                  body="Deploy the current builder bot and open the arena controls."
                  accent="#ffbf69"
                  onClick={() => {
                    deployCurrentDesign(deployTeam, builderName);
                    setTab('arena');
                  }}
                />
                <ActionCard
                  title="Train controller"
                  body="Jump straight into the learning lab for the selected combatant."
                  accent="#a9bbff"
                  onClick={() => {
                    setTab('learn');
                    if (!selectedCombatant && builderName) setSelectedCombatant(builderName);
                    trainSelected();
                  }}
                />
              </div>
            </div>

            <div style={{ display: 'grid', gap: 10, padding: isNarrow ? 14 : 16, borderRadius: 22, border: '1px solid rgba(255,255,255,0.08)', background: 'rgba(255,255,255,0.03)' }}>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                <SummaryStat label="builder" value={buildStage} detail={`${parts.length} parts / ${hinges.length} hinges`} />
                <SummaryStat label="library" value={String(savedBlueprints.length)} detail="stored blueprints" />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                <SummaryStat label="selection" value={selectedPartLabels.length ? selectedPartLabels.length.toString() : 'none'} detail={selectedPartLabels.join(', ') || 'no parts selected'} />
                <SummaryStat label="target" value={selectedCombatant || 'none'} detail={selectedCombatantState ? `hp ${selectedCombatantState.health}/${selectedCombatantState.maxHealth}` : 'pick a combatant to train'} />
              </div>
            </div>
          </div>
        </div>
      </header>

      <div style={{ display: 'grid', gridTemplateColumns: isNarrow ? '1fr' : 'minmax(0, 1fr) 390px', minHeight: 0 }}>
      <div ref={simulatorPaneRef} style={{ position: 'relative', borderRight: isNarrow ? 'none' : '1px solid var(--app-border)', borderBottom: isNarrow ? '1px solid var(--app-border)' : 'none', minHeight: isNarrow ? '54vh' : 'calc(100vh - 108px)', minWidth: 0 }}>
        <PhysicsSimulator
          commands={commands}
          width={simSize.width}
          height={simSize.height}
          onStateChange={setArenaState}
        />
        <div style={{ position: 'absolute', left: 16, bottom: 16, display: 'flex', gap: 8, flexWrap: 'wrap', maxWidth: 'min(92%, 780px)' }}>
          <QuickButton label="Refresh State" onClick={refreshArenaState} />
          <QuickButton label="Deploy Builder Bot" onClick={() => deployCurrentDesign(deployTeam, builderName)} />
          <QuickButton label="Spawn Primitive" onClick={spawnPrimitive} />
          <QuickButton label="Spawn Red Rival" onClick={() => savedBlueprints[0] ? void loadBlueprintForSparring(savedBlueprints[0].id, 'red') : loadAssembly('scorpion')} />
          <QuickButton label="Reset Arena" onClick={resetArena} />
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', minWidth: 0, background: 'linear-gradient(180deg, rgba(12, 22, 30, 0.88) 0%, rgba(7, 14, 19, 0.96) 100%)' }}>
        <div style={{ display: 'flex', gap: 6, padding: 10, borderBottom: '1px solid rgba(255,255,255,0.08)' }}>
          {(['builder', 'arena', 'learn'] as StudioTab[]).map((entry) => (
            <button
              key={entry}
              onClick={() => setTab(entry)}
              style={{
                border: '1px solid rgba(255,255,255,0.12)',
                background: tab === entry ? '#f4f7fb' : 'rgba(255,255,255,0.06)',
                color: tab === entry ? '#0f1722' : 'rgba(244,247,251,0.82)',
                borderRadius: 999,
                padding: '6px 12px',
                fontSize: 11,
                fontWeight: 800,
                letterSpacing: '0.12em',
                textTransform: 'uppercase',
                cursor: 'pointer',
              }}
            >
              {entry}
            </button>
          ))}
        </div>

        <div style={{ padding: 12, fontSize: 12, color: 'rgba(244,247,251,0.9)', borderBottom: '1px solid rgba(255,255,255,0.08)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'center' }}>
            <div style={{ fontWeight: 800, marginBottom: 4 }}>Physics workspace</div>
            <div style={{ fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.14em', color: 'rgba(244,247,251,0.46)' }}>{studioPulse}</div>
          </div>
          <div style={{ color: 'rgba(244,247,251,0.62)', lineHeight: 1.5 }}>{status}</div>
        </div>

        <div style={{ flex: 1, overflow: 'auto', padding: 12 }}>
          {tab === 'builder' && (
            <div style={{ display: 'grid', gap: 12 }}>
              <Section title="Starter Assemblies">
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  {Object.keys(STARTER_ASSEMBLIES).map((assemblyId) => (
                    <QuickButton key={assemblyId} label={STARTER_ASSEMBLIES[assemblyId as TrainingPresetId].label} onClick={() => loadAssembly(assemblyId)} />
                  ))}
                </div>
                <div style={{ marginTop: 10, display: 'grid', gap: 8 }}>
                  {Object.entries(STARTER_ASSEMBLIES).map(([assemblyId, assembly]) => (
                    <div key={assemblyId} style={{ border: '1px solid rgba(255,255,255,0.08)', borderRadius: 14, padding: 10, background: 'rgba(255,255,255,0.025)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'baseline' }}>
                        <strong>{assembly.label}</strong>
                        <span style={{ fontSize: 10, color: 'rgba(244,247,251,0.48)' }}>{TRAINING_PRESETS[assembly.preset].label}</span>
                      </div>
                      <div style={{ marginTop: 4, fontSize: 11, lineHeight: 1.45, color: 'rgba(244,247,251,0.6)' }}>{assembly.summary}</div>
                    </div>
                  ))}
                </div>
              </Section>

              <Section title="Component Palette">
                <div style={{ display: 'grid', gap: 8, gridTemplateColumns: '1fr 1fr' }}>
                  {templates.map((template) => (
                    <div
                      key={template.id}
                      draggable
                      onDragStart={(event) => event.dataTransfer.setData('text/plain', template.id)}
                      onDoubleClick={() => addPartFromTemplate(template.id)}
                      style={{ border: '1px solid rgba(255,255,255,0.12)', borderRadius: 14, padding: 10, background: 'rgba(255,255,255,0.04)', cursor: 'grab' }}
                    >
                      <div style={{ fontWeight: 800 }}>{template.name}</div>
                      <div style={{ marginTop: 4, fontSize: 11, color: 'rgba(244,247,251,0.62)' }}>{template.description}</div>
                      <div style={{ marginTop: 6, fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.12em', color: 'rgba(244,247,251,0.42)' }}>{template.shape} {template.role ? `· ${template.role}` : ''}</div>
                    </div>
                  ))}
                </div>
              </Section>

              <Section title="Builder Board">
                <div style={{ display: 'flex', gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
                  <QuickButton label="Attach Hinge" onClick={attachSelectedWithHinge} />
                  <QuickButton label="Save Bot" onClick={saveBlueprint} />
                  <QuickButton label="Remove Selected" onClick={removeSelected} />
                  <QuickButton label="Clear" onClick={clearBuilder} />
                </div>
                <div
                  ref={boardRef}
                  onDragOver={(event) => event.preventDefault()}
                  onDrop={onDropTemplate}
                  style={{
                    position: 'relative',
                    width: BOARD_WIDTH,
                    height: BOARD_HEIGHT,
                    borderRadius: 18,
                    border: '1px dashed rgba(255,255,255,0.18)',
                    background: 'radial-gradient(circle at top, rgba(100,150,255,0.18), rgba(8,12,18,0.72))',
                    overflow: 'hidden',
                  }}
                >
                  <svg width={BOARD_WIDTH} height={BOARD_HEIGHT} style={{ position: 'absolute', inset: 0 }}>
                    {hinges.map((hinge) => {
                      const parent = parts.find((entry) => entry.id === hinge.parentId);
                      const child = parts.find((entry) => entry.id === hinge.childId);
                      if (!parent || !child) return null;
                      return (
                        <line
                          key={hinge.id}
                          x1={parent.x}
                          y1={parent.y}
                          x2={child.x}
                          y2={child.y}
                          stroke="rgba(255,214,102,0.95)"
                          strokeWidth="3"
                          strokeDasharray="8 6"
                        />
                      );
                    })}
                  </svg>
                  {parts.map((part) => {
                    const template = templateMap.get(part.templateId);
                    const selected = selectedParts.includes(part.id);
                    return (
                      <button
                        key={part.id}
                        onPointerDown={(event) => beginPartDrag(part.id, event.clientX, event.clientY)}
                        onClick={() => setSelectedParts((prev) => prev.includes(part.id) ? prev.filter((entry) => entry !== part.id) : [...prev.slice(-1), part.id])}
                        style={{
                          position: 'absolute',
                          left: part.x - 32,
                          top: part.y - 22,
                          width: 64,
                          minHeight: 44,
                          borderRadius: 14,
                          border: selected ? '2px solid #ffd166' : '1px solid rgba(255,255,255,0.16)',
                          background: selected ? 'rgba(255,209,102,0.2)' : 'rgba(255,255,255,0.08)',
                          color: '#f4f7fb',
                          cursor: draggingPartId === part.id ? 'grabbing' : 'grab',
                          padding: 6,
                          fontSize: 10,
                          fontWeight: 800,
                        }}
                      >
                        <div>{part.label}</div>
                        <div style={{ marginTop: 2, fontSize: 9, color: 'rgba(244,247,251,0.58)' }}>{template?.role ?? template?.shape}</div>
                      </button>
                    );
                  })}
                </div>
              </Section>

              <Section title="Component Language">
                <div style={{ fontSize: 11, color: 'rgba(244,247,251,0.62)', marginBottom: 8 }}>
                  Define reusable components, place parts, and attach hinges with a small DSL. Movement comes from learned controllers later in the training tab; there is no manual piloting path.
                </div>
                <textarea
                  value={dsl}
                  onChange={(event) => setDsl(event.target.value)}
                  placeholder={[
                    'component ShockHammer shape=box size=1.0,0.2,0.35 mass=0.5 color=#ff6b57 role=weapon contactDamage=2.3',
                    'part hammer component=ShockHammer x=250 y=120',
                    'hinge hammer parent=Torso axis=0,0,1 anchorA=0.5,0,0 anchorB=-0.2,0,0',
                  ].join('\n')}
                  style={{ width: '100%', minHeight: 120, borderRadius: 14, border: '1px solid rgba(255,255,255,0.12)', background: 'rgba(0,0,0,0.24)', color: '#f4f7fb', padding: 10, fontFamily: 'monospace', fontSize: 11 }}
                />
                <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                  <QuickButton label="Apply DSL" onClick={applyDsl} />
                  <QuickButton label="Deploy Current Bot" onClick={() => deployCurrentDesign('user', builderName)} />
                  <QuickButton label="Load Scorpion Preset" onClick={() => loadAssembly('scorpion')} />
                </div>
              </Section>

              <Section title="Bot Library">
                <div style={{ fontSize: 11, color: 'rgba(244,247,251,0.62)', marginBottom: 8 }}>
                  Store named bots locally in the browser with their layout, generated body plan, and training defaults so they are easy to reload, deploy, and iterate on.
                </div>
                <div style={{ display: 'flex', gap: 8, marginBottom: 10, flexWrap: 'wrap' }}>
                  <QuickButton label="Save Current Bot" onClick={saveBlueprint} />
                  <QuickButton label="Refresh Library" onClick={refreshBlueprints} />
                  <QuickButton label="Export Snapshot" onClick={exportLibrarySnapshot} />
                  <QuickButton label="Import Merge" onClick={() => openSnapshotPicker('merge')} />
                  <QuickButton label="Import Replace" onClick={() => openSnapshotPicker('replace')} />
                </div>
                <input ref={snapshotInputRef} type="file" accept="application/json" onChange={importLibrarySnapshot} style={{ display: 'none' }} />
                <div style={{ marginBottom: 10, fontSize: 11, color: 'rgba(244,247,251,0.58)', lineHeight: 1.5 }}>
                  Export a single JSON snapshot to move blueprints and trained controllers between browsers or devices without reintroducing a backend.
                </div>
                <div style={{ display: 'grid', gap: 8 }}>
                  {savedBlueprints.length === 0 && <div style={{ color: 'rgba(244,247,251,0.62)' }}>No stored bots yet. Save the current design to create a reusable bot library.</div>}
                  {savedBlueprints.map((entry) => (
                    <div key={entry.id} style={{ border: '1px solid rgba(255,255,255,0.08)', borderRadius: 14, padding: 10, background: 'rgba(255,255,255,0.03)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'center' }}>
                        <strong>{entry.name}</strong>
                        <span style={{ fontSize: 10, color: 'rgba(244,247,251,0.5)' }}>{entry.partCount} parts</span>
                      </div>
                      <div style={{ marginTop: 4, fontSize: 10, color: 'rgba(244,247,251,0.56)' }}>{entry.hasLayout ? 'reloadable layout' : 'body plan only'} · {entry.hasBodyPlan ? 'deployable' : 'layout draft'}</div>
                      <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                        <QuickButton label="Load" onClick={() => { void loadBlueprintIntoStudio(entry.id); }} />
                        <QuickButton label="Deploy" onClick={() => { void deployBlueprint(entry.id); }} />
                        <QuickButton label="Delete" onClick={() => { void deleteBlueprint(entry.id); }} />
                      </div>
                    </div>
                  ))}
                </div>
              </Section>
            </div>
          )}

          {tab === 'arena' && (
            <div style={{ display: 'grid', gap: 12 }}>
              <Section title="Arena Operations">
                <div style={{ fontSize: 11, color: 'rgba(244,247,251,0.62)', marginBottom: 8 }}>
                  Arena actions deploy bodies into the sim and configure the environment. Actual movement should come from trained or loaded neural controllers, not direct input.
                </div>
                <div style={{ display: 'grid', gap: 8 }}>
                  <LabeledField label="Bot Id">
                    <input value={builderName} onChange={(event) => setBuilderName(event.target.value)} style={inputStyle} />
                  </LabeledField>
                  <LabeledField label="Team">
                    <select value={deployTeam} onChange={(event) => setDeployTeam(event.target.value)} style={inputStyle}>
                      <option value="user">user</option>
                      <option value="red">red</option>
                      <option value="blue">blue</option>
                      <option value="neutral">neutral</option>
                    </select>
                  </LabeledField>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <LabeledField label="Health"><input type="number" value={deployHealth} onChange={(event) => setDeployHealth(Number(event.target.value))} style={inputStyle} /></LabeledField>
                    <LabeledField label="Contact Damage"><input type="number" step="0.1" value={deployDamage} onChange={(event) => setDeployDamage(Number(event.target.value))} style={inputStyle} /></LabeledField>
                  </div>
                  <LabeledField label="Aggression"><input type="number" step="0.1" value={deployAggression} onChange={(event) => setDeployAggression(Number(event.target.value))} style={inputStyle} /></LabeledField>
                </div>
                <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
                  <QuickButton label="Deploy Current Bot" onClick={() => deployCurrentDesign(deployTeam, builderName)} />
                  <QuickButton label="Sparring Rules" onClick={() => queuePhysicsCmd('set_rules', { arenaHalfExtent: 18, contactDamageScale: 5, impactDamageThreshold: 2.4, allowSleep: false })} />
                  <QuickButton label="Reset Arena" onClick={resetArena} />
                </div>
              </Section>

              <Section title="Primitive Spawner">
                <div style={{ display: 'grid', gap: 8 }}>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <LabeledField label="Shape">
                      <select value={primitiveShape} onChange={(event) => setPrimitiveShape(event.target.value as NonNullable<PhysicsCmd['shape']>)} style={inputStyle}>
                        <option value="box">box</option>
                        <option value="sphere">sphere</option>
                        <option value="capsule">capsule</option>
                        <option value="torus">torus</option>
                      </select>
                    </LabeledField>
                    <LabeledField label="Color">
                      <input type="color" value={primitiveColor} onChange={(event) => setPrimitiveColor(event.target.value)} style={{ ...inputStyle, minHeight: 42, padding: 6 }} />
                    </LabeledField>
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <QuickButton label="Spawn Object" onClick={spawnPrimitive} />
                    <QuickButton label="Refresh State" onClick={refreshArenaState} />
                  </div>
                </div>
              </Section>

              <Section title="Saved Sparring Bots">
                <div style={{ fontSize: 11, color: 'rgba(244,247,251,0.62)', marginBottom: 8 }}>
                  Reuse stored blueprints as blue-team or red-team opponents for controller evaluation and training iterations.
                </div>
                <div style={{ display: 'grid', gap: 8 }}>
                  {savedBlueprints.length === 0 && <div style={{ color: 'rgba(244,247,251,0.62)' }}>No stored blueprints yet.</div>}
                  {savedBlueprints.slice(0, 10).map((entry) => (
                    <div key={entry.id} style={{ border: '1px solid rgba(255,255,255,0.08)', borderRadius: 14, padding: 10, background: 'rgba(255,255,255,0.03)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                        <strong>{entry.name}</strong>
                        <span style={{ fontSize: 10, color: 'rgba(244,247,251,0.52)' }}>{entry.partCount} parts</span>
                      </div>
                      <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                        <QuickButton label="Spawn Blue" onClick={() => { void loadBlueprintForSparring(entry.id, 'blue'); }} />
                        <QuickButton label="Spawn Red" onClick={() => { void loadBlueprintForSparring(entry.id, 'red'); }} />
                      </div>
                    </div>
                  ))}
                </div>
              </Section>

              <Section title="Duel HUD">
                <div style={{ display: 'grid', gap: 8 }}>
                  {liveCombatants.length === 0 && <div style={{ color: 'rgba(244,247,251,0.62)' }}>No live combatants yet. Deploy a bot body, then train or load a neural controller before sparring.</div>}
                  {liveCombatants.map(([id, combatant]) => (
                    <div key={id} style={{ border: '1px solid rgba(255,255,255,0.12)', borderRadius: 16, padding: 10, background: 'rgba(255,255,255,0.04)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                        <strong>{id}</strong>
                        <span style={{ fontSize: 10, textTransform: 'uppercase', letterSpacing: '0.12em', color: combatant.team === 'user' ? '#7ad8ff' : combatant.team === 'red' ? '#ff8a7a' : '#b6c2d9' }}>{combatant.team}</span>
                      </div>
                      <div style={{ marginTop: 6, height: 8, borderRadius: 999, background: 'rgba(255,255,255,0.08)', overflow: 'hidden' }}>
                        <div style={{ width: `${Math.max(0, Math.min(100, (combatant.health / Math.max(1, combatant.maxHealth)) * 100))}%`, height: '100%', background: combatant.eliminated ? '#5c677d' : '#6ee7b7' }} />
                      </div>
                      <div style={{ marginTop: 6, fontSize: 11, color: 'rgba(244,247,251,0.66)' }}>Health {combatant.health}/{combatant.maxHealth} · Aggro {combatant.aggression} · Damage {combatant.contactDamage}</div>
                    </div>
                  ))}
                </div>
              </Section>

              <Section title="Arena Rules">
                <div style={{ display: 'grid', gap: 8 }}>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, fontSize: 11, color: 'rgba(244,247,251,0.7)' }}>
                    <div>Arena Radius: {arenaState?.rules?.arenaHalfExtent ?? 'n/a'}</div>
                    <div>Ground Friction: {arenaState?.rules?.groundFriction ?? 'n/a'}</div>
                    <div>Impact Threshold: {arenaState?.rules?.impactDamageThreshold ?? 'n/a'}</div>
                    <div>Damage Scale: {arenaState?.rules?.contactDamageScale ?? 'n/a'}</div>
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                    <LabeledField label="Ground">
                      <select value={groundProfile} onChange={(event) => setGroundProfile(event.target.value as 'flat' | 'hills')} style={inputStyle}>
                        <option value="flat">flat</option>
                        <option value="hills">hills</option>
                      </select>
                    </LabeledField>
                    <LabeledField label="Hill Amplitude">
                      <input type="number" step="0.1" value={groundAmplitude} onChange={(event) => setGroundAmplitude(Number(event.target.value))} style={inputStyle} />
                    </LabeledField>
                  </div>
                  <LabeledField label="Hill Frequency">
                    <input type="number" step="0.01" value={groundFrequency} onChange={(event) => setGroundFrequency(Number(event.target.value))} style={inputStyle} />
                  </LabeledField>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                    <QuickButton label="Apply Ground" onClick={applyGroundProfile} />
                    <QuickButton label="Flat Arena" onClick={() => { setGroundProfile('flat'); setGroundAmplitude(0); setGroundFrequency(0.18); }} />
                    <QuickButton label="Rolling Hills" onClick={() => { setGroundProfile('hills'); setGroundAmplitude(1.1); setGroundFrequency(0.2); }} />
                  </div>
                </div>
              </Section>
            </div>
          )}

          {tab === 'learn' && (
            <div style={{ display: 'grid', gap: 12 }}>
              <Section title="Controller Lab">
                <div style={{ fontSize: 11, color: 'rgba(244,247,251,0.62)', marginBottom: 8 }}>
                  Train, evaluate, save, and deploy learned neural controllers for the selected combatant. This is the only movement path for user bots and LLM rivals.
                </div>
                {selectedCombatantState && (
                  <div style={{ marginBottom: 10, border: '1px solid rgba(255,255,255,0.08)', borderRadius: 14, padding: 10, background: 'rgba(255,255,255,0.03)', fontSize: 11, color: 'rgba(244,247,251,0.7)' }}>
                    Training target: <strong>{selectedCombatant}</strong> · health {selectedCombatantState.health}/{selectedCombatantState.maxHealth} · damage {selectedCombatantState.contactDamage} · aggression {selectedCombatantState.aggression}
                  </div>
                )}
                <LabeledField label="Combatant">
                  <select value={selectedCombatant} onChange={(event) => setSelectedCombatant(event.target.value)} style={inputStyle}>
                    <option value="">select combatant</option>
                    {liveCombatants.map(([id]) => <option key={id} value={id}>{id}</option>)}
                  </select>
                </LabeledField>
                <LabeledField label="Controller Id">
                  <input value={controllerId} onChange={(event) => setControllerId(event.target.value)} style={inputStyle} />
                </LabeledField>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                  <LabeledField label="Generations"><input type="number" value={generations} onChange={(event) => setGenerations(Number(event.target.value))} style={inputStyle} /></LabeledField>
                  <LabeledField label="Population"><input type="number" value={populationSize} onChange={(event) => setPopulationSize(Number(event.target.value))} style={inputStyle} /></LabeledField>
                  <LabeledField label="Sim Steps"><input type="number" value={simSteps} onChange={(event) => setSimSteps(Number(event.target.value))} style={inputStyle} /></LabeledField>
                  <LabeledField label="Mutation"><input type="number" step="0.01" value={mutationRate} onChange={(event) => setMutationRate(Number(event.target.value))} style={inputStyle} /></LabeledField>
                </div>
                <LabeledField label="Reward Function">
                  <textarea value={rewardFn} onChange={(event) => setRewardFn(event.target.value)} style={{ ...inputStyle, minHeight: 96, resize: 'vertical', fontFamily: 'monospace' }} />
                </LabeledField>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <QuickButton label="Train" onClick={trainSelected} />
                  <QuickButton label="Evaluate" onClick={evaluateSelectedController} />
                  <QuickButton label="Save" onClick={saveSelectedController} />
                  <QuickButton label="Refresh" onClick={refreshArenaState} />
                </div>
              </Section>

              <Section title="Training Presets">
                <div style={{ display: 'grid', gap: 8 }}>
                  {Object.entries(TRAINING_PRESETS).map(([presetId, preset]) => (
                    <div key={presetId} style={{ border: '1px solid rgba(255,255,255,0.08)', borderRadius: 14, padding: 10, background: 'rgba(255,255,255,0.025)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'baseline' }}>
                        <strong>{preset.label}</strong>
                        <span style={{ fontSize: 10, color: 'rgba(244,247,251,0.48)' }}>{preset.generations}g / {preset.populationSize}p / {preset.simSteps}s</span>
                      </div>
                      <div style={{ marginTop: 4, fontSize: 11, lineHeight: 1.45, color: 'rgba(244,247,251,0.6)' }}>{preset.summary}</div>
                      <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                        <QuickButton label="Apply" onClick={() => applyTrainingPreset(presetId as TrainingPresetId, { builderAlias: selectedCombatant || builderName })} />
                        <QuickButton label="Apply Ground" onClick={() => {
                          applyTrainingPreset(presetId as TrainingPresetId, { builderAlias: selectedCombatant || builderName, announce: false });
                          queuePhysicsCmd('set_rules', {
                            groundProfile: preset.groundProfile,
                            groundAmplitude: preset.groundAmplitude,
                            groundFrequency: preset.groundFrequency,
                          });
                          queuePhysicsCmd('get_state');
                          setStatus(`Applied ${preset.label.toLowerCase()} preset and arena ground.`);
                        }} />
                      </div>
                    </div>
                  ))}
                </div>
              </Section>

              <Section title="Deploy Saved Controllers">
                <LabeledField label="Saved Controller">
                  <select value={selectedController} onChange={(event) => setSelectedController(event.target.value)} style={inputStyle}>
                    <option value="">select saved controller</option>
                    {savedControllers.map((entry) => <option key={entry.id} value={entry.id}>{entry.name ?? entry.id}</option>)}
                  </select>
                </LabeledField>
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <QuickButton label="Load to Selected" onClick={loadSelectedController} />
                  <QuickButton label="Clear Controllers" onClick={() => queuePhysicsCmd('clear_controller', { combatantId: selectedCombatant || builderName })} />
                  <QuickButton label="Competitive Rules" onClick={() => queuePhysicsCmd('set_rules', { arenaHalfExtent: 18, contactDamageScale: 5.2, impactDamageThreshold: 2.4, allowSleep: false })} />
                </div>
                <div style={{ marginTop: 8, display: 'grid', gap: 6 }}>
                  {savedControllers.slice(0, 8).map((entry) => (
                    <div key={entry.id} style={{ border: '1px solid rgba(255,255,255,0.08)', borderRadius: 12, padding: 8, background: 'rgba(255,255,255,0.03)' }}>
                      <div style={{ fontWeight: 700 }}>{entry.name ?? entry.id}</div>
                      <div style={{ fontSize: 10, color: 'rgba(244,247,251,0.58)' }}>score {entry.performanceScore ?? 0} · iters {entry.iterations ?? 0}</div>
                      <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
                        <QuickButton label="Load" onClick={() => loadControllerEntry(entry.id)} />
                        <QuickButton label="Delete" onClick={() => deleteController(entry.id)} />
                      </div>
                    </div>
                  ))}
                </div>
              </Section>
            </div>
          )}

        </div>
      </div>
      </div>
    </div>
  );
}

function MetricPill({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ padding: '8px 12px', borderRadius: 999, border: '1px solid var(--app-border)', background: 'rgba(255,255,255,0.03)' }}>
      <div style={{ fontSize: 9, fontWeight: 800, letterSpacing: '0.16em', textTransform: 'uppercase', color: 'var(--app-fg-muted)' }}>{label}</div>
      <div style={{ fontSize: 16, fontWeight: 800, marginTop: 2 }}>{value}</div>
    </div>
  );
}

function WorkflowChip({ label, active, tone }: { label: string; active?: boolean; tone: 'mint' | 'amber' | 'slate' }) {
  const palette = tone === 'mint'
    ? { fg: '#7ee0c3', bg: 'rgba(126,224,195,0.12)', border: 'rgba(126,224,195,0.2)' }
    : tone === 'amber'
      ? { fg: '#ffbf69', bg: 'rgba(255,191,105,0.12)', border: 'rgba(255,191,105,0.24)' }
      : { fg: '#d7e4ff', bg: 'rgba(169,187,255,0.1)', border: 'rgba(169,187,255,0.18)' };
  return (
    <div style={{ padding: '7px 10px', borderRadius: 999, border: `1px solid ${palette.border}`, background: active ? palette.bg : 'rgba(255,255,255,0.03)', color: active ? palette.fg : 'rgba(244,247,251,0.58)', fontSize: 10, fontWeight: 900, letterSpacing: '0.12em', textTransform: 'uppercase' }}>
      {label}
    </div>
  );
}

function ActionCard({ title, body, accent, onClick }: { title: string; body: string; accent: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      style={{
        display: 'grid',
        gap: 6,
        textAlign: 'left',
        padding: '14px 14px 12px',
        borderRadius: 18,
        border: '1px solid rgba(255,255,255,0.08)',
        background: 'rgba(6,12,18,0.48)',
        color: '#f4f7fb',
        cursor: 'pointer',
        boxShadow: `inset 0 1px 0 rgba(255,255,255,0.04), 0 0 0 1px ${accent}22`,
      }}
    >
      <div style={{ fontSize: 11, fontWeight: 900, textTransform: 'uppercase', letterSpacing: '0.14em', color: accent }}>{title}</div>
      <div style={{ fontSize: 12, lineHeight: 1.5, color: 'rgba(244,247,251,0.68)' }}>{body}</div>
    </button>
  );
}

function SummaryStat({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div style={{ borderRadius: 16, border: '1px solid rgba(255,255,255,0.08)', background: 'rgba(0,0,0,0.18)', padding: '10px 12px' }}>
      <div style={{ fontSize: 10, fontWeight: 900, textTransform: 'uppercase', letterSpacing: '0.13em', color: 'rgba(244,247,251,0.46)' }}>{label}</div>
      <div style={{ marginTop: 6, fontSize: 18, fontWeight: 800 }}>{value}</div>
      <div style={{ marginTop: 4, fontSize: 11, lineHeight: 1.45, color: 'rgba(244,247,251,0.58)' }}>{detail}</div>
    </div>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section style={{ border: '1px solid rgba(255,255,255,0.08)', borderRadius: 18, padding: 12, background: 'rgba(255,255,255,0.03)' }}>
      <div style={{ marginBottom: 10, fontSize: 11, fontWeight: 900, textTransform: 'uppercase', letterSpacing: '0.14em', color: 'rgba(244,247,251,0.66)' }}>{title}</div>
      {children}
    </section>
  );
}

function LabeledField({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label style={{ display: 'grid', gap: 6, fontSize: 10, fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.12em', color: 'rgba(244,247,251,0.58)' }}>
      <span>{label}</span>
      {children}
    </label>
  );
}

function QuickButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <button
      onClick={onClick}
      style={{
        border: '1px solid rgba(255,255,255,0.12)',
        background: 'rgba(255,255,255,0.08)',
        color: '#f4f7fb',
        borderRadius: 999,
        padding: '8px 12px',
        fontSize: 10,
        fontWeight: 900,
        textTransform: 'uppercase',
        letterSpacing: '0.14em',
        cursor: 'pointer',
      }}
    >
      {label}
    </button>
  );
}

const inputStyle: React.CSSProperties = {
  width: '100%',
  borderRadius: 12,
  border: '1px solid rgba(255,255,255,0.12)',
  background: 'rgba(0,0,0,0.22)',
  color: '#f4f7fb',
  padding: '10px 12px',
  fontSize: 12,
  outline: 'none',
};