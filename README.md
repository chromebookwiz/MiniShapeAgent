# MiniShapeAgent

MiniShapeAgent is a stripped-down Next.js app focused on one job: building physics automata and training them with lightweight in-browser machine learning.

This version removes the original chat runtime, tool-executing agent surface, messaging integrations, file APIs, OLR workbench, and other local-only product features. The retained product is a single Vercel-friendly physics lab.

## What remains

- A browser-based 3D physics simulator powered by Three.js.
- A builder board for assembling articulated creatures from reusable components.
- A small DSL for defining custom parts and hinge relationships.
- Arena controls for spawning primitives, deploying bots, and changing ground rules.
- In-browser controller training, evaluation, save, and load flows with tuned starter presets.
- Browser-local persistence for blueprints and trained controllers, plus JSON export/import snapshots for moving them across devices.

## What was removed

- Chat UI and autonomous agent runtime.
- Server APIs for files, memory, models, bots, messaging, and tool orchestration.
- Discord, Telegram, email, wallet, and other external integrations.
- Local-first filesystem persistence requirements.
- Python orchestrator and local CLI as required runtime paths.

## Architecture

- [src/app/page.tsx](src/app/page.tsx) renders the MiniShapeAgent shell.
- [src/components/HomeShell.tsx](src/components/HomeShell.tsx) mounts the standalone physics studio.
- [src/components/PhysicsStudio.tsx](src/components/PhysicsStudio.tsx) contains the builder, arena, and controller-training UI.
- [src/components/PhysicsSimulator.tsx](src/components/PhysicsSimulator.tsx) runs the simulation and neural-controller loop.
- [src/lib/mini-shape-storage.ts](src/lib/mini-shape-storage.ts) stores blueprints and controllers in browser localStorage.
- [src/lib/physics-types.ts](src/lib/physics-types.ts) defines the command protocol between the studio and simulator.

## Local development

Install dependencies:

```bash
npm install
```

Start the app:

```bash
npm run dev
```

Open `http://localhost:3000`.

## Production build

Create a production build:

```bash
npm run build
```

Run the production server locally:

```bash
npm run start
```

## Vercel deployment

This app is designed to deploy directly as a standard Next.js project.

Key deployment characteristics:

- No server-side filesystem persistence is required.
- Blueprints and trained controllers are stored in the browser.
- The main route is static and Vercel-compatible.
- [vercel.json](vercel.json) pins the expected install, dev, and build commands.

Push-ready checklist:

1. Use Node 20 or newer locally and in Vercel.
2. Run `npm install`.
3. Run `npm run lint`.
4. Run `npm run build`.
5. Create a new Vercel project pointed at this repository root.
6. Keep the framework preset as Next.js and the build command as `npm run build`.
7. Do not add server-side storage environment variables unless you intentionally introduce a backend later.
8. Deploy and verify that the home route loads, the simulator renders, and local blueprint/controller saves work in the browser.

Recommended post-deploy smoke test:

1. Load a starter assembly.
2. Deploy it into the arena.
3. Spawn a primitive.
4. Train a controller.
5. Save and reload a blueprint or controller from browser storage.

## Persistence model

MiniShapeAgent stores two kinds of data in browser localStorage:

- Bot blueprints: builder layouts, body plans, and training defaults.
- Trained controllers: serialized neural-network weights and metadata.

This means saved data is tied to the browser profile running the app unless you add an external storage layer later.

MiniShapeAgent now also supports portable snapshot export/import for the browser library:

- Export snapshot: download all saved blueprints and controllers as one JSON file.
- Import merge: merge a snapshot into the current browser library.
- Import replace: replace the current browser library with the snapshot contents.

The live unsaved builder draft still stays local to the current browser tab/profile until you save it as a blueprint.

## First-run workflow

For a faster first run, each starter assembly now applies a matching training preset:

- Bruiser: stable close-range duel preset.
- Rover: flat-ground speed and contact preset.
- Scorpion: higher-aggression articulated strike preset.

You can reapply these presets from the learning tab, optionally pushing their recommended ground settings into the arena before training.

## Scope note

This repository is intentionally narrowed to the physics simulator, automata builder, and in-browser controller-training workflow. If you want persistent shared storage later, add a dedicated backend for blueprints and controller checkpoints rather than restoring the old local-agent runtime.