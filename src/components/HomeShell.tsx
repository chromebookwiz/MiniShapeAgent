"use client";

import PhysicsStudio from './PhysicsStudio';

export default function HomeShell() {
  return (
    <main className="min-h-screen bg-[var(--app-bg)] text-[var(--app-fg)]">
      <PhysicsStudio />
    </main>
  );
}