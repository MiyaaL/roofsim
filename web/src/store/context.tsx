import { createContext, useContext, type ReactNode } from 'react';
import { useStore } from 'zustand';
import type { Studio, StudioStore } from './store';

const Ctx = createContext<StudioStore | null>(null);

export function StudioProvider({ store, children }: { store: StudioStore; children: ReactNode }) {
  return <Ctx.Provider value={store}>{children}</Ctx.Provider>;
}

export function useStudioStore(): StudioStore {
  const s = useContext(Ctx);
  if (!s) throw new Error('useStudio must be used inside <StudioProvider>');
  return s;
}

export function useStudio<T>(selector: (s: Studio) => T): T {
  return useStore(useStudioStore(), selector);
}

export const useDocs = () => useStudio((s) => s.history.present);
