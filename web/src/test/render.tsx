import { render } from '@testing-library/react';
import { vi } from 'vitest';
import { App } from '../App';
import { StudioProvider } from '../store/context';
import { createStudioStore } from '../store/store';
import { RoofSimClient } from '../api/client';
import { fakeFetch } from './fakeApi';

export function renderStudio(overrides?: Parameters<typeof fakeFetch>[0]) {
  const f = fakeFetch(overrides);
  const download = vi.fn();
  const store = createStudioStore({ client: new RoofSimClient('/api/v1', f.fetchImpl), download, debounceMs: 5 });
  const utils = render(
    <StudioProvider store={store}>
      <App />
    </StudioProvider>,
  );
  return { ...utils, store, calls: f.calls, download };
}
