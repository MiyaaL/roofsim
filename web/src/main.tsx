import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@xyflow/react/dist/style.css';
import './styles.css';
import { App } from './App';
import { StudioProvider } from './store/context';
import { createStudioStore } from './store/store';

const store = createStudioStore();
if (window.matchMedia?.('(prefers-color-scheme: dark)').matches) store.getState().setTheme('dark');

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <StudioProvider store={store}>
      <App />
    </StudioProvider>
  </StrictMode>,
);
