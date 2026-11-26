import { useEffect } from 'react';
import { ReactFlowProvider } from '@xyflow/react';
import { useStudio } from './store/context';
import type { Tab } from './store/store';
import { TopBar } from './components/TopBar';
import { Toasts } from './components/Toasts';
import { ClusterCanvas } from './components/ClusterCanvas';
import { ClusterPanel } from './components/ClusterPanel';
import { GraphCanvas } from './components/GraphCanvas';
import { NodeInspector } from './components/NodeInspector';
import { Inspector } from './components/Inspector';
import { ErrorBox, Loading, Tabs } from './components/common';

const TABS: { id: Tab; label: string }[] = [
  { id: 'cluster', label: 'Canvas 1 · Cluster' },
  { id: 'graph', label: 'Canvas 2 · Compute graph' },
  { id: 'inspector', label: 'Inspector' },
];

function isEditable(t: EventTarget | null): boolean {
  const el = t as HTMLElement | null;
  return !!el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable);
}

export function App({ autoload = true }: { autoload?: boolean }) {
  const theme = useStudio((s) => s.theme);
  const tab = useStudio((s) => s.tab);
  const setTab = useStudio((s) => s.setTab);
  const bootstrap = useStudio((s) => s.bootstrap);
  const init = useStudio((s) => s.init);
  const loadDefaultSamples = useStudio((s) => s.loadDefaultSamples);
  const undo = useStudio((s) => s.undo);
  const redo = useStudio((s) => s.redo);

  useEffect(() => {
    if (!autoload) return;
    void init().then(() => loadDefaultSamples());
  }, [autoload, init, loadDefaultSamples]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!(e.ctrlKey || e.metaKey) || isEditable(e.target)) return;
      const k = e.key.toLowerCase();
      if (k === 'z' && !e.shiftKey) {
        e.preventDefault();
        undo();
      } else if ((k === 'z' && e.shiftKey) || k === 'y') {
        e.preventDefault();
        redo();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [undo, redo]);

  return (
    <div className={`app theme-${theme}`}>
      <TopBar />
      {bootstrap.status === 'loading' ? <Loading label="Connecting to the RoofSim API…" /> : null}
      {bootstrap.status === 'error' ? (
        <ErrorBox>
          Cannot reach the RoofSim API ({bootstrap.error}). Start it with <code>roofsim serve --dev</code> (dev) or <code>roofsim serve</code>.
        </ErrorBox>
      ) : null}
      <Tabs tabs={TABS} value={tab} onChange={setTab} label="Studio views" />
      <main className="main">
        <div role="tabpanel" id="tabpanel-cluster" aria-labelledby="tab-cluster" hidden={tab !== 'cluster'} className="split">
          {tab === 'cluster' ? (
            <ReactFlowProvider>
              <ClusterCanvas />
              <ClusterPanel />
            </ReactFlowProvider>
          ) : null}
        </div>
        <div role="tabpanel" id="tabpanel-graph" aria-labelledby="tab-graph" hidden={tab !== 'graph'} className="split">
          {tab === 'graph' ? (
            <ReactFlowProvider>
              <GraphCanvas />
              <NodeInspector />
            </ReactFlowProvider>
          ) : null}
        </div>
        <div role="tabpanel" id="tabpanel-inspector" aria-labelledby="tab-inspector" hidden={tab !== 'inspector'}>
          {tab === 'inspector' ? <Inspector /> : null}
        </div>
      </main>
      <Toasts />
    </div>
  );
}
