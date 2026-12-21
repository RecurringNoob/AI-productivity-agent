import { useAgentAPI } from './hooks/useAgentAPI';
import { useToast } from './utils/toastContext';
import Header from './components/Header';
import MetricsPanel from './components/MetricsPanel';
import AgentTerminal from './components/AgentTerminal';
import PendingPanel from './components/PendingPanel';
import styles from './App.module.css';

export default function App() {
  const toast = useToast();
  const api = useAgentAPI();

  const handleConnect = async (url, apiKey) => {
    const result = await api.connect(url, apiKey);
    if (result.ok) {
      toast('Connected to backend', 'success');
    } else {
      toast(result.error, 'error');
    }
    return result;
  };

  const handleRun = async (input) => {
    if (!api.connected) {
      toast('Connect to the backend first', 'error');
      return;
    }
    const result = await api.runAgent(input);
    if (result.ok) {
      toast(`Agent responded in ${result.data.latency}ms`, 'success');
    } else {
      toast(`Error: ${result.error}`, 'error');
    }
  };

  const handleResolve = async (id, decision) => {
    const result = await api.resolveAction(id, decision);
    if (result.ok) {
      toast(`Action ${decision === 'confirm' ? 'confirmed' : 'cancelled'}`, 'success');
    } else {
      toast(result.error, 'error');
    }
    return result;
  };

  return (
    <div className={styles.root}>
      <Header
        health={api.health}
        connected={api.connected}
        baseUrl={api.baseUrl}
      />

      <div className={styles.grid}>
        <MetricsPanel
          metrics={api.metrics}
          activity={api.activity}
        />

        <AgentTerminal
          baseUrl={api.baseUrl}
          setBaseUrl={api.setBaseUrl}
          connected={api.connected}
          processing={api.processing}
          responses={api.responses}
          onConnect={handleConnect}
          onRun={handleRun}
        />

        <PendingPanel
          pendingActions={api.pendingActions}
          onResolve={handleResolve}
        />
      </div>
    </div>
  );
}
