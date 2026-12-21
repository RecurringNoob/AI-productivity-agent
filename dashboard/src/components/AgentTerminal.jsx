import { useRef, useEffect, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import styles from './AgentTerminal.module.css';

const QUICK_CMDS = [
  'Find me a Codeforces contest this weekend',
  'Triage my inbox and flag meeting requests',
  'Schedule the next LeetCode weekly contest',
  'Show all pending calendar events',
];

function agentChipClass(agentUsed) {
  if (!agentUsed) return styles.agentSuper;
  const u = agentUsed.toUpperCase();
  if (u.includes('CONTEST')) return styles.agentContest;
  if (u.includes('EMAIL'))   return styles.agentEmail;
  return styles.agentSuper;
}

export default function AgentTerminal({
  baseUrl, setBaseUrl, connected, processing,
  responses, onConnect, onRun,
}) {
  const [input, setInput] = useState('');
  const [urlInput, setUrlInput] = useState(baseUrl);
  const [keyInput, setKeyInput] = useState('');
  const [connecting, setConnecting] = useState(false);
  const feedRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    if (feedRef.current) {
      feedRef.current.scrollTop = feedRef.current.scrollHeight;
    }
  }, [responses]);

  const handleRun = async () => {
    if (!input.trim() || processing) return;
    const val = input;
    setInput('');
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
    }
    await onRun(val);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleRun();
    }
  };

  const handleTextareaChange = (e) => {
    setInput(e.target.value);
    e.target.style.height = 'auto';
    e.target.style.height = `${e.target.scrollHeight}px`;
  };

  const handleConnect = async () => {
    setConnecting(true);
    setBaseUrl(urlInput);
    await onConnect(urlInput, keyInput);
    setConnecting(false);
  };

  return (
    <motion.main
      className={`${styles.panel} ${processing ? styles.processing : ''}`}
      initial={{ y: 20, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.45, delay: 0.2, ease: 'easeOut' }}
    >
      {/* URL Bar */}
      <div className={styles.urlBar}>
        <span className={styles.urlLabel}>API BASE</span>
        <input
          className={styles.urlInput}
          value={urlInput}
          onChange={e => setUrlInput(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && handleConnect()}
          placeholder="http://localhost:8000"
          spellCheck={false}
          aria-label="API base URL"
        />
        <input
          className={styles.keyInput}
          type="password"
          value={keyInput}
          onChange={e => setKeyInput(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && handleConnect()}
          placeholder="API key (optional)"
          autoComplete="off"
          aria-label="API key (optional)"
        />
        <button
          className={`${styles.connectBtn} ${connected ? styles.connectBtnConnected : ''}`}
          onClick={handleConnect}
          disabled={connecting}
        >
          {connecting ? 'Checking…' : connected ? '✓ Connected' : 'Connect'}
        </button>
      </div>

      {/* Panel header */}
      <div className={styles.panelHeader}>
        <span className={styles.panelTitle}>Agent Terminal</span>
        <span className={`${styles.statusBadge} ${processing ? styles.statusProcessing : connected ? styles.statusReady : styles.statusOffline}`}>
          {processing ? '● PROCESSING' : connected ? 'READY' : 'DISCONNECTED'}
        </span>
      </div>

      {/* Feed */}
      <div className={styles.feed} ref={feedRef}>
        <AnimatePresence>
          {responses.length === 0 && (
            <motion.div
              className={styles.emptyState}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
            >
              <TerminalIcon />
              <div className={styles.emptyTitle}>Mission Control Ready</div>
              <div className={styles.emptySub}>
                Enter a natural language instruction below to dispatch the agent.
                Try scheduling a contest or triaging your inbox.
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        <AnimatePresence>
          {responses.map(r => (
            <ResponseCard key={r.id} data={r} />
          ))}
        </AnimatePresence>
      </div>

      {/* Input */}
      <div className={styles.inputArea}>
        <div className={styles.inputWrap}>
          <textarea
            ref={textareaRef}
            className={styles.textarea}
            value={input}
            onChange={handleTextareaChange}
            onKeyDown={handleKeyDown}
            placeholder="Dispatch an instruction… e.g. 'Find me a Codeforces contest this weekend'"
            rows={1}
            disabled={!connected}
          />
          <button
            className={`${styles.runBtn} ${processing ? styles.runBtnLoading : ''}`}
            onClick={handleRun}
            disabled={!connected || processing || !input.trim()}
          >
            {processing ? '● RUNNING' : '▶ RUN'}
          </button>
        </div>

        <div className={styles.inputFooter}>
          <div className={styles.quickCmds}>
            {QUICK_CMDS.map(cmd => (
              <button
                key={cmd}
                className={styles.quickCmd}
                onClick={() => {
                  setInput(cmd);
                  textareaRef.current?.focus();
                }}
                disabled={!connected}
              >
                {cmd.length > 28 ? cmd.slice(0, 28) + '…' : cmd}
              </button>
            ))}
          </div>
          <span className={styles.hint}>⏎ Enter to run</span>
        </div>
      </div>
    </motion.main>
  );
}

function ResponseCard({ data }) {
  const chipClass = agentChipClass(data.agentUsed);
  const time = data.timestamp?.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) ?? '';

  return (
    <motion.div
      className={styles.responseCard}
      initial={{ opacity: 0, y: 20, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
    >
      <div className={styles.cardHeader}>
        <span className={`${styles.agentChip} ${chipClass}`}>
          {data.agentUsed || 'SUPERVISOR'}
        </span>
        <span className={styles.cardMeta}>{time} · {data.latency}ms</span>
      </div>
      <div className={styles.cardBody}>
        <div className={styles.userQuery}>{data.query}</div>
        <div className={styles.agentResponse}>{data.response}</div>
        {data.pendingId && (
          <div className={styles.pendingRef}>
            <span>⚠</span>
            Staged for review · <span style={{ color: 'var(--text-2)' }}>ID: {data.pendingId.slice(0, 8)}…</span>
            · Check Pending Actions →
          </div>
        )}
      </div>
    </motion.div>
  );
}

function TerminalIcon() {
  return (
    <svg width="64" height="64" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" style={{ opacity: 0.25 }}>
      <rect x="8" y="12" width="48" height="36" rx="3" stroke="var(--text-2)" strokeWidth="1.5"/>
      <path d="M8 20h48" stroke="var(--text-2)" strokeWidth="1"/>
      <circle cx="15" cy="16" r="1.5" fill="var(--text-2)"/>
      <circle cx="20" cy="16" r="1.5" fill="var(--text-2)"/>
      <circle cx="25" cy="16" r="1.5" fill="var(--text-2)"/>
      <path d="M16 30l6 4-6 4" stroke="var(--text-2)" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
      <path d="M28 38h12" stroke="var(--text-2)" strokeWidth="1.5" strokeLinecap="round"/>
    </svg>
  );
}
