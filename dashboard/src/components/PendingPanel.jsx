import { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { parseDescription } from '../api/contract';
import styles from './PendingPanel.module.css';

export default function PendingPanel({ pendingActions, onResolve }) {
  return (
    <motion.aside
      className={styles.panel}
      initial={{ x: 30, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      transition={{ duration: 0.45, delay: 0.3, ease: 'easeOut' }}
    >
      <div className={styles.panelHeader}>
        <span className={styles.panelTitle}>Pending Actions</span>
        <span className={`${styles.badge} ${pendingActions.length > 0 ? styles.badgeAmber : styles.badgeGreen}`}>
          {pendingActions.length} AWAITING
        </span>
      </div>

      <div className={styles.scroll}>
        <AnimatePresence>
          {pendingActions.length === 0 ? (
            <motion.div
              key="empty"
              className={styles.empty}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
            >
              <div className={styles.emptyIcon}>⏳</div>
              <div className={styles.emptyText}>No Pending Actions</div>
              <div className={styles.emptySub}>HITL queue is clear</div>
            </motion.div>
          ) : (
            pendingActions.map(action => (
              <PendingCard key={action.id} action={action} onResolve={onResolve} />
            ))
          )}
        </AnimatePresence>
      </div>
    </motion.aside>
  );
}

function PendingCard({ action, onResolve }) {
  const [resolving, setResolving] = useState(null); // 'confirm' | 'undo' | null
  const [pct, setPct] = useState(100);

  useEffect(() => {
    const created = new Date(action.created_at || Date.now());
    const expiry  = new Date(action.expires_at  || Date.now() + 1800000);
    const total   = expiry - created;

    const tick = () => {
      const elapsed = Date.now() - created.getTime();
      setPct(Math.max(0, Math.min(100, (1 - elapsed / total) * 100)));
    };
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, [action]);

  const handleResolve = async (decision) => {
    setResolving(decision);
    const result = await onResolve(action.id, decision);
    // On success the card disappears on the next refresh. On failure (e.g. 409: the slot was
    // taken meanwhile) give the buttons back instead of leaving the card stuck on "…".
    if (!result?.ok) setResolving(null);
  };

  const shortId    = (action.id || '').slice(0, 8) + '…';
  const typeLabel  = action.action_type || 'ACTION';
  const parsed     = parseDescription(action.description);
  const desc       = typeof action.description === 'string'
    ? parsed.text
    : (action.action_payload
        ? JSON.stringify(action.action_payload, null, 2)
        : JSON.stringify(action, null, 2));

  const barColor = pct > 50
    ? 'var(--amber)'
    : pct > 20
    ? 'linear-gradient(90deg, var(--amber), var(--red))'
    : 'var(--red)';

  return (
    <motion.div
      className={`${styles.card} ${parsed.flagged ? styles.cardFlagged : ''} ${resolving === 'confirm' ? styles.cardConfirming : resolving === 'undo' ? styles.cardUndoing : ''}`}
      initial={{ opacity: 0, x: 20 }}
      animate={{ opacity: 1, x: 0 }}
      exit={{ opacity: 0, x: 30, scale: 0.96 }}
      transition={{ duration: 0.3, ease: 'easeOut' }}
      layout
    >
      {/* Top row */}
      <div className={styles.cardTop}>
        <span className={styles.typeLabel}>{typeLabel}</span>
        <span className={styles.shortId}>{shortId}</span>
      </div>

      {/* Expiry bar */}
      <div className={styles.expiryTrack}>
        <motion.div
          className={styles.expiryBar}
          style={{ background: barColor }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 1, ease: 'linear' }}
        />
      </div>

      {/* Why a human is being asked: the injection heuristics that fired */}
      {parsed.flagged && (
        <div className={styles.flagRow}>
          <span className={styles.flagTag}>⚠ FLAGGED</span>
          {parsed.signals.map((sig) => (
            <span key={sig} className={styles.signal}>{sig}</span>
          ))}
        </div>
      )}

      {/* Description */}
      <div className={styles.desc}>{desc}</div>

      {/* CTA */}
      <div className={styles.ctaRow}>
        <button
          className={`${styles.ctaBtn} ${styles.confirmBtn}`}
          onClick={() => handleResolve('confirm')}
          disabled={!!resolving}
        >
          {resolving === 'confirm' ? '…' : '✓ Confirm'}
        </button>
        <button
          className={`${styles.ctaBtn} ${styles.undoBtn}`}
          onClick={() => handleResolve('undo')}
          disabled={!!resolving}
        >
          {resolving === 'undo' ? '…' : '✗ Undo'}
        </button>
      </div>
    </motion.div>
  );
}
