import { motion } from 'framer-motion';
import styles from './MetricsPanel.module.css';

const ENDPOINTS = [
  { method: 'GET',  path: '/health' },
  { method: 'GET',  path: '/metrics' },
  { method: 'POST', path: '/agent/run' },
  { method: 'GET',  path: '/agent/pending' },
  { method: 'POST', path: '/agent/confirm/{id}' },
];

const AGENTS = [
  { label: 'CONTEST', desc: 'Scheduling agent', color: 'var(--cyan)', bg: 'var(--cyan-dim)' },
  { label: 'EMAIL',   desc: 'Triage agent',     color: 'var(--amber)', bg: 'var(--amber-dim)' },
  { label: 'SUPER',   desc: 'Router agent',      color: 'var(--green)', bg: 'var(--green-dim)' },
];

export default function MetricsPanel({ metrics, activity }) {
  const stats = [
    { label: 'Awaiting',  val: metrics?.awaiting  ?? '—', color: 'var(--amber)' },
    { label: 'Confirmed', val: metrics?.confirmed ?? '—', color: 'var(--green)' },
    { label: 'Cancelled', val: metrics?.cancelled ?? '—', color: 'var(--text-2)' },
    { label: 'Failed',    val: metrics?.failed    ?? '—', color: 'var(--red)' },
  ];

  return (
    <motion.aside
      className={styles.panel}
      initial={{ x: -30, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      transition={{ duration: 0.45, delay: 0.1, ease: 'easeOut' }}
    >
      <div className={styles.panelHeader}>
        <span className={styles.panelTitle}>System Metrics</span>
        <span className={`${styles.badge} ${styles.badgeGreen}`}>LIVE</span>
      </div>

      <div className={styles.scroll}>
        {/* Stats */}
        <div className={styles.statGrid}>
          {stats.map(s => (
            <div key={s.label} className={styles.statCard}>
              <div className={styles.statVal} style={{ color: s.color }}>
                {s.val}
              </div>
              <div className={styles.statLabel}>{s.label}</div>
            </div>
          ))}
        </div>

        <div className={styles.statFoot}>
          <span><b>{metrics?.events ?? '—'}</b> calendar events</span>
          <span><b>{metrics?.expired ?? '—'}</b> expired</span>
        </div>

        <div className={styles.divider} />

        {/* Activity */}
        <div className={styles.sectionTitle}>Recent Activity</div>
        <div className={styles.activityList}>
          {activity.length === 0 ? (
            <div className={styles.activityItem}>
              <div className={styles.actDot} style={{ background: 'var(--text-3)' }} />
              <div>
                <div className={styles.actText}>No activity yet</div>
                <div className={styles.actTime}>Connect to backend</div>
              </div>
            </div>
          ) : activity.map(a => (
            <motion.div
              key={a.id}
              className={styles.activityItem}
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.2 }}
            >
              <div className={styles.actDot} style={{ background: a.color }} />
              <div>
                <div className={styles.actText}>{a.text}</div>
                <div className={styles.actTime}>{a.time}</div>
              </div>
            </motion.div>
          ))}
        </div>

        <div className={styles.divider} />

        {/* Endpoints */}
        <div className={styles.sectionTitle}>Endpoints</div>
        <div className={styles.endpointList}>
          {ENDPOINTS.map(e => (
            <div key={e.path} className={styles.endpointItem}>
              <span className={`${styles.methodTag} ${e.method === 'GET' ? styles.methodGet : styles.methodPost}`}>
                {e.method}
              </span>
              <span className={styles.endpointPath}>{e.path}</span>
            </div>
          ))}
        </div>

        <div className={styles.divider} />

        {/* Sub-agents */}
        <div className={styles.sectionTitle}>Sub-Agents</div>
        <div className={styles.endpointList}>
          {AGENTS.map(a => (
            <div key={a.label} className={styles.endpointItem}>
              <span className={styles.agentChip} style={{ color: a.color, background: a.bg, border: `1px solid ${a.color}33` }}>
                {a.label}
              </span>
              <span className={styles.endpointPath}>{a.desc}</span>
            </div>
          ))}
        </div>
      </div>
    </motion.aside>
  );
}
