import { motion } from 'framer-motion';
import styles from './Header.module.css';

export default function Header({ health, connected, baseUrl }) {
  const isOnline = health === 'online';
  const isOffline = health === 'offline';

  return (
    <motion.header
      className={styles.header}
      initial={{ y: -60, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.4, ease: 'easeOut' }}
    >
      <div className={styles.logo}>
        PROD<span className={styles.logoAccent}>.</span>AGENT
        <span className={styles.logoSub}> // MC</span>
      </div>

      <div className={styles.pulseWrap} aria-hidden>
        <PulseWave active={connected} />
      </div>

      <div className={styles.right}>
        <div
          className={styles.healthDot}
          style={{
            background: isOnline ? 'var(--green)' : isOffline ? 'var(--red)' : 'var(--amber)',
            boxShadow: isOnline
              ? '0 0 10px var(--green)'
              : isOffline
              ? '0 0 10px var(--red)'
              : '0 0 10px var(--amber)',
          }}
        />
        <span
          className={styles.healthLabel}
          style={{
            color: isOnline ? 'var(--green)' : isOffline ? 'var(--red)' : 'var(--amber)',
          }}
        >
          {isOnline ? 'ONLINE' : isOffline ? 'OFFLINE' : 'CONNECTING'}
        </span>

        <div className={styles.apiBadge}>
          {baseUrl.replace('http://', '').replace('https://', '').slice(0, 22)}
        </div>
      </div>
    </motion.header>
  );
}

function PulseWave({ active }) {
  return (
    <svg
      viewBox="0 0 300 36"
      xmlns="http://www.w3.org/2000/svg"
      preserveAspectRatio="none"
      style={{ width: '100%', height: 36 }}
    >
      <defs>
        <linearGradient id="pulseGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%"   stopColor="#00E5FF" stopOpacity="0" />
          <stop offset="35%"  stopColor="#00E5FF" stopOpacity="0.9" />
          <stop offset="65%"  stopColor="#00E5FF" stopOpacity="0.9" />
          <stop offset="100%" stopColor="#00E5FF" stopOpacity="0" />
        </linearGradient>
      </defs>

      {active ? (
        <>
          <path className={styles.pulseLineActive}
            d="M0,18 Q30,18 60,18 Q90,18 110,4 Q120,0 130,4 Q150,18 170,30 Q180,36 190,30 Q210,18 230,18 Q260,18 300,18"
            stroke="url(#pulseGrad)" strokeWidth="1.5" fill="none"
          />
          <path
            d="M0,18 Q30,18 60,18 Q90,18 110,4 Q120,0 130,4 Q150,18 170,30 Q180,36 190,30 Q210,18 230,18 Q260,18 300,18"
            stroke="#00E5FF" strokeWidth="5" fill="none" opacity="0.08"
            className={styles.pulseGlowActive}
          />
        </>
      ) : (
        <>
          <path className={styles.pulseLineIdle}
            d="M0,18 Q30,18 60,18 Q90,18 110,14 Q120,12 130,14 Q140,16 150,18 Q180,18 220,18 Q260,18 300,18"
            stroke="url(#pulseGrad)" strokeWidth="1.5" fill="none"
          />
          <path
            d="M0,18 Q30,18 60,18 Q90,18 110,14 Q120,12 130,14 Q140,16 150,18 Q180,18 220,18 Q260,18 300,18"
            stroke="#00E5FF" strokeWidth="4" fill="none" opacity="0.06"
            className={styles.pulseGlowIdle}
          />
        </>
      )}
    </svg>
  );
}
