"use client";

import { useEffect, useState } from "react";
import { usePathname } from "next/navigation";
import { Menu, X, ExternalLink } from "lucide-react";
import { PRIMARY_NAVIGATION, navigationSection } from "./navigation";
import { useAppRuntime } from "./AppRuntime";
import styles from "./application.module.css";

export default function AppNavigation() {
  const pathname = usePathname();
  const [hash, setHash] = useState("");
  const [open, setOpen] = useState(false);
  const { info, activeRuns } = useAppRuntime();
  useEffect(() => {
    const update = () => {
      setHash(window.location.hash);
      setOpen(false);
    };
    update();
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, [pathname]);
  const active = navigationSection(pathname, hash);
  return (
    <header className={styles.navigation}>
      <a className={styles.brand} href="/" aria-label="RoboGoGoGo home">
        robo<span>go</span>gogo
      </a>
      <button
        className={styles.menuButton}
        aria-label={open ? "Close navigation" : "Open navigation"}
        aria-expanded={open}
        aria-controls="application-navigation"
        onClick={() => setOpen(!open)}
      >
        {open ? <X size={20} /> : <Menu size={20} />}
      </button>
      <nav
        id="application-navigation"
        className={open ? styles.open : ""}
        aria-label="Application"
      >
        {PRIMARY_NAVIGATION.map((item) => (
          <a
            key={item.id}
            href={item.href}
            aria-current={active === item.id ? "page" : undefined}
            onClick={() => setOpen(false)}
          >
            {item.label}
          </a>
        ))}
      </nav>
      <div className={styles.navigationMeta}>
        {activeRuns ? (
          <a className={styles.activeRuns} href="/workbench/#runs">
            {activeRuns} {activeRuns === 1 ? "run" : "runs"} active
          </a>
        ) : null}
        {info && <span className={styles.service}>{info.label}</span>}
        <a
          className={styles.source}
          href="https://github.com/Exciton-Research/RoboGoGoGo"
          target="_blank"
          rel="noreferrer"
          aria-label="Source on GitHub"
        >
          <ExternalLink size={16} />
        </a>
      </div>
    </header>
  );
}
