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
  const [search, setSearch] = useState("");
  const [open, setOpen] = useState(false);
  const { activeRuns, activity } = useAppRuntime();
  useEffect(() => {
    const update = () => {
      setHash(window.location.hash);
      setSearch(window.location.search);
      setOpen(false);
    };
    update();
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, [pathname]);
  const active = navigationSection(pathname, hash, search);
  return (
    <header className={styles.navigation}>
      <a className={styles.brand} href="/" aria-label="RoboGoGoGo home">
        Robo<span>GoGoGo</span>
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
        <a className={styles.mobileUtility} href="/help/">
          Help
        </a>
        <a className={styles.mobileUtility} href="/settings/">
          Settings
        </a>
      </nav>
      <div className={styles.navigationMeta}>
        <a
          className={styles.activeRuns}
          href="/runs/"
          aria-label={
            activeRuns === null
              ? "Run status unavailable; open Runs"
              : `${activeRuns} active runs: ${activity!.workflows.active.length} workflows, ${activity!.training.active.length} training`
          }
        >
          {activeRuns === null ? "— active" : `${activeRuns} active`}
        </a>
        <a
          className={styles.utility}
          href="/help/"
          aria-current={active === "help" ? "page" : undefined}
        >
          Help
        </a>
        <a
          className={styles.utility}
          href="/settings/"
          aria-current={active === "settings" ? "page" : undefined}
        >
          Settings
        </a>
        <a
          className={styles.source}
          href="https://github.com/RoboGoGoGo/RoboGoGoGo"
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
