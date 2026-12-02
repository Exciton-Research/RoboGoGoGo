"use client";

import { useState } from "react";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import local from "./catalog.module.css";

type Integration = {
  id: string;
  name: string;
  role: string;
  level: string;
  provider: string;
  runtime: string;
  adapter: string;
  scope: string;
  distribution?: { name: string; version: string } | null;
  requirements?: string[];
  checkpoint?: { repository: string | null; revision: string | null };
};
type Catalog = {
  schema: string;
  scope: string;
  levels: Record<string, string>;
  integrations: Integration[];
};
const label = (value: string) => value.charAt(0).toUpperCase() + value.slice(1);

export default function IntegrationsPanel() {
  const resource = useResource<Catalog>("/integrations");
  const [query, setQuery] = useState("");
  const rows = resource.data?.integrations.filter((item) =>
    `${item.name} ${item.id} ${item.adapter} ${item.runtime} ${item.distribution?.name ?? ""}`
      .toLowerCase()
      .includes(query.trim().toLowerCase()),
  );
  return (
    <section className={local.form} id="integrations" aria-label="Integrations">
      <h2>Integrations</h2>
      <p>
        Inspect environment adapters and reviewed policy pairings. Recorded
        validation applies to the named checkpoint, task and conditions; local
        software, assets and weights are checked when you run the workflow.
      </p>
      {resource.error && <p role="alert">{resource.error}</p>}
      {resource.loading && !resource.data && (
        <p role="status">Loading integrations…</p>
      )}
      {resource.data && (
        <>
          <label>
            Search integrations
            <input
              type="search"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Adapter, model, runtime or package"
            />
          </label>
          <p role="status">
            {rows?.length} of {resource.data.integrations.length} integrations
          </p>
          <div
            className={local.tableWrap}
            role="region"
            aria-label="Integration support"
            tabIndex={0}
          >
            <table>
              <thead>
                <tr>
                  <th>Integration</th>
                  <th>Recorded support</th>
                  <th>Runtime</th>
                  <th>Compatibility and evidence</th>
                </tr>
              </thead>
              <tbody>
                {rows?.map((item) => (
                  <tr key={item.id}>
                    <td>
                      <strong>{item.name}</strong>
                      <p>
                        {label(item.role)} · {item.provider}
                      </p>
                    </td>
                    <td>{label(item.level)}</td>
                    <td>{item.runtime}</td>
                    <td>
                      <details>
                        <summary>Inspect {item.name}</summary>
                        <p>{item.scope}</p>
                        <p>Adapter: {item.adapter}</p>
                        {item.distribution && (
                          <p>
                            Package: {item.distribution.name}{" "}
                            {item.distribution.version}
                          </p>
                        )}
                        {!!item.requirements?.length && (
                          <p>Dependencies: {item.requirements.join("; ")}</p>
                        )}
                        {item.checkpoint && (
                          <p>
                            Checkpoint: {item.checkpoint.repository} ·{" "}
                            {item.checkpoint.revision}
                          </p>
                        )}
                        {item.provider === "plugin" && (
                          <p>
                            This adapter runs in a child process using the
                            workbench interpreter. Its dependencies must be
                            installed in that environment.
                          </p>
                        )}
                      </details>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {rows?.length === 0 && <p>No integrations match your search.</p>}
          <details>
            <summary>How support levels work</summary>
            <dl>
              {Object.entries(resource.data.levels).map(([level, meaning]) => (
                <div key={level}>
                  <dt>{label(level)}</dt>
                  <dd>{meaning}</dd>
                </div>
              ))}
            </dl>
          </details>
          <p>{resource.data.scope}</p>
        </>
      )}
      <div className={styles.actions}>
        <button
          className={styles.secondaryButton}
          disabled={resource.loading}
          onClick={() => void resource.refresh().catch(() => {})}
        >
          Refresh integrations
        </button>
        <a className={styles.secondaryButton} href="/models/">
          Choose a policy workflow
        </a>
        <a className={styles.secondaryButton} href="/workbench/#library">
          Browse environments
        </a>
      </div>
    </section>
  );
}
