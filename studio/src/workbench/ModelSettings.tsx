import type { Catalog, Parameters } from "./types";
import styles from "./workbench.module.css";

export default function ModelSettings({
  catalog,
  parameters: p,
  update,
}: {
  catalog: Catalog;
  parameters: Parameters;
  update: (value: Parameters) => void;
}) {
  const model = catalog.models.find(
    (item) => item.id === (p.recipe ?? "openvla-libero-spatial"),
  );
  return (
    <>
      <label className={styles.field}>
        Policy model
        <select
          aria-label="Policy model"
          value={String(p.recipe ?? "openvla-libero-spatial")}
          onChange={(e) =>
            update({
              recipe: e.target.value,
              repository: "",
              revision: "",
              local_path: "",
            })
          }
        >
          {catalog.models.map((model) => (
            <option key={model.id} value={model.id}>
              {model.name}
            </option>
          ))}
        </select>
      </label>
      <p className={styles.help}>{model?.description}</p>
      <p className={styles.help}>{model?.validation}</p>
      <p className={styles.help}>
        Approximately {model?.approximate_download_gb} GB checkpoint download;
        recommended {model?.recommended_vram_gb} GB free GPU memory. Runtime and
        backbone downloads are additional.
      </p>
      <p className={styles.help}>
        Selecting a recipe configures its required cameras and state
        representation on connected environment nodes. The selected task and
        robot remain your choices.
      </p>
      <label className={styles.field}>
        Your compatible Hugging Face checkpoint (optional)
        <input
          value={String(p.repository ?? "")}
          placeholder="owner/model-name"
          onChange={(e) => update({ repository: e.target.value })}
        />
      </label>
      <label className={styles.field}>
        Checkpoint revision
        <input
          value={String(p.revision ?? "")}
          placeholder="Published revision, or main for a custom checkpoint"
          onChange={(e) => update({ revision: e.target.value })}
        />
      </label>
      <label className={styles.field}>
        Local checkpoint directory (optional)
        <input
          value={String(p.local_path ?? "")}
          placeholder="Existing compatible checkpoint"
          onChange={(e) => update({ local_path: e.target.value })}
        />
      </label>
      <label className={styles.field}>
        Inference device
        <select
          aria-label="VLA inference device"
          value={String(p.device ?? "cuda")}
          onChange={(e) => update({ device: e.target.value })}
        >
          <option value="cuda">CUDA GPU</option>
          <option value="cpu">CPU (slow; large memory requirement)</option>
        </select>
      </label>
      <p className={styles.help}>
        Custom checkpoints must match this recipe's architecture and
        robot/action conventions. Other VLA or action-producing WMA models can
        use a local model-process policy.
      </p>
      <a href="/models/">Browse models and compatibility</a>
    </>
  );
}
