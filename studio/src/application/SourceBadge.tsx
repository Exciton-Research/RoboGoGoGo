import { originLabels, originDescriptions, type Origin } from "./provenance";
import local from "./provenance.module.css";
export default function SourceBadge({
  origin,
  children,
}: {
  origin: Origin;
  children?: React.ReactNode;
}) {
  return (
    <span
      className={`${local.badge} ${local[origin]}`}
      data-origin={origin}
      title={originDescriptions[origin]}
    >
      {children ?? originLabels[origin]}
    </span>
  );
}
export function SourceLegend() {
  return (
    <p className={local.legend}>
      <SourceBadge origin="workspace" /> Created on this server.{" "}
      <SourceBadge origin="example" /> Supplied recording.{" "}
      <SourceBadge origin="published" /> Publisher resource. Labels describe
      source, not task success.
    </p>
  );
}
