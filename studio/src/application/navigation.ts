export type AppInfo = {
  product: string;
  service: "workbench";
  label: string;
  home: string;
  version: string;
  features: "workbench"[];
};

export const PRIMARY_NAVIGATION = [
  { id: "workbench", label: "Workbench", href: "/workbench/" },
  { id: "library", label: "Robots & assets", href: "/workbench/#library" },
  { id: "simulators", label: "Simulators", href: "/simulators/" },
  { id: "datasets", label: "Datasets", href: "/datasets/" },
  { id: "models", label: "Models", href: "/models/" },
  { id: "packages", label: "Packages", href: "/packages/" },
  { id: "runs", label: "Runs", href: "/workbench/#runs" },
  { id: "examples", label: "Examples", href: "/examples/" },
  { id: "help", label: "Help", href: "/help/" },
  { id: "settings", label: "Settings", href: "/settings/" },
] as const;

export function navigationSection(path: string, hash: string) {
  if (path === "/" || path === "/workbench/") {
    if (hash === "#library") return "library";
    if (hash === "#runs") return "runs";
    return "workbench";
  }
  if (path.startsWith("/simulators/")) return "simulators";
  if (path.startsWith("/datasets/")) return "datasets";
  if (path.startsWith("/models/")) return "models";
  if (path.startsWith("/packages/")) return "packages";
  if (path.startsWith("/settings/")) return "settings";
  if (path.startsWith("/compare/")) return "runs";
  if (path.startsWith("/help/")) return "help";
  return "examples";
}
