export type AppInfo = {
  product: string;
  service: "workbench";
  label: string;
  home: string;
  version: string;
  features: "workbench"[];
};

export const PRIMARY_NAVIGATION = [
  { id: "start", label: "Start", href: "/" },
  { id: "simulate", label: "Simulate", href: "/simulate/" },
  { id: "train", label: "Train", href: "/train/" },
  { id: "runs", label: "Runs", href: "/runs/" },
  { id: "library", label: "Library", href: "/library/" },
] as const;

export function navigationSection(path: string, hash: string, search = "") {
  if (path === "/") return "start";
  if (path.startsWith("/help/")) return "help";
  if (path.startsWith("/settings/")) return "settings";
  if (
    path.startsWith("/train/") ||
    (path.startsWith("/models/") &&
      (hash === "#online-training" || new URLSearchParams(search).has("train")))
  )
    return "train";
  if (
    path.startsWith("/runs/") ||
    path.startsWith("/compare/") ||
    (path.startsWith("/workbench/") && hash === "#runs")
  )
    return "runs";
  if (
    ["/library/", "/models/", "/datasets/", "/packages/"].some((p) =>
      path.startsWith(p),
    ) ||
    (path.startsWith("/workbench/") && hash === "#library")
  )
    return "library";
  if (path.startsWith("/examples/")) return "start";
  return "simulate";
}
