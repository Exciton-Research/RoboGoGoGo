export type Feature = "workbench" | "panda" | "prototype";
export type AppInfo = {
  product: string;
  service: Feature;
  label: string;
  home: string;
  version: string;
  features: Feature[];
};

const source = "git+https://github.com/Exciton-Research/RoboGoGoGo.git";
export const TOOLS = {
  workbench: {
    title: "Workflow workbench",
    path: "/workbench/",
    port: 8765,
    description:
      "Build robot workflows, run compatible policies, inspect recordings and export datasets.",
    commands: [`pip install 'robogogogo @ ${source}'`, "robogo"],
  },
  panda: {
    title: "Standalone Panda demo",
    path: "/examples/panda/",
    port: 8766,
    description:
      "A scripted grasp-and-place example with object imports, manual controls and local recording.",
    commands: [
      `pip install 'robogogogo[studio,demo] @ ${source}'`,
      "robogogogo-demo --setup",
      "robogogogo-demo",
    ],
  },
  prototype: {
    title: "RG Mobile Duo prototype",
    path: "/simulation/",
    port: 8767,
    description:
      "Explore the reference mobile dual-arm design, simulation, telemetry and command-test tools.",
    commands: [
      `pip install 'robogogogo[studio] @ ${source}'`,
      "JAX_PLATFORMS=cpu robogogogo-studio",
    ],
  },
} as const;

export const PRIMARY_NAVIGATION = [
  { id: "workbench", label: "Workbench", href: "/workbench/" },
  { id: "library", label: "Robots & assets", href: "/workbench/#library" },
  { id: "runs", label: "Runs", href: "/workbench/#runs" },
  { id: "examples", label: "Examples", href: "/examples/" },
  { id: "help", label: "Help", href: "/help/" },
] as const;

export function navigationSection(path: string, hash: string) {
  if (path === "/" || path === "/workbench/") {
    if (hash === "#library") return "library";
    if (hash === "#runs") return "runs";
    return "workbench";
  }
  if (path.startsWith("/help/")) return "help";
  return "examples";
}
