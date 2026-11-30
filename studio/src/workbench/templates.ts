import type { Catalog } from "./types";
type Template = Catalog["templates"][number];
const order = [
  "vla-demo",
  "sample",
  "policy",
  "dataset",
  "smolvla-libero",
  "vla",
  "pi05-libero",
  "planned-policy",
  "smolvla-transfer",
];
export function templateSections(templates: Template[]) {
  return [
    { category: "basics", title: "Start here" },
    { category: "models", title: "Run learned policies" },
    { category: "experimental", title: "Experimental transfer" },
    { category: "Installed packages", title: "Installed packages" },
  ]
    .map((section) => ({
      ...section,
      templates: templates
        .filter(
          (t) =>
            (t.category ??
              (order.indexOf(t.id) >= 0 && order.indexOf(t.id) < 4
                ? "basics"
                : t.id === "smolvla-transfer"
                  ? "experimental"
                  : "models")) === section.category,
        )
        .sort(
          (a, b) =>
            (order.indexOf(a.id) < 0 ? order.length : order.indexOf(a.id)) -
            (order.indexOf(b.id) < 0 ? order.length : order.indexOf(b.id)),
        ),
    }))
    .filter((section) => section.templates.length);
}
