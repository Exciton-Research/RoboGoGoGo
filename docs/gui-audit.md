# GUI audit — 30 November 2026

The audit covered the workbench, templates, robot/asset library, environment
picker, model library, comparisons, connections, examples and help at desktop
(1600px), tablet (1024px) and phone (390px) widths.

Fixed issues:

- A new reset preview could override an explicitly selected older run.
- Replay metadata and slider position could disagree with the visible seed or
  frame. Switching recordings now loads its first frame, and late responses from
  another selection are discarded.
- Comparison loading and failed requests looked like an empty history. Loading,
  empty, error and retry states are now distinct. Selecting different runs clears
  the old report.
- Removing a provider connection left the old model ID in the form. Removal now
  refreshes those fields, pending edits are protected during requests, and errors
  use an alert instead of the success status.
- Model verification badges now reflect the recipe's declared validation status.

New simulations default to **400 steps** in all scene presets, templates,
environment recommendations and added nodes. The core environment configuration
and default planner budget also use 400. Explicit saved budgets stay unchanged.

Verification: 163 backend tests and nine frontend unit tests passed, alongside
nine browser regression scenarios. A native robosuite motion check executed all
400 steps without an execution error. All 27 audited views had no page overflow,
JavaScript errors or axe-core WCAG A/AA violations under the selected rule tags.
These checks do not establish full accessibility compliance or task-solving
performance. [Detailed validation](validation/gui-audit-0.11.2.json).

Repeat the browser scenarios with `npm run test:gui --prefix studio` while the
workbench is running. See [contributing](../CONTRIBUTING.md) for browser setup.

The 0.14 release adds regression coverage for metadata inspection and revision
pinning, stale import invalidation, curation notes and native failures, export and
retest links, imported workflow restoration, and replay jumps from diagnostics.
All 16 persistent browser scenarios passed. Models, Datasets and the xArm6
workflow also passed the same selected axe-core rules at 1600, 1024 and 390 px
with no overflow or page errors. [Release validation](validation/workbench-0.14.json).

The 0.14.1 follow-up checks exact names for import selectors, metadata reuse when
only environment/device settings change, active short-check progress with
duplicate-submission prevention, and automatic review of imported retest drafts.
It also exercises the real trained SmolVLA checkpoint through local import,
simulation, two-camera dataset export and fresh comparison.

The December 2026 playback regression keeps the displayed frame count and slider
stable while the next frame loads. Loading/buffering feedback appears separately
after 350 ms, so ordinary playback requests do not flash text in place of the
counter. Browser fixtures hold both playback and manual seek responses, then
switch recordings to verify that late frames cannot replace the selected run.
All 25 current browser scenarios passed with no page errors; frontend unit tests,
TypeScript checks and the bundled static build also passed.
