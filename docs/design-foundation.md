# Shared robot application styles

RoboGoGoGo and RoboScenario use the same packaged foundation:
`src/robogogogo/design/base.css`. It defines the dark canvas/surface palette,
semantic status colors, accent, typography and keyboard focus treatment. The
Next.js studio imports this file; RoboScenario serves the identical resource
from its RoboGoGoGo dependency. Neither app needs a font CDN.

The packaged Latin DM Sans (400/500/600/700) and IBM Plex Mono (400/500) WOFF2
files are the same Fontsource 5.3.0 font files previously used by the studio.
Their OFL-1.1 licenses and original source checksums ship beside the fonts.
`fonts.json` records those identities. Font packages remain in the studio's
existing dependency/notice inventory.

Keep component geometry consistent with the studio's application navigation,
workbench panels, primary/secondary controls and native camera viewport. A sibling
app should expose its supported operations rather than copy unrelated menus.
Changing this foundation requires a studio build plus browser/style and package
resource checks in its consumers.
