# Research views and checkpoint testing

Open a saved experiment from **Runs → Training**. Its `/train/?run=<id>` link
identifies the experiment; the page shows the robot/task, state, saved progress,
reported worker elapsed time, optimizer updates and simulation-worker count.
Copy the run ID or download the experiment JSON to retain the exact request and
available before/after evaluations.

## Run the saved checkpoint

**Run checkpoint in simulation** appears near the top when training finishes or
stops with a verified complete checkpoint. The matching native robot,
environment, observation/action contract and controller are selected
automatically. The action opens a new simulation and recording in **Simulate**.

A stopped experiment can be tested without completing the original interaction
budget or manufacturing a final evaluation. Its checkpoint receipt and inference
files are verified; simulation loads only the safetensors actor, native
environment definition and normalization metadata. Replay, optimizers, training
RNG and the original experiment remain unchanged. Completed experiments retain
their verified portable-release path. SAC and TD-MPC2 use their matching managed
inference runtimes.

While a run is active, stop/save or wait for completion before using this
shortcut. A stopped run with no final evaluation says **Not recorded**. Pending
is reserved for an evaluation that may still be produced by active work.

## Read the curves

Chart.js is bundled locally; charts do not load scripts or send measurements to
a chart-hosting service. Select a recorded measurement, a horizontal axis and a
linear or logarithmic vertical scale. Axes use actual environment interactions,
optimizer updates or recorded elapsed seconds, including irregular intervals.
The selected metric, axis and scale remain in the run URL after a reload.

| Measurement | Interpretation |
|---|---|
| SAC critic / actor loss | The learner's recorded optimization objectives; they can have different scales and signs |
| TD-MPC2 consistency / reward / value / total loss | Recorded latent-dynamics and planning-model objectives |
| Entropy coefficient / learning rate | Optimizer settings or learned coefficients, labeled separately from losses |
| Active grasps / objects placed | Recorded physical interaction diagnostics when supplied by the worker |
| Native task success | Successful native evaluation trials, with counts and seeds; separate from optimization loss |

Curves are unsmoothed. Missing measurements remain gaps, including collection
before optimization begins. Negative and zero measurements remain visible on a
linear scale; logarithmic view requires positive recorded values. Tooltips show
the corresponding coordinate and value. The HTML values table provides an
accessible alternative to the canvas; zero is distinct from missing data.

The history endpoint returns at most 2,000 evenly sampled rows by default,
within an 8 MB / 50,000-row read window. The UI reports the available/displayed
counts, interaction range, sampling, truncation and skipped malformed/incomplete
records. Sampling may omit short spikes; displayed minima/maxima describe plotted
values. Use the raw download for complete analysis.

- **PNG:** the chart, labeled axes, source run ID and an opaque background.
- **Plotted CSV:** the displayed metric with exact interaction/update/time values;
  missing fields remain empty.
- **Raw metrics JSONL:** a stream of complete lines present at export time,
  without the chart's sampling/window limits; subsequent appends belong to a later
  download.
- **Experiment JSON:** the saved request, state, progress and available baseline
  and final evaluations.

Active curves refresh every six seconds; the last records are fetched when a
run stops. A failed history request leaves an explicit error and identifies any
retained last-loaded snapshot. An empty curve does not imply zero loss.

## Compare native outcomes

**Runs → Compare simulation runs** keeps native success, number of trials,
errors, inference latency and step counts together. The bar chart and downloadable
JSON use the same saved report as the table. Unknown outcomes have no numerical
bar; a known zero-success rate is labeled `0%`. The report flags differences in
tasks, goals, seeds and budgets. Example replays and mixed example/live workflows
are excluded from fresh comparisons.

Before/after training bars show the actual saved evaluations, their trial counts
and seed lists. A missing final evaluation is labeled; it is never converted to a
zero-success measurement. A single run does not supply a multi-seed uncertainty
estimate or establish reliable task competence.

## Interface audit

| Finding | Current behavior |
|---|---|
| Loss sparkline used record order and only a recent tail | Chart.js uses true coordinates and a separately bounded history API, with raw export |
| Learning statistics were hidden in expert details | Curves and key progress metrics are visible; request JSON and logs remain secondary |
| Simulation action was below results and required a completed export | A prominent action opens completed policies or verified stopped checkpoints with their native binding |
| Stopped evaluations looked as though they were still pending | Missing terminal evaluations say Not recorded |
| Comparison rates were only a table | A labeled chart accompanies the full table, condition checks and JSON export |
| Examples could be confused with user results | Existing source labels/colors remain on runs, data and models |
| Charts could lose research context when shared | Run ID, metric, axes, scale and data exports retain their source and units |
| Narrow screens and inaccessible canvas-only data | Responsive controls and charts, plus an HTML values table and data downloads |

Qualification covers real recorded loss, negative/missing values, explicit
sampling, unavailable metrics, downloads, copied chart URLs, unknown comparison
rates and 390/320-pixel layouts. The native stopped-checkpoint test checks actor
identity, the original robot/environment binding, fresh recording and unchanged
checkpoint bytes. [Local validation record](validation/research-interface-0.27.json).

Chart.js integration follows its [bundler documentation](https://www.chartjs.org/docs/latest/getting-started/integration.html),
[accessibility guidance](https://www.chartjs.org/docs/latest/general/accessibility.html)
and [performance guidance](https://www.chartjs.org/docs/latest/general/performance.html).
