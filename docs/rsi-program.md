# Robot RSI research questions

The public [simulation and learning foundation](architecture.md) supports
experiments toward [general robot intelligence](vision.md). The questions below
are research objectives, not claims of a released autonomous improvement system.

## Acquire, retain and reuse

Can a robot acquire a missing capability through interaction, retain what it
learned and reuse it on a held-out task or environment? Record target exposure,
interaction cost, compute and human assistance. Compare frozen checkpoints and
fixed learning procedures under equivalent conditions.

## Improve later learning

Can retained experience improve a subsequent learning process, beyond the effect
of collecting more data? Separate policy updates from changes to exploration,
experiment selection or learning procedures. Use independent evaluations and
report regressions as well as gains.

## Use the public tools

Use [RoboGoGoGo interaction learning](online-learning.md),
[policy evaluation](evaluation-suites.md) and
[shared data contracts](data-standard.md) to run reproducible experiments.
The public tools and their documented results do not establish general adaptation
or recursive self-improvement. Each additional research claim needs its own
protocol and retained evidence.
