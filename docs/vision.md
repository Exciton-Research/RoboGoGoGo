# Robot RSI and general robot intelligence

RoboGoGoGo and RoboPolicy provide open-source simulation and learning tools for
research into robots that acquire and retain useful capability across tasks,
environments and robot bodies. General intelligence and recursive
self-improvement remain research goals, not demonstrated outcomes.

## General intelligence through experience and action

A robot needs to connect observations, feasible actions and measured outcomes.
Policies, skills and world models can help it use prior knowledge and learn from
new interactions. No single robot, task, simulator or model family defines that
goal. Physical feasibility and observation/action compatibility remain explicit.

## The improvement loop

Observe → identify a capability gap → acquire experience → update → evaluate →
retain → test on a later problem.

RoboGoGoGo supplies native simulation, recording and evaluation. RoboPolicy
supplies supported learning methods, checkpoints and inference releases. Their
[shared contracts](data-standard.md) retain artifact identity and compatibility.

## Evidence before claims

A completed training process does not establish task success. A better policy
alone does not establish a better learning procedure. Compare exact checkpoints
under declared tasks, seeds and resource budgets, retain failed trials, and test
reuse on held-out problems. Broad transfer and recursive improvement need
separate evidence.

See the [public architecture](architecture.md) and
[research questions](rsi-program.md).
