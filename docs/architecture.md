# Architecture and implementation boundaries

The public foundation has two applications: **RoboGoGoGo** for native simulation
and evaluation, and **RoboPolicy** for policy and world-model learning. The shared
SDK defines portable artifact identities and compatibility contracts.

```mermaid
flowchart TD
    G[RoboGoGoGo: simulate and record] --> D[Native datasets and outcome records]
    D --> P[RoboPolicy: train and evaluate]
    P --> R[Inference release and checkpoint-bound evidence]
    R --> S[Shared SDK: verify artifacts and compatibility]
    S --> G
```

## Public components

| Component | Responsibility | Boundary |
| --- | --- | --- |
| RoboGoGoGo | Native simulation, policy execution, camera recordings and evaluation | Each policy needs a supported robot, observation/action and runtime pairing |
| RoboPolicy | Supported learning methods, checkpoints, evaluation and inference export | Completing training does not prove useful task competence |
| Shared SDK | Artifact schemas, immutable identities and verification | A valid manifest does not establish controller compatibility or performance |

## The experiment boundary

Training state, inference releases and execution results are different artifacts.
Keep exact checkpoint identity, dataset provenance, environment configuration,
seeds and evaluation conditions with each comparison. Preserve failed outcomes.

The [data standard](data-standard.md) and [storage guide](data-formats.md) describe
the published exchange formats. [Research objectives](vision.md) remain distinct
from the capabilities documented by these public packages.
