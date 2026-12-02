# Compose and compare robot intelligence

robogogogo separates the environment, learned policy, instruction planner and
experiment outputs. Use **Models** to start from a declared model/environment
pairing. All learned-policy recipes run in isolated local Python environments.

For policies you trained locally, start with **Models → Trained locally → Run
simulation**. The app discovers completed RoboAgent candidates and prepared
RoboPolicy models and uses their saved environment automatically.
[Discovery and storage details](trained-policies.md).

## Model recipes

| Family | Checkpoint | Adapter |
|---|---|---|
| OpenVLA | `openvla/openvla-7b-finetuned-libero-spatial` | LIBERO Spatial, native Panda OSC, 256px agent camera |
| SmolVLA | `lerobot/smolvla_libero` | LIBERO Panda OSC, two 256px cameras, 8D EEF state, saved LeRobot processors |
| DDPG (state policy) | `UFACTORY-Developer/ddpg-XArm6Reach-v3` | Native xArm6 Reach; numeric target + EEF state, 3 world-frame position deltas, 25 Hz, CPU |
| RL Zoo TQC (state policies) | `sb3/tqc-PandaPush-v1`, `sb3/tqc-PandaPickAndPlace-v1` | Pinned Panda-Gym v3 port; robot/object state + numeric target + time, 25 Hz, CPU; [run guide and evidence](trained-panda.md) |
| π0.5 | `lerobot/pi05-libero` | LIBERO Panda OSC, two 256px cameras, 8D EEF state, saved LeRobot processors |

These are specific published checkpoints. The model library reports the scope
of local validation. It does not imply that every model can control every robot.
Custom checkpoints must retain their recipe's architecture and control contract.
Other embodiments and architectures can use a Python or model-process adapter.

The model selector configures required camera/state preprocessing on connected
environment nodes. It preserves the selected task, robot and goal. Incompatible
pairings fail validation before installing environments or downloading weights.
Use the recipe's starter when unsure about camera or state requirements.

VLA weights are fetched at immutable Hub revisions, using safetensors. The pinned
xArm6 DDPG ZIP checkpoint is checksum-verified and only `policy.pth` is read with
PyTorch `weights_only=True`; its actor is converted to NumPy arrays. Serialized
SB3 metadata and optimizer pickles are never loaded. OpenVLA's
inference code is pinned separately. The additional families use LeRobot 0.7.0
and Transformers 5.22.2 in a separate runtime. SmolVLA's backbone is also pinned.
π0.5 uses the public Google SentencePiece tokenizer referenced by the official
[OpenPI implementation](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/tokenizer.py),
with a recorded SHA-256 checksum. It does not need gated model weights for that
tokenizer. Interactive π0.5 inference uses eager execution to avoid compiler warm-up.

Fresh 0.13 integration checks on the RTX A6000 covered LIBERO Spatial tasks
0, 1 and 2, each with seeds 0 and 1 and a 400-step budget:

| Checkpoint family | Native task checks reached | Execution errors |
|---|---:|---:|
| OpenVLA | 5/6 | 0 |
| SmolVLA | 5/6 | 0 |
| π0.5 | 6/6 | 0 |

All six task/seed groups started with identical native agent-camera pixels across
the three policies. Native initial-state indices matched the selected seeds, and
all policy instructions matched the native task check. OpenVLA needed 341 steps
on task 0, seed 1; a short budget would have missed this completion. Its task 2,
seed 0 trial and SmolVLA's task 1, seed 1 trial reached 400 steps without native
success. These were task outcomes, not execution errors.

These 18 trials establish working adapters on three closely related tabletop
tasks, not a reliable model ranking or generalization to other robots or arbitrary
goals. GPU contention differed during the checks, so their timing is not a speed
comparison. The [validation record](validation/workbench-0.13.json) retains the
case outcomes and source hashes. Raw recordings and model caches remain local.
The earlier opt-in SmolVLA robosuite transfer completed its 220-step software
check but did not solve the lifting task; it was not repeated in this matrix.

CUDA inference was exercised on Linux. CPU selection uses a separate local
runtime; CPU/macOS learned-policy inference has not been validated in this release.

Model cards and upstream terms govern downloaded artifacts. Checkpoints and
tokenizer assets stay in local caches and are not redistributed in this repository.
The π0.5 checkpoint declares the Gemma license; consult its model card for terms.

## Planner → policy → environment

Open the **Manual plan workflow** from Models. It contains:

1. A robot/environment and its native cameras.
2. An editable Goal node.
3. A planner that returns a bounded instruction sequence.
4. SmolVLA and its robot/action adapter.
5. Simulation, live viewing and episode inspection.

The manual planner accepts up to eight lines and divides its step budget between
them. A blank sequence forwards the goal as one instruction. Change the planner
to OpenAI or Anthropic/Claude to generate the sequence through that provider.
The low-level policy receives the active instruction at each control step.
Cached LeRobot actions reset when the instruction changes.

The planner runs once per workflow. Instruction transitions follow declared
simulation-step budgets; they do not infer subtask success. If the rollout
outlasts the plan allocation, the final instruction remains active. Review the
plan, provider usage and latency by selecting its completed node. Live scenes
show the active plan instruction.

The original goal, generated plan, provider/model identity, input digest and
usage are recorded. Episode provenance includes the complete budget schedule;
LeRobot exports use the active instruction for each transition. A native 20-step
export check confirmed that its task labels switch at the declared frame 10. Benchmark feedback
continues to evaluate the native simulator task. Arbitrary goal completion remains
unknown without a matching independent evaluator.

## Provider connections

Open **Settings → Connections** and enter the provider key and a model ID that
supports function/tool calls. A node-specific model ID overrides the connection's
default. Keys can alternatively come from `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY` in the Python service environment.

Stored keys live in `<workspace>/settings/connections.json` with mode `0600`.
The API returns configuration status, never key values. Keys are excluded from
workflow JSON and browser drafts. Saving a connection does not contact a provider.
Missing planner credentials/model configuration fail before native setup.
Both HTTP transports were tested against local fixture servers. Live provider
inference remains unverified because this workspace has no configured provider keys.

Planner requests send the goal and task configuration. Camera sharing is off by
default; enabling it sends up to two connected simulator frames. This choice is
shown in node settings. Cancellation terminates the planner process just like
other workflow processes. Generated plans and token usage are available as local
run artifacts; provider billing remains authoritative for monetary costs.

## Repeated evaluation suites

Use **Runs → Compare policy runs → Configure evaluation** to schedule a common
task, seed and step-budget matrix across model recipes, baselines or saved custom
policy workflows. Each case retains its graph, trial outcomes and provenance.
Interrupted evaluations can resume without repeating finished cases.
[Evaluation suite guide](evaluation-suites.md).

## Compare fresh policy runs

Open **Runs → Compare policy runs**, select two to eight completed attempts, and
choose **Compare**. Recorded demo replays are excluded. Error trials with a saved
summary can still be compared.

The report checks task configuration, root goal, seed coverage and step budgets.
Camera/state preprocessing is recorded separately because different policy
families require different inputs. Comparisons describe the complete configured
policy stack. Different conditions produce an explicit descriptive-comparison
notice instead of a matched-experiment label.

Reports contain native task outcomes, trial/error counts, mean executed steps,
per-control-step policy latency, wall time, per-trial provenance and source hashes.
Each trial identifies baseline controllers that ignore language, aligned native
task instructions, or custom instructions without an independent goal evaluator.
A native task false flag is not evidence that a different custom goal failed.
Unknown outcomes and failures are retained. Aggregate success is withheld unless
all outcomes are known. A small number of trials is an integration check, not a
reliable model ranking.

Physics advances after a policy action returns. Simulation control frequency
therefore describes the physics timebase, not a real-time deployment guarantee.
Mean policy latency includes cached action-chunk requests; model loading appears
in wall time. Inspect chunk size and provenance before interpreting timing.

CLI users can compare the same run directories:

```sh
robogogogo-workbench compare runs/experiment-a runs/experiment-b \
  --output runs/comparison
```

## Bring another VLA or action-producing WMA

Choose **Local VLA / WMA model process** in a Robot policy node. Supply a JSON
argument list using the model's own interpreter:

```json
["/path/to/model-env/bin/python", "-m", "robogogogo.workbench.policy_process", "--factory", "my_model:build"]
```

Install the package in the model environment so the bridge is
available. A factory receives `EnvironmentSpec` and `seed`, returning an object
with `act(observation, instruction=...)` and optional `metadata`/`close()`.
The bridge forwards RGB/state/time and validates native action vectors. Model
logging goes to stderr, preserving the JSON-lines protocol on stdout.

A custom process can also implement the reset/observation protocol directly; see
[the platform guide](platform.md). The bridge supports action-producing policies.
A predictive video/world model needs an action head or planner and is not yet a
first-class learned-environment backend. WMA checkpoint compatibility requires
its own native validation; three VLA recipes do not establish WMA coverage.

## Experimental transfer

The **experimental transfer workflow** starts a robosuite `Lift` task with a
fixed Panda and the SmolVLA LIBERO checkpoint. Its adapter explicitly selects an
8D EEF state, both policy cameras and a world-frame delta OSC controller with the
LIBERO output scales. This matters: robosuite's default controller can otherwise
interpret commands in a different frame despite having the same vector length.

The adapter setting makes transfer opt-in. It records the training domain and
experimental transfer flag in policy provenance. It does not assert that a
LIBERO-trained checkpoint solves a new task, or that this profile supports other
grippers/embodiments. A new robot needs its own declared and verified conversion.
Use the process interface for additional research adapters and compare complete
policy stacks under explicit conditions.

See the [0.11 software validation record](validation/workbench-0.11.json) for
installation, browser, transport and native adapter checks.

See [the policy import, curation and retest guide](policy-data-loop.md) for the guided import flow, exact training contracts and the CPU xArm6 pairing.

Guided inspection now checks saved processor JSON and every referenced
normalization-state file before model setup. Local model runs record SHA-256
fingerprints for checkpoint files so fresh comparisons can detect replaced
weights. [Checkpoint retesting and reproducibility](policy-data-loop.md).
