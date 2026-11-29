# Give a policy your goal

Add **Goal** from **Nodes** in the left sidebar. Select it and type your
instruction in **Your goal**, for example “Pick up the black bowl and place it
on the plate.” Connect its `goal` output to the `goal` input on either:

- **Robot action adapter**, for the supplied local OpenVLA workflow.
- **Robot policy**, for your language-conditioned Python or LeRobot policy.

The pretrained OpenVLA starter workflow already includes a connected Goal node.
One Goal can feed several compatible policies. Select a scene containing the
objects you describe, configure the policy, and click **Run workflow**. The model
must support the selected robot, cameras and action contract.

![Goal node and separate policy/native task instructions](images/goal-node.png)

A goal is a policy instruction. The current node does not generate a new scene,
spawn missing objects or construct a success detector from text. The right panel
shows **Policy goal** and, when it differs, **Simulator success check**. Native
rewards and success flags continue to evaluate the configured simulator task.
A model can receive a valid goal without being capable of completing it.
Zero and random baselines ignore language.

## Defaults and compatibility

The `goal` input is optional. An unconnected policy uses its environment's native
task instruction. Existing workflows keep working. Older OpenVLA adapter nodes
may retain a legacy model instruction; a connected Goal takes precedence.

A Goal contains a nonempty string of up to 1,000 characters. Invalid goals and
incompatible port connections are rejected before simulator/model installation.
Workflow JSON retains the text and its actual connections:

```json
{
  "id": "my-goal",
  "type": "goal",
  "position": {"x": 20, "y": 530},
  "parameters": {"text": "Pick up the black bowl and place it on the plate."}
}
```

Connect `my-goal.goal` to `adapter.goal` or `policy.goal`. A disconnected Goal
does not change any policy's instruction.

## Policies, recordings and datasets

The runner passes the goal through `act(observation, instruction=...)` on every
step. Isolated model processes receive it in each observation request. Custom
Python policies must honor that argument; the supplied OpenVLA and LeRobot
bridges already consume it.

Recordings preserve the effective policy instruction, the original native task
instruction and the scope of the success feedback. Playback displays the goal
saved with the episode. Editing a draft does not relabel an existing recording.

LeRobot export uses the recorded policy instruction for the dataset's `task`
language. Source metadata retains the simulator task and marks success as native
simulator feedback. Interpret those flags against the native task when filtering
custom-goal demonstrations; they are not an independent assessment of the text.

The CLI has the same path:

```sh
robogogogo-workbench run --config my-task.json --seed 0 \
  --instruction 'Pick up the black bowl and place it on the plate.' \
  --policy my_policy:create_policy --output runs/my-goal-run
```

[Policy integration](platform.md) describes factories and the process protocol.
[Goal-node validation](validation/workbench-0.8.json) records the executed checks.
