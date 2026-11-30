# Give a policy your goal

Every starter workflow includes a **Goal** node with an example instruction.
Type directly in the Goal card or select it and edit **Your goal** on the left;
both fields stay synchronized. **Edit goal** in the environment settings opens
the connected Goal, or creates one if you removed it.
**Use example goal** restores the selected environment's example instruction.

You can also add **Goal** from **Nodes** and connect its `goal` output to the
`goal` input on either:

- **Robot action adapter**, for the supplied local OpenVLA workflow.
- **Robot policy**, for your language-conditioned Python or LeRobot policy.

Starter Goals use the simulator's example instruction by default. Replace it
with your own instruction to experiment. One Goal can feed several
compatible policies. Select a scene containing the
objects you describe, configure the policy, and click **Run workflow**. The model
must support the selected robot, cameras and action contract.

![Editable goal, active workflow and live robot camera](images/live-workflow.png)

A goal is a policy instruction. The current node does not generate a new scene,
spawn missing objects or construct a success detector from text. You can try any
nonempty goal without matching the example task. The right panel shows **Your
goal** alongside the robot camera. Native benchmark checks remain available in
the detailed episode inspector and saved metadata. Native
rewards and success flags continue to evaluate the configured simulator task.
A model can receive a valid goal without being capable of completing it.
For the supplied SmolVLA and π0.5 recipes, **Model input** shows the instruction
tokenized by the model runtime. Its token count and prompt fingerprint are saved
with the run. This verifies delivery through preprocessing; it does not establish
that the policy obeyed the instruction. A LIBERO-finetuned checkpoint may still
perform its familiar bowl task when asked to pick up a plate. Review its actual
motion rather than interpreting native task success as custom-goal success.

With a custom instruction, a live LIBERO run continues to its configured step
limit (400 by default), cancellation or an environment interruption. Reaching the
original benchmark criterion no longer ends that trial. Matching benchmark
instructions keep their usual success termination. Raw native rewards and success
flags remain in recordings; **Original benchmark task feedback** identifies the
instruction they evaluate. Editing goal text does not change the scene objects,
the benchmark predicates or the checkpoint's learned capabilities.

Motion, zero and random baselines ignore language. The **Selected control**
panel identifies them explicitly. A Goal supplies text to a connected policy;
adding one does not load a trained model. Use a compatible Python/LeRobot
policy, or **Use pretrained OpenVLA** for LIBERO Spatial, to attempt the goal.

Recorded-demo workflows also include a Goal for drafting. Their recording and
playback keep the original instruction and actions; select a live workflow to
try your edited goal. Existing browser drafts without a Goal gain a prefilled
node when opened. Existing Goal text and connections are preserved.

Editing a goal during a run prepares the next run. The active run keeps its
original instruction, live camera and logs; **Current run goal** identifies that
instruction. After completion, **Last run goal** distinguishes the recording
from your edited draft. Click **Run workflow** to apply the new goal.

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
[Live workflow validation](validation/workbench-0.8.1.json) covers inline editing,
free-form goals and camera updates during real simulator/model execution.
