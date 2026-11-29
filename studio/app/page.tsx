import WorkflowEditor from "../src/workbench/WorkflowEditor";
import RuntimeGate from "../src/application/RuntimeGate";

export default function Home() {
  return (
    <RuntimeGate feature="workbench">
      <WorkflowEditor />
    </RuntimeGate>
  );
}
