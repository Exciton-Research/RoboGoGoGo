import StartPage from "../src/application/StartPage";
import RuntimeGate from "../src/application/RuntimeGate";
export default function Home() {
  return (
    <RuntimeGate>
      <StartPage />
    </RuntimeGate>
  );
}
