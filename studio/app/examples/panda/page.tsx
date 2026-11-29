"use client";

import dynamic from "next/dynamic";
import RuntimeGate from "../../../src/application/RuntimeGate";
const Panda = dynamic(() => import("../../../src/demo/PickPlaceDemo"), {
  ssr: false,
  loading: () => <p role="status">Loading the Panda example…</p>,
});

export default function PandaExample() {
  return (
    <RuntimeGate feature="panda">
      <Panda />
    </RuntimeGate>
  );
}
