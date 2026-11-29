import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "Prototype overview | RoboGoGoGo",
  description:
    "Simulation, telemetry and command-test integrations for the reference prototype.",
};

export default function Layout({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
