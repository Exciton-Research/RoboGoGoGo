import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "Prototype telemetry | RoboGoGoGo",
  description:
    "Read-only telemetry and calibration tools for the reference prototype.",
};

export default function Layout({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
