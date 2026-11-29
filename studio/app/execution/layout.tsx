import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "Prototype command test | RoboGoGoGo",
  description: "Command lifecycle tests for the reference prototype.",
};

export default function Layout({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
