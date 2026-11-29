import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "Standalone Panda example | RoboGoGoGo",
  description: "The optional scripted Panda grasp-and-place example.",
};

export default function Layout({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
