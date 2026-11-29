import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "Prototype simulation | RoboGoGoGo",
  description: "RG Mobile Duo reference design and simulation tools.",
};

export default function Layout({ children }: { children: ReactNode }) {
  return <>{children}</>;
}
