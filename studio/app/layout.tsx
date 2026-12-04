import type { Metadata } from "next";
import "../src/styles.css";
import { AppRuntimeProvider } from "../src/application/AppRuntime";
import AppNavigation from "../src/application/AppNavigation";

export const metadata: Metadata = {
  title: "RoboGoGoGo · Simulate and learn",
  description:
    "Run robot policies in simulation, train through interaction and inspect saved experiments.",
  icons: { icon: "/favicon.svg" },
};
export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <AppRuntimeProvider>
          <AppNavigation />
          <div className="application-content">{children}</div>
        </AppRuntimeProvider>
      </body>
    </html>
  );
}
