import type { Metadata } from "next";
import "@fontsource/dm-sans/latin-400.css";
import "@fontsource/dm-sans/latin-500.css";
import "@fontsource/dm-sans/latin-600.css";
import "@fontsource/dm-sans/latin-700.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "../src/styles.css";
import { AppRuntimeProvider } from "../src/application/AppRuntime";
import AppNavigation from "../src/application/AppNavigation";

export const metadata: Metadata = {
  title: "robogogogo · Robot workbench",
  description:
    "A visual robotics workflow editor for simulation, policy evaluation, episode playback, and dataset collection.",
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
