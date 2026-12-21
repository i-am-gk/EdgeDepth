import "./globals.css";
import type { Metadata } from "next";
export const metadata: Metadata = {
  title: "EdgeDepth — Mobile Monocular Depth & Compression Benchmark",
  description: "Compression and temporal-consistency benchmark for Depth-Anything-V2-Small relative inverse depth, by Ghani Abdul Rehman Khan.",
};
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
