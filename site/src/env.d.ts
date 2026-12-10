/// <reference types="astro/client" />

declare module "virtual:chapter-manifest" {
  export const chapterRoutes: import("@lib/edge-data").ChapterRouteRecord[];
  export const buildId: string;
}

declare module "*?bytes" {
  const bytes: Uint8Array;
  export default bytes;
}

declare module "*.wasm" {
  const module: WebAssembly.Module;
  export default module;
}

declare namespace App {
  interface Locals {
    runtime?: import("@lib/edge-data").CloudflareRuntime;
  }
}

declare global {
  interface Window {
    Alpine?: import("alpinejs").Alpine;
    seekChapterVideo?: (seconds: number | string | undefined) => void;
  }
}

export {};
