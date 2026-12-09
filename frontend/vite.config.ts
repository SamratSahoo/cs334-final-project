import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run dev` proxies to a running backend, for working on the page itself.
const backend = "http://127.0.0.1:8840";

export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1200 },
  // Module workers: body tracking loads MediaPipe's runtime with import().
  worker: { format: "es" },
  server: {
    proxy: {
      "/ws": { target: backend, ws: true },
      "/sounds": backend,
      "/api": backend,
    },
  },
});
