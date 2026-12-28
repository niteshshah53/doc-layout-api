import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  // During development the API runs separately on port 8000.
  server: { proxy: { "/api": "http://localhost:8000" } },
  test: { environment: "jsdom" },
});
