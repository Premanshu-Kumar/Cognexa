import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: {
    // `npm run dev` serves the page; the Flask app must be running too
    proxy: { "/api": process.env.API_URL || "http://127.0.0.1:5000" },
  },
});
