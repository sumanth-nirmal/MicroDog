import fs from "node:fs";
import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Some hosts will not serve .onnx and .glb files to every visitor. PACKED=1
// stores them as base64 inside .json files instead.
const packed = process.env.PACKED === "1";
const packBinaries = {
  name: "pack-binaries",
  closeBundle() {
    for (const f of fs.readdirSync("dist/robots", { recursive: true })) {
      if (!/\.(onnx|glb)$/.test(f)) continue;
      const file = path.join("dist/robots", f);
      fs.writeFileSync(`${file}.json`, JSON.stringify({ base64: fs.readFileSync(file, "base64") }));
      fs.rmSync(file);
    }
  },
};

export default defineConfig({
  define: { __PACKED__: JSON.stringify(packed) },
  // Relative by default, so the built folder works from any address.
  base: process.env.VITE_BASE || "./",
  plugins: [react(), ...(packed ? [packBinaries] : [])],
  optimizeDeps: { exclude: ["@mujoco/mujoco", "onnxruntime-web"] },
  build: {
    target: "es2022",
    assetsDir: "bundle",
    assetsInlineLimit: 0,
    chunkSizeWarningLimit: 1500,
  },
});
