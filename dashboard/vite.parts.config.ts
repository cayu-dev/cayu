import path from "path"
import { defineConfig } from "vite-plus"
import react from "@vitejs/plugin-react"

// The parts in src/parts as an ES module library (`npm run build:parts`): one file per
// source module, with react, react-query and the app's `@kit` left for the app to provide.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist/parts-package/dist",
    emptyOutDir: true,
    minify: false,
    copyPublicDir: false,
    lib: {
      entry: {
        "parts/index": path.resolve(import.meta.dirname, "src/parts/index.ts"),
        "parts/inbox/index": path.resolve(import.meta.dirname, "src/parts/inbox/index.ts"),
        "parts/markdown/index": path.resolve(import.meta.dirname, "src/parts/markdown/index.tsx"),
      },
      formats: ["es"],
    },
    rolldownOptions: {
      // The package's own dependencies (react-markdown, remark-gfm) stay imports too: npm
      // installs them beside it, and an app that already has them shares one copy.
      external: [
        "react",
        "react-dom",
        "react/jsx-runtime",
        "@tanstack/react-query",
        "react-markdown",
        "remark-gfm",
        /^@kit\//,
      ],
      output: {
        preserveModules: true,
        preserveModulesRoot: path.resolve(import.meta.dirname, "src"),
        entryFileNames: "[name].js",
      },
    },
  },
})
