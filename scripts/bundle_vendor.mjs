/**
 * Bundle `@huggingface/transformers` (including `onnxruntime-web` & `onnxruntime-common`)
 * into a self-contained browser ESM module with zero bare imports, and copy ONNX WASM assets
 * into `extension/vendor/` for Chrome/Edge Manifest V3.
 */
import { copyFileSync, mkdirSync, rmSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ortSrcDir = resolve(root, "node_modules/@huggingface/transformers/dist");
const outDir = resolve(root, "extension/vendor");

mkdirSync(outDir, { recursive: true });
rmSync(resolve(outDir, "transformers.web.min.js"), { force: true });

await build({
  stdin: {
    contents: `export { AutoModel, AutoTokenizer, env } from "@huggingface/transformers";`,
    resolveDir: root,
    loader: "js"
  },
  bundle: true,
  format: "esm",
  platform: "browser",
  target: ["chrome120", "edge120"],
  minify: true,
  outfile: resolve(outDir, "transformers.bundle.js")
});
console.log("Bundled @huggingface/transformers -> extension/vendor/transformers.bundle.js");

for (const file of ["ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"]) {
  copyFileSync(resolve(ortSrcDir, file), resolve(outDir, file));
  console.log(`Copied ${file} -> extension/vendor/${file}`);
}
