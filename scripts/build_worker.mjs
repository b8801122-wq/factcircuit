#!/usr/bin/env node
/**
 * Stage only the runtime files needed by the Cloudflare Python Worker into
 * .wrangler/worker-src so reports/, experiments/, tests/, and integrations/
 * are excluded from the deployed bundle.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outDir = path.join(root, ".wrangler", "worker-src");

const INCLUDE_DIRS = ["factcircuit", "newsverify"];
const INCLUDE_FILES = ["worker.py"];
const ALLOWED_EXTS = new Set([".py", ".json"]);

function copyFilteredDir(srcDir, dstDir) {
  fs.mkdirSync(dstDir, { recursive: true });
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (entry.name === "__pycache__" || entry.name.startsWith(".")) {
      continue;
    }
    const srcPath = path.join(srcDir, entry.name);
    const dstPath = path.join(dstDir, entry.name);
    if (entry.isDirectory()) {
      copyFilteredDir(srcPath, dstPath);
    } else if (entry.isFile() && ALLOWED_EXTS.has(path.extname(entry.name))) {
      fs.copyFileSync(srcPath, dstPath);
    }
  }
}

fs.rmSync(outDir, { recursive: true, force: true });
fs.mkdirSync(outDir, { recursive: true });

for (const file of INCLUDE_FILES) {
  fs.copyFileSync(path.join(root, file), path.join(outDir, file));
}

for (const dir of INCLUDE_DIRS) {
  copyFilteredDir(path.join(root, dir), path.join(outDir, dir));
}

console.log(`Staged FactCircuit Python Worker bundle in ${path.relative(root, outDir)}`);
