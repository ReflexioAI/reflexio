// Transpile one docs source file to CommonJS for the vm-based regressions.
//
// TypeScript 7 ships no compiler API, so `ts.transpileModule` is gone. This runs
// the project's own `tsc` CLI the way transpileModule worked: one file, no type
// checking, no import resolution. A syntax error still fails the run.
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const docsRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const tsc = path.join(
	path.dirname(createRequire(import.meta.url).resolve("typescript/package.json")),
	"lib",
	"tsc.js",
);

export function transpile(sourcePath) {
	const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "docs-transpile-"));
	try {
		try {
			execFileSync(
				process.execPath,
				[
					tsc,
					"--ignoreConfig",
					"--noCheck",
					"--noResolve",
					"--isolatedModules",
					"--module",
					"commonjs",
					"--target",
					"es2022",
					"--jsx",
					"react-jsx",
					"--rootDir",
					docsRoot,
					"--outDir",
					outDir,
					sourcePath,
				],
				{ encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] },
			);
		} catch (error) {
			throw new Error(`${sourcePath} must transpile cleanly:\n${error.stdout}${error.stderr}`);
		}
		const output = path.relative(docsRoot, sourcePath).replace(/\.tsx?$/, ".js");
		return fs.readFileSync(path.join(outDir, output), "utf8");
	} finally {
		fs.rmSync(outDir, { recursive: true, force: true });
	}
}
