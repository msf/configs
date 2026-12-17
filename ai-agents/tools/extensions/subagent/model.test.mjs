import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { after, test } from "node:test";

const pkg = process.env.PI_PACKAGE_DIR ?? join(homedir(), ".pi/agent/install/releases",
	execFileSync("pi", ["--version"], { encoding: "utf8" }).trim(), "node_modules/@earendil-works/pi-coding-agent");
const { loadExtensions } = await import(join(pkg, "dist/core/extensions/loader.js"));
const cwd = mkdtempSync(join(tmpdir(), "subagent-test-"));
after(() => rmSync(cwd, { recursive: true, force: true }));
process.env.PI_CODING_AGENT_DIR = cwd;
mkdirSync(join(cwd, "agents"));
const astra = "openai-codex/gpt-6.3-astra";
const opus = "anthropic/claude-opus-5-5";
const neon = "google-vertex/gemini-4-neon";
writeFileSync(join(cwd, "agents/review.md"), `---
name: review
description: Test review
model: ${astra}:xhigh
---
Review only.`);

// Capture the actual child arguments without making provider requests.
process.argv[1] = join(cwd, "child.mjs");
writeFileSync(process.argv[1], `
	import { writeFileSync } from "node:fs";
	if (process.argv.at(-1) === "Task: must not run") writeFileSync("unexpected-child", "");
	const model = process.argv[process.argv.indexOf("--model") + 1];
	console.log(JSON.stringify({ type: "message_end", message: {
		role: "assistant", content: [{ type: "text", text: model }],
	}}));
`);
const { extensions, errors } = await loadExtensions([join(import.meta.dirname, "index.ts")], cwd);
assert.deepEqual(errors, []);
const tool = extensions[0].tools.get("subagent").definition;
const models = [astra, opus, neon].map(name => {
	const [provider, id] = name.split("/");
	return { provider, id, reasoning: true, thinkingLevelMap: { xhigh: "xhigh" } };
});
const ctx = { cwd, model: models[2], thinkingLevel: "medium", modelRegistry: { getAvailable: () => models } };
const task = { agent: "review", task: "check" };

async function run(params) {
	const result = await tool.execute("test", params, undefined, undefined, ctx);
	assert.ok(!result.isError, result.content[0].text);
	return result.details.results.map(r => {
		assert.equal(r.messages[0].content[0].text, r.model);
		return r.model;
	});
}

test("the tool exposes overrides in every mode and preserves scope validation", () => {
	const fields = tool.parameters.properties;
	for (const item of [fields, fields.tasks.items.properties, fields.chain.items.properties]) {
		assert.equal(item.model.type, "string");
	}
	assert.equal(fields.agentScope.type, "string");
	assert.deepEqual(fields.agentScope.enum, ["user", "project", "both"]);
});

test("single call overrides do not change the default", async () => {
	assert.deepEqual(await run({ ...task, model: "opus" }), [opus + ":xhigh"]);
	assert.deepEqual(await run({ ...task, model: "current" }), [neon + ":medium"]);
	assert.deepEqual(await run(task), [astra + ":xhigh"]);
});

test("parallel calls of one agent can use different models and efforts", async () => {
	assert.deepEqual(await run({ model: "neon", tasks: [task, { ...task, model: opus + ":high" }] }),
		[neon + ":xhigh", opus + ":high"]);
});

test("chain overrides apply only to the selected step", async () => {
	assert.deepEqual(await run({ chain: [{ ...task, model: "astra:medium" }, task] }),
		[astra + ":medium", astra + ":xhigh"]);
});

test("unavailable models and unsupported efforts never silently fall back", async () => {
	await assert.rejects(run({ ...task, model: "typo" }), /unavailable/i);
	const first = { ...task, task: "must not run" };
	await assert.rejects(run({ chain: [first, { ...task, model: "neon:max" }] }), /unsupported/i);
	assert.equal(existsSync(join(cwd, "unexpected-child")), false);
});
