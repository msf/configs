/**
 * throughput: show prompt-processing and generation token rates on the
 * footer status line after each assistant response.
 *
 *   ⚡ pp 2.4k/s · tg 87/s
 *
 * pp = prompt tokens (input + cache read/write) divided by time-to-first
 * streamed token. Includes network, provider queueing, and any bridge
 * subprocess overhead, so read it as "how fast the prompt gets answered"
 * rather than pure prefill speed. Cached tokens count at face value.
 * tg = output tokens (reasoning included, matching usage.output) divided by
 * the span from first streamed token to message end.
 *
 * The window opens at turn_start, which fires before every provider call
 * (including each tool-loop turn). Provider-level anchors are unreliable:
 * claude-bridge never fires before_provider_request and emits its stream
 * "start" event lazily, right before the first token.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const STATUS_KEY = "throughput";

// Generation spans shorter than this are dominated by buffering: a provider
// that delivers a short reply in one burst would report absurd tg values.
const MIN_GENERATION_MS = 200;

// Every streamed content kind counts as the first token, so turns that only
// emit a tool call still get measured.
const DELTA_TYPES = new Set(["text_delta", "thinking_delta", "toolcall_delta"]);

// Sub-millisecond clock: Date.now() truncates to whole ms, which can collapse
// short intervals to zero.
const nowMs = () => performance.now();

function fmtRate(perSecond: number): string {
	if (perSecond >= 1000) return `${(perSecond / 1000).toFixed(1)}k`;
	if (perSecond >= 100) return String(Math.round(perSecond));
	return perSecond.toFixed(1);
}

export default function (pi: ExtensionAPI) {
	// Per-turn timing window, reset before each provider call.
	let turnStartedAt: number | undefined;
	let firstTokenAt: number | undefined;

	pi.on("turn_start", () => {
		turnStartedAt = nowMs();
		firstTokenAt = undefined;
	});

	pi.on("message_update", (event) => {
		if (firstTokenAt !== undefined || turnStartedAt === undefined) return;
		if (DELTA_TYPES.has(event.assistantMessageEvent.type)) firstTokenAt = nowMs();
	});

	pi.on("message_end", (event, ctx) => {
		if (event.message.role !== "assistant" || !ctx.hasUI) return;
		const startedAt = turnStartedAt;
		const firstAt = firstTokenAt;
		const endedAt = nowMs();
		const { input, output, cacheRead, cacheWrite } = event.message.usage;

		const parts: string[] = [];
		const promptTokens = input + cacheRead + cacheWrite;
		if (startedAt !== undefined && firstAt !== undefined && firstAt > startedAt && promptTokens > 0) {
			parts.push(`pp ${fmtRate(promptTokens / ((firstAt - startedAt) / 1000))}/s`);
		}
		const generationMs = firstAt === undefined ? 0 : endedAt - firstAt;
		if (generationMs >= MIN_GENERATION_MS && output > 0) {
			parts.push(`tg ${fmtRate(output / (generationMs / 1000))}/s`);
		}
		if (parts.length === 0) return;
		ctx.ui.setStatus(STATUS_KEY, `⚡ ${parts.join(" · ")}`);
	});
}
