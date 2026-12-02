import browser from './browser-polyfill';
import type { GenerationTiming } from './subtitle-generation';

// Wall-clock time of the last transcription of each video, so the transcript header can show it after the bar is gone.
// A single map keeps the storage small: the newest 100 entries, oldest dropped first.
const STORE = 'qiaomuTranscriptTimings', LIMIT = 100;
const local = () => { try { return browser.storage?.local; } catch { return undefined; } };
const valid = (value: unknown): value is GenerationTiming => Boolean(value) && typeof value === 'object' && Number.isFinite((value as GenerationTiming).totalSec) && Number.isFinite((value as GenerationTiming).prepareSec);

export async function saveTranscriptTiming(id: string, timing: GenerationTiming): Promise<void> {
	const store = local(); if (!store || !id || !valid(timing)) return;
	try {
		const all = ((await store.get(STORE))[STORE] || {}) as Record<string, GenerationTiming>;
		all[id] = timing;
		const keys = Object.keys(all);
		for (const old of keys.slice(0, Math.max(0, keys.length - LIMIT))) delete all[old];
		await store.set({ [STORE]: all });
	} catch { /* statistics must never block transcription */ }
}

export async function readTranscriptTiming(id: string): Promise<GenerationTiming | undefined> {
	const store = local(); if (!store || !id) return undefined;
	try { const all = (await store.get(STORE))[STORE] as Record<string, GenerationTiming> | undefined; return valid(all?.[id]) ? all![id] : undefined; } catch { return undefined; }
}
