export const clamp = (v: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, v));

export const round2 = (v: number): number => Number(v.toFixed(2));

export const getDayOfYear = (date: Date): number => {
  const start = new Date(date.getFullYear(), 0, 0);
  return Math.floor((date.getTime() - start.getTime()) / 86_400_000);
};

export const hashUnit = (...parts: Array<string | number>): number => {
  const text = parts.join("|");
  let hash = 2_166_136_261;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16_777_619);
  }
  return ((hash >>> 0) % 10_000) / 10_000;
};

export const signedJitter = (
  scale: number,
  ...parts: Array<string | number>
): number => (hashUnit(...parts) - 0.5) * 2 * scale;