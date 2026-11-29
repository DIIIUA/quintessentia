export const PALETTE_KEYS = ["--bg", "--panel", "--panel-2", "--text", "--muted", "--line", "--accent"];
export function validatePalette(value: unknown): Record<string, string> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected a JSON palette object.");
  const palette: Record<string, string> = {};
  for (const [key, color] of Object.entries(value)) {
    if (!PALETTE_KEYS.includes(key) || typeof color !== "string" || !/^#[a-f0-9]{6}$/i.test(color)) throw new Error(`Unsupported theme entry: ${key}. Use six-digit hex colors.`);
    palette[key] = color;
  }
  return palette;
}
export function contrast(a: string, b: string) {
  const luminance = (hex: string) => { const values = [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(v => v <= .04045 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4); return .2126 * values[0] + .7152 * values[1] + .0722 * values[2]; };
  const x = luminance(a), y = luminance(b); return (Math.max(x, y) + .05) / (Math.min(x, y) + .05);
}
export function saveJson(name: string, value: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], { type: "application/json" })); const a = document.createElement("a"); a.href = url; a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
