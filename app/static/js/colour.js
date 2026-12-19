const BINS = 36;

/** The strongest colour in RGBA pixels, as an OKLCH hue, and how colourful they are (0 to 1). */
export function dominantColour(pixels) {
  const bins = Array.from({ length: BINS }, () => ({ weight: 0, a: 0, b: 0 }));
  let seen = 0;
  for (let i = 0; i < pixels.length; i += 4) {
    if (pixels[i + 3] < 128) continue;
    seen += 1;
    const [a, b] = oklabAB(pixels[i], pixels[i + 1], pixels[i + 2]);
    const chroma = Math.hypot(a, b);
    const bin = bins[Math.floor(((Math.atan2(b, a) / (2 * Math.PI) + 1) % 1) * BINS)];
    bin.weight += chroma;
    bin.a += a;
    bin.b += b;
  }
  const top = bins.reduce((best, bin) => (bin.weight > best.weight ? bin : best));
  const hue = (Math.atan2(top.b, top.a) * 180) / Math.PI;
  return { hue: Math.round((hue + 360) % 360), vivid: seen ? Math.min(1, (top.weight / seen) * 90) : 0 };
}

function oklabAB(...rgb) {
  const [r, g, b] = rgb.map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
  const l = Math.cbrt(0.4122 * r + 0.5363 * g + 0.0515 * b);
  const m = Math.cbrt(0.2119 * r + 0.6807 * g + 0.1074 * b);
  const s = Math.cbrt(0.0883 * r + 0.2817 * g + 0.63 * b);
  return [1.978 * l - 2.4286 * m + 0.4506 * s, 0.0259 * l + 0.7828 * m - 0.8087 * s];
}

export function colourOf(image) {
  const canvas = new OffscreenCanvas(64, 64);
  const context = canvas.getContext('2d');
  context.drawImage(image, 0, 0, 64, 64);
  return dominantColour(context.getImageData(0, 0, 64, 64).data);
}

export function applyColour(element, colour) {
  element.style.setProperty('--hue', colour?.hue ?? 45);
  element.style.setProperty('--vivid', colour?.vivid ?? 1);
}
