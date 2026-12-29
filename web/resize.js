// Same triangle-filter resampling as Pillow's BILINEAR, which the model was
// trained with. Canvas scaling skips the filtering when shrinking, and the
// resulting aliasing on asphalt looks like damage to the model.

export const ROAD_W = 800, ROAD_H = 128;

function weights(start, end, size, limit) {
  const scale = (end - start) / size, support = Math.max(1, scale);
  return Array.from({ length: size }, (_, i) => {
    const centre = start + (i + 0.5) * scale;
    const first = Math.max(0, Math.floor(centre - support + 0.5));
    const last = Math.min(limit, Math.floor(centre + support + 0.5));
    const w = [];
    for (let k = first; k < last; k++) w.push(Math.max(0, 1 - Math.abs((k + 0.5 - centre) / support)));
    const sum = w.reduce((a, b) => a + b, 0);
    return { first, w: w.map((v) => v / sum) };
  });
}

/** RGBA pixels -> planar RGB in [0, 1], resized from rows [top, bottom) to 128x800. */
export function resizeRoad(rgba, width, height, top, bottom) {
  const across = weights(0, width, ROAD_W, width);
  const down = weights(top, bottom, ROAD_H, height);
  const rows = new Float32Array(3 * height * ROAD_W);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < ROAD_W; x++) {
      const { first, w } = across[x];
      let r = 0, g = 0, b = 0;
      for (let k = 0, p = 4 * (y * width + first); k < w.length; k++, p += 4) {
        r += w[k] * rgba[p]; g += w[k] * rgba[p + 1]; b += w[k] * rgba[p + 2];
      }
      const o = 3 * (y * ROAD_W + x);
      rows[o] = r; rows[o + 1] = g; rows[o + 2] = b;
    }
  }
  const n = ROAD_W * ROAD_H, out = new Float32Array(3 * n);
  for (let y = 0; y < ROAD_H; y++) {
    const { first, w } = down[y];
    for (let k = 0; k < w.length; k++) {
      const source = 3 * (first + k) * ROAD_W, weight = w[k] / 255;
      for (let x = 0; x < ROAD_W; x++) {
        for (let c = 0; c < 3; c++) out[c * n + y * ROAD_W + x] += weight * rows[source + 3 * x + c];
      }
    }
  }
  return out;
}
