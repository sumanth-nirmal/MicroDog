// A snapshot in a comic frame, with the credit line that goes wherever the picture goes.
export function snap(renderer, scene, camera) {
  renderer.render(scene, camera); // the drawing buffer is only readable right after a render
  const src = renderer.domElement, k = Math.min(1, 1600 / Math.max(src.width, src.height));
  const w = Math.round(src.width * k), h = Math.round(src.height * k), u = Math.min(w, h) / 100;
  const c = document.createElement("canvas"), g = c.getContext("2d"), pad = 3 * u, foot = 13 * u;
  c.width = w + 2 * pad;
  c.height = h + pad + foot;
  g.fillStyle = "#faf3e0";
  g.fillRect(0, 0, c.width, c.height);
  g.drawImage(src, pad, pad, w, h);
  g.strokeStyle = "#0d0b12";
  g.lineWidth = 0.8 * u;
  g.strokeRect(pad, pad, w, h);
  g.textBaseline = "middle";
  const y = h + pad + foot / 2;
  g.font = `${8 * u}px Anton, Impact, sans-serif`;
  g.fillStyle = "#ff7a2f";
  g.fillText("MICRODOG", pad, y);
  const left = pad + g.measureText("MICRODOG").width + 3 * u;
  g.font = `600 ${2.7 * u}px system-ui, sans-serif`;
  g.fillStyle = "#0d0b12";
  g.fillText("The dog that thinks it's a duck", left, y - 2 * u);
  g.fillText("Built on Pollen Robotics' Micro Duck", left, y + 2 * u);
  return c.toDataURL("image/png");
}
