// Copies the trained policies from ../policies into the robot folders, because the page can only load files from its
// own site. Each robot.json names the files it needs. Files already in a robot's folder and not in ../policies stay.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const from = path.join(here, "../../policies"), robots = path.join(here, "../public/robots");
for (const id of fs.readdirSync(robots)) {
  const settings = path.join(robots, id, "robot.json");
  if (!fs.existsSync(settings)) continue;
  for (const { file } of Object.values(JSON.parse(fs.readFileSync(settings, "utf8")).policies)) {
    const source = path.join(from, file), target = path.join(robots, id, file);
    if (fs.existsSync(source)) fs.copyFileSync(source, target);
    else if (!fs.existsSync(target)) throw new Error(`${id} needs ${file}, which is not in policies/ or ${path.dirname(target)}`);
  }
}
