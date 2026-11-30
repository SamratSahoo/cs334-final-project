// npm test: the spellcasting checks (recogniser, game rules, wand finder).

import { finish } from "./check";
import { gameTests } from "./game.test";
import { mocapTests } from "./mocap.test";
import { recognizeTests } from "./recognize.test";
import { roundTests } from "./round.test";
import { visionTests } from "./vision.test";

const only = process.argv[2];
// The everyday run: recogniser, rules, and one camera scene.
if (only === "quick") {
  recognizeTests();
  gameTests();
  roundTests();
  mocapTests();
  visionTests(false, 0);
}
if (!only || only === "recognize") recognizeTests();
if (!only || only === "game") gameTests();
if (!only || only === "round") roundTests();
if (!only || only === "mocap") mocapTests();
if (!only || only === "vision" || only === "vision-verbose") visionTests(only === "vision-verbose");
// One scene only, e.g. "scene 2", so several can run side by side.
if (only === "scene") visionTests(false, Number(process.argv[3]));
finish();
