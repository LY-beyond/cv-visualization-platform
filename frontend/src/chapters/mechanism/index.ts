import type { MechanismContent } from "./types";

import { ch1Mechanism } from "./ch1";
import { ch2Mechanism } from "./ch2";
import { ch2StitchMechanism } from "./ch2stitch";
import { ch3Mechanism } from "./ch3";
import { ch4Mechanism } from "./ch4";
import { ch5Mechanism } from "./ch5";
import { ch6Mechanism } from "./ch6";
import { ch6ActionMechanism } from "./ch6action";
import { ch7Mechanism } from "./ch7";
import { ch8Mechanism } from "./ch8";
import { ch9Mechanism } from "./ch9";
import { ch10Mechanism } from "./ch10";
import { ch11Mechanism } from "./ch11";
import { diagramFigures } from "./figures";

/** 没有课件图的专题补一张自绘示意图，保证每个算法专题都图文并茂。 */
function withFigures(content: MechanismContent): MechanismContent {
  return content.map((section) => {
    if (section.figures && section.figures.length > 0) return section;
    const diagram = diagramFigures[section.id];
    return diagram ? { ...section, figures: [diagram] } : section;
  });
}

/** 章节算法拆解内容索引：key 与 chapters/config.ts 的章节 id 对应。 */
export const chapterMechanisms: Record<string, MechanismContent> = {
  ch1: withFigures(ch1Mechanism),
  ch2: withFigures(ch2Mechanism),
  "ch2-stitch": withFigures(ch2StitchMechanism),
  ch3: withFigures(ch3Mechanism),
  ch4: withFigures(ch4Mechanism),
  ch5: withFigures(ch5Mechanism),
  ch6: withFigures(ch6Mechanism),
  "ch6-action": withFigures(ch6ActionMechanism),
  ch7: withFigures(ch7Mechanism),
  ch8: withFigures(ch8Mechanism),
  ch9: withFigures(ch9Mechanism),
  ch10: withFigures(ch10Mechanism),
  ch11: withFigures(ch11Mechanism),
};
