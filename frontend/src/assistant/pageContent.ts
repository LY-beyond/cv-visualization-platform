/**
 * 页面内容采集：从当前 <main> 提取可见文本摘要（标题、按钮、图像说明、表格），
 * 让学习助手能"看到"页面实际渲染内容并结合内容答疑。只读 DOM，不注入任何标记。
 */

const MAX_CHARS = 3200;

interface Section {
  heading: string;
  lines: string[];
}

function visible(element: Element): boolean {
  return element instanceof HTMLElement && element.offsetParent !== null;
}

function clean(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

function collectHeadings(root: Element): string[] {
  return Array.from(root.querySelectorAll("h1, h2, h3, h4"))
    .filter(visible)
    .map((node) => clean(node.textContent ?? ""))
    .filter((text) => text.length > 0 && text.length <= 60)
    .slice(0, 14);
}

function collectButtons(root: Element): string[] {
  const seen = new Set<string>();
  const lines: string[] = [];
  for (const node of Array.from(root.querySelectorAll("button, a[href]"))) {
    if (!visible(node)) continue;
    const label = clean(node.textContent ?? "");
    if (!label || label.length > 24) continue;
    if (seen.has(label)) continue;
    seen.add(label);
    lines.push(label);
    if (lines.length >= 26) break;
  }
  return lines;
}

function collectFigures(root: Element): string[] {
  const images = Array.from(root.querySelectorAll("img[alt]"))
    .filter(visible)
    .map((node) => clean(node.getAttribute("alt") ?? ""))
    .filter((text) => text.length > 0 && !text.startsWith("data:"))
    .slice(0, 10);
  const captions = Array.from(root.querySelectorAll("figcaption"))
    .filter(visible)
    .map((node) => clean(node.textContent ?? ""))
    .filter((text) => text.length > 0)
    .slice(0, 8);
  return [...new Set([...images, ...captions])];
}

function collectTables(root: Element): string[][] {
  return Array.from(root.querySelectorAll("table"))
    .filter(visible)
    .slice(0, 5)
    .map((table) => {
      const rows = Array.from(table.querySelectorAll("tr")).slice(0, 8);
      return rows.map((row) => {
        const cells = Array.from(row.querySelectorAll("th, td")).slice(0, 8);
        return cells.map((cell) => clean(cell.textContent ?? "")).filter(Boolean).join(" | ");
      }).filter(Boolean);
    })
    .filter((rows) => rows.length > 0);
}

/** 采集当前页面内容摘要；超过 MAX_CHARS 时截断并标注。 */
export function collectPageContent(): string {
  const root = document.querySelector("main") ?? document.body;
  const sections: Section[] = [];

  const headings = collectHeadings(root);
  if (headings.length > 0) sections.push({ heading: "页面结构", lines: headings });

  const buttons = collectButtons(root);
  if (buttons.length > 0) sections.push({ heading: "可点击元素", lines: buttons });

  const figures = collectFigures(root);
  if (figures.length > 0) sections.push({ heading: "图像与说明", lines: figures });

  const tables = collectTables(root);
  tables.forEach((rows, index) => {
    sections.push({ heading: `表格 ${index + 1}`, lines: rows });
  });

  if (sections.length === 0) return "";

  let body = "";
  for (const section of sections) {
    const chunk = `【${section.heading}】\n${section.lines.map((line) => `- ${line}`).join("\n")}\n`;
    if (body.length + chunk.length > MAX_CHARS) {
      body += `【…】\n- 内容过长已截断\n`;
      break;
    }
    body += chunk;
  }
  return body.trim();
}
