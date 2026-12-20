// Capture docs/screenshot.png from a running server.
//
// Uploads the evaluation corpus through the API, asks one question in the UI
// and waits for the streamed answer to finish. Uses the globally installed
// Playwright, so no package.json is needed:
//
//   NODE_PATH="$(npm root -g)" node scripts/screenshot.cjs [base-url]
//
// CHROMIUM overrides the browser binary.

"use strict";

const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const BASE = process.argv[2] || "http://127.0.0.1:8000";
const ROOT = path.resolve(__dirname, "..");
const CORPUS = path.join(ROOT, "eval", "corpus");
const OUT = path.join(ROOT, "docs", "screenshot.png");
const QUESTION = "كم يوماً للإجازة السنوية وهل يمكن ترحيلها؟";

async function upload(file) {
  const form = new FormData();
  form.append("file", new Blob([fs.readFileSync(path.join(CORPUS, file))]), file);
  const response = await fetch(`${BASE}/documents`, { method: "POST", body: form });
  if (!response.ok) throw new Error(`upload ${file}: HTTP ${response.status}`);
}

async function main() {
  for (const file of fs.readdirSync(CORPUS).sort()) await upload(file);

  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM || "/opt/pw-browsers/chromium",
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 860 },
      deviceScaleFactor: 2,
    });
    await page.goto(BASE, { waitUntil: "networkidle" });
    await page.fill("#question", QUESTION);
    await page.click("#ask-button");
    await page.waitForSelector('#answer[data-state="done"]', { timeout: 15_000 });
    await page.evaluate(() => document.fonts.ready);
    fs.mkdirSync(path.dirname(OUT), { recursive: true });
    await page.screenshot({ path: OUT, fullPage: true });
    console.log(`wrote ${path.relative(ROOT, OUT)}`);
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
