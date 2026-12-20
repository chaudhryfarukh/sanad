"use strict";

// Everything here builds DOM with textContent: document text and model output
// are untrusted and never go through innerHTML.

const $ = (id) => document.getElementById(id);

const EXAMPLES = [
  "كم يوماً للإجازة السنوية وهل يمكن ترحيلها؟",
  "What is the hotel limit in Dubai?",
  "ما مدة فترة التجربة؟",
];

const ARABIC = /[\u0600-\u06ff\u0750-\u077f]/g;
const LATIN = /[A-Za-z]/g;

function isArabic(text) {
  const ar = (text.match(ARABIC) || []).length;
  const latin = (text.match(LATIN) || []).length;
  return ar > 0 && ar / (ar + latin) >= 0.3;
}

function setDirection(el, text) {
  const rtl = isArabic(text);
  el.dir = rtl ? "rtl" : "ltr";
  el.lang = rtl ? "ar" : "en";
}

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

let toastTimer;
function toast(message, kind = "info") {
  const box = $("toast");
  box.textContent = message;
  box.className = `toast ${kind}`;
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, 4500);
}

// With SANAD_API_KEY set, the server answers 401 until the key is sent. The
// key is asked for once and kept for this tab only, not in localStorage.
const KEY_STORE = "sanad-api-key";

async function api(path, options = {}) {
  for (;;) {
    const key = sessionStorage.getItem(KEY_STORE);
    const headers = new Headers(options.headers || {});
    if (key) headers.set("authorization", `Bearer ${key}`);
    const response = await fetch(path, { ...options, headers });
    if (response.status !== 401) return response;
    const entered = prompt(key ? "That API key was not accepted. API key:" : "This server needs an API key:");
    if (!entered || !entered.trim()) return response;
    sessionStorage.setItem(KEY_STORE, entered.trim());
  }
}

async function errorMessage(response) {
  try {
    const body = await response.json();
    return body.error?.message || response.statusText;
  } catch {
    return response.statusText || `HTTP ${response.status}`;
  }
}

function pages(source) {
  return source.page_start === source.page_end
    ? `p. ${source.page_start}`
    : `pp. ${source.page_start}–${source.page_end}`;
}

// Status and documents -----------------------------------------------------

async function refreshStatus() {
  const response = await fetch("/healthz");
  if (!response.ok) return;
  const health = await response.json();
  $("status").replaceChildren(
    el("span", { class: "pill" }, "answerer ", el("strong", {}, health.answerer)),
    el("span", { class: "pill" }, "embedder ", el("strong", {}, health.embedder.split(":")[0])),
  );
}

async function loadDocuments() {
  const response = await api("/documents");
  if (!response.ok) return toast(await errorMessage(response), "error");
  renderDocuments(await response.json());
}

function renderDocuments(documents) {
  const list = $("doc-list");
  list.replaceChildren(
    ...documents.map((doc) =>
      el(
        "li",
        { class: "doc", dataset: { id: doc.id } },
        el("span", { class: "doc-name", dir: "auto" }, doc.filename),
        el(
          "span",
          { class: "doc-meta" },
          el("span", { class: "lang" }, doc.lang.toUpperCase()),
          `${doc.page_count} ${doc.page_count === 1 ? "page" : "pages"} · ${doc.chunk_count} chunks`,
        ),
        el(
          "button",
          {
            class: "doc-delete",
            type: "button",
            title: `Delete ${doc.filename}`,
            "aria-label": `Delete ${doc.filename}`,
            onclick: () => deleteDocument(doc),
          },
          "×",
        ),
      ),
    ),
  );
  $("doc-empty").hidden = documents.length > 0;
  $("doc-count").textContent = documents.length ? String(documents.length) : "";
}

async function uploadFiles(files) {
  for (const file of files) {
    const form = new FormData();
    form.append("file", file);
    const response = await api("/documents", { method: "POST", body: form });
    if (!response.ok) {
      toast(`${file.name}: ${await errorMessage(response)}`, "error");
      continue;
    }
    const { document: doc, created } = await response.json();
    toast(created ? `Added ${doc.filename} (${doc.chunk_count} chunks)` : `${doc.filename} is already indexed`);
  }
  await loadDocuments();
  refreshStatus();
}

async function deleteDocument(doc) {
  if (!confirm(`Delete “${doc.filename}”?`)) return;
  const response = await api(`/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
  if (!response.ok && response.status !== 404) return toast(await errorMessage(response), "error");
  await loadDocuments();
}

function wireUploads() {
  const zone = $("dropzone");
  const input = $("file-input");
  input.addEventListener("change", () => {
    uploadFiles([...input.files]);
    input.value = "";
  });
  for (const type of ["dragenter", "dragover"]) {
    zone.addEventListener(type, (event) => {
      event.preventDefault();
      zone.classList.add("over");
    });
  }
  for (const type of ["dragleave", "drop"]) {
    zone.addEventListener(type, () => zone.classList.remove("over"));
  }
  zone.addEventListener("drop", (event) => {
    event.preventDefault();
    uploadFiles([...event.dataTransfer.files]);
  });
}

// Asking -------------------------------------------------------------------

// Server-sent events arrive over a POST, which EventSource cannot send, so we
// parse the stream ourselves: frames are separated by a blank line.
async function* readEvents(response) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      let event = "message";
      let data = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      yield { event, data: JSON.parse(data) };
    }
  }
}

function renderWithCitations(container, text, onCite) {
  const parts = text.split(/\[(\d+)\]/);
  // Each stretch between citations is its own bidi isolate. Otherwise a
  // clause number such as "2-1" that follows Arabic text is reordered by the
  // bidi algorithm and reads "1-2".
  container.replaceChildren(
    ...parts.map((part, i) =>
      i % 2 === 0
        ? el("span", { dir: container.dir }, part)
        : el("button", { class: "cite", type: "button", title: `Source ${part}`, onclick: () => onCite(Number(part)) }, part),
    ),
  );
}

function sourceItem(source) {
  const snippet = el("blockquote", { class: "snippet" }, source.text);
  setDirection(snippet, source.text);
  const subtitle = [pages(source), source.section].filter(Boolean).join(" · ");
  return el(
    "li",
    {},
    el(
      "details",
      { class: "source", id: `source-${source.n}` },
      el(
        "summary",
        {},
        el("span", { class: "source-n" }, source.n),
        el("span", { class: "source-title", dir: "auto" }, source.filename, el("span", { class: "source-sub", dir: "auto" }, subtitle)),
        el("span", { class: "source-chevron", "aria-hidden": "true" }, "›"),
      ),
      snippet,
    ),
  );
}

function openSource(n) {
  const details = $(`source-${n}`);
  if (!details) return;
  if (details.closest("#also-block")) $("also-block").open = true;
  details.open = true;
  details.scrollIntoView({ behavior: "smooth", block: "nearest" });
  details.classList.remove("flash");
  void details.offsetWidth;
  details.classList.add("flash");
}

function renderAnswer(answer) {
  const box = $("answer");
  const text = $("answer-text");
  box.classList.toggle("declined", answer.declined);
  text.classList.remove("streaming");
  setDirection(text, answer.answer);
  renderWithCitations(text, answer.answer, openSource);

  const meta = [`${answer.answerer}`, `${answer.timings_ms.total} ms`];
  if (answer.declined) meta.unshift(answer.decline_reason === "weak_evidence" ? "no strong evidence" : "declined");
  $("answer-meta").replaceChildren(...meta.map((m) => el("span", { class: "pill" }, m)));
  $("warnings").replaceChildren(...answer.warnings.map((w) => el("li", {}, w)));

  // A declined answer cites nothing; showing the closest passages anyway lets
  // the reader see what the documents do say.
  const cited = answer.sources.filter((s) => s.cited);
  const primary = cited.length ? cited : answer.sources;
  const secondary = cited.length ? answer.sources.filter((s) => !s.cited) : [];
  $("source-list").replaceChildren(...primary.map(sourceItem));
  $("also-list").replaceChildren(...secondary.map(sourceItem));
  $("sources-title").textContent = cited.length ? "Sources" : "Closest passages";
  $("sources-block").hidden = primary.length === 0;
  $("also-block").hidden = secondary.length === 0;
  $("also-block").open = false;
  if (cited.length) $(`source-${cited[0].n}`).open = true;
  box.dataset.state = "done";
}

async function ask(question) {
  const button = $("ask-button");
  const box = $("answer");
  const text = $("answer-text");
  button.disabled = true;
  box.hidden = false;
  box.dataset.state = "pending";
  box.classList.remove("declined");
  $("answer-meta").replaceChildren(el("span", { class: "pill" }, "searching…"));
  $("warnings").replaceChildren();
  $("sources-block").hidden = true;
  setDirection(text, question);
  text.textContent = "";
  text.classList.add("streaming");

  try {
    const response = await api("/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, stream: true }),
    });
    if (!response.ok) throw new Error(await errorMessage(response));
    let streamed = "";
    for await (const { event, data } of readEvents(response)) {
      if (event === "sources") {
        $("answer-meta").replaceChildren(el("span", { class: "pill" }, `${data.sources.length} passages`));
      } else if (event === "token") {
        streamed += data.text;
        text.textContent = streamed;
      } else if (event === "done") {
        renderAnswer(data);
      } else if (event === "error") {
        throw new Error(data.message);
      }
    }
  } catch (error) {
    text.classList.remove("streaming");
    box.dataset.state = "error";
    toast(error.message || "Something went wrong", "error");
  } finally {
    button.disabled = false;
  }
}

function wireAsk() {
  const form = $("ask-form");
  const input = $("question");
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (question) ask(question);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  $("examples").replaceChildren(
    ...EXAMPLES.map((q) =>
      el("button", {
        class: "example",
        type: "button",
        dir: "auto",
        onclick: () => {
          input.value = q;
          form.requestSubmit();
        },
      }, q),
    ),
  );
}

wireUploads();
wireAsk();
loadDocuments();
refreshStatus();
