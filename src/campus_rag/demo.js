"use strict";

const byId = id => document.getElementById(id);
const sessions = byId("sessions");
const messages = byId("messages");
const question = byId("question");
const status = byId("status");
const error = byId("error");
let activeSession = "";

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = String(content);
  return node;
}

function sourceLink(title, value) {
  let url;
  try {
    if (typeof value === "string" && /^https?:\/\//i.test(value)) url = new URL(value);
  } catch {
    return element("span", title + " " + value, "plain");
  }
  if (!url || !["http:", "https:"].includes(url.protocol)) {
    return element("span", title + " " + (value || ""), "plain");
  }
  const link = element("a", title || url.href, "plain");
  link.href = url.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

async function request(path, method = "GET", data) {
  const options = { method };
  if (data !== undefined) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  if (response.status === 204) return;
  const body = await response.json();
  if (!response.ok) {
    const detail = typeof body.detail === "string" ? body.detail : "请求未通过校验";
    throw new Error(body.request_id ? detail + "（" + body.request_id + "）" : detail);
  }
  return body;
}

function details(label) {
  const box = element("details");
  box.append(element("summary", label));
  return box;
}

function render(turn) {
  const card = element("article");
  card.append(element("p", turn.question, "plain question"), element("p", turn.answer, "plain answer"));
  const elapsed = Number(turn.seconds);
  card.append(element("p",
    (turn.status === "refused" ? "资料或条件不足 · " : "") +
    (Number.isFinite(elapsed) ? elapsed.toFixed(2) + " 秒 · " : "") +
    "检索 " + (turn.retrieval_rounds ?? 0) + " 轮 · 模型调用 " + (turn.model_calls ?? 0) + " 次",
    "metrics"));
  if (turn.evidence?.length || turn.references?.length) {
    const box = details("引用与原文");
    for (const item of turn.evidence || []) {
      const entry = element("p", undefined, "plain");
      entry.append(sourceLink(item.title, item.source_url), element("br"), element("span", item.text));
      box.append(entry);
    }
    if (!turn.evidence?.length) {
      for (const reference of turn.references) box.append(element("p", reference, "plain"));
    }
    card.append(box);
  }
  if (turn.calculation) {
    const box = details("计算步骤");
    box.append(element("pre", JSON.stringify(turn.calculation.steps, null, 2)));
    card.append(box);
  }
  if (turn.request_id) {
    const box = details("执行摘要");
    const summary = element("pre", "正在读取…");
    let loaded = false;
    box.append(summary);
    box.addEventListener("toggle", async () => {
      if (!box.open || loaded) return;
      try {
        const run = await request("/v1/runs/" + encodeURIComponent(turn.request_id));
        summary.textContent = JSON.stringify(run, null, 2);
        loaded = true;
      } catch (failure) {
        summary.textContent = failure.message;
      }
    });
    card.append(box);
  }
  messages.append(card);
}

async function refreshSessions() {
  const items = await request("/v1/sessions");
  sessions.replaceChildren(new Option("独立问答", ""));
  for (const item of items) sessions.add(new Option("会话 " + item.id.slice(0, 8), item.id));
  sessions.value = activeSession;
}

async function run(message, operation) {
  error.textContent = "";
  status.textContent = message;
  const controls = [sessions, byId("create"), byId("delete"), byId("send")];
  for (const control of controls) control.disabled = true;
  try {
    await operation();
  } catch (failure) {
    error.textContent = failure.message;
  } finally {
    status.textContent = "";
    for (const control of controls) control.disabled = false;
    byId("delete").disabled = !activeSession;
    sessions.value = activeSession;
  }
}

sessions.addEventListener("change", () => {
  const id = sessions.value;
  void run("读取会话…", async () => {
    const session = id ? await request("/v1/sessions/" + encodeURIComponent(id)) : { history: [] };
    activeSession = id;
    messages.replaceChildren();
    session.history.forEach(render);
  });
});

byId("create").addEventListener("click", () => void run("创建会话…", async () => {
  activeSession = (await request("/v1/sessions", "POST")).id;
  messages.replaceChildren();
  await refreshSessions();
}));

byId("delete").addEventListener("click", () => {
  if (!activeSession || !window.confirm("删除该会话及其执行记录？")) return;
  void run("删除会话…", async () => {
    await request("/v1/sessions/" + encodeURIComponent(activeSession), "DELETE");
    activeSession = "";
    messages.replaceChildren();
    await refreshSessions();
  });
});

byId("ask").addEventListener("submit", event => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text) return;
  void run("检索并回答…", async () => {
    const reply = await request("/v1/ask", "POST", { question: text, session_id: activeSession || null });
    render(reply);
    if (question.value.trim() === text) question.value = "";
  });
});

void run("读取会话…", refreshSessions);
