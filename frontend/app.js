const API = "/api";
let activeProject = null;

// ---------------------------------------------------------------- utils ---
function el(id) { return document.getElementById(id); }

function escapeHtml(str) {
  return str.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
}

// Small markdown-ish renderer: code fences, headers, bold/italic, inline code, lists.
function renderInline(text) {
  let html = escapeHtml(text);
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(^|\s)\*([^*\s][^*]*?)\*(?=\s|$)/g, "$1<em>$2</em>");
  return html;
}

function renderMarkdown(text) {
  if (!text) return "";
  const parts = text.split(/```(\w*)\n([\s\S]*?)```/g);
  let html = "";
  for (let i = 0; i < parts.length; i++) {
    if (i % 3 === 2) {
      html += `<pre><code>${escapeHtml(parts[i])}</code></pre>`;
      continue;
    }
    if (i % 3 === 1) continue; // language tag, already consumed above

    const lines = parts[i].split("\n");
    let inList = false;
    for (const line of lines) {
      const h = line.match(/^(#{1,4})\s+(.*)/);
      const li = line.match(/^\s*[-*]\s+(.*)/);
      if (h) {
        if (inList) { html += "</ul>"; inList = false; }
        const level = Math.min(h[1].length + 2, 6);
        html += `<h${level}>${renderInline(h[2])}</h${level}>`;
      } else if (li) {
        if (!inList) { html += "<ul>"; inList = true; }
        html += `<li>${renderInline(li[1])}</li>`;
      } else {
        if (inList) { html += "</ul>"; inList = false; }
        if (line.trim() === "") { html += "<br>"; }
        else { html += `<p>${renderInline(line)}</p>`; }
      }
    }
    if (inList) html += "</ul>";
  }
  return html;
}

function setStatus(msg, kind) {
  const s = el("index-status");
  s.textContent = msg;
  s.className = "status-line" + (kind ? " " + kind : "");
}

// ---------------------------------------------------------- pipeline UI ---
function resetPipeline() {
  document.querySelectorAll(".pipe-node").forEach((n) => n.classList.remove("active", "done"));
}

const AGENT_ORDER = ["planner", "retriever", "code_analyzer", "reasoning", "response"];

function setStageActive(agent) {
  document.querySelectorAll(".pipe-node").forEach((n) => {
    if (n.dataset.agent === agent) {
      n.classList.remove("done");
      n.classList.add("active");
    } else if (n.classList.contains("active")) {
      n.classList.remove("active");
      n.classList.add("done");
    }
  });
}

function setAllDone() {
  document.querySelectorAll(".pipe-node").forEach((n) => {
    n.classList.remove("active");
    n.classList.add("done");
  });
}

/**
 * Calls a streaming NDJSON endpoint and lights up each pipeline gauge in
 * real time as the backend genuinely finishes that stage — not a simulated
 * or evenly-spaced animation. Each line of the response body is one JSON
 * event: {"event":"stage","agent":"planner"} while running, and finally
 * {"event":"done","answer":...,"sources":...}.
 * Returns the parsed final event once the stream ends.
 */
async function runPipelineStream(url, body) {
  resetPipeline();
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok || !res.body) {
    let detail = "Request failed";
    try { detail = (await res.json()).detail || detail; } catch {}
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalEvent = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop(); // last (possibly incomplete) line stays in the buffer
    for (const line of lines) {
      if (!line.trim()) continue;
      const evt = JSON.parse(line);
      if (evt.event === "stage") {
        setStageActive(evt.agent);
        // "response" has no separate backend node — it's just the final
        // packaging step — so light it the moment reasoning completes.
        if (evt.agent === "reasoning") setStageActive("response");
      } else if (evt.event === "done") {
        finalEvent = evt;
      }
    }
  }
  if (buffer.trim()) {
    const evt = JSON.parse(buffer);
    if (evt.event === "done") finalEvent = evt;
  }

  setAllDone();
  return finalEvent || {};
}

// ------------------------------------------------------------- projects ---
async function refreshProjects() {
  const res = await fetch(`${API}/projects`);
  const data = await res.json();
  const list = el("project-list");
  list.innerHTML = "";
  if (!data.projects.length) {
    list.innerHTML = `<div class="empty-hint">No projects indexed yet — add one above</div>`;
    return;
  }
  data.projects.forEach((name) => {
    const item = document.createElement("div");
    item.className = "project-item" + (name === activeProject ? " active" : "");
    item.innerHTML = `<span>${escapeHtml(name)}</span><span class="del-btn" title="Remove project">✕</span>`;
    item.querySelector("span:first-child").onclick = () => selectProject(name);
    item.querySelector(".del-btn").onclick = async (e) => {
      e.stopPropagation();
      await fetch(`${API}/projects/${encodeURIComponent(name)}`, { method: "DELETE" });
      if (activeProject === name) selectProject(null);
      refreshProjects();
    };
    list.appendChild(item);
  });
}

function selectProject(name) {
  activeProject = name;
  el("active-project-name").textContent = name || "none selected";
  refreshProjects();
}

// ------------------------------------------------------------- indexing ---
el("clone-btn").onclick = async () => {
  const repo_url = el("repo-url").value.trim();
  const branch = el("repo-branch").value.trim() || "main";
  const project_name = el("repo-name").value.trim() || undefined;
  if (!repo_url) { setStatus("Enter a repository URL first.", "error"); return; }

  setStatus("Cloning & indexing… this can take a minute.");
  try {
    const res = await fetch(`${API}/index/clone`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ repo_url, branch, project_name }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Indexing failed");
    setStatus(`Indexed ${data.files_indexed} files / ${data.chunks_indexed} chunks.`);
    selectProject(data.project_name);
    refreshProjects();
  } catch (e) {
    setStatus(e.message, "error");
  }
};

el("upload-btn").onclick = async () => {
  const project_name = el("upload-name").value.trim();
  const file = el("upload-file").files[0];
  if (!project_name || !file) { setStatus("Provide a project name and a .zip file.", "error"); return; }

  setStatus("Uploading & indexing…");
  try {
    const form = new FormData();
    form.append("project_name", project_name);
    form.append("file", file);
    const res = await fetch(`${API}/index/upload`, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Indexing failed");
    setStatus(`Indexed ${data.files_indexed} files / ${data.chunks_indexed} chunks.`);
    selectProject(data.project_name);
    refreshProjects();
  } catch (e) {
    setStatus(e.message, "error");
  }
};

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const mode = btn.dataset.mode;
    el("clone-form").classList.toggle("hidden", mode !== "clone");
    el("upload-form").classList.toggle("hidden", mode !== "upload");
  };
});

// ------------------------------------------------------------- panels ---
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    el(`panel-${btn.dataset.panel}`).classList.add("active");
    el("ask-bar").style.display = btn.dataset.panel === "ask" ? "flex" : "none";
  };
});

function requireProject() {
  if (!activeProject) {
    alert("Select or index a project first.");
    return false;
  }
  return true;
}

// ------------------------------------------------------------------ ask ---
function appendChat(role, text, sources) {
  const log = el("chat-log");
  const wrap = document.createElement("div");
  wrap.className = "chat-msg " + role;
  wrap.innerHTML = `
    <div class="role">${role === "user" ? "you" : "assistant"}</div>
    <div class="chat-bubble">${renderMarkdown(text)}</div>
    ${sources && sources.length ? `<div class="sources-line">sources: ${sources.map(escapeHtml).join(" · ")}</div>` : ""}
  `;
  log.appendChild(wrap);
  log.scrollTop = log.scrollHeight;
}

async function sendAsk() {
  if (!requireProject()) return;
  const input = el("ask-input");
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  appendChat("user", question);

  const sendBtn = el("ask-send");
  sendBtn.disabled = true;

  try {
    const data = await runPipelineStream(`${API}/ask/stream`, { project_name: activeProject, question });
    appendChat("assistant", data.answer || "", data.sources);
  } catch (e) {
    appendChat("assistant", `Error: ${e.message}`);
  } finally {
    sendBtn.disabled = false;
  }
}
el("ask-send").onclick = sendAsk;
el("ask-input").addEventListener("keydown", (e) => { if (e.key === "Enter") sendAsk(); });

// -------------------------------------------------------------- explain ---
el("explain-btn").onclick = async () => {
  if (!requireProject()) return;
  const symbol = el("explain-symbol").value.trim();
  if (!symbol) return;
  const out = el("explain-result");
  out.innerHTML = "Analyzing…";
  try {
    const data = await runPipelineStream(`${API}/explain/stream`, { project_name: activeProject, symbol });
    out.innerHTML = renderMarkdown(data.answer || "No result.");
  } catch (e) {
    out.innerHTML = `Error: ${escapeHtml(e.message)}`;
  }
};

// -------------------------------------------------------------- usages ---
el("usages-btn").onclick = async () => {
  if (!requireProject()) return;
  const variable = el("usages-var").value.trim();
  if (!variable) return;
  const out = el("usages-result");
  out.innerHTML = "Searching…";
  try {
    const data = await runPipelineStream(`${API}/find-usages/stream`, { project_name: activeProject, variable });
    out.innerHTML = renderMarkdown(data.answer || "No result.");
  } catch (e) {
    out.innerHTML = `Error: ${escapeHtml(e.message)}`;
  }
};

// -------------------------------------------------------------- similar ---
el("similar-btn").onclick = async () => {
  if (!requireProject()) return;
  const code_snippet = el("similar-code").value.trim();
  if (!code_snippet) return;
  const out = el("similar-result");
  out.innerHTML = "Searching…";
  const res = await fetch(`${API}/find-similar`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_name: activeProject, code_snippet, top_k: 5 }),
  });
  const data = await res.json();
  if (!data.matches || !data.matches.length) { out.innerHTML = "No similar code found."; return; }
  out.innerHTML = data.matches.map((m) => `
    <div class="match-card">
      <div class="match-meta">${escapeHtml(m.file_path)}:${m.lines} — similarity ${m.similarity ?? "n/a"}</div>
      <pre><code>${escapeHtml(m.content)}</code></pre>
    </div>
  `).join("");
};

// ----------------------------------------------------------------- docs ---
el("docs-btn").onclick = async () => {
  if (!requireProject()) return;
  const target = el("docs-target").value.trim() || null;
  const out = el("docs-result");
  out.innerHTML = "Generating documentation…";
  const res = await fetch(`${API}/generate-docs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ project_name: activeProject, target }),
  });
  const data = await res.json();
  out.innerHTML = renderMarkdown(data.documentation || data.detail || "No result.");
};

// ----------------------------------------------------------------- init ---
async function checkHealth() {
  try {
    const res = await fetch(`${API}/health`);
    const data = await res.json();
    const line = el("health-line");
    if (data.ollama_reachable) {
      const ok = data.chat_model_available && data.embed_model_available;
      line.textContent = ok ? "Ollama connected" : "Ollama connected — pull required models";
      line.className = "vitals-line" + (ok ? "" : " error");
    } else {
      line.textContent = "Ollama unreachable — start it locally";
      line.className = "vitals-line error";
    }
  } catch {
    el("health-line").textContent = "Backend unreachable";
    el("health-line").className = "vitals-line error";
  }
}

refreshProjects();
checkHealth();