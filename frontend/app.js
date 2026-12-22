/* DynoLM Dashboard Controller */

const state = {
  activeTab: "chat",
  hardware: null,
  config: null,
  engine: null,
  models: [],
  recommendedModels: [],
  recommendedMeta: null,
  recommendedFilter: "all",
  exploreModels: [],
  exploreWarning: null,
  exploreLoading: false,
  exploreQuery: "",
  exploreSort: "trending",
  exploreFitsOnly: true,
  exploreTrustedOnly: false,
  exploreCategory: "all",
  activeModelsTab: "recommended",
  localTotalDiskGb: 0,
  downloads: {},
  quantModalRepo: null,
  quantModalFiles: [],
  activeSnippet: "python",
  currentChatId: null,
  savedChats: [],
  memoryEnabled: true,
  selectedModel: "auto",
  chatMessages: [],
  escalateNextCloud: false,
  isStreaming: false,
  benchmarkingModelId: null,
};

const PROVIDER_LABELS = {
  gemini: "Google Gemini",
  openai: "OpenAI",
  claude: "Anthropic Claude",
  deepseek: "DeepSeek",
};

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(text) {
  return String(text || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdownSafe(text) {
  const raw = String(text || "");
  if (typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
    const html = marked.parse(raw, { breaks: true });
    return DOMPurify.sanitize(html);
  }
  return `<pre style="white-space:pre-wrap;margin:0;border:none;background:transparent;padding:0;">${escapeHtml(raw)}</pre>`;
}

function showToast(message, type = "ok") {
  const container = $("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

function formatBytesGB(bytes) {
  if (!bytes) return "0.00 GB";
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

// ---------------------------------------------------------------------------
// Navigation & Modals
// ---------------------------------------------------------------------------

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabName);
  });
  document.querySelectorAll(".view").forEach((view) => {
    view.classList.toggle("active", view.id === `view-${tabName}`);
  });
  if (tabName === "connect") {
    renderSnippet();
    refreshRoutingHistory();
  }
  if (tabName === "models") {
    refreshLocalModels();
    if (!state.recommendedModels.length) {
      refreshRecommendedModels();
    }
  }
}

function openLicensesModal() {
  const list = $("downloadedModelLicenses");
  const downloaded = state.models.filter((m) => m.downloaded);
  if (!downloaded.length) {
    list.innerHTML = `<p class="muted">No local GGUF models downloaded yet.</p>`;
  } else {
    list.innerHTML = downloaded
      .map(
        (m) =>
          `<div class="hf-file-row"><span><strong>${escapeHtml(m.name)}</strong></span><span class="mono-sm">${escapeHtml(m.license || "See Model Card")}</span></div>`
      )
      .join("");
  }
  $("licensesModal").classList.remove("hidden");
}

// ---------------------------------------------------------------------------
// Hardware, Engine & Config Polling
// ---------------------------------------------------------------------------

async function refreshHardware() {
  try {
    state.hardware = await apiJson("/api/hardware");
    renderHardwareUI();
  } catch (err) {
    $("gpuText").textContent = "Hardware scan failed";
  }
}

function renderHardwareUI() {
  const hw = state.hardware;
  if (!hw) return;
  const gpu = hw.gpu || {};
  const tierLabel = String(hw.tier || "cpu_only").toUpperCase();
  const vramStr = gpu.total_vram_gb ? `${gpu.total_vram_gb} GB VRAM` : "CPU Mode";
  $("gpuText").textContent = `${gpu.name || "Unknown GPU"} • ${vramStr} • Tier: ${tierLabel}`;

  $("hwSummarySubtitle").textContent =
    `Backend: ${String(hw.backend).toUpperCase()} • Usable VRAM: ${hw.usable_vram_gb} GB (reserved ${hw.vram_headroom_gb} GB for Windows DWM) • Recommended Context: ${hw.recommended_ctx}`;

  $("hwMetricsGrid").innerHTML = `
    <div class="hw-stat">
      <div class="hw-stat-label">GPU &amp; Tier</div>
      <div class="hw-stat-value">${escapeHtml(gpu.name || "CPU Only")} (${tierLabel})</div>
    </div>
    <div class="hw-stat">
      <div class="hw-stat-label">VRAM (Usable / Total)</div>
      <div class="hw-stat-value">${hw.usable_vram_gb} / ${gpu.total_vram_gb || 0} GB</div>
    </div>
    <div class="hw-stat">
      <div class="hw-stat-label">CPU</div>
      <div class="hw-stat-value">${hw.cpu.physical_cores}C / ${hw.cpu.logical_cores}T</div>
    </div>
    <div class="hw-stat">
      <div class="hw-stat-label">System RAM</div>
      <div class="hw-stat-value">${hw.ram.available_gb} / ${hw.ram.total_gb} GB free</div>
    </div>
    <div class="hw-stat">
      <div class="hw-stat-label">Models Disk Free</div>
      <div class="hw-stat-value">${hw.disk.free_gb} GB</div>
    </div>
  `;
}

async function refreshEngineStatus() {
  try {
    const data = await apiJson("/api/engine/status");
    state.engine = data;
    renderEngineStatus(data);
  } catch (_err) {
    // Ignore transient poll errors
  }
}

function renderEngineStatus(data) {
  const dot = $("engineDot");
  const txt = $("engineText");
  const pill = $("enginePill");
  const stopBtn = $("stopEngineBtn");

  dot.className = "dot";
  if (data.swapping) {
    dot.classList.add("dot-amber");
    txt.textContent = data.status_message || "Swapping model...";
    pill.title = data.status_message || "Swapping model...";
    stopBtn.disabled = false;
  } else if (data.running) {
    dot.classList.add("dot-green");
    txt.textContent = `Running: ${data.active_model_name || data.active_model_id}`;
    pill.title = data.skip_chat_parsing
      ? `${txt.textContent} (Pure content parser enabled)`
      : txt.textContent;
    stopBtn.disabled = false;
  } else {
    dot.classList.add("dot-muted");
    txt.textContent = "Engine Stopped";
    pill.title = "Engine Stopped";
    stopBtn.disabled = false;
  }

  // Live VRAM bar
  if (data.live_vram && data.live_vram.total_vram_gb > 0) {
    $("vramMeterWrap").classList.remove("hidden");
    const pct = Math.min(100, Math.round((data.live_vram.used_vram_gb / data.live_vram.total_vram_gb) * 100));
    $("vramBarFill").style.width = `${pct}%`;
    $("vramMeterText").textContent = `${data.live_vram.used_vram_gb} / ${data.live_vram.total_vram_gb} GB`;
  } else {
    $("vramMeterWrap").classList.add("hidden");
  }

  // Binary install banner
  const bin = data.binary || {};
  if (!bin.installed || !bin.runnable) {
    $("binaryBanner").classList.remove("hidden");
    if (bin.installed && !bin.runnable) {
      $("binaryBannerMsg").innerHTML = `<code>llama-server.exe</code> failed to execute (${escapeHtml(bin.error || "missing DLLs")}). Reinstall via 1-Click Install.`;
    }
  } else {
    $("binaryBanner").classList.add("hidden");
  }
}

async function installBinary() {
  const btn = $("installBinaryBtn");
  btn.disabled = true;
  btn.textContent = "Installing...";
  $("binaryProgressWrap").classList.remove("hidden");

  try {
    await apiJson("/api/engine/install-binary", { method: "POST" });
    const poll = setInterval(async () => {
      try {
        const prog = await apiJson("/api/engine/install-progress");
        $("binaryProgressBar").style.width = `${prog.percent || 0}%`;
        $("binaryProgressText").textContent = `${prog.percent || 0}% • ${prog.stage || ""}`;
        if (prog.status === "completed") {
          clearInterval(poll);
          btn.disabled = false;
          btn.textContent = "1-Click Install Engine";
          showToast("llama-server.exe installed successfully!");
          await refreshEngineStatus();
        } else if (prog.status === "error") {
          clearInterval(poll);
          btn.disabled = false;
          btn.textContent = "Retry Install";
          showToast(`Binary install failed: ${prog.error}`, "err");
        }
      } catch (_err) {
        clearInterval(poll);
        btn.disabled = false;
      }
    }, 600);
  } catch (err) {
    btn.disabled = false;
    btn.textContent = "1-Click Install Engine";
    showToast(err.message, "err");
  }
}

async function stopEngine() {
  try {
    await apiJson("/api/engine/stop", { method: "POST" });
    showToast("Engine stopped. 100% of VRAM released!");
    await refreshEngineStatus();
  } catch (err) {
    showToast(err.message, "err");
  }
}

async function refreshConfig() {
  state.config = await apiJson("/api/config");
  renderSettingsUI();
  updateSidebarLanes();
}

function updateSidebarLanes() {
  const cfg = state.config;
  if (!cfg) return;
  const findName = (id) => {
    if (!id) return "Unassigned";
    const m = state.models.find((x) => x.id === id);
    return m ? m.name.replace(" (Q4_K_M)", "").replace(" Instruct", "") : id;
  };
  $("sidebarFastModel").textContent = findName(cfg.fast_model_id);
  $("sidebarHeavyModel").textContent = findName(cfg.heavy_model_id);

  if (cfg.cloud_overflow_enabled && cfg.has_api_keys?.[cfg.active_cloud_provider]) {
    $("sidebarCloudModel").textContent = cfg.cloud_models?.[cfg.active_cloud_provider] || cfg.active_cloud_provider;
  } else if (cfg.has_api_keys?.[cfg.active_cloud_provider]) {
    $("sidebarCloudModel").textContent = `Manual (${cfg.active_cloud_provider})`;
  } else {
    $("sidebarCloudModel").textContent = "Disabled";
  }

  $("quickRoutingMode").value = cfg.routing_mode || "auto_rules";
  const port = cfg.server_port || 8080;
  $("baseUrlValue").textContent = `http://127.0.0.1:${port}/v1`;
  populateChatModelSelector();
}

function populateChatModelSelector() {
  const select = $("chatModelSelect");
  if (!select) return;
  const previous = state.selectedModel || select.value || "auto";
  const cfg = state.config || {};

  let html = `
    <option value="auto">⚡ Auto (Smart Router)</option>
    <option value="local-fast">⚡ Fast Local Lane</option>
    <option value="local-heavy">🧠 Heavy Local Lane</option>
  `;

  const downloaded = (state.models || []).filter((m) => m.downloaded);
  if (downloaded.length) {
    html += `<optgroup label="Downloaded Local Models">`;
    downloaded.forEach((m) => {
      html += `<option value="${escapeHtml(m.id)}">${escapeHtml(m.name)}</option>`;
    });
    html += `</optgroup>`;
  }

  html += `<optgroup label="Cloud BYOK Providers">`;
  ["gemini", "openai", "claude", "deepseek"].forEach((p) => {
    const hasKey = cfg.has_api_keys?.[p];
    const modelName = cfg.cloud_models?.[p] || p;
    const status = hasKey ? modelName : "no key";
    html += `<option value="cloud-${p}">☁️ ${escapeHtml(PROVIDER_LABELS[p])} (${escapeHtml(status)})</option>`;
  });
  html += `</optgroup>`;

  select.innerHTML = html;
  const optionExists = Array.from(select.options).some((opt) => opt.value === previous);
  select.value = optionExists ? previous : "auto";
  state.selectedModel = select.value;
}

function updateMemoryChipUI() {
  const chip = $("memoryToggleChip");
  if (!chip) return;
  chip.classList.toggle("active", state.memoryEnabled);
  chip.textContent = state.memoryEnabled ? "🧠 Memory: ON" : "🧠 Memory: OFF";
}

// ---------------------------------------------------------------------------
// Saved Chat History
// ---------------------------------------------------------------------------

async function refreshSavedChats() {
  try {
    const data = await apiJson("/api/chats");
    state.savedChats = data.chats || [];
    renderSavedChatsList();
  } catch (_err) {}
}

function renderSavedChatsList() {
  const listEl = $("savedChatsList");
  if (!listEl) return;
  if (!state.savedChats.length) {
    listEl.innerHTML = `<div class="saved-chats-empty">No saved chats yet</div>`;
    return;
  }
  listEl.innerHTML = state.savedChats
    .map(
      (c) => `
      <div class="saved-chat-item ${c.id === state.currentChatId ? "active" : ""}" onclick="openSavedChat('${escapeHtml(c.id)}')" title="${escapeHtml(c.title)}">
        <span class="saved-chat-title">${escapeHtml(c.title)}</span>
        <button class="saved-chat-del" type="button" title="Delete chat" onclick="deleteSavedChat(event, '${escapeHtml(c.id)}')">&times;</button>
      </div>
    `
    )
    .join("");
}

function startNewChat() {
  if (state.isStreaming) return;
  state.currentChatId = null;
  state.chatMessages = [];
  $("chatMessages").querySelectorAll(".msg-row").forEach((el) => el.remove());
  $("chatEmptyState").classList.remove("hidden");
  renderSavedChatsList();
  $("chatInput").focus();
}

window.openSavedChat = async (chatId) => {
  if (state.isStreaming) return;
  try {
    const data = await apiJson(`/api/chats/${encodeURIComponent(chatId)}`);
    const chat = data.chat;
    state.currentChatId = chat.id;
    state.memoryEnabled = chat.memory_enabled !== false;
    state.selectedModel = chat.selected_model || "auto";
    state.chatMessages = Array.isArray(chat.messages) ? chat.messages : [];

    updateMemoryChipUI();
    populateChatModelSelector();

    const container = $("chatMessages");
    container.querySelectorAll(".msg-row").forEach((el) => el.remove());
    if (!state.chatMessages.length) {
      $("chatEmptyState").classList.remove("hidden");
    } else {
      $("chatEmptyState").classList.add("hidden");
      state.chatMessages.forEach((msg) => {
        if (msg.role === "user") {
          appendMessageElement("user", msg.content);
        } else {
          const row = appendMessageElement("assistant");
          const thinkEl = row.querySelector(".thinking-block");
          const mdBody = row.querySelector(".markdown-body");
          const metaFooter = row.querySelector(".msg-meta-footer");

          const extracted = splitThinkTags(msg.content || "");
          const reasoningText = msg.reasoning || extracted.reasoning;
          const answerText = msg.reasoning ? msg.content : extracted.answer;

          if (reasoningText) {
            const durLabel = msg.thinking_duration
              ? `Thought for ${Number(msg.thinking_duration).toFixed(1)}s`
              : "View reasoning";
            updateThinkingBlockUI(thinkEl, reasoningText, durLabel, false, false);
          }
          mdBody.innerHTML = renderMarkdownSafe(answerText);
          enhanceCodeBlocks(mdBody);
          if (msg.meta) {
            renderMetaFooter(metaFooter, msg.meta);
          }
        }
      });
    }
    switchTab("chat");
    renderSavedChatsList();
  } catch (err) {
    showToast(err.message, "err");
  }
};

window.deleteSavedChat = async (event, chatId) => {
  event.stopPropagation();
  try {
    await apiJson(`/api/chats/${encodeURIComponent(chatId)}`, { method: "DELETE" });
    if (state.currentChatId === chatId) {
      startNewChat();
    }
    await refreshSavedChats();
    showToast("Chat deleted");
  } catch (err) {
    showToast(err.message, "err");
  }
};

async function persistCurrentChat() {
  if (!state.chatMessages.length) return;
  const firstUser = state.chatMessages.find((m) => m.role === "user");
  const title = firstUser
    ? firstUser.content.replace(/\s+/g, " ").trim().slice(0, 44) || "New Chat"
    : "New Chat";

  const payload = {
    title,
    memory_enabled: state.memoryEnabled,
    selected_model: state.selectedModel,
    messages: state.chatMessages,
  };

  try {
    if (!state.currentChatId) {
      const res = await apiJson("/api/chats", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.currentChatId = res.chat.id;
    } else {
      await apiJson(`/api/chats/${encodeURIComponent(state.currentChatId)}`, {
        method: "PUT",
        body: JSON.stringify(payload),
      });
    }
    await refreshSavedChats();
  } catch (_err) {}
}

// ---------------------------------------------------------------------------
// View 1: Chat & SSE Streaming
// ---------------------------------------------------------------------------

function appendMessageElement(role, initialText = "") {
  $("chatEmptyState").classList.add("hidden");
  const container = $("chatMessages");

  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";

  if (role === "user") {
    bubble.textContent = initialText;
  } else {
    bubble.innerHTML = `
      <div class="msg-status-banner hidden"></div>
      <details class="thinking-block hidden">
        <summary>
          <span class="thinking-chevron">▶</span>
          <span class="thinking-pulse hidden"></span>
          <span class="thinking-label">View reasoning</span>
        </summary>
        <div class="thinking-content"></div>
      </details>
      <div class="markdown-body"></div>
      <div class="msg-meta-footer hidden"></div>
    `;
  }

  row.appendChild(bubble);
  container.appendChild(row);
  container.scrollTop = container.scrollHeight;
  return row;
}

function enhanceCodeBlocks(containerEl) {
  containerEl.querySelectorAll("pre").forEach((pre) => {
    const code = pre.querySelector("code");
    if (code && typeof hljs !== "undefined") {
      hljs.highlightElement(code);
    }
    if (!pre.querySelector(".code-copy-btn")) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "code-copy-btn";
      btn.textContent = "Copy";
      btn.onclick = () => {
        navigator.clipboard.writeText(code ? code.textContent : pre.textContent);
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = "Copy"), 1500);
      };
      pre.appendChild(btn);
    }
  });
}

function renderMetaFooter(footerEl, meta) {
  if (!meta) return;
  const lane = meta.lane || "fast_local";
  const laneLabel =
    lane === "fast_local"
      ? "⚡ Fast Local"
      : lane === "heavy_local"
      ? "🧠 Heavy Local"
      : `☁️ Cloud (${meta.provider || "api"})`;
  const speed = meta.tokens_per_sec ? `${meta.tokens_per_sec} tok/s` : "";
  const ttft = meta.ttft_ms ? `TTFT ${Math.round(meta.ttft_ms)}ms` : "";
  const cost =
    meta.estimated_cost_usd && meta.estimated_cost_usd > 0
      ? `~$${meta.estimated_cost_usd.toFixed(5)}`
      : "$0.00";

  footerEl.innerHTML = `
    <span class="lane-pill lane-${escapeHtml(lane)}">${escapeHtml(laneLabel)} • ${escapeHtml(meta.model_name || meta.model || "")}</span>
    ${meta.reason ? `<span title="Routing Reason">${escapeHtml(meta.reason)}</span>` : ""}
    ${speed ? `<span>• ${escapeHtml(speed)}</span>` : ""}
    ${ttft ? `<span>• ${escapeHtml(ttft)}</span>` : ""}
    <span>• ${escapeHtml(cost)}</span>
  `;
  footerEl.classList.remove("hidden");
}

function stripThinkTags(text) {
  return String(text || "")
    .replace(/<think>[\s\S]*?<\/think>/gi, "")
    .replace(/<\/?think>/gi, "")
    .trim();
}

function splitThinkTags(text) {
  const raw = String(text || "");
  const reasons = [];
  const answer = raw
    .replace(/<think>([\s\S]*?)<\/think>/gi, (_m, inner) => {
      if (inner && inner.trim()) reasons.push(inner.trim());
      return "";
    })
    .trim();
  return { reasoning: reasons.join("\n\n"), answer };
}

function updateThinkingBlockUI(thinkEl, reasoningText, label, isStreamingThink, shouldOpen) {
  if (!thinkEl || !reasoningText) return;
  thinkEl.classList.remove("hidden");
  const labelEl = thinkEl.querySelector(".thinking-label");
  const pulseEl = thinkEl.querySelector(".thinking-pulse");
  const contentEl = thinkEl.querySelector(".thinking-content");
  if (labelEl) labelEl.textContent = label;
  if (pulseEl) pulseEl.classList.toggle("hidden", !isStreamingThink);
  if (contentEl) {
    contentEl.textContent = reasoningText;
    if (isStreamingThink) {
      contentEl.scrollTop = contentEl.scrollHeight;
    }
  }
  if (typeof shouldOpen === "boolean") {
    thinkEl.open = shouldOpen;
  }
}

function createThinkStreamParser() {
  let inThink = false;
  let pending = "";
  let reasoning = "";
  let answer = "";

  function longestTagPrefix(str, tag) {
    const lower = str.toLowerCase();
    for (let len = Math.min(str.length, tag.length - 1); len >= 1; len--) {
      if (lower.endsWith(tag.slice(0, len))) {
        return len;
      }
    }
    return 0;
  }

  return {
    pushReasoning(chunk) {
      if (chunk) reasoning += chunk;
    },
    pushContent(chunk) {
      if (!chunk) return;
      pending += chunk;
      while (pending.length > 0) {
        const lower = pending.toLowerCase();
        if (!inThink) {
          const openIdx = lower.indexOf("<think>");
          if (openIdx !== -1) {
            answer += pending.slice(0, openIdx);
            pending = pending.slice(openIdx + 7);
            inThink = true;
            continue;
          }
          const prefixLen = longestTagPrefix(pending, "<think>");
          answer += pending.slice(0, pending.length - prefixLen);
          pending = pending.slice(pending.length - prefixLen);
          break;
        } else {
          const closeIdx = lower.indexOf("</think>");
          if (closeIdx !== -1) {
            reasoning += pending.slice(0, closeIdx);
            pending = pending.slice(closeIdx + 8);
            inThink = false;
            continue;
          }
          const prefixLen = longestTagPrefix(pending, "</think>");
          reasoning += pending.slice(0, pending.length - prefixLen);
          pending = pending.slice(pending.length - prefixLen);
          break;
        }
      }
    },
    flush() {
      if (pending) {
        if (inThink) reasoning += pending;
        else answer += pending;
        pending = "";
      }
      return {
        reasoning: reasoning.trim(),
        answer: answer.trim(),
        isThinkingActive: inThink && !answer.trim(),
      };
    },
    snapshot() {
      return {
        reasoning: reasoning.trim(),
        answer: answer.trim(),
        isThinkingActive: inThink || (reasoning.length > 0 && answer.length === 0),
      };
    },
  };
}

async function sendChatMessage(promptText) {
  const text = promptText.trim();
  if (!text || state.isStreaming) return;

  state.isStreaming = true;
  $("sendChatBtn").disabled = true;
  $("chatInput").value = "";

  state.chatMessages.push({ role: "user", content: text });
  appendMessageElement("user", text);
  await persistCurrentChat();

  const assistantRow = appendMessageElement("assistant");
  const statusBanner = assistantRow.querySelector(".msg-status-banner");
  const thinkEl = assistantRow.querySelector(".thinking-block");
  const mdBody = assistantRow.querySelector(".markdown-body");
  const metaFooter = assistantRow.querySelector(".msg-meta-footer");
  mdBody.innerHTML = `<span class="muted">Thinking...</span>`;

  let userToggledThinking = false;
  let autoCollapsedThinking = false;
  thinkEl.addEventListener("toggle", () => {
    userToggledThinking = true;
  });

  const forceCloud = state.escalateNextCloud;
  if (state.escalateNextCloud) {
    state.escalateNextCloud = false;
    $("escalateCloudChip").classList.remove("active");
  }

  const thinkParser = createThinkStreamParser();
  let thinkingStartedAt = null;
  let thinkingDurationSec = null;
  let initialMeta = {
    lane: "fast_local",
    model_name: "",
    reason: "",
  };
  let finalMeta = null;

  const outgoingMessages = state.memoryEnabled
    ? state.chatMessages.map((m) => ({
        role: m.role,
        content: m.role === "assistant" ? stripThinkTags(m.content) : m.content,
      }))
    : [{ role: "user", content: text }];

  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-DynoLM-Client": "dashboard",
      },
      body: JSON.stringify({
        model: state.selectedModel || "auto",
        messages: outgoingMessages,
        stream: true,
        force_cloud: forceCloud,
      }),
    });

    if (!resp.ok) {
      const errData = await resp.json().catch(() => ({}));
      throw new Error(errData.detail || `HTTP ${resp.status}`);
    }

    initialMeta = {
      lane: resp.headers.get("X-Router-Lane") || "fast_local",
      provider: resp.headers.get("X-Router-Provider") || "local",
      model_name: resp.headers.get("X-Router-Model") || "",
      reason: resp.headers.get("X-Router-Reason") || "",
    };
    renderMetaFooter(metaFooter, initialMeta);

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let currentEvent = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const rawLine of lines) {
        const line = rawLine.trimEnd();
        if (!line) {
          currentEvent = "";
          continue;
        }
        if (line.startsWith(":")) continue;
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
          continue;
        }
        if (!line.startsWith("data:")) continue;
        const payloadStr = line.slice(5).trim();
        if (payloadStr === "[DONE]") continue;

        let parsed;
        try {
          parsed = JSON.parse(payloadStr);
        } catch (_e) {
          continue;
        }

        if (currentEvent === "router_status" || parsed.type === "router_status") {
          statusBanner.textContent = `⏳ ${parsed.message || "Swapping local model..."}`;
          statusBanner.classList.remove("hidden");
          continue;
        }

        if (parsed.error) {
          throw new Error(parsed.error.message || "Streaming error");
        }

        if (parsed.x_router_meta) {
          finalMeta = parsed.x_router_meta;
          renderMetaFooter(metaFooter, parsed.x_router_meta);
        }

        const delta = parsed.choices?.[0]?.delta || {};
        const deltaReasoning = delta.reasoning_content || "";
        const deltaContent = delta.content || "";

        if (deltaReasoning || deltaContent) {
          statusBanner.classList.add("hidden");
          if (deltaReasoning) thinkParser.pushReasoning(deltaReasoning);
          if (deltaContent) thinkParser.pushContent(deltaContent);

          const snap = thinkParser.snapshot();
          if (snap.reasoning) {
            if (thinkingStartedAt === null) {
              thinkingStartedAt = performance.now();
            }
            const elapsedSec = Math.max(0.1, (performance.now() - thinkingStartedAt) / 1000);
            if (!snap.answer) {
              updateThinkingBlockUI(
                thinkEl,
                snap.reasoning,
                `Thinking... (${elapsedSec.toFixed(1)}s)`,
                true,
                userToggledThinking ? undefined : true
              );
            } else {
              if (thinkingDurationSec === null) {
                thinkingDurationSec = Number(elapsedSec.toFixed(1));
              }
              const shouldCollapse = !autoCollapsedThinking && !userToggledThinking;
              if (shouldCollapse) autoCollapsedThinking = true;
              updateThinkingBlockUI(
                thinkEl,
                snap.reasoning,
                `Thought for ${thinkingDurationSec.toFixed(1)}s`,
                false,
                shouldCollapse ? false : undefined
              );
            }
          }

          if (snap.answer) {
            mdBody.innerHTML = renderMarkdownSafe(snap.answer);
          } else if (snap.reasoning) {
            mdBody.innerHTML = `<span class="muted">Formulating answer...</span>`;
          }
          $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
        }
      }
    }

    const doneState = thinkParser.flush();
    if (doneState.reasoning) {
      if (thinkingDurationSec === null) {
        thinkingDurationSec =
          thinkingStartedAt !== null
            ? Number(Math.max(0.1, (performance.now() - thinkingStartedAt) / 1000).toFixed(1))
            : null;
      }
      const label = thinkingDurationSec
        ? `Thought for ${thinkingDurationSec.toFixed(1)}s`
        : "View reasoning";
      const shouldCollapse = !userToggledThinking ? false : undefined;
      updateThinkingBlockUI(thinkEl, doneState.reasoning, label, false, shouldCollapse);
    }

    const finalContent = doneState.answer || (doneState.reasoning ? "" : "");
    if (finalContent || doneState.reasoning) {
      mdBody.innerHTML = finalContent
        ? renderMarkdownSafe(finalContent)
        : `<span class="muted">(Reasoning completed above)</span>`;
      enhanceCodeBlocks(mdBody);
      const savedMsg = {
        role: "assistant",
        content: finalContent || "",
        meta: finalMeta || initialMeta,
      };
      if (doneState.reasoning) {
        savedMsg.reasoning = doneState.reasoning;
      }
      if (thinkingDurationSec !== null) {
        savedMsg.thinking_duration = thinkingDurationSec;
      }
      state.chatMessages.push(savedMsg);
      await persistCurrentChat();
    } else {
      mdBody.innerHTML = `<span class="muted">(Empty response)</span>`;
    }
    refreshEngineStatus();
  } catch (err) {
    statusBanner.classList.add("hidden");
    mdBody.innerHTML = `<span style="color:var(--crimson)">Error: ${escapeHtml(err.message)}</span>`;
    showToast(err.message, "err");
  } finally {
    state.isStreaming = false;
    $("sendChatBtn").disabled = false;
    $("chatInput").focus();
  }
}

// ---------------------------------------------------------------------------
// View 2: Models & Benchmark (3-Tab Hub + Quantization Picker Modal)
// ---------------------------------------------------------------------------

function compatBadgeClass(compat) {
  if (compat === "Optimal") return "badge-optimal";
  if (compat === "Fits") return "badge-fits";
  if (compat === "Tight") return "badge-tight";
  return "badge-too-large";
}

function formatCompactCount(num) {
  const n = Number(num || 0);
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function formatTimeAgo(unixSeconds) {
  if (!unixSeconds) return "";
  const mins = Math.max(0, Math.round((Date.now() / 1000 - unixSeconds) / 60));
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.round(mins / 60);
  return `${hrs}h ago`;
}

function switchModelsSubtab(subtab) {
  state.activeModelsTab = subtab;
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.modelsTab === subtab);
  });
  $("modelsPaneRecommended").classList.toggle("hidden", subtab !== "recommended");
  $("modelsPaneExplore").classList.toggle("hidden", subtab !== "explore");
  $("modelsPaneLocal").classList.toggle("hidden", subtab !== "local");

  if (subtab === "explore" && !state.exploreModels.length && !state.exploreLoading) {
    searchExploreModels();
  }
  if (subtab === "local") {
    refreshLocalModels();
  }
}

async function refreshModels() {
  await refreshLocalModels();
}

async function refreshLocalModels() {
  try {
    const data = await apiJson("/api/models/local");
    state.models = data.models || [];
    state.localTotalDiskGb = data.total_disk_gb || 0;
    state.downloads = data.downloads || {};
    $("localCountBadge").textContent = String(state.models.length);
    $("localStorageSummary").textContent = `${state.models.length} model(s) • ${state.localTotalDiskGb} GB on disk`;
    renderLocalModelsGrid();
    renderActiveDownloads();
    updateSidebarLanes();
    pollActiveDownloadsIfNeeded();
  } catch (err) {
    showToast(err.message, "err");
  }
}

async function refreshRecommendedModels(forceRefresh = false) {
  const grid = $("recommendedGrid");
  if (!state.recommendedModels.length || forceRefresh) {
    grid.innerHTML = `<div class="skeleton-card"></div><div class="skeleton-card"></div><div class="skeleton-card"></div>`;
  }
  try {
    const data = await apiJson(`/api/models/recommended?force_refresh=${forceRefresh ? "true" : "false"}`);
    state.recommendedModels = data.models || [];
    state.recommendedMeta = data;
    $("recCountBadge").textContent = String(state.recommendedModels.length);

    const badge = $("recFreshnessBadge");
    if (data.source === "huggingface" || data.source === "cache") {
      const ago = formatTimeAgo(data.fetched_at);
      badge.textContent = `Live from Hugging Face • Updated ${ago || "just now"}`;
    } else {
      badge.textContent = "Offline Curated Fallback";
    }

    const warn = $("recWarningBanner");
    if (data.warning) {
      warn.textContent = data.warning;
      warn.classList.remove("hidden");
    } else {
      warn.classList.add("hidden");
    }
    renderRecommendedGrid();
  } catch (err) {
    grid.innerHTML = `<div class="card"><p style="color:var(--crimson)">Failed to load recommended models: ${escapeHtml(err.message)}</p></div>`;
  }
}

function getActiveDownloadForRepo(repoId) {
  const entries = Object.values(state.downloads || {});
  return entries.find((d) => {
    if (d.status !== "downloading") return false;
    const m = state.models.find((x) => x.id === d.model_id);
    if (m && String(m.hf_repo || "").toLowerCase() === String(repoId || "").toLowerCase()) {
      return true;
    }
    const slug = String(repoId || "").split("/").pop().toLowerCase().replace(/[^a-z0-9]+/g, "-");
    return String(d.model_id || "").includes(slug.slice(0, 14));
  });
}

function renderDiscoveryCard(m, mode = "recommended") {
  const activeDl = getActiveDownloadForRepo(m.repo_id);
  const isInstalled = m.downloaded || (m.local_model_ids && m.local_model_ids.length > 0);
  const cats = (m.categories || []).map(
    (c) => `<span class="badge badge-cat">${escapeHtml(c)}</span>`
  ).join("");
  const roleBadge =
    mode === "recommended"
      ? `<span class="badge badge-lane">${m.recommended_role === "fast" ? "⚡ Fast Pick" : "🧠 Heavy Pick"}</span>`
      : "";

  let actionArea = "";
  if (activeDl) {
    actionArea = `
      <div class="progress-inline" style="width:100%">
        <div class="progress-track" style="flex:1">
          <div class="progress-fill" style="width:${activeDl.percent || 0}%"></div>
        </div>
        <span class="mono-sm">${activeDl.percent || 0}% (${activeDl.speed_mbps || 0} MB/s)</span>
        <button class="btn btn-danger btn-sm" onclick="cancelDownload('${escapeHtml(activeDl.model_id)}')">Cancel</button>
      </div>
    `;
  } else if (mode === "recommended") {
    actionArea = `
      ${
        isInstalled
          ? `<span class="badge badge-optimal">✓ Installed</span>
             <button class="btn btn-secondary btn-sm" onclick="switchModelsSubtab('local')">Manage in My Models</button>`
          : `<button class="btn btn-primary btn-sm" onclick="oneClickDownloadRepo('${escapeHtml(m.repo_id)}', '${escapeHtml(m.recommended_role || "auto")}', '${escapeHtml(m.license || "")}')">1-Click Download (~${m.est_q4_size_gb || m.size_gb || "?"} GB)</button>`
      }
      <button class="btn btn-ghost btn-sm" onclick="openQuantModal('${escapeHtml(m.repo_id)}')">Choose Quant...</button>
    `;
  } else {
    actionArea = `
      ${isInstalled ? `<span class="badge badge-optimal">✓ Installed</span>` : ""}
      <button class="btn btn-primary btn-sm" onclick="openQuantModal('${escapeHtml(m.repo_id)}')">Inspect &amp; Download</button>
    `;
  }

  return `
    <div class="model-card">
      <div class="model-card-top">
        <div>
          <div class="model-title">${escapeHtml(m.name)}</div>
          <div class="mono-sm">${escapeHtml(m.repo_id)}</div>
        </div>
        <span class="badge ${compatBadgeClass(m.compatibility)}">${escapeHtml(m.compatibility)}</span>
      </div>
      <div class="model-badges-row">
        ${m.trusted ? `<span class="badge badge-trusted">✓ Trusted</span>` : ""}
        ${m.params_b ? `<span class="badge badge-cat">${m.params_b}B</span>` : ""}
        ${roleBadge}
        ${cats}
      </div>
      <div class="model-specs">
        <span>Est Q4: ~${m.est_q4_size_gb || m.size_gb || "?"} GB</span>
        ${m.downloads ? `<span>⬇ ${formatCompactCount(m.downloads)}</span>` : ""}
        ${m.likes ? `<span>♥ ${formatCompactCount(m.likes)}</span>` : ""}
        <span>${escapeHtml(m.license || "")}</span>
      </div>
      <div class="model-actions">${actionArea}</div>
    </div>
  `;
}

function renderRecommendedGrid() {
  const grid = $("recommendedGrid");
  let list = state.recommendedModels || [];
  const f = state.recommendedFilter;
  if (f === "fast" || f === "heavy") {
    list = list.filter((m) => m.recommended_role === f);
  } else if (f === "coding" || f === "reasoning") {
    list = list.filter((m) => (m.categories || []).includes(f));
  }

  if (!list.length) {
    grid.innerHTML = `<div class="card"><p class="muted">No recommended models match this filter for your hardware tier.</p></div>`;
    return;
  }
  grid.innerHTML = list.map((m) => renderDiscoveryCard(m, "recommended")).join("");
}

let exploreDebounceTimer = null;
function scheduleExploreSearch() {
  clearTimeout(exploreDebounceTimer);
  exploreDebounceTimer = setTimeout(() => {
    searchExploreModels();
  }, 400);
}

async function searchExploreModels() {
  const grid = $("exploreGrid");
  const warn = $("exploreWarningBanner");
  state.exploreLoading = true;
  grid.innerHTML = `<div class="skeleton-card"></div><div class="skeleton-card"></div><div class="skeleton-card"></div>`;

  const params = new URLSearchParams({
    q: state.exploreQuery,
    sort: state.exploreSort,
    fits_only: state.exploreFitsOnly ? "true" : "false",
    trusted_only: state.exploreTrustedOnly ? "true" : "false",
    category: state.exploreCategory,
    limit: "24",
  });

  try {
    const data = await apiJson(`/api/models/explore?${params.toString()}`);
    state.exploreModels = data.models || [];
    state.exploreWarning = data.warning;
    $("exploreCountBadge").textContent = String(state.exploreModels.length);

    if (data.warning) {
      warn.textContent = data.warning;
      warn.classList.remove("hidden");
    } else {
      warn.classList.add("hidden");
    }
    renderExploreGrid();
  } catch (err) {
    warn.textContent = `Search failed: ${err.message}`;
    warn.classList.remove("hidden");
    grid.innerHTML = `<div class="card"><p class="muted">Unable to reach Hugging Face right now.</p></div>`;
  } finally {
    state.exploreLoading = false;
  }
}

function renderExploreGrid() {
  const grid = $("exploreGrid");
  const list = state.exploreModels || [];
  if (!list.length) {
    grid.innerHTML = `
      <div class="card">
        <p class="muted">
          No models matched your search &amp; filters.
          ${state.exploreFitsOnly ? "Try toggling off <strong>Fits My GPU Only</strong> if you are searching for larger models (e.g. 14B–70B)." : ""}
        </p>
      </div>
    `;
    return;
  }
  grid.innerHTML = list.map((m) => renderDiscoveryCard(m, "explore")).join("");
}

function renderActiveDownloads() {
  const wrap = $("activeDownloadsSection");
  const active = Object.values(state.downloads || {}).filter((d) => d.status === "downloading");
  if (!active.length) {
    wrap.classList.add("hidden");
    wrap.innerHTML = "";
    return;
  }
  wrap.classList.remove("hidden");
  wrap.innerHTML = active
    .map(
      (dl) => `
      <div class="download-banner-card">
        <div style="flex:1;min-width:0">
          <div class="mono-sm" style="color:var(--text)">Downloading: ${escapeHtml(dl.filename || dl.model_id)}</div>
          <div class="progress-inline">
            <div class="progress-track" style="flex:1">
              <div class="progress-fill" style="width:${dl.percent || 0}%"></div>
            </div>
            <span class="mono-sm">${dl.percent || 0}% (${dl.speed_mbps || 0} MB/s)</span>
          </div>
        </div>
        <button class="btn btn-danger btn-sm" onclick="cancelDownload('${escapeHtml(dl.model_id)}')">Cancel</button>
      </div>
    `
    )
    .join("");
}

function renderLocalModelsGrid() {
  const grid = $("localModelsGrid");
  const list = state.models || [];
  if (!list.length) {
    grid.innerHTML = `<div class="card"><p class="muted">No local GGUF models downloaded yet. Use <strong>Recommended for My PC</strong> or <strong>Explore All Models</strong> to download one.</p></div>`;
    return;
  }

  grid.innerHTML = list
    .map((m) => {
      const bench = m.benchmark;
      const isBenchRunning = state.benchmarkingModelId === m.id;
      const benchSection = bench
        ? `
          <div class="benchmark-box">
            <div><strong>${bench.gen_tok_s} tok/s</strong> • TTFT ${bench.ttft_ms}ms • <span style="color:var(--emerald)">${escapeHtml(bench.rating)}</span></div>
            <div class="mono-sm">${escapeHtml(bench.gpu_offload_label || "")}</div>
          </div>
        `
        : "";

      return `
        <div class="model-card">
          <div class="model-card-top">
            <div>
              <div class="model-title">${escapeHtml(m.name)}</div>
              <div class="mono-sm">${escapeHtml(m.local_filename || "")}</div>
              <div class="model-specs">
                <span>${m.actual_size_gb || m.size_gb} GB</span>
                <span>Min VRAM: ${m.min_vram_gb} GB</span>
                <span>${escapeHtml(m.license || "")}</span>
              </div>
            </div>
            <span class="badge ${compatBadgeClass(m.compatibility)}">${escapeHtml(m.compatibility)}</span>
          </div>
          ${benchSection}
          <div class="model-actions">
            <button class="btn btn-secondary btn-sm ${m.is_fast_assigned ? "role-btn-active" : ""}" onclick="assignModelRole('${m.id}', 'fast')">
              ${m.is_fast_assigned ? "✓ Fast Lane" : "⚡ Set as Fast"}
            </button>
            <button class="btn btn-secondary btn-sm ${m.is_heavy_assigned ? "role-btn-active" : ""}" onclick="assignModelRole('${m.id}', 'heavy')">
              ${m.is_heavy_assigned ? "✓ Heavy Lane" : "🧠 Set as Heavy"}
            </button>
            <button class="btn btn-primary btn-sm" onclick="runModelBenchmark('${m.id}')" ${isBenchRunning ? "disabled" : ""}>
              ${isBenchRunning ? "Benchmarking..." : "🏁 Benchmark (15s)"}
            </button>
            <button class="btn btn-ghost btn-sm" onclick="deleteModel('${m.id}')">🗑 Delete</button>
          </div>
        </div>
      `;
    })
    .join("");
}

let downloadPollTimer = null;
function pollActiveDownloadsIfNeeded() {
  const anyActive = Object.values(state.downloads || {}).some((d) => d.status === "downloading");
  if (anyActive && !downloadPollTimer) {
    downloadPollTimer = setInterval(async () => {
      const dlData = await apiJson("/api/models/downloads").catch(() => null);
      if (!dlData) return;
      const prevActiveIds = new Set(
        Object.values(state.downloads || {})
          .filter((d) => d.status === "downloading")
          .map((d) => d.model_id)
      );
      state.downloads = dlData.downloads || {};
      const stillActive = Object.values(state.downloads).some((d) => d.status === "downloading");
      const justFinished = Object.values(state.downloads).some(
        (d) => prevActiveIds.has(d.model_id) && d.status === "completed"
      );

      renderActiveDownloads();
      if (state.activeModelsTab === "recommended") renderRecommendedGrid();
      if (state.activeModelsTab === "explore") renderExploreGrid();
      if (!$("quantModal").classList.contains("hidden")) renderQuantModalFiles();

      if (justFinished || !stillActive) {
        clearInterval(downloadPollTimer);
        downloadPollTimer = null;
        await refreshLocalModels();
        if (justFinished) {
          showToast("Model download completed!");
          refreshRecommendedModels(false);
        }
      }
    }, 800);
  }
}

window.switchModelsSubtab = switchModelsSubtab;

window.oneClickDownloadRepo = async (repoId, role = "auto", license = "") => {
  try {
    showToast(`Resolving best quantization for ${repoId}...`);
    const res = await apiJson("/api/models/hf/download", {
      method: "POST",
      body: JSON.stringify({ repo_id: repoId, filename: null, role, license }),
    });
    showToast(`Started downloading ${res.filename}`);
    await refreshLocalModels();
    renderRecommendedGrid();
  } catch (err) {
    showToast(err.message, "err");
  }
};

window.openQuantModal = async (repoId) => {
  state.quantModalRepo = repoId;
  state.quantModalFiles = [];
  $("quantModalTitle").textContent = repoId.split("/").pop() || repoId;
  const link = $("quantModalRepoLink");
  link.textContent = repoId;
  link.href = `https://huggingface.co/${repoId}`;
  $("quantModalBody").innerHTML = `<p class="muted">Fetching GGUF files and exact sizes from Hugging Face...</p>`;
  $("quantModal").classList.remove("hidden");

  try {
    const data = await apiJson("/api/models/hf/inspect", {
      method: "POST",
      body: JSON.stringify({ repo_id: repoId }),
    });
    state.quantModalFiles = data.files || [];
    if (data.has_split_only && !state.quantModalFiles.length) {
      $("quantModalBody").innerHTML = `<p class="muted">This repository only contains multi-part split GGUF shards, which are not supported for 1-click download.</p>`;
      return;
    }
    if (!state.quantModalFiles.length) {
      $("quantModalBody").innerHTML = `<p class="muted">No single-file .gguf files found in this repository.</p>`;
      return;
    }
    renderQuantModalFiles();
  } catch (err) {
    $("quantModalBody").innerHTML = `<p style="color:var(--crimson)">${escapeHtml(err.message)}</p>`;
  }
};

function renderQuantModalFiles() {
  const body = $("quantModalBody");
  const files = state.quantModalFiles || [];
  if (!files.length) return;
  body.innerHTML = `<div class="quant-list">` + files.map((f) => {
    const activeDl = Object.values(state.downloads || {}).find(
      (d) => d.status === "downloading" && String(d.filename || "").toLowerCase() === f.basename.toLowerCase()
    );
    const isInstalled = f.already_downloaded || state.models.some(
      (m) => String(m.local_filename || "").toLowerCase() === f.basename.toLowerCase() && m.downloaded
    );
    let btnHtml = "";
    if (activeDl) {
      btnHtml = `<span class="mono-sm">${activeDl.percent || 0}% (${activeDl.speed_mbps || 0} MB/s)</span>`;
    } else if (isInstalled) {
      btnHtml = `<span class="badge badge-optimal">✓ Downloaded</span>`;
    } else {
      btnHtml = `<button class="btn btn-primary btn-sm" onclick="downloadSpecificQuant('${escapeHtml(state.quantModalRepo)}', '${escapeHtml(f.filename)}')">Download</button>`;
    }
    return `
      <div class="quant-row ${f.is_recommended ? "quant-recommended" : ""}">
        <div class="quant-info">
          <div class="quant-title-line">
            <span class="badge badge-cat">${escapeHtml(f.quant)}</span>
            ${f.is_recommended ? `<span class="badge badge-optimal">★ Recommended for your GPU</span>` : ""}
            <span class="badge ${compatBadgeClass(f.compatibility)}">${escapeHtml(f.compatibility)}</span>
            <span class="mono-sm">${f.size_gb} GB • Est VRAM ${f.min_vram_gb} GB</span>
          </div>
          <div class="mono-sm" style="color:var(--text)">${escapeHtml(f.basename)}</div>
          <div class="muted" style="font-size:12px">${escapeHtml(f.quality_note || "")}</div>
        </div>
        <div>${btnHtml}</div>
      </div>
    `;
  }).join("") + `</div>`;
}

window.downloadSpecificQuant = async (repoId, filename) => {
  try {
    const res = await apiJson("/api/models/hf/download", {
      method: "POST",
      body: JSON.stringify({ repo_id: repoId, filename, role: "auto" }),
    });
    showToast(`Started downloading ${res.filename}`);
    await refreshLocalModels();
    renderQuantModalFiles();
  } catch (err) {
    showToast(err.message, "err");
  }
};

window.cancelDownload = async (modelId) => {
  try {
    await apiJson(`/api/models/${encodeURIComponent(modelId)}/cancel`, { method: "POST" });
    showToast("Download cancelled");
    await refreshLocalModels();
    renderRecommendedGrid();
    renderExploreGrid();
  } catch (err) {
    showToast(err.message, "err");
  }
};

window.assignModelRole = async (modelId, role) => {
  const patch = role === "fast" ? { fast_model_id: modelId } : { heavy_model_id: modelId };
  try {
    state.config = await apiJson("/api/config", {
      method: "PUT",
      body: JSON.stringify(patch),
    });
    showToast(`Assigned to ${role === "fast" ? "Fast" : "Heavy"} Local lane`);
    await refreshLocalModels();
  } catch (err) {
    showToast(err.message, "err");
  }
};

window.deleteModel = async (modelId) => {
  if (!confirm("Delete this GGUF model file from ./models/ to free disk space?")) return;
  try {
    await apiJson(`/api/models/${encodeURIComponent(modelId)}`, { method: "DELETE" });
    showToast("Model removed");
    await refreshConfig();
    await refreshLocalModels();
    await refreshEngineStatus();
    refreshRecommendedModels(false);
  } catch (err) {
    showToast(err.message, "err");
  }
};

window.runModelBenchmark = async (modelId) => {
  state.benchmarkingModelId = modelId;
  renderLocalModelsGrid();
  showToast("Loading model and running 15s benchmark...");
  try {
    const res = await apiJson(`/api/benchmark/${encodeURIComponent(modelId)}`, { method: "POST" });
    showToast(`Benchmark complete: ${res.gen_tok_s} tok/s (${res.rating})`);
    await refreshLocalModels();
    await refreshEngineStatus();
  } catch (err) {
    showToast(`Benchmark failed: ${err.message}`, "err");
  } finally {
    state.benchmarkingModelId = null;
    renderLocalModelsGrid();
  }
};

async function runRecommendedSetup() {
  const btn = $("oneClickSetupBtn");
  btn.disabled = true;
  btn.textContent = "Setting up...";
  try {
    const res = await apiJson("/api/models/recommended-setup", { method: "POST" });
    await refreshConfig();
    await refreshLocalModels();
    if (res.downloads_started.length) {
      showToast(`Downloading ${res.downloads_started.length} recommended model(s)...`);
      switchModelsSubtab("local");
    } else {
      showToast("Recommended models assigned and ready!");
    }
  } catch (err) {
    showToast(err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "⚡ 1-Click Recommended Setup";
  }
}

// ---------------------------------------------------------------------------
// View 3: API & Connect
// ---------------------------------------------------------------------------

function renderSnippet() {
  const baseUrl = $("baseUrlValue").textContent;
  const snippets = {
    python: `from openai import OpenAI

client = OpenAI(
    base_url="${baseUrl}",
    api_key="local-not-required",
)

resp = client.chat.completions.create(
    model="auto",  # or "local-fast", "local-heavy", "cloud-gemini"
    messages=[{"role": "user", "content": "Explain CUDA cores simply."}],
)
print(resp.choices[0].message.content)`,
    continue: `name: DynoLM Auto-Router
version: 1.0.0
schema: v1
models:
  - name: DynoLM Auto
    provider: openai
    model: auto
    apiBase: ${baseUrl}
    apiKey: local-not-required
  - name: DynoLM Heavy Code
    provider: openai
    model: local-heavy
    apiBase: ${baseUrl}
    apiKey: local-not-required`,
    cursor: `# In Cursor -> Settings -> Models -> OpenAI API Key:
#   OpenAI API Key:  local-not-required
#   Override Base URL: ${baseUrl}
#   Add Custom Model: auto  (or local-heavy)

# In Open WebUI -> Connections -> OpenAI API:
#   URL: ${baseUrl}
#   Key: local-not-required`,
    curl: `curl ${baseUrl}/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "auto",
    "messages": [{"role": "user", "content": "Hello DynoLM!"}]
  }'`,
  };
  const codeEl = $("snippetCodeBlock");
  codeEl.textContent = snippets[state.activeSnippet] || snippets.python;
  if (typeof hljs !== "undefined") {
    hljs.highlightElement(codeEl);
  }
}

async function refreshRoutingHistory() {
  try {
    const data = await apiJson("/api/router/history");
    const body = $("routingHistoryBody");
    const rows = data.history || [];
    if (!rows.length) {
      body.innerHTML = `<tr><td colspan="7" class="muted center">No requests routed yet.</td></tr>`;
      return;
    }
    body.innerHTML = rows
      .slice(0, 10)
      .map((r) => {
        const dt = new Date(r.timestamp).toLocaleTimeString();
        return `
          <tr>
            <td class="mono-sm">${escapeHtml(dt)}</td>
            <td><span class="lane-pill lane-${escapeHtml(r.lane)}">${escapeHtml(r.lane)}</span></td>
            <td>${escapeHtml(r.model)}</td>
            <td class="mono-sm">${r.estimated_tokens}</td>
            <td class="mono-sm">${r.tok_s ? `${r.tok_s} tok/s` : "—"}</td>
            <td class="mono-sm">${r.cost_usd ? `$${r.cost_usd.toFixed(5)}` : "$0.00"}</td>
            <td class="muted">${escapeHtml(r.reason)}</td>
          </tr>
        `;
      })
      .join("");
  } catch (_err) {}
}

// ---------------------------------------------------------------------------
// View 4: Settings & Logs
// ---------------------------------------------------------------------------

function renderSettingsUI() {
  const cfg = state.config;
  if (!cfg) return;

  document.querySelectorAll('input[name="routingMode"]').forEach((el) => {
    el.checked = el.value === cfg.routing_mode;
  });
  $("manualTargetRow").classList.toggle("hidden", cfg.routing_mode !== "manual");
  $("manualTargetSelect").value = cfg.manual_target || "fast_local";

  $("cloudOverflowToggle").checked = Boolean(cfg.cloud_overflow_enabled);
  $("overflowThresholdRange").value = cfg.cloud_overflow_token_threshold || 3000;
  $("overflowThresholdValue").textContent = cfg.cloud_overflow_token_threshold || 3000;
  $("activeCloudSelect").value = cfg.active_cloud_provider || "gemini";
  $("contextSizeSelect").value = String(cfg.context_size || 4096);

  const grid = $("providersGrid");
  grid.innerHTML = ["gemini", "openai", "claude", "deepseek"]
    .map((p) => {
      const hasKey = cfg.has_api_keys?.[p];
      const masked = cfg.api_keys?.[p] || "";
      const modelName = cfg.cloud_models?.[p] || "";
      return `
        <div class="provider-card">
          <div class="provider-card-header">
            <strong>${PROVIDER_LABELS[p]}</strong>
            <span class="badge ${hasKey ? "badge-optimal" : "badge-tight"}">${hasKey ? "Key Saved" : "No Key"}</span>
          </div>
          <input type="password" class="input" id="keyInput-${p}" value="${escapeHtml(masked)}" placeholder="Paste ${PROVIDER_LABELS[p]} API key" autocomplete="off" />
          <input type="text" class="input" id="modelInput-${p}" value="${escapeHtml(modelName)}" placeholder="Model ID" />
          <div class="model-actions">
            <button type="button" class="btn btn-secondary btn-sm" onclick="testCloudProvider('${p}')">Test Connection</button>
            <button type="button" class="btn btn-ghost btn-sm" onclick="clearProviderKey('${p}')">Clear Key</button>
          </div>
          <div id="testMsg-${p}" class="provider-test-msg"></div>
        </div>
      `;
    })
    .join("");
}

window.testCloudProvider = async (provider) => {
  const msgEl = $(`testMsg-${provider}`);
  msgEl.style.color = "var(--text-muted)";
  msgEl.textContent = "Testing connection...";
  try {
    const res = await apiJson(`/api/providers/${provider}/test`, {
      method: "POST",
      body: JSON.stringify({
        api_key: $(`keyInput-${provider}`).value.trim(),
        model: $(`modelInput-${provider}`).value.trim(),
      }),
    });
    if (res.ok) {
      msgEl.style.color = "var(--emerald)";
      msgEl.textContent = `Connected (${res.latency_ms}ms) • "${res.reply}"`;
    } else {
      msgEl.style.color = "var(--crimson)";
      msgEl.textContent = res.error || "Test failed";
    }
  } catch (err) {
    msgEl.style.color = "var(--crimson)";
    msgEl.textContent = err.message;
  }
};

window.clearProviderKey = async (provider) => {
  try {
    state.config = await apiJson("/api/config", {
      method: "PUT",
      body: JSON.stringify({ clear_api_keys: [provider] }),
    });
    renderSettingsUI();
    updateSidebarLanes();
    showToast(`Cleared ${PROVIDER_LABELS[provider]} key`);
  } catch (err) {
    showToast(err.message, "err");
  }
};

async function saveSettings() {
  const selectedMode =
    document.querySelector('input[name="routingMode"]:checked')?.value || "auto_rules";
  const patch = {
    routing_mode: selectedMode,
    manual_target: $("manualTargetSelect").value,
    cloud_overflow_enabled: $("cloudOverflowToggle").checked,
    cloud_overflow_token_threshold: Number($("overflowThresholdRange").value),
    active_cloud_provider: $("activeCloudSelect").value,
    context_size: Number($("contextSizeSelect").value),
    api_keys: {},
    cloud_models: {},
  };

  ["gemini", "openai", "claude", "deepseek"].forEach((p) => {
    const k = $(`keyInput-${p}`)?.value;
    const m = $(`modelInput-${p}`)?.value;
    if (k !== undefined) patch.api_keys[p] = k;
    if (m !== undefined && m.trim()) patch.cloud_models[p] = m.trim();
  });

  try {
    state.config = await apiJson("/api/config", {
      method: "PUT",
      body: JSON.stringify(patch),
    });
    renderSettingsUI();
    updateSidebarLanes();
    showToast("Settings saved cleanly!");
  } catch (err) {
    showToast(err.message, "err");
  }
}

async function refreshEngineLogs() {
  try {
    const data = await apiJson("/api/engine/logs");
    $("engineLogsOutput").textContent = (data.lines || []).join("\n") || "No logs recorded yet.";
  } catch (_err) {}
}

// ---------------------------------------------------------------------------
// Initialization & Event Listeners
// ---------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("stopEngineBtn").addEventListener("click", stopEngine);
  $("installBinaryBtn").addEventListener("click", installBinary);
  $("oneClickSetupBtn").addEventListener("click", runRecommendedSetup);
  $("openLicensesBtn").addEventListener("click", openLicensesModal);
  $("closeLicensesBtn").addEventListener("click", () => $("licensesModal").classList.add("hidden"));

  // Chat events
  $("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage($("chatInput").value);
  });
  $("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendChatMessage($("chatInput").value);
    }
  });
  document.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => sendChatMessage(chip.dataset.prompt));
  });
  $("clearChatBtn").addEventListener("click", startNewChat);
  $("newChatBtn").addEventListener("click", startNewChat);
  $("chatModelSelect").addEventListener("change", async (e) => {
    state.selectedModel = e.target.value || "auto";
    if (state.currentChatId) {
      await persistCurrentChat();
    }
  });
  $("memoryToggleChip").addEventListener("click", async () => {
    state.memoryEnabled = !state.memoryEnabled;
    updateMemoryChipUI();
    showToast(
      state.memoryEnabled
        ? "Chat Memory ON (model sees earlier messages)"
        : "Chat Memory OFF (each message sent independently)"
    );
    if (state.currentChatId) {
      await persistCurrentChat();
    }
  });
  $("escalateCloudChip").addEventListener("click", () => {
    state.escalateNextCloud = !state.escalateNextCloud;
    $("escalateCloudChip").classList.toggle("active", state.escalateNextCloud);
  });
  $("quickRoutingMode").addEventListener("change", async (e) => {
    try {
      state.config = await apiJson("/api/config", {
        method: "PUT",
        body: JSON.stringify({ routing_mode: e.target.value }),
      });
      renderSettingsUI();
      showToast(`Routing mode: ${e.target.value}`);
    } catch (err) {
      showToast(err.message, "err");
    }
  });

  // Models 3-Tab & Quant Modal events
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchModelsSubtab(btn.dataset.modelsTab));
  });
  document.querySelectorAll("[data-rec-filter]").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.recommendedFilter = pill.dataset.recFilter;
      document.querySelectorAll("[data-rec-filter]").forEach((p) =>
        p.classList.toggle("active", p === pill)
      );
      renderRecommendedGrid();
    });
  });
  $("refreshCatalogBtn").addEventListener("click", () => refreshRecommendedModels(true));
  $("closeQuantModalBtn").addEventListener("click", () => $("quantModal").classList.add("hidden"));

  $("exploreSearchInput").addEventListener("input", (e) => {
    state.exploreQuery = e.target.value;
    $("clearExploreSearchBtn").classList.toggle("hidden", !state.exploreQuery);
    scheduleExploreSearch();
  });
  $("clearExploreSearchBtn").addEventListener("click", () => {
    $("exploreSearchInput").value = "";
    state.exploreQuery = "";
    $("clearExploreSearchBtn").classList.add("hidden");
    searchExploreModels();
  });
  $("exploreSortSelect").addEventListener("change", (e) => {
    state.exploreSort = e.target.value;
    searchExploreModels();
  });
  $("exploreFitsToggle").addEventListener("click", () => {
    state.exploreFitsOnly = !state.exploreFitsOnly;
    $("exploreFitsToggle").classList.toggle("active", state.exploreFitsOnly);
    $("exploreFitsToggle").textContent = state.exploreFitsOnly ? "✓ Fits My GPU Only" : "Fits My GPU Only";
    searchExploreModels();
  });
  $("exploreTrustedToggle").addEventListener("click", () => {
    state.exploreTrustedOnly = !state.exploreTrustedOnly;
    $("exploreTrustedToggle").classList.toggle("active", state.exploreTrustedOnly);
    searchExploreModels();
  });
  document.querySelectorAll("[data-explore-cat]").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.exploreCategory = pill.dataset.exploreCat;
      document.querySelectorAll("[data-explore-cat]").forEach((p) =>
        p.classList.toggle("active", p === pill)
      );
      searchExploreModels();
    });
  });

  // Connect events
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const val = $(btn.dataset.copyTarget).textContent;
      navigator.clipboard.writeText(val);
      showToast(`Copied: ${val}`);
    });
  });
  document.querySelectorAll(".snippet-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      state.activeSnippet = tab.dataset.snippet;
      document.querySelectorAll(".snippet-tab").forEach((t) =>
        t.classList.toggle("active", t === tab)
      );
      renderSnippet();
    });
  });
  $("copySnippetBtn").addEventListener("click", () => {
    navigator.clipboard.writeText($("snippetCodeBlock").textContent);
    showToast("Snippet copied to clipboard");
  });
  $("refreshHistoryBtn").addEventListener("click", refreshRoutingHistory);

  // Settings events
  document.querySelectorAll('input[name="routingMode"]').forEach((el) => {
    el.addEventListener("change", () => {
      $("manualTargetRow").classList.toggle("hidden", el.value !== "manual");
    });
  });
  $("overflowThresholdRange").addEventListener("input", (e) => {
    $("overflowThresholdValue").textContent = e.target.value;
  });
  $("saveSettingsBtn").addEventListener("click", saveSettings);
  $("refreshLogsBtn").addEventListener("click", (e) => {
    e.preventDefault();
    refreshEngineLogs();
  });

  // Initial load
  await Promise.all([
    refreshHardware(),
    refreshModels(),
    refreshConfig(),
    refreshEngineStatus(),
    refreshSavedChats(),
  ]);
  updateMemoryChipUI();
  renderSnippet();

  setInterval(refreshEngineStatus, 4000);
});
