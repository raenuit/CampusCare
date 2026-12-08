// CampusCare 校园健康求助工作台前端逻辑（支持登录认证、历史会话列表与多轮健康咨询）

const ROLE_LABELS = {
  general: "总导诊/兜底",
  symptom: "症状与身心护理",
  medication: "用药安全",
  clinic: "校医院与就医",
  escalation: "紧急预警",
};

const authView = document.getElementById("authView");
const appShell = document.getElementById("appShell");
const tabLogin = document.getElementById("tabLogin");
const tabRegister = document.getElementById("tabRegister");
const authForm = document.getElementById("authForm");
const authUsername = document.getElementById("authUsername");
const authPassword = document.getElementById("authPassword");
const authError = document.getElementById("authError");
const authSubmitBtn = document.getElementById("authSubmitBtn");

const loggedInUserEl = document.getElementById("loggedInUser");
const sessionListEl = document.getElementById("sessionList");
const currentSessionTitle = document.getElementById("currentSessionTitle");
const sessionMetaText = document.getElementById("sessionMetaText");
const healthBadges = document.getElementById("healthBadges");
const messagesContainer = document.getElementById("messagesContainer");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");

const modalBackdrop = document.getElementById("modalBackdrop");
const modalTitle = document.getElementById("modalTitle");
const modalBody = document.getElementById("modalBody");
const toastEl = document.getElementById("toast");

let authMode = "login"; // "login" | "register"
let currentUser = null;
let currentSession = "default";
let isSending = false;
let toastTimer = null;

function showToast(text, durationMs = 2600) {
  toastEl.textContent = text;
  toastEl.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toastEl.classList.add("hidden"), durationMs);
}

function openModal(title, data) {
  modalTitle.textContent = title;
  modalBody.textContent = typeof data === "string" ? data : JSON.stringify(data, null, 2);
  modalBackdrop.classList.remove("hidden");
}

function closeModal() {
  modalBackdrop.classList.add("hidden");
}

async function apiFetch(url, options = {}) {
  const response = await fetch(url, {
    credentials: "same-origin",
    ...options,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = data.detail || `请求失败 (HTTP ${response.status})`;
    const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    error.status = response.status;
    throw error;
  }
  return data;
}

// ==================== 登录 / 注册 ====================

function setAuthMode(mode) {
  authMode = mode;
  tabLogin.classList.toggle("active", mode === "login");
  tabRegister.classList.toggle("active", mode === "register");
  authSubmitBtn.textContent = mode === "login" ? "登录进入工作台" : "注册并登录";
  authError.classList.add("hidden");
}

tabLogin.addEventListener("click", () => setAuthMode("login"));
tabRegister.addEventListener("click", () => setAuthMode("register"));

function showAuthView() {
  currentUser = null;
  appShell.classList.add("hidden");
  authView.classList.remove("hidden");
  authPassword.value = "";
}

async function enterWorkspace(userId) {
  currentUser = userId;
  loggedInUserEl.textContent = userId;
  authView.classList.add("hidden");
  appShell.classList.remove("hidden");
  await loadHealth();
  const sessions = await loadUserSessions();
  if (sessions.length > 0) {
    currentSession = sessions[0].session_name;
  } else {
    currentSession = "default";
  }
  renderSessionList(sessions);
  await loadHistory();
}

authForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  authError.classList.add("hidden");
  const username = authUsername.value.trim();
  const password = authPassword.value;
  if (!username || !password) return;

  authSubmitBtn.disabled = true;
  try {
    const endpoint = authMode === "login" ? "/api/v1/auth/login" : "/api/v1/auth/register";
    const data = await apiFetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    showToast(authMode === "login" ? `欢迎回来，${data.user_id}` : `注册成功，欢迎 ${data.user_id}`);
    await enterWorkspace(data.user_id);
  } catch (error) {
    authError.textContent = error.message;
    authError.classList.remove("hidden");
  } finally {
    authSubmitBtn.disabled = false;
  }
});

document.getElementById("logoutBtn").addEventListener("click", async () => {
  try {
    await apiFetch("/api/v1/auth/logout", { method: "POST" });
  } catch (_) {}
  showToast("已退出登录");
  showAuthView();
});

// ==================== 系统状态与历史会话列表 ====================

async function loadHealth() {
  try {
    const data = await apiFetch("/health");
    healthBadges.innerHTML = "";
    const items = [
      { label: data.status === "ok" ? "服务正常" : "启动中", cls: data.status === "ok" ? "badge-ok" : "badge-muted" },
      { label: `存储: ${data.storage_backend || "json"}`, cls: "badge-info" },
      { label: `缓存: ${data.cache_backend || "memory"}`, cls: "badge-info" },
      { label: `知识片段: ${data.knowledge_chunks ?? 0}`, cls: "badge-muted" },
    ];
    for (const item of items) {
      const span = document.createElement("span");
      span.className = `badge ${item.cls}`;
      span.textContent = item.label;
      healthBadges.appendChild(span);
    }
  } catch (error) {
    healthBadges.innerHTML = `<span class="badge badge-muted">连接失败</span>`;
  }
}

async function loadUserSessions() {
  if (!currentUser) return [];
  try {
    const data = await apiFetch(`/api/v1/users/${encodeURIComponent(currentUser)}/sessions`);
    const sessions = data.sessions || [];
    renderSessionList(sessions);
    return sessions;
  } catch (error) {
    if (error.status === 401) {
      showAuthView();
      return [];
    }
    showToast(`加载会话列表失败：${error.message}`);
    return [];
  }
}

function renderSessionList(sessions) {
  sessionListEl.innerHTML = "";
  const hasCurrent = sessions.some((s) => s.session_name === currentSession);
  const displayList = hasCurrent
    ? sessions
    : [{ session_name: currentSession, turns: 0, updated_at: "新会话" }, ...sessions];

  if (displayList.length === 0) {
    sessionListEl.innerHTML = `<div class="session-empty">暂无历史会话</div>`;
    return;
  }

  for (const item of displayList) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `session-item ${item.session_name === currentSession ? "active" : ""}`;
    btn.innerHTML = `
      <div class="session-item-top">
        <span class="session-item-name"></span>
        <span class="session-item-turns"></span>
      </div>
      <div class="session-item-time"></div>
    `;
    btn.querySelector(".session-item-name").textContent = item.session_name;
    btn.querySelector(".session-item-turns").textContent = `${item.turns ?? 0} 轮`;
    btn.querySelector(".session-item-time").textContent = item.updated_at || "";
    btn.addEventListener("click", async () => {
      currentSession = item.session_name;
      renderSessionList(sessions);
      await loadHistory();
    });
    sessionListEl.appendChild(btn);
  }
}

document.getElementById("newSessionBtn").addEventListener("click", async () => {
  const defaultName = `chat_${Date.now().toString().slice(-4)}`;
  const name = window.prompt("请输入新会话名称（字母、数字、下划线或连字符）：", defaultName);
  if (!name) return;
  const cleaned = name.trim();
  if (!/^[A-Za-z0-9_-]{1,64}$/.test(cleaned)) {
    showToast("会话名仅支持 1-64 位英文字母、数字、下划线或连字符");
    return;
  }
  currentSession = cleaned.toLowerCase();
  const sessions = await loadUserSessions();
  renderSessionList(sessions);
  await loadHistory();
  showToast(`已切换到新会话 ${currentSession}`);
});

// ==================== 聊天区渲染与消息收发 ====================

function renderEmptyState() {
  messagesContainer.innerHTML = "";
  const box = document.createElement("div");
  box.className = "empty-state";
  box.innerHTML = `
    <h3>欢迎使用 CampusCare 校园健康求助助手</h3>
    <p>当前会话 <strong></strong> 还没有咨询记录。你可以描述身体不适、用药疑问或失眠压力，也可以点击下方常见场景快速开始：</p>
  `;
  box.querySelector("strong").textContent = currentSession;

  const samples = [
    "昨晚淋雨现在发烧 38.6℃，嗓子痛，宿舍有布洛芬和 999 感冒灵能一起吃吗？校医院周末开不开门？",
    "打篮球崴脚肿起来了，现在该冰敷还是热敷？需要去校医院拍片吗？",
    "考试周压力特别大，连续三天失眠睡不着，有点心慌焦虑怎么缓解？",
  ];
  const list = document.createElement("div");
  list.className = "sample-prompts";
  for (const text of samples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-btn";
    btn.textContent = text;
    btn.addEventListener("click", () => {
      messageInput.value = text;
      sendMessage();
    });
    list.appendChild(btn);
  }
  box.appendChild(list);
  messagesContainer.appendChild(box);
}

function appendMessage(role, content, meta = null) {
  const empty = messagesContainer.querySelector(".empty-state");
  if (empty) empty.remove();

  const row = document.createElement("div");
  row.className = `msg-row ${role}`;

  const roleLabel = document.createElement("div");
  roleLabel.className = "msg-role";
  roleLabel.textContent = role === "user" ? currentUser || "你" : "CampusCare";
  row.appendChild(roleLabel);

  const bubble = document.createElement("div");
  const isEmergencyAlert =
    role === "assistant" &&
    meta &&
    (meta.primary_agent === "escalation" || meta.escalated === true);
  bubble.className = isEmergencyAlert ? "bubble bubble-alert" : "bubble";
  bubble.textContent = content;
  row.appendChild(bubble);

  if (role === "assistant" && meta) {
    const metaBar = document.createElement("div");
    metaBar.className = "msg-meta";

    if (meta.primary_agent) {
      const pill = document.createElement("span");
      pill.className = meta.primary_agent === "escalation" ? "meta-pill danger" : "meta-pill accent";
      const displayRole = ROLE_LABELS[meta.primary_agent] || meta.primary_agent;
      pill.textContent = `角色: ${displayRole}`;
      metaBar.appendChild(pill);
    }
    if (meta.intent) {
      const pill = document.createElement("span");
      pill.className = "meta-pill";
      pill.textContent = `意图: ${meta.intent}`;
      metaBar.appendChild(pill);
    }
    if (meta.tools_used && meta.tools_used.length > 0) {
      const pill = document.createElement("span");
      pill.className = "meta-pill";
      pill.textContent = `工具: ${meta.tools_used.join("、")}`;
      metaBar.appendChild(pill);
    }
    if (typeof meta.elapsed_ms === "number") {
      const pill = document.createElement("span");
      pill.className = "meta-pill";
      pill.textContent = `${meta.elapsed_ms} ms`;
      metaBar.appendChild(pill);
    }
    if (metaBar.childElementCount > 0) {
      row.appendChild(metaBar);
    }

    if (meta.tool_trace && meta.tool_trace.length > 0) {
      const details = document.createElement("details");
      details.className = "trace-details";
      const summary = document.createElement("summary");
      summary.textContent = `查看工具调用明细 (${meta.tool_trace.length} 次)`;
      const pre = document.createElement("pre");
      pre.textContent = JSON.stringify(meta.tool_trace, null, 2);
      details.appendChild(summary);
      details.appendChild(pre);
      row.appendChild(details);
    }
  }

  messagesContainer.appendChild(row);
  messagesContainer.scrollTop = messagesContainer.scrollHeight;
  return row;
}

async function loadHistory() {
  if (!currentUser) return;
  currentSessionTitle.textContent = `${currentUser} / ${currentSession}`;
  try {
    const data = await apiFetch(
      `/api/v1/sessions/${encodeURIComponent(currentSession)}/history?user_id=${encodeURIComponent(currentUser)}`
    );
    messagesContainer.innerHTML = "";
    if (!data.history || data.history.length === 0) {
      renderEmptyState();
    } else {
      for (const item of data.history) {
        appendMessage(item.role === "user" ? "user" : "assistant", item.content);
      }
    }
    sessionMetaText.textContent = `已加载 ${data.history_turns ?? 0} 轮历史对话${data.summary ? "（含压缩摘要）" : ""}`;
  } catch (error) {
    if (error.status === 401) {
      showAuthView();
      return;
    }
    renderEmptyState();
    sessionMetaText.textContent = "加载历史失败";
    showToast(`加载历史失败：${error.message}`);
  }
}

async function sendMessage() {
  if (isSending || !currentUser) return;
  const text = messageInput.value.trim();
  if (!text) return;

  isSending = true;
  sendBtn.disabled = true;
  messageInput.value = "";

  appendMessage("user", text);
  const pendingRow = appendMessage("assistant", "正在思考与检索中...");

  try {
    const data = await apiFetch("/api/v1/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: currentUser,
        session_name: currentSession,
        message: text,
      }),
    });
    pendingRow.remove();
    appendMessage("assistant", data.content || "(无回复内容)", data);
    sessionMetaText.textContent = `当前共 ${data.history_turns ?? 0} 轮历史对话`;
    await loadUserSessions();
  } catch (error) {
    pendingRow.remove();
    if (error.status === 401) {
      showToast("登录已过期，请重新登录");
      showAuthView();
      return;
    }
    const tip = error.status === 429 ? `触发限流：${error.message}` : `发送失败：${error.message}`;
    appendMessage("assistant", `⚠️ ${tip}`);
    showToast(tip, 3500);
  } finally {
    isSending = false;
    sendBtn.disabled = false;
    messageInput.focus();
  }
}

// ==================== 按钮事件 ====================

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage();
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});

document.getElementById("refreshHealthBtn").addEventListener("click", () => {
  loadHealth();
  loadUserSessions();
  showToast("状态与会话列表已刷新");
});

document.getElementById("resetSessionBtn").addEventListener("click", async () => {
  if (!currentUser) return;
  try {
    await apiFetch(
      `/api/v1/sessions/${encodeURIComponent(currentSession)}/reset?user_id=${encodeURIComponent(currentUser)}`,
      { method: "POST" }
    );
    renderEmptyState();
    sessionMetaText.textContent = "已清空当前会话";
    await loadUserSessions();
    showToast("当前会话已清空");
  } catch (error) {
    showToast(`清空失败：${error.message}`);
  }
});

document.getElementById("showProfileBtn").addEventListener("click", async () => {
  if (!currentUser) return;
  try {
    const data = await apiFetch(`/api/v1/users/${encodeURIComponent(currentUser)}/profile`);
    openModal(`健康画像 (${currentUser})`, data);
  } catch (error) {
    showToast(`读取画像失败：${error.message}`);
  }
});

document.getElementById("clearProfileBtn").addEventListener("click", async () => {
  if (!currentUser) return;
  try {
    const data = await apiFetch(`/api/v1/users/${encodeURIComponent(currentUser)}/profile`, {
      method: "DELETE",
    });
    showToast(data.message || "用户画像已清空");
  } catch (error) {
    showToast(`清空画像失败：${error.message}`);
  }
});

document.getElementById("showStatsBtn").addEventListener("click", async () => {
  try {
    const data = await apiFetch("/api/v1/stats");
    openModal("Agent 健康度与工具统计", data);
  } catch (error) {
    showToast(`读取统计失败：${error.message}`);
  }
});

document.getElementById("reloadKnowledgeBtn").addEventListener("click", async () => {
  try {
    const data = await apiFetch("/api/v1/knowledge/reload", { method: "POST" });
    showToast(`知识库重载完成，共 ${data.chunks_count} 个片段`);
    loadHealth();
  } catch (error) {
    showToast(`知识库重载失败：${error.message}`);
  }
});

document.getElementById("modalCloseBtn").addEventListener("click", closeModal);
modalBackdrop.addEventListener("click", (event) => {
  if (event.target === modalBackdrop) closeModal();
});

// 页面打开自动检查是否已登录（Cookie 免登录）
async function bootstrap() {
  try {
    const me = await apiFetch("/api/v1/auth/me");
    if (me.authenticated && me.user_id) {
      await enterWorkspace(me.user_id);
      return;
    }
  } catch (_) {}
  showAuthView();
}

bootstrap();
