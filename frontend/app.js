(() => {
  const API_BASE = (window.POLICY_QA_API_BASE || "").replace(/\/$/, "");

  const state = {
    documents: [],
    selectedDocId: null,
    isQuerying: false,
    isUploading: false,
    history: [],
  };

  const els = {
    healthBadge: document.getElementById("healthBadge"),
    errorBanner: document.getElementById("errorBanner"),
    errorMessage: document.getElementById("errorMessage"),
    dismissErrorBtn: document.getElementById("dismissErrorBtn"),
    docCountBadge: document.getElementById("docCountBadge"),
    docList: document.getElementById("docList"),
    uploadBtn: document.getElementById("uploadBtn"),
    pdfFileInput: document.getElementById("pdfFileInput"),
    uploadDropzone: document.getElementById("uploadDropzone"),
    uploadStatus: document.getElementById("uploadStatus"),
    quickPrompts: document.getElementById("quickPrompts"),
    activeDocSummary: document.getElementById("activeDocSummary"),
    qaHistory: document.getElementById("qaHistory"),
    emptyState: document.getElementById("emptyState"),
    clearHistoryBtn: document.getElementById("clearHistoryBtn"),
    queryForm: document.getElementById("queryForm"),
    questionInput: document.getElementById("questionInput"),
    askBtn: document.getElementById("askBtn"),
  };

  const SAMPLE_PROMPTS_BY_DOC = {
    "employee-handbook": [
      { label: "Grounded", text: "How many days of paid leave do new hires get?" },
      { label: "Grounded", text: "How many weeks of paid parental leave are offered?" },
      { label: "Out-of-scope", text: "What is the CEO salary?" },
    ],
    "apache-2-0-license": [
      { label: "Grounded", text: "What conditions apply to redistributing modified files?" },
      { label: "Grounded", text: "When does the patent license terminate under Section 3?" },
      { label: "Out-of-scope", text: "What is the annual enterprise subscription price for Apache 2.0?" },
    ],
    "public-privacy-policy": [
      { label: "Grounded", text: "Within how many days is workspace data purged after account deletion?" },
      { label: "Grounded", text: "What is the security breach notification timeframe?" },
      { label: "Out-of-scope", text: "Does Northstar support biometric iris login on smartwatches?" },
    ],
  };

  function showError(msg) {
    els.errorMessage.textContent = msg;
    els.errorBanner.classList.remove("hidden");
  }

  function clearError() {
    els.errorBanner.classList.add("hidden");
    els.errorMessage.textContent = "";
  }

  async function apiFetch(path, options = {}) {
    const res = await fetch(`${API_BASE}${path}`, options);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed with status ${res.status}`);
    }
    return data;
  }

  async function loadHealth() {
    try {
      const data = await apiFetch("/api/health");
      els.healthBadge.textContent = `${data.embedding_model} · ${data.llm_mode}`;
      els.healthBadge.className = "pill pill-ready";
    } catch (err) {
      els.healthBadge.textContent = "Backend unavailable";
      els.healthBadge.className = "pill pill-not-found";
    }
  }

  async function loadDocuments(preferDocId = null) {
    try {
      const data = await apiFetch("/api/documents");
      state.documents = data.documents || [];
      if (preferDocId && state.documents.some((d) => d.doc_id === preferDocId)) {
        state.selectedDocId = preferDocId;
      } else if (
        !state.selectedDocId ||
        !state.documents.some((d) => d.doc_id === state.selectedDocId)
      ) {
        state.selectedDocId = state.documents.length > 0 ? state.documents[0].doc_id : null;
      }
      renderDocuments();
      renderQuickPrompts();
    } catch (err) {
      showError(`Could not load documents: ${err.message}`);
    }
  }

  function getActiveDoc() {
    return state.documents.find((d) => d.doc_id === state.selectedDocId) || null;
  }

  function renderDocuments() {
    els.docCountBadge.textContent = `${state.documents.length} doc${state.documents.length === 1 ? "" : "s"}`;

    if (state.documents.length === 0) {
      els.docList.innerHTML = `<div class="skeleton-card">No PDFs indexed yet. Upload a PDF above.</div>`;
      els.activeDocSummary.textContent = "No document selected";
      return;
    }

    els.docList.innerHTML = "";
    for (const doc of state.documents) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `doc-card ${doc.doc_id === state.selectedDocId ? "active" : ""}`;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", String(doc.doc_id === state.selectedDocId));
      btn.innerHTML = `
        <div class="doc-card-title">
          <span>${escapeHtml(doc.filename)}</span>
          <span class="doc-tag ${escapeHtml(doc.source_type)}">${escapeHtml(doc.source_type)}</span>
        </div>
        <div class="doc-card-meta">
          indexed and ready · ${doc.page_count} page${doc.page_count === 1 ? "" : "s"} · ${doc.chunk_count} chunks
        </div>
      `;
      btn.addEventListener("click", () => {
        state.selectedDocId = doc.doc_id;
        renderDocuments();
        renderQuickPrompts();
      });
      els.docList.appendChild(btn);
    }

    const active = getActiveDoc();
    if (active) {
      els.activeDocSummary.textContent = `Active: ${active.filename} (${active.page_count} pages, ${active.chunk_count} indexed chunks)`;
      els.questionInput.placeholder = `Ask about ${active.filename}...`;
    }
  }

  function renderQuickPrompts() {
    const active = getActiveDoc();
    const fallbackPrompts = [
      { label: "Grounded", text: "Summarize the key rules or obligations in this document." },
      { label: "Out-of-scope", text: "What is the CEO salary?" },
    ];
    const list = (active && SAMPLE_PROMPTS_BY_DOC[active.doc_id]) || fallbackPrompts;

    els.quickPrompts.innerHTML = "";
    for (const item of list) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "prompt-chip";
      chip.innerHTML = `<span class="prompt-chip-tag">[${escapeHtml(item.label)}]</span> ${escapeHtml(item.text)}`;
      chip.addEventListener("click", () => {
        els.questionInput.value = item.text;
        els.questionInput.focus();
      });
      els.quickPrompts.appendChild(chip);
    }
  }

  async function handleFileUpload(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      showError("Only PDF (.pdf) files are supported.");
      return;
    }

    clearError();
    state.isUploading = true;
    els.uploadBtn.disabled = true;
    els.uploadStatus.textContent = `Parsing, chunking, and embedding ${file.name}...`;
    els.uploadStatus.classList.remove("hidden");

    try {
      const formData = new FormData();
      formData.append("file", file);
      const data = await apiFetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      els.uploadStatus.textContent = data.message || `${file.name} indexed and ready.`;
      await loadDocuments(data.document.doc_id);
      await loadHealth();
    } catch (err) {
      els.uploadStatus.classList.add("hidden");
      showError(`Upload failed: ${err.message}`);
    } finally {
      state.isUploading = false;
      els.uploadBtn.disabled = false;
      els.pdfFileInput.value = "";
    }
  }

  function setQueryLoading(loading) {
    state.isQuerying = loading;
    els.askBtn.disabled = loading;
    els.questionInput.disabled = loading;
    const label = els.askBtn.querySelector(".btn-label");
    const spinner = els.askBtn.querySelector(".spinner");
    label.textContent = loading ? "Searching..." : "Ask";
    spinner.classList.toggle("hidden", !loading);
  }

  function renderHistory() {
    if (state.history.length === 0) {
      els.qaHistory.innerHTML = "";
      els.qaHistory.appendChild(els.emptyState);
      els.clearHistoryBtn.classList.add("hidden");
      return;
    }

    els.clearHistoryBtn.classList.remove("hidden");
    els.qaHistory.innerHTML = "";

    state.history.forEach((item, idx) => {
      const isLatest = idx === state.history.length - 1;
      const card = document.createElement("article");
      card.className = `qa-card ${item.found ? "grounded" : "not-found"}`;

      if (item.found) {
        const topChunk = (item.retrieved_chunks && item.retrieved_chunks[0]) || null;
        const scoreBadge = topChunk
          ? `<span class="pill pill-ready">Grounded · score ${topChunk.score.toFixed(2)}</span>`
          : `<span class="pill pill-ready">Grounded</span>`;

        card.innerHTML = `
          <div class="qa-question">
            <span class="qa-question-prefix">Q:</span>${escapeHtml(item.question)}
          </div>
          <div>
            <div class="qa-answer-section-title">Answer</div>
            <p class="qa-answer-text">${escapeHtml(item.answer)}</p>
          </div>
          <details class="source-details" ${isLatest ? "open" : ""}>
            <summary class="source-summary">
              <span class="source-summary-left">
                <span>Source · page ${escapeHtml(String(item.page_number))}</span>
                <span class="pill pill-neutral">${escapeHtml(item.source_document || "")}</span>
                ${scoreBadge}
              </span>
              <span class="chevron">&#9660;</span>
            </summary>
            <div class="source-body">
              <blockquote class="quoted-passage">${escapeHtml(item.quoted_passage || "")}</blockquote>
              ${item.explanation ? `<p class="source-footnote">${escapeHtml(item.explanation)}</p>` : ""}
            </div>
          </details>
        `;
      } else {
        card.innerHTML = `
          <div class="qa-question">
            <span class="qa-question-prefix">Q:</span>${escapeHtml(item.question)}
          </div>
          <div>
            <div class="qa-answer-section-title">Answer</div>
            <div><span class="pill pill-not-found">${escapeHtml(item.answer)}</span></div>
            ${
              item.explanation
                ? `<p class="not-found-explanation">${escapeHtml(item.explanation)}</p>`
                : ""
            }
          </div>
          <div class="no-source-box">No source passage retrieved.</div>
        `;
      }

      els.qaHistory.appendChild(card);
    });

    els.qaHistory.scrollTop = els.qaHistory.scrollHeight;
  }

  async function submitQuestion(e) {
    e.preventDefault();
    const question = els.questionInput.value.trim();
    if (!question || state.isQuerying) return;

    clearError();
    setQueryLoading(true);
    try {
      const payload = {
        question,
        doc_id: state.selectedDocId,
      };
      const data = await apiFetch("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.history.push(data);
      els.questionInput.value = "";
      renderHistory();
    } catch (err) {
      showError(`Query failed: ${err.message}`);
    } finally {
      setQueryLoading(false);
      els.questionInput.focus();
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Wire UI events
  els.dismissErrorBtn.addEventListener("click", clearError);
  els.uploadBtn.addEventListener("click", () => els.pdfFileInput.click());
  els.pdfFileInput.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    handleFileUpload(file);
  });

  els.uploadDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.uploadDropzone.classList.add("drag-over");
  });
  els.uploadDropzone.addEventListener("dragleave", () => {
    els.uploadDropzone.classList.remove("drag-over");
  });
  els.uploadDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.uploadDropzone.classList.remove("drag-over");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    handleFileUpload(file);
  });

  els.clearHistoryBtn.addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  els.queryForm.addEventListener("submit", submitQuestion);

  // Initialize app
  loadHealth();
  loadDocuments();
})();
