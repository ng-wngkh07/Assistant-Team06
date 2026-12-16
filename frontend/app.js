document.addEventListener("DOMContentLoaded", () => {
    const storageScope = document.querySelector?.('meta[name="study-account-scope"]')?.content || "local";
    let selectedSourcePage = null;
    let selectedSourceMode = "page";
    const sourceScope = document.getElementById("qa-source-scope");
    const sourceLabel = document.getElementById("qa-source-label");
    const sourceClearButton = document.getElementById("qa-source-clear");
    function updateSourceScopeLabel() {
        if (!selectedSourcePage || !sourceScope || !sourceLabel) return;
        const unit = /\.pdf$/i.test(selectedSourcePage.filename || "") ? "trang" : "phần";
        const range = selectedSourceMode === "document" ? "toàn tài liệu" : `${unit} ${selectedSourcePage.page_num}`;
        sourceScope.hidden = false;
        sourceLabel.textContent = `Nguồn đang chọn: ${selectedSourcePage.title} · ${range}. `;
        if (sourceClearButton) sourceClearButton.textContent = "Tìm trong toàn bộ thư viện";
    }
    function clearSourceScope() {
        selectedSourcePage = null;
        selectedSourceMode = "page";
        if (sourceScope) sourceScope.hidden = true;
        document.dispatchEvent(new Event("app-source-cleared"));
    }
    document.addEventListener("app-source-selected", event => {
        selectedSourcePage = event.detail;
        selectedSourceMode = "page";
        updateSourceScopeLabel();
    });
    document.addEventListener("app-source-cleared", () => {
        selectedSourcePage = null;
        selectedSourceMode = "page";
        if (sourceScope) sourceScope.hidden = true;
    });
    document.getElementById("qa-source-clear")?.addEventListener("click", clearSourceScope);
    document.addEventListener("app-show-qa", clearSourceScope);
    // DOM Elements
    const chatForm = document.getElementById("chat-form");
    const userInput = document.getElementById("user-input");
    const btnSend = document.getElementById("btn-send");
    const btnClear = document.getElementById("btn-clear-chat");
    const btnClearHistory = document.getElementById("btn-clear-history");
    const btnNewChatSidebar = document.getElementById("btn-new-chat-sidebar");
    const inputSessionSearch = document.getElementById("input-session-search");
    const messagesContainer = document.getElementById("messages-container");
    const historyList = document.getElementById("history-list");
    const sessionBar = document.getElementById("session-bar");
    const sessionActiveTitle = document.getElementById("session-active-title");
    const btnRenameSession = document.getElementById("btn-rename-session");
    const btnSummarizeSession = document.getElementById("btn-summarize-session");
    const sessionSummaryBox = document.getElementById("session-summary-box");
    const sessionSummaryText = document.getElementById("session-summary-text");
    const btnCloseSummary = document.getElementById("btn-close-summary");
    const btnResumeLastQuestion = document.getElementById("btn-resume-last-question");
    const resumeSourceList = document.getElementById("resume-source-list");
    const recentSourcesWrapper = document.getElementById("recent-sources-wrapper");
    const btnRecentSourcesToggle = document.getElementById("btn-recent-sources-toggle");
    const recentSourcesMenu = document.getElementById("recent-sources-menu");
    const recentSourcesDivider = document.getElementById("recent-sources-divider");
    const resumeSourceHeader = document.getElementById("resume-source-header");
    const processingLevelSelect = document.getElementById("processing-level");
    const contextUsage = document.getElementById("context-usage");
    const contextDraft = document.getElementById("context-draft");
    const contextNewChat = document.getElementById("btn-context-new-chat");
    function resetContextUsage() {
        if (contextUsage) { contextUsage.hidden = true; contextUsage.textContent = ""; }
        if (contextNewChat) contextNewChat.hidden = true;
    }
    function updateDraftSize() {
        if (!contextDraft) return;
        // This is only draft size: retrieval and the chat template are not yet known.
        const bytes = new TextEncoder().encode(userInput.value).length;
        contextDraft.hidden = !bytes;
        contextDraft.textContent = bytes ? `Bản nháp: ${bytes.toLocaleString("vi-VN")} byte UTF-8 (không phải token). Dung lượng context được tính khi gửi, gồm nguồn và lịch sử.` : "";
    }
    function showContextUsage(info) {
        const capacity = Number(info.context_capacity);
        const input = Number(info.input_estimate), reserve = Number(info.output_reserve);
        if (!contextUsage || !(capacity > 0) || !Number.isFinite(input) || !Number.isFinite(reserve)) return;
        const used = input + reserve;
        const omitted = Number(info.history_turns_omitted || 0) + Number(info.store_history_turns_omitted || 0);
        const method = info.budget_method === "exact_tokenizer" ? "tokenizer chính xác" : "ước lượng bảo thủ";
        contextUsage.hidden = false;
        contextUsage.textContent = `Lần gửi gần nhất: ${used.toLocaleString("vi-VN")} / ${capacity.toLocaleString("vi-VN")} token, gồm ${reserve.toLocaleString("vi-VN")} dự phòng trả lời (${method}).`;
        if (omitted) contextUsage.textContent += ` Đã bỏ ${omitted} lượt cũ khỏi đầu vào; lịch sử vẫn được lưu.`;
        if (used / capacity >= 0.8 || omitted) contextUsage.textContent += " Nên mở chat mới khi chuyển chủ đề; nêu lại dữ kiện cần giữ.";
        if (contextNewChat) contextNewChat.hidden = !(used / capacity >= 0.8 || omitted);
        updateDraftSize();
    }
    resetContextUsage();
    contextNewChat?.addEventListener("click", () => {
        // Preserve an unsent draft while offering an explicit session transition.
        const draft = userInput.value;
        startNewChat();
        userInput.value = draft;
        updateDraftSize();
    });

    function closeRecentSourcesMenu() {
        if (recentSourcesMenu) recentSourcesMenu.hidden = true;
        if (btnRecentSourcesToggle) {
            btnRecentSourcesToggle.setAttribute("aria-expanded", "false");
            btnRecentSourcesToggle.classList.remove("active");
        }
    }

    function toggleRecentSourcesMenu() {
        if (!recentSourcesMenu) return;
        const willOpen = recentSourcesMenu.hidden;
        recentSourcesMenu.hidden = !willOpen;
        if (btnRecentSourcesToggle) {
            btnRecentSourcesToggle.setAttribute("aria-expanded", String(willOpen));
            if (willOpen) btnRecentSourcesToggle.classList.add("active");
            else btnRecentSourcesToggle.classList.remove("active");
        }
    }

    function renderResumeControls(turn, fallbackCitations = []) {
        const previousCitations = latestRestorableTurn?.citations || [];
        latestRestorableTurn = turn && turn.question ? {
            ...turn,
            citations: turn.citations?.length ? turn.citations : (fallbackCitations.length ? fallbackCitations : previousCitations),
        } : null;

        const hasRestorableTurn = Boolean(latestRestorableTurn);
        if (btnResumeLastQuestion) {
            btnResumeLastQuestion.hidden = !hasRestorableTurn;
            btnResumeLastQuestion.textContent = "↩ Mở câu hỏi gần nhất";
        }

        const citations = (latestRestorableTurn?.citations || []).filter(c => c && c.page_num && (c.doc_id || c.filename));
        const unique = [];
        const seen = new Set();
        for (const citation of citations) {
            const key = `${citation.doc_id || citation.filename}:${citation.page_num}`;
            if (!seen.has(key)) { seen.add(key); unique.push(citation); }
        }
        const hasSources = unique.length > 0;

        if (resumeSourceHeader) {
            resumeSourceHeader.hidden = !hasSources;
        }
        if (recentSourcesDivider) {
            recentSourcesDivider.hidden = !(hasRestorableTurn && hasSources);
        }

        if (resumeSourceList) {
            resumeSourceList.replaceChildren();
            if (hasSources) {
                for (const citation of unique) {
                    const button = document.createElement("button");
                    button.type = "button";
                    button.className = "recent-menu-source-item";
                    button.title = "Giới hạn lượt tìm kiếm mới vào trang này; nội dung và citation sẽ được truy xuất lại.";

                    const iconSpan = document.createElement("span");
                    iconSpan.className = "source-item-icon";
                    iconSpan.textContent = "📄";

                    const titleSpan = document.createElement("span");
                    titleSpan.className = "source-item-title";
                    titleSpan.textContent = citation.book_title || citation.filename || "Tài liệu";

                    const pageSpan = document.createElement("span");
                    pageSpan.className = "source-item-page";
                    pageSpan.textContent = `tr. ${citation.page_num}`;

                    button.append(iconSpan, titleSpan, pageSpan);
                    button.addEventListener("click", () => {
                        closeRecentSourcesMenu();
                        selectPreviousSource(citation);
                    });
                    resumeSourceList.appendChild(button);
                }
                resumeSourceList.hidden = false;
            } else {
                resumeSourceList.hidden = true;
            }
        }

        if (recentSourcesWrapper) {
            const shouldShowWrapper = hasRestorableTurn || hasSources;
            recentSourcesWrapper.hidden = !shouldShowWrapper;
            if (!shouldShowWrapper) {
                closeRecentSourcesMenu();
            }
        }
    }

    async function selectPreviousSource(citation) {
        if (isGenerating) return;
        const page = Number(citation.page_num);
        if (citation.material_id || citation.is_private) {
            const matId = citation.material_id;
            const title = citation.book_title || citation.filename || "Tài liệu riêng";
            activeAttachment = {
                id: matId,
                material_id: matId,
                filename: citation.filename || title,
                title: title,
                is_private: true,
            };
            if (Number.isInteger(page) && page > 0) {
                selectedSourcePage = { material_id: matId, page_num: page, title: title };
                selectedSourceMode = "page";
            } else {
                selectedSourcePage = null;
                selectedSourceMode = "document";
            }
            updateAttachmentBanner();
            chatStatus.textContent = "Đã chọn lại tài liệu riêng. Khi gửi câu hỏi mới, hệ thống sẽ truy xuất lại bằng chứng cho lượt đó.";
            return;
        }
        let docId = Number(citation.doc_id);
        if ((!Number.isInteger(docId) || docId < 1) && citation.filename && Number.isInteger(page) && page > 0) {
            try {
                const params = new URLSearchParams({ filename: citation.filename, page_num: String(page) });
                const response = await fetch(`/api/documents/source-preview?${params}`);
                if (response.ok) docId = Number((await response.json()).doc_id);
            } catch (_) {}
        }
        if (!Number.isInteger(docId) || docId < 1 || !Number.isInteger(page) || page < 1) {
            chatStatus.textContent = "Không thể khôi phục phạm vi nguồn này. Hãy chọn lại tài liệu trong thư viện.";
            return;
        }
        const title = citation.book_title || citation.filename || "Tài liệu trước";
        document.dispatchEvent(new CustomEvent("app-source-selected", {
            detail: { doc_id: docId, page_num: page, title }
        }));
        chatStatus.textContent = "Đã chọn lại trang nguồn. Khi gửi câu hỏi mới, hệ thống sẽ truy xuất lại bằng chứng cho lượt đó.";
    }

    // Stats
    const statDocs = document.getElementById("stat-docs");
    const statPages = document.getElementById("stat-pages");
    const statChunks = document.getElementById("stat-chunks");
    const statScanned = document.getElementById("stat-scanned");
    const ollamaStatus = document.getElementById("ollama-status");
    let modelReadyLabel = ""; // set by fetchOllamaModels, reused by the status poll

    // Modal elements
    const kbModal = document.getElementById("kb-modal");
    const btnOpenKb = document.getElementById("btn-open-kb");
    const btnCloseKb = document.getElementById("btn-close-kb");
    const kbTableBody = document.getElementById("kb-table-body");
    const btnReindex = document.getElementById("btn-reindex");
    const reindexModal = document.getElementById("reindex-modal");
    const reindexMsg = document.getElementById("reindex-msg");
    const reindexSpinner = document.getElementById("reindex-spinner");
    const btnCloseReindex = document.getElementById("btn-close-reindex");

    // State
    let currentSessionId = null;
    let sessionsApiSupported = null;
    let searchTimeout = null;
    let isGenerating = false;
    const chatStatus = document.createElement("p");
    chatStatus.id = "chat-request-status";
    chatStatus.setAttribute("role", "status");
    chatStatus.setAttribute("aria-live", "polite");
    chatStatus.style.cssText = "font-size:0.85rem; margin:8px 0; color:var(--text-muted);";
    chatForm.insertAdjacentElement("afterend", chatStatus);
    const initialWelcomeHTML = messagesContainer ? messagesContainer.innerHTML : "";
    let embeddingCoverage = 0;
    let clientChatHistory = [];
    let latestRestorableTurn = null;
    let viewRevision = 0;
    let isLoadingSession = true;
    let statusPollAuthBlocked = false;
    let statusAccountEpoch = 0;
    let statusRequestSeq = 0;
    let latestAppliedSidebarSeq = 0;
    let latestAppliedFullSeq = 0;
    let summaryStatusInFlight = null;
    let summaryStatusInFlightEpoch = -1;
    let summaryStatusAbortController = null;
    let summaryNextFlightPromise = null;
    let summaryNextFlightEpoch = -1;
    let pendingExplicitSummaryEpoch = -1;
    let fullKbStatusInFlight = null;
    let fullKbStatusAbortController = null;
    btnSend.disabled = true;

    function canUseProtectedApis() {
        return !(
            typeof window !== "undefined" &&
            window.StudyAccount &&
            typeof window.StudyAccount.canAccessProtectedApis === "function" &&
            !window.StudyAccount.canAccessProtectedApis()
        );
    }

    function isDocumentVisible() {
        if (typeof document === "undefined" || !document) return true;
        if (document.visibilityState === "hidden") return false;
        if (document.hidden === true) return false;
        return true;
    }

    async function refreshKnowledgeBaseStatus(options = {}) {
        const opts = (options && typeof options === "object") ? options : {};
        const explicit = Boolean(opts.explicit);
        if (statusPollAuthBlocked || !canUseProtectedApis()) {
            return "auth_required";
        }
        if (!explicit && !isDocumentVisible()) {
            return "hidden";
        }
        const callerEpoch = statusAccountEpoch;
        if (summaryStatusInFlight && summaryStatusInFlightEpoch === callerEpoch) {
            if (explicit) {
                pendingExplicitSummaryEpoch = callerEpoch;
            }
            return summaryStatusInFlight;
        }
        if (summaryStatusInFlight && summaryStatusInFlightEpoch !== callerEpoch) {
            if (summaryNextFlightPromise && summaryNextFlightEpoch === callerEpoch) {
                if (explicit) {
                    pendingExplicitSummaryEpoch = callerEpoch;
                }
                return summaryNextFlightPromise;
            }
            const waitPrev = summaryStatusInFlight;
            const queuedPromise = (async () => {
                try {
                    await waitPrev;
                } catch (_) {
                    // Ignore failures from superseded account flights before starting the next epoch.
                }
                if (summaryNextFlightPromise === queuedPromise) {
                    summaryNextFlightPromise = null;
                    summaryNextFlightEpoch = -1;
                }
                if (callerEpoch !== statusAccountEpoch || statusPollAuthBlocked || !canUseProtectedApis()) {
                    return callerEpoch !== statusAccountEpoch ? "stale" : "auth_required";
                }
                return refreshKnowledgeBaseStatus({
                    explicit: explicit || pendingExplicitSummaryEpoch === callerEpoch,
                });
            })();
            summaryNextFlightPromise = queuedPromise;
            summaryNextFlightEpoch = callerEpoch;
            return queuedPromise;
        }
        const runPromise = (async () => {
            let statusResult = "ok";
            try {
                do {
                    if (pendingExplicitSummaryEpoch === callerEpoch) {
                        pendingExplicitSummaryEpoch = -1;
                    }
                    if (statusPollAuthBlocked || !canUseProtectedApis() || callerEpoch !== statusAccountEpoch) {
                        return callerEpoch !== statusAccountEpoch ? "stale" : "auth_required";
                    }
                    const controller = (typeof AbortController === "function") ? new AbortController() : null;
                    summaryStatusAbortController = controller;
                    statusResult = await fetchKnowledgeBaseStatus({
                        full: false,
                        signal: controller ? controller.signal : undefined,
                    });
                    if (summaryStatusAbortController === controller) {
                        summaryStatusAbortController = null;
                    }
                    if (statusResult === "auth_required" && callerEpoch === statusAccountEpoch) {
                        statusPollAuthBlocked = true;
                        if (pendingExplicitSummaryEpoch === callerEpoch) {
                            pendingExplicitSummaryEpoch = -1;
                        }
                        break;
                    }
                } while (
                    pendingExplicitSummaryEpoch === callerEpoch
                    && !statusPollAuthBlocked
                    && canUseProtectedApis()
                    && callerEpoch === statusAccountEpoch
                );
            } finally {
                if (summaryStatusInFlight === runPromise) {
                    summaryStatusInFlight = null;
                    summaryStatusInFlightEpoch = -1;
                    summaryStatusAbortController = null;
                }
            }
            return statusResult;
        })();
        summaryStatusInFlight = runPromise;
        summaryStatusInFlightEpoch = callerEpoch;
        return runPromise;
    }
    const fetchStatus = () => refreshKnowledgeBaseStatus({ explicit: true });

    function startAuthenticatedBootstrap() {
        refreshKnowledgeBaseStatus();
        fetchOllamaModels();
        loadSessions().then(() => {
            const savedSessionId = sessionStorage.getItem((storageScope === "local" ? "active_session_id" : `active_session_id-${storageScope}`));
            if (savedSessionId && sessionsApiSupported) {
                return openSession(savedSessionId, { autoRestore: true }).catch(() => {
                    sessionStorage.removeItem((storageScope === "local" ? "active_session_id" : `active_session_id-${storageScope}`));
                    currentSessionId = null;
                });
            }
        }).finally(() => {
            isLoadingSession = false;
            btnSend.disabled = isGenerating;
        });
    }

    // Initialize
    if (typeof window !== "undefined" && window.StudyAccount && typeof window.StudyAccount.whenReady === "function") {
        window.StudyAccount.whenReady().then((authState) => {
            if (authState && authState.required && !authState.account) {
                statusPollAuthBlocked = true;
                if (ollamaStatus) {
                    ollamaStatus.textContent = "🔒 Đăng nhập để xem trạng thái mô hình và thư viện";
                    ollamaStatus.className = "status-indicator";
                }
                isLoadingSession = false;
                btnSend.disabled = isGenerating;
                return;
            }
            startAuthenticatedBootstrap();
        });
    } else {
        startAuthenticatedBootstrap();
    }
    setInterval(refreshKnowledgeBaseStatus, 5000);
    if (typeof document !== "undefined" && typeof document.addEventListener === "function") {
        document.addEventListener("visibilitychange", () => {
            if (isDocumentVisible() && !statusPollAuthBlocked && canUseProtectedApis()) {
                refreshKnowledgeBaseStatus();
            }
        });
    }

    // Event Listeners
    userInput.addEventListener("input", () => {
        updateDraftSize();
        userInput.style.height = "auto";
        userInput.style.height = Math.min(userInput.scrollHeight, 96) + "px";
    });

    let isComposing = false;
    userInput.addEventListener("compositionstart", () => {
        isComposing = true;
    });
    userInput.addEventListener("compositionend", () => {
        isComposing = false;
    });
    userInput.addEventListener("blur", () => {
        isComposing = false;
    });

    userInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
            if (e.shiftKey) {
                return;
            }
            if (isComposing || e.isComposing || e.keyCode === 229) {
                return;
            }
            e.preventDefault();
            chatForm.dispatchEvent(new Event("submit"));
        }
    });

    // New Chat buttons
    if (btnClear) {
        btnClear.addEventListener("click", () => {
            if (isGenerating) {
                chatStatus.textContent = "Đang tạo câu trả lời, vui lòng chờ hoàn tất trước khi mở cuộc trò chuyện mới.";
                return;
            }
            startNewChat();
        });
    }
    if (btnNewChatSidebar) {
        btnNewChatSidebar.addEventListener("click", () => {
            if (isGenerating) {
                chatStatus.textContent = "Đang tạo câu trả lời, vui lòng chờ hoàn tất trước khi mở cuộc trò chuyện mới.";
                return;
            }
            startNewChat();
        });
    }

    if (btnRenameSession) {
        btnRenameSession.addEventListener("click", () => {
            if (currentSessionId) {
                renameSessionPrompt(currentSessionId, sessionActiveTitle.textContent);
            }
        });
    }

    if (sessionActiveTitle) {
        sessionActiveTitle.addEventListener("click", () => {
            if (currentSessionId) {
                renameSessionPrompt(currentSessionId, sessionActiveTitle.textContent);
            }
        });
    }

    if (btnSummarizeSession) {
        btnSummarizeSession.addEventListener("click", summarizeCurrentSession);
    }

    if (btnResumeLastQuestion) {
        btnResumeLastQuestion.addEventListener("click", () => {
            closeRecentSourcesMenu();
            if (isGenerating || !latestRestorableTurn) return;
            const draft = userInput.value.trim();
            userInput.value = draft && draft !== latestRestorableTurn.question
                ? `${draft}\n${latestRestorableTurn.question}`
                : latestRestorableTurn.question;
            userInput.dispatchEvent(new Event("input"));
            userInput.focus();
            chatStatus.textContent = "Câu hỏi gần nhất đã được đưa vào ô nhập; bấm Gửi nếu muốn chạy lại với nguồn và chế độ hiện tại.";
        });
    }

    if (btnRecentSourcesToggle) {
        btnRecentSourcesToggle.addEventListener("click", (e) => {
            e.stopPropagation();
            toggleRecentSourcesMenu();
        });
    }

    document.addEventListener("click", (e) => {
        if (recentSourcesWrapper && !recentSourcesWrapper.contains(e.target)) {
            closeRecentSourcesMenu();
        }
    });

    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
            closeRecentSourcesMenu();
        }
    });

    if (processingLevelSelect) {
        try {
            const savedLevel = localStorage.getItem("qa_processing_level");
            if (["standard", "careful"].includes(savedLevel)) processingLevelSelect.value = savedLevel;
            else if (savedLevel === "auto") processingLevelSelect.value = "standard";
        } catch (_) {}
        processingLevelSelect.addEventListener("change", () => {
            try { localStorage.setItem("qa_processing_level", processingLevelSelect.value); } catch (_) {}
        });
    }

    if (btnCloseSummary) {
        btnCloseSummary.addEventListener("click", () => {
            sessionSummaryBox.style.display = "none";
        });
    }

    if (inputSessionSearch) {
        inputSessionSearch.addEventListener("input", (e) => {
            clearTimeout(searchTimeout);
            searchTimeout = setTimeout(() => {
                loadSessions(e.target.value.trim());
            }, 300);
        });
    }

    btnClearHistory.addEventListener("click", async () => {
        if (isGenerating) { chatStatus.textContent = "Chờ câu trả lời hoàn tất trước khi xóa lịch sử."; return; }
        if (!confirm("Xóa toàn bộ các cuộc trò chuyện và lịch sử tra cứu đã lưu trên máy này?")) return;
        try {
            if (sessionsApiSupported) {
                const deletion = await fetch("/api/sessions", { method: "DELETE" });
                if (!deletion.ok) throw new Error("Chưa xóa lịch sử. Có thể một yêu cầu khác đang xử lý.");
            } else {
                const deletion = await fetch("/api/history", { method: "DELETE" });
                if (!deletion.ok) throw new Error("Chưa xóa lịch sử. Có thể một yêu cầu khác đang xử lý.");
            }
            startNewChat();
            loadSessions();
        } catch (e) {
            console.error("Clear history error:", e);
        }
    });

    // Modal open/close
    async function loadKnowledgeBaseModalDetails() {
        if (!kbModal) return "error";
        kbModal.classList.add("active");
        if (!canUseProtectedApis()) {
            if (kbTableBody) {
                kbTableBody.innerHTML = '<tr><td colspan="5" style="text-align:center;">Vui lòng đăng nhập để xem chi tiết thư viện.</td></tr>';
            }
            window.StudyAccount?.openAuthModal?.();
            return "auth_required";
        }
        if (kbTableBody) {
            kbTableBody.innerHTML = '<tr><td colspan="5" style="text-align:center;">Đang tải danh sách tài liệu...</td></tr>';
        }
        if (fullKbStatusInFlight) {
            return fullKbStatusInFlight;
        }
        const activeEpoch = statusAccountEpoch;
        const controller = (typeof AbortController === "function") ? new AbortController() : null;
        fullKbStatusAbortController = controller;
        const reqPromise = (async () => {
            try {
                const statusResult = await fetchKnowledgeBaseStatus({
                    full: true,
                    signal: controller ? controller.signal : undefined,
                });
                if (activeEpoch !== statusAccountEpoch) {
                    return "stale";
                }
                if (statusResult === "auth_required") {
                    statusPollAuthBlocked = true;
                    if (kbTableBody) {
                        kbTableBody.innerHTML = '<tr><td colspan="5" style="text-align:center;">Vui lòng đăng nhập để xem chi tiết thư viện.</td></tr>';
                    }
                    return statusResult;
                }
                if (statusResult !== "ok") {
                    if (kbTableBody) {
                        kbTableBody.innerHTML = '<tr><td colspan="5" style="text-align:center; color:#f87171;">Không thể tải danh sách tài liệu. Vui lòng thử lại. <button type="button" class="btn btn-sm btn-outline btn-kb-retry" style="margin-left:8px;">Thử lại</button></td></tr>';
                        kbTableBody.querySelector?.(".btn-kb-retry")?.addEventListener("click", () => {
                            loadKnowledgeBaseModalDetails();
                        });
                    }
                    return statusResult;
                }
                renderKbTable();
                return "ok";
            } finally {
                if (fullKbStatusAbortController === controller) {
                    fullKbStatusAbortController = null;
                }
                if (fullKbStatusInFlight === reqPromise) {
                    fullKbStatusInFlight = null;
                }
            }
        })();
        fullKbStatusInFlight = reqPromise;
        return reqPromise;
    }

    if (btnOpenKb && kbModal) {
        btnOpenKb.addEventListener("click", loadKnowledgeBaseModalDetails);
    }

    btnCloseKb.addEventListener("click", () => {
        kbModal.classList.remove("active");
    });

    kbModal.addEventListener("click", (e) => {
        if (e.target === kbModal) kbModal.classList.remove("active");
    });

    const btnCopyStoragePath = document.getElementById("btn-copy-storage-path");
    if (btnCopyStoragePath) {
        btnCopyStoragePath.addEventListener("click", async () => {
            const pathEl = document.getElementById("storage-sources-path");
            if (pathEl && pathEl.textContent && pathEl.textContent !== "Đang tải đường dẫn...") {
                try {
                    await navigator.clipboard.writeText(pathEl.textContent);
                    btnCopyStoragePath.textContent = "✅ Đã chép";
                    setTimeout(() => { btnCopyStoragePath.textContent = "📋 Chép"; }, 2000);
                } catch (_) {}
            }
        });
    }

    btnCloseReindex.addEventListener("click", () => {
        if (!btnCloseReindex.disabled) reindexModal.classList.remove("active");
    });

    btnReindex.addEventListener("click", async () => {
        if (btnReindex.disabled) return;
        if (!confirm("Quá trình tái lập chỉ mục sẽ quét lại toàn bộ PDF và bổ sung embedding. Bạn có muốn tiếp tục?")) return;
        btnReindex.disabled = true;
        btnCloseReindex.disabled = true;
        reindexSpinner.style.display = "";
        reindexModal.classList.add("active");
        reindexMsg.textContent = "Đang gửi yêu cầu lập chỉ mục tới máy chủ...";

        try {
            const res = await fetch("/api/index", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ force: false, ocr: true })
            });
            const data = await res.json();
            if (res.ok) {
                reindexMsg.textContent = `✅ Thành công! Đã xử lý ${data.report.total_files} tài liệu, tạo ${data.report.total_chunks_created} đoạn chỉ mục.`;
                setTimeout(() => {
                    reindexModal.classList.remove("active");
                    refreshKnowledgeBaseStatus({ explicit: true });
                }, 2000);
            } else {
                reindexMsg.textContent = `❌ Lỗi: ${data.detail || 'Không xác định'}`;
            }
        } catch (err) {
            reindexMsg.textContent = `❌ Lỗi kết nối: ${err.message}`;
        } finally {
            reindexSpinner.style.display = "none";
            btnCloseReindex.disabled = false;
            btnReindex.disabled = false;
        }
    });

    function submitRecoveryQuery(query, nextScope, verifiedScope = {}) {
        if (isGenerating) return;
        if (nextScope === "library") {
            clearSourceScope();
        } else if ((nextScope === "document" || nextScope === "page") && verifiedScope.document_id) {
            const current = selectedSourcePage;
            selectedSourcePage = {
                doc_id: Number(verifiedScope.document_id),
                page_num: Number(verifiedScope.page_num || current?.page_num || 1),
                title: current?.doc_id === Number(verifiedScope.document_id) ? current.title : `Tài liệu ${verifiedScope.document_id}`,
            };
            selectedSourceMode = nextScope;
            updateSourceScopeLabel();
        }
        const draft = userInput.value;
        userInput.value = query;
        userInput.dispatchEvent(new Event("input"));
        chatForm.dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
        if (draft && draft.trim() && draft.trim() !== query) {
            userInput.value = draft;
            userInput.dispatchEvent(new Event("input"));
        }
    }

    function openSourceLookupWithQuestion(question) {
        if (!userInput.value.trim()) userInput.value = question;
        else if (userInput.value.trim() !== question) userInput.value = `${userInput.value.trim()}\n${question}`;
        userInput.dispatchEvent(new Event("input"));
        document.dispatchEvent(new CustomEvent("app-open-tool-tab", { detail: "practice" }));
        const lookup = document.getElementById("document-query");
        if (lookup && !lookup.value.trim()) lookup.value = question.slice(0, 500);
        lookup?.focus();
        chatStatus.textContent = "Tìm và chọn nguồn để giới hạn lượt truy xuất mới. Câu hỏi gốc vẫn được giữ trong ô nhập và chưa được gửi lại.";
    }

    function addRecoveryActions(assistantMsgEl, query, searchScope, options = {}) {
        if (!assistantMsgEl || assistantMsgEl.querySelector(".qa-recovery-actions")) return;
        const actions = document.createElement("div");
        actions.className = "qa-recovery-actions";
        const kind = searchScope?.kind || "library";
        const addButton = (label, handler) => {
            const button = document.createElement("button");
            button.type = "button";
            button.className = "btn btn-outline btn-sm";
            button.textContent = label;
            button.addEventListener("click", handler);
            actions.appendChild(button);
        };
        const focusQuestionForEdit = () => {
            if (!userInput.value.trim()) userInput.value = query;
            else if (userInput.value.trim() !== query) userInput.value = `${userInput.value.trim()}\n${query}`;
            userInput.dispatchEvent(new Event("input"));
            userInput.focus();
            chatStatus.textContent = "Hãy chỉnh câu hỏi trong ô nhập rồi bấm Gửi.";
        };
        const suggested = Array.isArray(options.suggestedActions) ? options.suggestedActions : [];
        if (suggested.length) {
            for (const item of suggested) {
                const handler = {
                    retry: () => submitRecoveryQuery(query, kind, searchScope || {}),
                    expand_to_document: () => submitRecoveryQuery(query, "document", searchScope),
                    expand_library: () => submitRecoveryQuery(query, "library", searchScope),
                    select_other_document: () => openSourceLookupWithQuestion(query),
                    select_other_page: () => openSourceLookupWithQuestion(query),
                    rephrase_query: focusQuestionForEdit,
                    focus_single_concept: focusQuestionForEdit,
                }[item.action] || (() => openSourceLookupWithQuestion(query));
                addButton(item.label || "Tiếp tục", handler);
            }
        } else if (options.technical) {
            addButton("Thử lại câu hỏi", () => submitRecoveryQuery(query, kind, searchScope || {}));
            addButton("Sửa câu hỏi rồi thử lại", focusQuestionForEdit);
            addButton("Chọn tài liệu hoặc trang khác", () => openSourceLookupWithQuestion(query));
        } else {
            if (kind === "page") {
                addButton("Mở rộng ra toàn tài liệu", () => submitRecoveryQuery(query, "document", searchScope));
                addButton("Tìm trong toàn bộ thư viện", () => submitRecoveryQuery(query, "library", searchScope));
            } else if (kind === "document") {
                addButton("Mở rộng ra toàn bộ thư viện", () => submitRecoveryQuery(query, "library", searchScope));
            }
            addButton("Sửa câu hỏi rồi thử lại", () => {
                focusQuestionForEdit();
            });
            addButton("Chọn trang hoặc tài liệu khác", () => openSourceLookupWithQuestion(query));
        }
        assistantMsgEl.querySelector(".message-body")?.appendChild(actions);
    }

    // Chat form submit
    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        if (isComposing) return;
        const query = userInput.value.trim();
        if (typeof canUseProtectedApis === "function" && !canUseProtectedApis()) {
            chatStatus.textContent = "Vui lòng đăng nhập để gửi câu hỏi.";
            window.StudyAccount?.openAuthModal?.();
            return;
        }
        if (isGenerating) {
            chatStatus.textContent = "Đang xử lý câu hỏi trước. Câu mới được giữ trong ô nhập; bạn gửi lại sau khi câu trước hoàn tất.";
            return;
        }
        if (!query || isLoadingSession) return;
        if (query.length > 4000) {
            chatStatus.textContent = `Câu hỏi dài ${query.length.toLocaleString("vi-VN")} ký tự, vượt quá giới hạn 4.000 ký tự. Vui lòng rút ngắn câu hỏi trước khi gửi.`;
            userInput.focus();
            return;
        }
        chatStatus.textContent = "";
        viewRevision += 1;

        // Snapshot target session ID and generate unique request ID
        const targetSessionId = currentSessionId;
        const requestId = "req_" + Date.now() + "_" + Math.random().toString(36).substring(2, 8);

        // Reset input
        userInput.value = "";
        userInput.style.height = "auto";
        updateDraftSize();

        // Remove welcome card and exit welcome-mode
        const welcomeCard = messagesContainer.querySelector(".welcome-card");
        if (welcomeCard) welcomeCard.remove();
        const qaPanel = document.getElementById("qa-panel");
        if (qaPanel) qaPanel.classList.remove("welcome-mode");

        // Check for attached document from active attachments or current session context
        let activeAttachment = null;
        if (typeof attachmentPreviewRegistry !== "undefined" && attachmentPreviewRegistry && attachmentPreviewRegistry.size > 0) {
            const allAttached = Array.from(attachmentPreviewRegistry.values());
            activeAttachment = currentInspectedAttachment || allAttached[allAttached.length - 1];
        }
        if (!activeAttachment && window.sessionActiveAttachment) {
            activeAttachment = window.sessionActiveAttachment;
        }
        if (!activeAttachment && selectedSourcePage) {
            activeAttachment = {
                filename: selectedSourcePage.filename || selectedSourcePage.clean_title || selectedSourcePage.book_title || "Tài liệu đính kèm",
                doc_id: selectedSourcePage.doc_id,
            };
        }
        if (activeAttachment) {
            window.sessionActiveAttachment = activeAttachment;
        }

        // Append User Message with attachment pill
        appendMessage("user", query, { attachment: activeAttachment });

        // Prepare Assistant Message Placeholder
        const assistantMsgEl = appendMessage("assistant", "");
        const contentDiv = assistantMsgEl.querySelector(".msg-content");
        contentDiv.innerHTML = '<span class="typing-indicator">Đang tra cứu thư viện và soạn câu trả lời...</span>';

        // Clear preview tray in input area for subsequent queries
        if (typeof chatAttachmentPreviewTray !== "undefined" && chatAttachmentPreviewTray) {
            chatAttachmentPreviewTray.replaceChildren();
            chatAttachmentPreviewTray.hidden = true;
        }
        if (typeof attachmentPreviewRegistry !== "undefined" && attachmentPreviewRegistry) {
            attachmentPreviewRegistry.clear();
        }
        currentInspectedAttachment = null;
        if (typeof syncGenerateButtonState === "function") {
            syncGenerateButtonState();
        }

        isGenerating = true;
        chatStatus.textContent = "Đang xử lý một câu hỏi. Bạn có thể soạn câu tiếp theo; câu đó chưa được gửi.";
        btnSend.disabled = true;
        if (btnClear) {
            btnClear.disabled = true;
            btnClear.title = "Đang tạo câu trả lời, vui lòng chờ hoàn tất trước khi mở cuộc trò chuyện mới.";
        }
        if (btnNewChatSidebar) {
            btnNewChatSidebar.disabled = true;
            btnNewChatSidebar.title = "Đang tạo câu trả lời, vui lòng chờ hoàn tất trước khi mở cuộc trò chuyện mới.";
        }

        let provisionalAnswer = "";
        let provisionalCitations = [];
        let accumulatedAnswer = "";
        let completionReceived = false;
        let streamFailed = false;
        let finalCitations = [];
        let responseKind = "";
        let responseScope = {};
        let historyWasTrimmed = false;
        let storedHistoryOmitted = 0;
        let passagesWereTrimmed = false;

        function clearUncommittedUi() {
            provisionalAnswer = "";
            provisionalCitations = [];
            accumulatedAnswer = "";
            finalCitations = [];
            renderCitations(assistantMsgEl, []);
        }

        let composerUnlocked = false;
        function unlockComposer() {
            if (composerUnlocked) return;
            composerUnlocked = true;
            isGenerating = false;
            if (!completionReceived) {
                if (userInput.value.trim()) {
                    chatStatus.textContent = "Lượt xử lý gặp lỗi. Câu bạn đang soạn được giữ nguyên; dùng các nút bên dưới câu trả lời để thử lại hoặc sửa câu trước.";
                } else {
                    chatStatus.textContent = "Lượt xử lý gặp lỗi. Dùng các nút bên dưới câu trả lời để thử lại, sửa câu hỏi hoặc chọn nguồn khác.";
                }
            } else if (userInput.value.trim()) {
                chatStatus.textContent = "Câu trước đã hoàn tất. Câu bạn đang soạn chưa được gửi.";
            } else {
                chatStatus.textContent = "";
            }
            btnSend.disabled = false;
            if (btnClear) {
                btnClear.disabled = false;
                btnClear.title = "Bắt đầu cuộc trò chuyện mới";
            }
            if (btnNewChatSidebar) {
                btnNewChatSidebar.disabled = false;
                btnNewChatSidebar.title = "Bắt đầu cuộc trò chuyện mới";
            }
        }

        try {
            const reqBody = {
                query: query,
                temperature: 0.2,
                processing_level: processingLevelSelect?.value || "standard",
                session_id: targetSessionId,
                request_id: requestId
            };
            if (activeAttachment && activeAttachment.filename) {
                reqBody.attachment_filename = activeAttachment.filename;
                const docId = Number.isInteger(activeAttachment.doc_id)
                    ? activeAttachment.doc_id
                    : (Number.isInteger(activeAttachment.material?.doc_id) ? activeAttachment.material.doc_id : null);
                const matId = activeAttachment.material_id
                    || (typeof activeAttachment.id === "string" && !docId ? activeAttachment.id : null)
                    || activeAttachment.material?.id;

                if (!selectedSourcePage) {
                    if (docId) {
                        reqBody.source_document_id = docId;
                    } else if (matId) {
                        reqBody.material_id = matId;
                    }
                }
            }
            if (selectedSourcePage) {
                if (Number.isInteger(selectedSourcePage.doc_id)) {
                    reqBody.source_document_id = selectedSourcePage.doc_id;
                } else if (selectedSourcePage.material_id) {
                    reqBody.material_id = selectedSourcePage.material_id;
                }
                if (selectedSourceMode === "page") reqBody.source_page_num = selectedSourcePage.page_num;
            }
            if (!sessionsApiSupported && clientChatHistory.length > 0) {
                reqBody.chat_history = clientChatHistory.slice(-6);
            }

            const response = await fetch("/api/chat/stream", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(reqBody)
            });

            if (!response.ok) {
                if (response.status === 503) {
                    let errMsg = "GPU hiện đang bận huấn luyện mô hình MLX LoRA. Vui lòng thử lại sau ít phút.";
                    try {
                        const errData = await response.json();
                        if (errData.detail) errMsg = errData.detail;
                    } catch (_) {}
                    throw new Error(errMsg);
                }
                if (response.status === 422) {
                    let errMsg = "Câu hỏi vượt quá giới hạn 4.000 ký tự hoặc dữ liệu không hợp lệ. Vui lòng kiểm tra lại.";
                    try {
                        const errData = await response.json();
                        if (typeof errData.detail === "string") errMsg = errData.detail;
                        else if (Array.isArray(errData.detail) && errData.detail[0]?.msg) errMsg = errData.detail[0].msg;
                    } catch (_) {}
                    throw new Error(errMsg);
                }
                let detail = `Mã lỗi máy chủ: ${response.status}`;
                try { const data = await response.json(); if (typeof data.detail === "string") detail = data.detail; } catch (_) {}
                throw new Error(detail);
            }

            const reader = response.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let buffer = "";

            function handleEvent(event) {
                if (event.type === "provisional") {
                    if (completionReceived || streamFailed || accumulatedAnswer) {
                        return;
                    }
                    if (typeof event.text === "string" && event.text) {
                        provisionalAnswer = event.text;
                    } else if (typeof event.content === "string") {
                        provisionalAnswer += event.content;
                    }
                    if (Array.isArray(event.citations)) {
                        provisionalCitations = event.citations;
                    }
                    if (provisionalAnswer) {
                        contentDiv.innerHTML = renderMarkdown(provisionalAnswer);
                    }
                    renderCitations(assistantMsgEl, provisionalCitations);
                    scrollToBottom();
                } else if (event.type === "token") {
                    provisionalAnswer = "";
                    provisionalCitations = [];
                    if (accumulatedAnswer === "") {
                        contentDiv.innerHTML = "";
                    }
                    accumulatedAnswer += event.content || "";
                    contentDiv.innerHTML = renderMarkdown(accumulatedAnswer);
                    renderCitations(assistantMsgEl, finalCitations);
                    scrollToBottom();
                } else if (event.type === "citations") {
                    finalCitations = Array.isArray(event.citations) ? event.citations : [];
                    if (accumulatedAnswer || provisionalAnswer || !finalCitations.length) {
                        renderCitations(assistantMsgEl, finalCitations);
                    }
                } else if (event.type === "crisis") {
                    provisionalAnswer = "";
                    provisionalCitations = [];
                    finalCitations = [];
                    renderCitations(assistantMsgEl, []);
                    accumulatedAnswer = event.content;
                    assistantMsgEl.querySelector(".message-body")?.classList.add("crisis-box");
                    contentDiv.innerHTML = renderMarkdown(accumulatedAnswer);
                } else if (event.type === "context") {
                    if (event.scope === "stored_history_window") storedHistoryOmitted = Number(event.history_turns_omitted || 0);
                    else showContextUsage({...event, store_history_turns_omitted: storedHistoryOmitted + Number(event.store_history_turns_omitted || 0)});
                    if (event.history_turns_omitted || event.store_history_turns_omitted) historyWasTrimmed = true;
                    if (event.passages_omitted) passagesWereTrimmed = true;
                } else if (event.type === "done") {
                    completionReceived = true;
                    provisionalAnswer = "";
                    provisionalCitations = [];
                    responseKind = event.response_kind || "";
                    responseScope = event.search_scope || {};
                    if (typeof event.replace_answer === "string") {
                        accumulatedAnswer = event.replace_answer;
                        contentDiv.innerHTML = renderMarkdown(accumulatedAnswer);
                    } else if (event.cached_replay && event.answer) {
                        accumulatedAnswer = event.answer;
                        contentDiv.innerHTML = renderMarkdown(accumulatedAnswer);
                    } else if (!accumulatedAnswer && typeof event.answer === "string") {
                        accumulatedAnswer = event.answer;
                        contentDiv.innerHTML = renderMarkdown(accumulatedAnswer);
                    }
                    if (Array.isArray(event.citations)) {
                        finalCitations = event.citations;
                    }
                    if (event.is_truncated) {
                        const truncNotice = document.createElement("div");
                        truncNotice.className = "truncation-warning";
                        truncNotice.style.cssText = "margin-top: 8px; font-size: 0.85rem; color: #b45309; background: #fef3c7; border: 1px solid #fde68a; border-radius: 6px; padding: 4px 8px;";
                        truncNotice.textContent = "⚠️ Câu trả lời đạt giới hạn token tối đa nên có thể chưa hoàn tất trọn vẹn.";
                        assistantMsgEl.querySelector(".message-body")?.appendChild(truncNotice);
                    }
                    renderCitations(assistantMsgEl, finalCitations);
                    if (event.resolved_processing_level) {
                        const metaBox = document.createElement("div");
                        metaBox.className = "processing-meta text-muted";
                        metaBox.style.cssText = "margin-top: 6px; font-size: 0.8rem; color: var(--text-muted, #6b7280);";
                        const levelLabel = event.resolved_processing_level === "careful" ? "Kiểm tra kỹ" : "Nhanh";
                        let statusText = "";
                        if (event.check_status === "verified") {
                            statusText = " · Đã qua đối chiếu tự động";
                        } else if (event.check_status === "partially_verified") {
                            statusText = " · Đối chiếu một phần";
                        } else if (event.check_status === "unverified") {
                            statusText = " · Chưa xác minh";
                        }
                        const callsText = event.generation_calls ? ` (${event.generation_calls} lượt xử lý)` : "";
                        metaBox.textContent = `Mức xử lý: ${levelLabel}${statusText}${callsText}`;
                        assistantMsgEl.querySelector(".message-body")?.appendChild(metaBox);
                    }
                    if (event.suggest_careful && event.resolved_processing_level !== "careful") {
                        const suggBox = document.createElement("div");
                        suggBox.className = "careful-suggestion-card";
                        suggBox.style.cssText = "margin-top: 8px; padding: 8px 12px; background: rgba(59, 130, 246, 0.08); border: 1px solid rgba(59, 130, 246, 0.25); border-radius: 6px; font-size: 0.82rem; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;";
                        const msgText = document.createElement("span");
                        msgText.textContent = event.careful_suggestion || "💡 Câu hỏi có nhiều ý hoặc yêu cầu đối chiếu sâu. Bạn có thể chọn mức 'Kiểm tra kỹ' để đối chiếu kỹ hơn.";
                        suggBox.appendChild(msgText);
                        const switchBtn = document.createElement("button");
                        switchBtn.type = "button";
                        switchBtn.className = "btn-switch-careful";
                        switchBtn.textContent = "Chuyển sang Kiểm tra kỹ";
                        switchBtn.style.cssText = "padding: 4px 10px; font-size: 0.8rem; border-radius: 4px; border: 1px solid var(--primary, #3b82f6); background: var(--primary, #3b82f6); color: #fff; cursor: pointer; white-space: nowrap;";
                        switchBtn.addEventListener("click", () => {
                            if (processingLevelSelect) {
                                processingLevelSelect.value = "careful";
                                try { localStorage.setItem("qa_processing_level", "careful"); } catch (_) {}
                            }
                            switchBtn.textContent = "Đã chọn Kiểm tra kỹ ✓";
                            switchBtn.disabled = true;
                            switchBtn.style.opacity = "0.7";
                            switchBtn.style.cursor = "default";
                        });
                        suggBox.appendChild(switchBtn);
                        assistantMsgEl.querySelector(".message-body")?.appendChild(suggBox);
                    }
                    if (responseKind === "insufficient_evidence") {
                        addRecoveryActions(assistantMsgEl, query, responseScope, {
                            suggestedActions: event.suggested_actions || [],
                        });
                    }
                    if (historyWasTrimmed || passagesWereTrimmed) {
                        const notice = document.createElement("div");
                        notice.className = "context-trim-notice";
                        notice.textContent = historyWasTrimmed
                            ? "Một phần lịch sử hội thoại đã không được đưa vào ngữ cảnh của lượt này. Nêu lại ý cần tiếp tục nếu thiếu thông tin; citation từ lượt trước không được dùng làm bằng chứng mới."
                            : "Một số đoạn truy xuất không vừa cửa sổ ngữ cảnh. Câu trả lời dùng các đoạn đã được đưa vào và kiểm tra trong lượt này.";
                        assistantMsgEl.querySelector(".message-body")?.appendChild(notice);
                    }
                    // Update session ID if newly created
                    if (event.session_id) {
                        currentSessionId = event.session_id;
                        sessionStorage.setItem((storageScope === "local" ? "active_session_id" : `active_session_id-${storageScope}`), event.session_id);
                        if (sessionActiveTitle) sessionActiveTitle.textContent = event.session_title || "Cuộc trò chuyện";
                        if (sessionBar) sessionBar.style.display = "flex";
                        loadSessions(inputSessionSearch ? inputSessionSearch.value.trim() : "");
                    } else if (
                        !sessionsApiSupported
                        && accumulatedAnswer
                        && !event.is_truncated
                        && responseKind !== "generation_failed"
                        && responseKind !== "technical_error"
                    ) {
                        clientChatHistory.push({ role: "user", content: query });
                        clientChatHistory.push({ role: "assistant", content: accumulatedAnswer });
                    }
                    try {
                        renderResumeControls({ question: query, citations: finalCitations });
                    } catch (rcErr) {
                        console.error("renderResumeControls error:", rcErr);
                    }
                } else if (event.type === "error") {
                    streamFailed = true;
                    clearUncommittedUi();
                    const prefix = event.gpu_busy ? "⚠️" : "❌ Lỗi:";
                    contentDiv.innerHTML = renderMarkdown(`${prefix} ${event.content || "Lượt xử lý chưa hoàn tất."}`);
                    responseKind = event.response_kind || "technical_error";
                    responseScope = event.search_scope || {};
                    addRecoveryActions(assistantMsgEl, query, responseScope, {
                        technical: true,
                        suggestedActions: event.suggested_actions || [],
                    });
                }
            }

            function processRawLine(line) {
                if (!line.startsWith("data: ")) return;
                const jsonStr = line.replace(/^data: /, "").trim();
                if (!jsonStr) return;
                let event;
                try {
                    event = JSON.parse(jsonStr);
                } catch (pe) {
                    console.error("Parse event error:", pe);
                    return;
                }
                try {
                    handleEvent(event);
                } catch (handlerErr) {
                    console.error("Event handler error:", handlerErr);
                    if (!completionReceived) {
                        streamFailed = true;
                    }
                }
            }

            const setStreamEofMarker = (val) => {
                if (chatForm && typeof chatForm.setAttribute === "function") {
                    chatForm.setAttribute("data-last-stream-eof", val);
                }
            };
            setStreamEofMarker("pending");

            while (true) {
                const { done, value } = await reader.read();
                if (value) {
                    buffer += decoder.decode(value, { stream: !done });
                    const lines = buffer.split("\n\n");
                    buffer = lines.pop() || "";

                    for (const line of lines) {
                        processRawLine(line);
                    }
                }
                if (completionReceived || streamFailed) {
                    unlockComposer();
                    userInput.focus();
                }
                if (done) {
                    buffer += decoder.decode();
                    if (buffer.trim()) {
                        const remainingLines = buffer.split("\n\n");
                        for (const line of remainingLines) {
                            processRawLine(line);
                        }
                    }
                    setStreamEofMarker("eof");
                    break;
                }
            }

            if (!completionReceived && !streamFailed) {
                buffer += decoder.decode();
                if (buffer.trim()) {
                    const remainingLines = buffer.split("\n\n");
                    for (const line of remainingLines) {
                        processRawLine(line);
                    }
                }
            }

            if (!completionReceived && !streamFailed) {
                throw new Error("Kết nối kết thúc trước khi câu trả lời hoàn tất. Kết quả chưa được xác nhận; hãy mở lại phiên để kiểm tra trước khi gửi lại.");
            }
        } catch (err) {
            if (!completionReceived) {
                clearUncommittedUi();
                const isBusy = err.message.includes("GPU") || err.message.includes("bận");
                const prefix = isBusy ? "⚠️" : "❌";
                const errorText = document.createElement("p");
                errorText.className = isBusy ? "text-warning" : "text-danger";
                errorText.textContent = `${prefix} ${err.message}`;
                contentDiv.innerHTML = renderMarkdown(`${prefix} ${err.message}`);
                if (typeof contentDiv.replaceChildren === "function") {
                    contentDiv.replaceChildren(errorText);
                }
                const failedScope = responseScope.kind ? responseScope : (selectedSourcePage ? {
                    kind: selectedSourceMode,
                    document_id: selectedSourcePage.doc_id,
                    ...(selectedSourceMode === "page" ? { page_num: selectedSourcePage.page_num } : {}),
                } : { kind: "library" });
                addRecoveryActions(assistantMsgEl, query, failedScope, { technical: true });
            } else {
                if (chatForm && typeof chatForm.setAttribute === "function") {
                    chatForm.setAttribute("data-last-stream-eof", `error:${err && err.message ? err.message : err}`);
                }
                console.error("Post-completion stream error:", err);
            }
        } finally {
            unlockComposer();
            userInput.focus();
        }
    });

    // =========================================================================
    // Session & History Handlers
    // =========================================================================

    let currentSessionOffset = 0;
    async function loadSessions(searchQuery = "", offset = 0, append = false) {
        if (!canUseProtectedApis()) {
            return;
        }
        // Capability detection on first load
        if (sessionsApiSupported === null) {
            try {
                const testRes = await fetch("/api/sessions?limit=1");
                if (testRes.status === 401) {
                    if (historyList) {
                        historyList.textContent = "Đăng nhập để xem lịch sử trò chuyện.";
                    }
                    return;
                }
                sessionsApiSupported = testRes.ok;
            } catch (_) {
                sessionsApiSupported = false;
            }
        }

        if (!sessionsApiSupported) {
            return fetchLegacyHistory();
        }

        try {
            if (!canUseProtectedApis()) {
                return;
            }
            const limit = 50;
            const url = searchQuery
                ? `/api/sessions/search?q=${encodeURIComponent(searchQuery)}&limit=${limit}&offset=${offset}`
                : `/api/sessions?limit=${limit}&offset=${offset}`;
            const res = await fetch(url);
            if (res.status === 401) {
                statusPollAuthBlocked = true;
                if (historyList) {
                    historyList.textContent = "Đăng nhập để xem lịch sử trò chuyện.";
                }
                return;
            }
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            const items = data.items || [];

            if (!append) {
                historyList.replaceChildren();
                currentSessionOffset = 0;
            }
            currentSessionOffset = offset + items.length;

            if (!append && !items.length) {
                historyList.textContent = searchQuery ? "Không tìm thấy cuộc trò chuyện phù hợp." : "Chưa có cuộc trò chuyện nào.";
                return;
            }

            const oldMoreBtn = document.getElementById("btn-load-more-sessions");
            if (oldMoreBtn) oldMoreBtn.remove();

            let hasLegacyDivider = false;
            items.forEach((s) => {
                if (s.is_legacy && !hasLegacyDivider && !searchQuery) {
                    const divider = document.createElement("div");
                    divider.className = "legacy-history-divider";
                    divider.textContent = "📜 Lịch sử cũ (đơn lượt)";
                    historyList.appendChild(divider);
                    hasLegacyDivider = true;
                }

                const itemEl = document.createElement("div");
                itemEl.className = "session-item" + (s.id === currentSessionId ? " active" : "");
                itemEl.dataset.sessionId = s.id;

                const infoBtn = document.createElement("button");
                infoBtn.className = "session-info";

                const titleSpan = document.createElement("span");
                titleSpan.className = "session-title-text";
                titleSpan.textContent = s.title || "Cuộc trò chuyện";
                titleSpan.title = s.title;

                const metaDiv = document.createElement("div");
                metaDiv.className = "session-meta";

                const badge = document.createElement("span");
                badge.className = "session-badge";
                badge.textContent = `${s.turn_count || 1} lượt`;

                const timeSpan = document.createElement("span");
                timeSpan.textContent = formatTime(s.updated_at);

                metaDiv.append(badge, timeSpan);
                infoBtn.append(titleSpan, metaDiv);

                const actionsDiv = document.createElement("div");
                actionsDiv.className = "session-actions";

                const btnRen = document.createElement("button");
                btnRen.className = "session-action-btn";
                btnRen.textContent = "✏️";
                btnRen.title = "Đổi tên cuộc trò chuyện";
                btnRen.onclick = (e) => {
                    e.stopPropagation();
                    renameSessionPrompt(s.id, s.title);
                };

                const btnDel = document.createElement("button");
                btnDel.className = "session-action-btn btn-del";
                btnDel.textContent = "×";
                btnDel.title = "Xóa cuộc trò chuyện";
                btnDel.onclick = (e) => {
                    e.stopPropagation();
                    deleteSession(s.id);
                };

                actionsDiv.append(btnRen, btnDel);
                itemEl.append(infoBtn, actionsDiv);

                infoBtn.onclick = () => openSession(s.id);
                historyList.appendChild(itemEl);
            });

            if (data.total > currentSessionOffset) {
                const moreBtn = document.createElement("button");
                moreBtn.id = "btn-load-more-sessions";
                moreBtn.className = "btn btn-sm";
                moreBtn.style.cssText = "width: 100%; margin: 8px 0; font-size: 0.78rem; background: var(--bg-card);";
                moreBtn.textContent = `Tải thêm (${currentSessionOffset}/${data.total})...`;
                moreBtn.onclick = () => loadSessions(searchQuery, currentSessionOffset, true);
                historyList.appendChild(moreBtn);
            }
        } catch (err) {
            if (!canUseProtectedApis()) {
                return;
            }
            console.error("Lỗi tải danh sách phiên:", err);
            fetchLegacyHistory();
        }
    }

    async function openSession(sessionId, options = {}) {
        const autoRestore = Boolean(options && options.autoRestore);
        if (!autoRestore) {
            document.dispatchEvent(new Event("app-show-qa"));
        }
        if (isGenerating) {
            alert("Đang tạo câu trả lời, vui lòng chờ hoàn tất trước khi chuyển cuộc trò chuyện.");
            return;
        }
        const draftText = userInput.value;
        const requestedView = ++viewRevision;
        isLoadingSession = true;
        btnSend.disabled = true;
        try {
            const res = await fetch(`/api/sessions/${sessionId}`);
            if (requestedView !== viewRevision) return;
            if (!res.ok) {
                if (res.status === 404) {
                    sessionStorage.removeItem((storageScope === "local" ? "active_session_id" : `active_session_id-${storageScope}`));
                    currentSessionId = null;
                    if (!autoRestore) {
                        startNewChat();
                    } else {
                        startNewChat({ autoRestore: true });
                    }
                }
                throw new Error("Không thể tải cuộc trò chuyện");
            }
            const data = await res.json();
            if (requestedView !== viewRevision || isGenerating) return;

            currentSessionId = data.id;
            resetContextUsage();
            sessionStorage.setItem((storageScope === "local" ? "active_session_id" : `active_session_id-${storageScope}`), data.id);
            sessionActiveTitle.textContent = data.title || "Cuộc trò chuyện";
            sessionBar.style.display = "flex";

            if (data.summary) {
                sessionSummaryText.textContent = "Tóm tắt dựa trên ngữ cảnh có giới hạn: " + data.summary;
                sessionSummaryBox.style.display = "block";
            } else {
                sessionSummaryBox.style.display = "none";
            }

            // Render all turns in order
            messagesContainer.innerHTML = "";
            const qaPanel = document.getElementById("qa-panel");
            if (qaPanel) qaPanel.classList.remove("welcome-mode");
            const turns = data.turns || [];
            const latestCitedTurn = [...turns].reverse().find(turn => Array.isArray(turn.citations) && turn.citations.length);
            renderResumeControls(turns.length ? turns[turns.length - 1] : null, latestCitedTurn?.citations || []);
            turns.forEach(turn => {
                let turnAttachment = null;
                const scope = turn.search_scope || {};
                const attFilename = scope.attachment_filename
                    || ((scope.kind === "document" || scope.kind === "material") && Array.isArray(turn.citations) && turn.citations[0]?.filename)
                    || null;
                if (attFilename) {
                    turnAttachment = {
                        filename: attFilename,
                        doc_id: scope.document_id || (Array.isArray(turn.citations) && turn.citations[0]?.doc_id) || null,
                        material_id: scope.material_id || (Array.isArray(turn.citations) && turn.citations[0]?.material_id) || null,
                        is_private: Boolean(scope.material_id || (Array.isArray(turn.citations) && turn.citations[0]?.is_private)),
                    };
                    window.sessionActiveAttachment = turnAttachment;
                }
                appendMessage("user", turn.question, { attachment: turnAttachment });
                const asstEl = appendMessage("assistant", turn.answer);
                if (turn.citations && turn.citations.length > 0) {
                    renderCitations(asstEl, turn.citations);
                }
            });

            // Update active state in sidebar
            document.querySelectorAll(".session-item").forEach(el => {
                el.classList.toggle("active", el.dataset.sessionId === currentSessionId);
            });
            scrollToBottom();
            if (autoRestore && draftText && !userInput.value) {
                userInput.value = draftText;
            }
        } catch (err) {
            console.error("Open session error:", err);
        } finally {
            if (requestedView === viewRevision) {
                isLoadingSession = false;
                btnSend.disabled = isGenerating;
            }
        }
    }

    function startNewChat(options = {}) {
        const autoRestore = Boolean(options && options.autoRestore);
        if (!autoRestore) {
            document.dispatchEvent(new Event("app-show-qa"));
        }
        if (isGenerating) {
            chatStatus.textContent = "Đang tạo câu trả lời, vui lòng chờ hoàn tất trước khi mở cuộc trò chuyện mới.";
            return;
        }
        viewRevision += 1;
        isLoadingSession = false;
        btnSend.disabled = false;
        currentSessionId = null;
        resetContextUsage();
        sessionStorage.removeItem((storageScope === "local" ? "active_session_id" : `active_session_id-${storageScope}`));
        clientChatHistory = [];
        window.sessionActiveAttachment = null;
        renderResumeControls(null);
        clearSourceScope();
        if (sessionActiveTitle) sessionActiveTitle.textContent = "Cuộc trò chuyện";
        if (sessionBar) sessionBar.style.display = "none";
        if (sessionSummaryBox) sessionSummaryBox.style.display = "none";
        if (sessionSummaryText) sessionSummaryText.textContent = "";
        const qaPanel = document.getElementById("qa-panel");
        if (qaPanel) qaPanel.classList.add("welcome-mode");
        if (messagesContainer) {
            messagesContainer.innerHTML = initialWelcomeHTML || `
                <div class="message assistant welcome-card">
                    <div class="arym-spatial-hero">
                        <div class="arym-hero-lens-badge">ARYM · Adaptive Revision Yields Mastery</div>
                        <h3>Xin chào! Bạn muốn học gì hôm nay?</h3>
                    </div>
                </div>
            `;
        }
        document.querySelectorAll(".session-item").forEach(el => el.classList.remove("active"));
        userInput.value = "";
        userInput.style.height = "auto";
        updateDraftSize();
        chatStatus.textContent = "";
        if (!autoRestore) {
            userInput.focus();
        }
    }

    async function renameSessionPrompt(sid, oldTitle) {
        const newTitle = await new Promise((resolve) => {
            const dialog = document.createElement("dialog");
            dialog.className = "session-rename-dialog";
            dialog.innerHTML = '<form method="dialog"><label for="session-rename-input">Tên cuộc trò chuyện</label><input id="session-rename-input" maxlength="120" required><div><button value="cancel" formnovalidate>Hủy</button><button value="save">Lưu tên</button></div></form>';
            const input = dialog.querySelector("input");
            input.value = oldTitle || "";
            dialog.addEventListener("close", () => {
                resolve(dialog.returnValue === "save" ? input.value : null);
                dialog.remove();
            }, { once: true });
            document.body.appendChild(dialog);
            dialog.showModal();
            input.focus();
            input.select();
        });
        if (!newTitle || !newTitle.trim() || newTitle.trim() === oldTitle) return;
        try {
            const res = await fetch(`/api/sessions/${sid}`, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: newTitle.trim() })
            });
            if (res.ok) {
                if (currentSessionId === sid) {
                    sessionActiveTitle.textContent = newTitle.trim();
                }
                loadSessions(inputSessionSearch ? inputSessionSearch.value.trim() : "");
            }
        } catch (err) {
            console.error("Rename session error:", err);
        }
    }

    async function deleteSession(sid) {
        if (isGenerating) { chatStatus.textContent = "Chờ câu trả lời hoàn tất trước khi xóa cuộc trò chuyện."; return; }
        if (!confirm("Xóa cuộc trò chuyện này và toàn bộ các lượt hỏi đáp bên trong?")) return;
        try {
            const res = await fetch(`/api/sessions/${sid}`, { method: "DELETE" });
            if (res.ok) {
                if (currentSessionId === sid) {
                    sessionStorage.removeItem((storageScope === "local" ? "active_session_id" : `active_session_id-${storageScope}`));
                    startNewChat();
                }
                loadSessions(inputSessionSearch ? inputSessionSearch.value.trim() : "");
            }
        } catch (err) {
            console.error("Delete session error:", err);
        }
    }

    async function summarizeCurrentSession() {
        if (!currentSessionId || isGenerating || isLoadingSession) return;
        const summarySessionId = currentSessionId;
        const summaryView = viewRevision;
        btnSummarizeSession.disabled = true;
        btnSummarizeSession.textContent = "⏳ Đang tóm tắt...";
        try {
            const res = await fetch(`/api/sessions/${summarySessionId}/summarize`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({})
            });
            if (!res.ok) throw new Error(`HTTP ${res.status}`);
            const data = await res.json();
            if (summarySessionId !== currentSessionId || summaryView !== viewRevision) return;
            if (data.status === "stale_revision") {
                alert("Phiên trò chuyện đã có cập nhật mới trong khi đang tóm tắt. Vui lòng bấm tóm tắt lại.");
            } else if (data.status === "gpu_busy") {
                alert("GPU hiện đang bận. Nội dung phiên vẫn được lưu; bạn có thể bấm Tóm tắt lại sau khi GPU sẵn sàng.");
            } else if (data.status === "failed") {
                alert("Tóm tắt chưa thành công: " + (data.reason || data.error || "Lỗi mô hình"));
            } else {
                if (data.summary) {
                    sessionSummaryText.textContent = "Tóm tắt dựa trên ngữ cảnh có giới hạn: " + data.summary;
                    sessionSummaryBox.style.display = "block";
                }
                if (data.title) {
                    sessionActiveTitle.textContent = data.title;
                }
            }
            loadSessions(inputSessionSearch ? inputSessionSearch.value.trim() : "");
        } catch (err) {
            alert("Không thể tóm tắt: " + err.message);
        } finally {
            btnSummarizeSession.disabled = false;
            btnSummarizeSession.textContent = "📝 Tóm tắt chủ đề";
        }
    }

    async function fetchLegacyHistory() {
        if (!canUseProtectedApis()) {
            return;
        }
        try {
            const response = await fetch("/api/history");
            if (response.status === 401) {
                statusPollAuthBlocked = true;
                if (historyList) {
                    historyList.textContent = "Đăng nhập để xem lịch sử trò chuyện.";
                }
                return;
            }
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            const { items } = await response.json();
            historyList.replaceChildren();
            if (!items || !items.length) {
                historyList.textContent = "Chưa có lượt tra cứu nào.";
                return;
            }
            items.forEach((saved) => {
                const row = document.createElement("div");
                row.className = "history-item";
                row.dataset.historyId = saved.id;
                const open = document.createElement("button");
                open.className = "history-open";
                open.textContent = saved.question;
                open.title = `${new Date(saved.created_at).toLocaleString("vi-VN")} · ${saved.model}`;
                const remove = document.createElement("button");
                remove.className = "history-delete";
                remove.textContent = "×";
                remove.title = "Xóa lượt tra cứu này";
                remove.onclick = async (e) => {
                    e.stopPropagation();
                    const res = await fetch(`/api/history/${saved.id}`, { method: "DELETE" });
                    if (res.ok) fetchLegacyHistory();
                };
                open.onclick = async () => {
                    if (isGenerating) return;
                    const requestedView = ++viewRevision;
                    const res = await fetch(`/api/history/${saved.id}`);
                    if (!res.ok) return;
                    const data = await res.json();
                    if (requestedView !== viewRevision || isGenerating) return;
                    currentSessionId = null;
                    sessionStorage.removeItem((storageScope === "local" ? "active_session_id" : `active_session_id-${storageScope}`));
                    clientChatHistory = [
                        { role: "user", content: data.question },
                        { role: "assistant", content: data.answer }
                    ];
                    sessionBar.style.display = "none";
                    sessionSummaryBox.style.display = "none";
                    messagesContainer.innerHTML = "";
                    appendMessage("user", data.question);
                    const asst = appendMessage("assistant", data.answer);
                    if (data.citations) renderCitations(asst, data.citations);
                };
                row.append(open, remove);
                historyList.appendChild(row);
            });
        } catch (_) {
            historyList.textContent = "Chưa tải được lịch sử.";
        }
    }

    function formatTime(isoStr) {
        if (!isoStr) return "";
        try {
            const d = new Date(isoStr);
            const now = new Date();
            const diffMin = Math.floor((now - d) / 60000);
            if (diffMin < 1) return "Vừa xong";
            if (diffMin < 60) return `${diffMin}p trước`;
            const diffHour = Math.floor(diffMin / 60);
            if (diffHour < 24) return `${diffHour}h trước`;
            return d.toLocaleDateString("vi-VN", { day: "numeric", month: "numeric" });
        } catch (_) {
            return "";
        }
    }

    const renderedCitationBoxes = new WeakMap();

    function renderCitations(assistantMsgEl, citations) {
        const prev = renderedCitationBoxes.get(assistantMsgEl);
        const hasCitations = Array.isArray(citations) && citations.length > 0;
        const nextSig = hasCitations ? JSON.stringify(citations) : "";
        if (prev && prev.sig === nextSig) return;
        const msgBody = assistantMsgEl?.querySelector?.(".message-body");
        function detachPrevBox(box) {
            if (!box) return;
            box.innerHTML = "";
            box.remove?.();
            if (msgBody && Array.isArray(msgBody.children)) {
                const idx = msgBody.children.indexOf(box);
                if (idx >= 0) msgBody.children.splice(idx, 1);
            }
        }
        if (!hasCitations) {
            if (prev?.box) {
                detachPrevBox(prev.box);
                renderedCitationBoxes.delete(assistantMsgEl);
            }
            return;
        }
        if (!msgBody) return;
        const citBox = document.createElement("div");
        citBox.className = "citations-block";
        const heading = document.createElement("strong");
        heading.className = "citations-heading";
        heading.textContent = "📚 Đối chiếu với tài liệu gốc:";
        citBox.appendChild(heading);
        citations.forEach((c, index) => {
            const detail = document.createElement("details");
            detail.className = "citation-detail";
            detail.open = index === 0;
            const summary = document.createElement("summary");
            summary.className = "citation-summary";
            const page = Number(c.page_num || c.page);
            const fname = c.filename || "";
            const isPdf = Boolean(fname.toLowerCase().endsWith(".pdf"));
            const isPptx = Boolean(fname.toLowerCase().endsWith(".pptx"));
            const isDocx = Boolean(fname.toLowerCase().endsWith(".docx"));
            const unitLabel = isPdf ? "trang" : (isPptx ? "slide" : "phần");
            summary.textContent = `[${c.id || 'S'}] ${c.book_title || c.filename || c.book || ''} · ${unitLabel} ${page || '?'}`;
            detail.appendChild(summary);
            if (c.page_quality?.needs_review) {
                const notice = document.createElement("p");
                notice.className = "source-review-notice context-trim-notice";
                notice.textContent = "Trang nguồn này chưa được duyệt đầy đủ. Cần đối chiếu với tài liệu gốc, nhất là hình, bảng và công thức.";
                detail.appendChild(notice);
            }
            if (Array.isArray(c.claims) && c.claims.length > 0) {
                const claimsContainer = document.createElement("div");
                claimsContainer.className = "citation-claims-block";
                const claimsHeading = document.createElement("div");
                claimsHeading.className = "citation-claims-heading";
                claimsHeading.textContent = "Nhận định gắn nguồn:";
                claimsContainer.appendChild(claimsHeading);
                const claimsList = document.createElement("ul");
                claimsList.className = "citation-claims-list";
                c.claims.forEach(claim => {
                    if (typeof claim === "string" && claim.trim()) {
                        const li = document.createElement("li");
                        li.textContent = claim.trim();
                        claimsList.appendChild(li);
                    }
                });
                claimsContainer.appendChild(claimsList);
                detail.appendChild(claimsContainer);
            }
            const evidenceQuotes = Array.isArray(c.evidence_quotes)
                ? c.evidence_quotes.filter(text => typeof text === "string" && text.trim())
                : [];
            const sourcePassage = evidenceQuotes.length
                ? [...new Set(evidenceQuotes)].join("\n\n")
                : (typeof c.snippet === "string" ? c.snippet.trim() : "");
            if (sourcePassage) {
                const quote = document.createElement("blockquote");
                quote.className = "citation-snippet";
                quote.textContent = sourcePassage;
                detail.appendChild(quote);
            }
            async function attachOriginalPage() {
                if (c.material_id || c.is_private) {
                    const downloadUrl = c.download_url || `/api/materials/download?material_id=${encodeURIComponent(c.material_id)}`;
                    const origLink = document.createElement("a");
                    origLink.className = "citation-preview-link citation-private-link";
                    origLink.href = downloadUrl;
                    origLink.target = "_blank";
                    origLink.rel = "noopener noreferrer";
                    const pageText = (Number.isInteger(page) && page > 0) ? ` · Trang ${page}` : "";
                    origLink.textContent = `🔒 Tải tệp tài liệu riêng gốc (${fname || 'tài liệu'})${pageText}`;
                    detail.appendChild(origLink);
                    return;
                }
                let id = Number(c.doc_id);
                if (!Number.isInteger(page) || page < 1) return;
                if ((!Number.isInteger(id) || id < 1) && c.filename) {
                    try {
                        const params = new URLSearchParams({filename:c.filename,page_num:String(page)});
                        const response = await fetch(`/api/documents/source-preview?${params}`);
                        if (!response.ok) return;
                        id = Number((await response.json()).doc_id);
                    } catch (_) { return; }
                }
                if (!Number.isInteger(id) || id < 1) return;

                if (isPdf) {
                    const link = document.createElement("a");
                    link.className = "citation-preview-link";
                    link.href = `/api/documents/${id}/pdf#page=${page}`;
                    link.target = "_blank";
                    link.rel = "noopener noreferrer";
                    link.textContent = `📄 Mở trang PDF ${page} để đối chiếu`;
                    detail.appendChild(link);
                } else if (isPptx) {
                    const origLink = document.createElement("a");
                    origLink.className = "citation-preview-link";
                    origLink.href = `/api/documents/${id}/original`;
                    origLink.target = "_blank";
                    origLink.rel = "noopener noreferrer";
                    origLink.textContent = `📊 Tải tệp bài giảng gốc (.pptx)`;
                    detail.appendChild(origLink);
                } else if (isDocx) {
                    const origLink = document.createElement("a");
                    origLink.className = "citation-preview-link";
                    origLink.href = `/api/documents/${id}/original`;
                    origLink.target = "_blank";
                    origLink.rel = "noopener noreferrer";
                    origLink.textContent = `📝 Tải tài liệu Word gốc (.docx) · Phần ${page}`;
                    detail.appendChild(origLink);
                } else {
                    const origLink = document.createElement("a");
                    origLink.className = "citation-preview-link";
                    origLink.href = `/api/documents/${id}/original`;
                    origLink.target = "_blank";
                    origLink.rel = "noopener noreferrer";
                    origLink.textContent = `📥 Tải tệp nguồn gốc`;
                    detail.appendChild(origLink);
                }
            }
            attachOriginalPage();
            citBox.appendChild(detail);
        });
        if (prev?.box) {
            if (typeof prev.box.replaceWith === "function") {
                prev.box.replaceWith(citBox);
            } else {
                detachPrevBox(prev.box);
                msgBody.appendChild(citBox);
            }
        } else {
            msgBody.appendChild(citBox);
        }
        renderedCitationBoxes.set(assistantMsgEl, { sig: nextSig, box: citBox });
    }

    function appendMessage(role, text, options = {}) {
        const msgDiv = document.createElement("div");
        msgDiv.className = `message ${role}`;

        const avatar = role === "user" ? "👤" : "🧠";
        let attachmentHtml = "";
        const att = options && options.attachment;
        if (att) {
            const fname = att.filename || "Tài liệu đính kèm";
            attachmentHtml = `
                <div class="message-attachment-card" data-filename="${escapeHtml(fname)}" title="Nhấn để mở tài liệu trong Canvas">
                    <div class="message-attachment-icon">
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                            <polyline points="14 2 14 8 20 8"></polyline>
                            <line x1="16" y1="13" x2="8" y2="13"></line>
                            <line x1="16" y1="17" x2="8" y2="17"></line>
                        </svg>
                    </div>
                    <div class="message-attachment-meta">
                        <div class="message-attachment-title">${escapeHtml(fname)}</div>
                        <div class="message-attachment-sub">Document</div>
                    </div>
                </div>
            `;
        }

        if (role === "user" && attachmentHtml) {
            msgDiv.innerHTML = `
                <div class="message-avatar">${avatar}</div>
                <div class="message-user-col">
                    ${attachmentHtml}
                    <div class="message-body">
                        <div class="msg-content">${text ? renderMarkdown(text) : ""}</div>
                    </div>
                </div>
            `;
        } else {
            msgDiv.innerHTML = `
                <div class="message-avatar">${avatar}</div>
                <div class="message-body">
                    ${attachmentHtml}
                    <div class="msg-content">${text ? renderMarkdown(text) : ""}</div>
                </div>
            `;
        }
        if (att) {
            const attCard = msgDiv.querySelector(".message-attachment-card");
            attCard?.addEventListener("click", async () => {
                const stored = (typeof attachmentPreviewRegistry !== "undefined" && att.cardKey && attachmentPreviewRegistry.get(att.cardKey))
                    || att.material
                    || att;
                if (!stored) return;
                if ((stored.pages && stored.pages.length > 0) || (stored.extracted_pages && stored.extracted_pages.length > 0)) {
                    if (typeof openDocumentContentViewer === "function") {
                        openDocumentContentViewer(stored);
                    }
                    return;
                }
                try {
                    const res = await fetch("/api/materials/inspect-library", {
                        method: "POST",
                        headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({
                            filename: stored.filename,
                            document_id: stored.doc_id || undefined,
                            persist_to_src: false
                        })
                    });
                    const data = await res.json();
                    if (res.ok && data.material && typeof openDocumentContentViewer === "function") {
                        openDocumentContentViewer(data.material);
                    } else if (typeof openDocumentContentViewer === "function") {
                        openDocumentContentViewer(stored);
                    }
                } catch (_) {
                    if (typeof openDocumentContentViewer === "function") {
                        openDocumentContentViewer(stored);
                    }
                }
            });
        }
        messagesContainer.appendChild(msgDiv);
        scrollToBottom();
        return msgDiv;
    }

    document.getElementById("btn-model-check")?.addEventListener("click", async () => {
        const button = document.getElementById("btn-model-check");
        const status = document.getElementById("model-check-result");
        if (typeof canUseProtectedApis === "function" && !canUseProtectedApis()) {
            if (status) status.textContent = "Vui lòng đăng nhập để kiểm tra mô hình.";
            window.StudyAccount?.openAuthModal?.();
            return;
        }
        button.disabled = true;
        status.textContent = "Đang khởi tạo và chạy thử mô hình cục bộ…";
        try {
            const response = await fetch("/api/model/check", {method: "POST"});
            const data = await response.json();
            status.textContent = response.ok ? data.message : (data.detail || "Không kiểm tra được mô hình.");
            await (typeof refreshKnowledgeBaseStatus === "function"
                ? refreshKnowledgeBaseStatus({ explicit: true })
                : fetchKnowledgeBaseStatus());
        } catch (_) {
            status.textContent = "Không kết nối được tới máy chủ dịch vụ. Vui lòng thử lại sau hoặc liên hệ người vận hành hệ thống.";
        } finally {
            button.disabled = false;
        }
    });

    function applySidebarStatusPayload(data, kb) {
        const trainingBanner = document.getElementById("training-banner");
        const trainingBannerText = document.getElementById("training-banner-text");
        if (data.gpu && data.gpu.busy) {
            if (trainingBanner) {
                trainingBanner.style.display = "flex";
                if (data.gpu.message && trainingBannerText) {
                    trainingBannerText.textContent = data.gpu.message;
                }
            }
            if (ollamaStatus) {
                ollamaStatus.textContent = "🟡 Đang huấn luyện MLX LoRA (GPU bận - Web hoạt động, suy luận tạm hoãn)";
                ollamaStatus.className = "status-indicator";
            }
        } else {
            if (trainingBanner) {
                trainingBanner.style.display = "none";
            }
            if (ollamaStatus) {
                if (data.inference_ready) {
                    ollamaStatus.textContent = "🟢 Môi trường mô hình sẵn sàng · Bấm Kiểm tra mô hình để chạy thử";
                    ollamaStatus.className = "status-indicator connected";
                } else {
                    ollamaStatus.textContent = `🔴 ${data.service_message || "Mô hình hỏi đáp chưa sẵn sàng"}`;
                    ollamaStatus.className = "status-indicator disconnected";
                }
            }
        }

        const searchableDocs = (typeof kb.searchable_documents === "number")
            ? kb.searchable_documents
            : (kb.total_documents || 0);
        const registeredDocs = (typeof kb.registered_documents === "number")
            ? kb.registered_documents
            : (kb.total_documents || 0);
        const discoveredFiles = (typeof kb.discovered_files === "number")
            ? kb.discovered_files
            : registeredDocs;
        if (statDocs) {
            statDocs.textContent = searchableDocs;
            if (discoveredFiles > searchableDocs) {
                statDocs.title = `${searchableDocs} tài liệu có thể tìm kiếm / ${discoveredFiles} tệp phát hiện trong thư mục nguồn`;
            } else {
                statDocs.title = "";
            }
        }
        if (btnOpenKb) {
            btnOpenKb.textContent = discoveredFiles > searchableDocs
                ? `Xem chi tiết ${searchableDocs}/${discoveredFiles} tài liệu`
                : `Xem chi tiết ${searchableDocs} tài liệu`;
        }
        if (statPages) statPages.textContent = kb.total_indexed_pages || 0;
        if (statChunks) statChunks.textContent = kb.total_chunks || 0;
        if (statScanned) statScanned.textContent = kb.scanned_documents || 0;
        embeddingCoverage = kb.total_chunks ? (kb.embedded_chunks || 0) / kb.total_chunks : 0;

        if (data.storage) {
            const storagePathEl = document.getElementById("storage-sources-path");
            const storagePathRow = document.getElementById("storage-sources-path-row");
            const copyStorageBtn = document.getElementById("btn-copy-storage-path");
            if (data.storage.sources_dir) {
                if (storagePathEl) {
                    storagePathEl.textContent = data.storage.sources_dir;
                    storagePathEl.title = data.storage.sources_dir;
                }
                if (storagePathRow) storagePathRow.style.display = "";
                if (copyStorageBtn) copyStorageBtn.style.display = "";
            } else {
                if (storagePathRow) storagePathRow.style.display = "none";
                if (copyStorageBtn) copyStorageBtn.style.display = "none";
            }

            const watchStatusEl = document.getElementById("storage-watch-status");
            const w = data.storage.watcher || data.watcher;
            if (watchStatusEl && w) {
                if (!w.enabled) {
                    watchStatusEl.textContent = "Tự động quét nguồn chung: Đang tắt (bật qua cấu hình máy chủ)";
                } else {
                    const parts = [w.running ? "Đang bật" : "Đã dừng"];
                    if (w.auto_ocr === false) {
                        parts.push("OCR tự động: Tắt");
                    } else if (w.ocr_runtime_available === false) {
                        parts.push("OCR cục bộ: Chưa sẵn sàng");
                    } else if (w.auto_ocr) {
                        parts.push("OCR tự động: Bật");
                    }
                    const tree = w.tree;
                    if (tree?.status === "ready") {
                        parts.push(`Cây chủ đề: ${tree.classified_documents}/${tree.doc_count} đã phân loại`);
                        if (tree.unclassified_documents) parts.push(`Chưa phân loại: ${tree.unclassified_documents}`);
                    } else if (tree) {
                        parts.push(tree.status === "error" ? "Lỗi cập nhật cây · sẽ thử lại"
                            : tree.status === "building" ? "Đang dựng cây chủ đề" : "Chờ cập nhật cây");
                    }
                    if (w.pending_count) parts.push(`Chờ: ${w.pending_count}`);
                    if (w.indexed_count) parts.push(`Đã đồng bộ: ${w.indexed_count}`);
                    if (w.ocr_running_count) parts.push(`Đang chạy OCR: ${w.ocr_running_count}`);
                    if (w.captured_pending_review_count) parts.push(`Đã chụp chờ duyệt: ${w.captured_pending_review_count}`);
                    if (w.hold_count) parts.push(`HOLD: ${w.hold_count}`);
                    if (w.needs_ocr_count) parts.push(`Cần OCR: ${w.needs_ocr_count}`);
                    if (w.vector_pending_count) parts.push(`Chờ vector: ${w.vector_pending_count}`);
                    if (w.needs_update_count) parts.push(`Cần cập nhật: ${w.needs_update_count}`);
                    if (w.missing_source_count) parts.push(`Thiếu tệp: ${w.missing_source_count}`);
                    if (w.waiting_gpu_count) parts.push(`Chờ GPU: ${w.waiting_gpu_count}`);
                    if (w.error_count) parts.push(`Lỗi: ${w.error_count}`);
                    watchStatusEl.textContent = `Tự động quét nguồn chung: ${parts.join(" · ")}`;
                }
            }
        }
    }

    function applyModalStatusPayload(data, kb) {
        if (typeof window === "undefined") return;
        if (Array.isArray(kb.documents)) {
            window.kbData = kb.documents;
        }
        const nextWatcherItems = (data.watcher && Array.isArray(data.watcher.items))
            ? data.watcher.items
            : ((data.storage && data.storage.watcher && Array.isArray(data.storage.watcher.items))
                ? data.storage.watcher.items
                : null);
        if (nextWatcherItems !== null) {
            window.watcherItems = nextWatcherItems;
        }
    }

    async function fetchKnowledgeBaseStatus(options = {}) {
        const opts = (options && typeof options === "object") ? options : {};
        const full = Boolean(opts.full);
        const signal = opts.signal;
        const requestUrl = full ? "/api/status" : "/api/status?summary=1";
        const requestEpoch = typeof statusAccountEpoch === "number" ? statusAccountEpoch : 0;
        const requestSeq = typeof statusRequestSeq === "number" ? ++statusRequestSeq : 0;
        const isStaleEpoch = () => (
            (typeof statusAccountEpoch === "number" && requestEpoch !== statusAccountEpoch)
            || Boolean(signal && signal.aborted)
        );
        const isStaleSidebar = () => (
            typeof latestAppliedSidebarSeq === "number" && requestSeq < latestAppliedSidebarSeq
        );
        const isStaleFull = () => (
            typeof latestAppliedFullSeq === "number" && requestSeq < latestAppliedFullSeq
        );
        try {
            if (isStaleEpoch()) return "stale";
            const res = signal ? await fetch(requestUrl, { signal }) : await fetch(requestUrl);
            if (isStaleEpoch()) {
                return "stale";
            }
            if (typeof canUseProtectedApis === "function" && !canUseProtectedApis()) {
                return "auth_required";
            }
            if (!res.ok) {
                if (res.status === 401) {
                    if (isStaleSidebar()) {
                        return "stale";
                    }
                    if (typeof latestAppliedSidebarSeq === "number" && requestSeq > latestAppliedSidebarSeq) {
                        latestAppliedSidebarSeq = requestSeq;
                    }
                    if (ollamaStatus) {
                        ollamaStatus.textContent = "🔒 Đăng nhập để xem trạng thái mô hình và thư viện";
                        ollamaStatus.className = "status-indicator";
                    }
                    return "auth_required";
                }
                if (full) {
                    return "error";
                }
                if (isStaleSidebar()) {
                    return "stale";
                }
                if (typeof latestAppliedSidebarSeq === "number" && requestSeq > latestAppliedSidebarSeq) {
                    latestAppliedSidebarSeq = requestSeq;
                }
                if (ollamaStatus) {
                    ollamaStatus.textContent = `🔴 Máy chủ web phản hồi lỗi HTTP ${res.status}`;
                    ollamaStatus.className = "status-indicator disconnected";
                }
                return "error";
            }
            const data = await res.json();
            if (isStaleEpoch()) {
                return "stale";
            }
            if (typeof canUseProtectedApis === "function" && !canUseProtectedApis()) {
                return "auth_required";
            }
            const staleSidebar = isStaleSidebar();
            if (!full && staleSidebar) {
                return "stale";
            }
            const kb = data.knowledge_base || {};
            if (!staleSidebar) {
                if (typeof latestAppliedSidebarSeq === "number" && requestSeq > latestAppliedSidebarSeq) {
                    latestAppliedSidebarSeq = requestSeq;
                }
                applySidebarStatusPayload(data, kb);
            }
            if (full && !isStaleFull()) {
                if (typeof latestAppliedFullSeq === "number" && requestSeq > latestAppliedFullSeq) {
                    latestAppliedFullSeq = requestSeq;
                }
                applyModalStatusPayload(data, kb);
            }
            return "ok";
        } catch (e) {
            if (isStaleEpoch()) {
                return "stale";
            }
            console.error("Status fetch error:", e);
            if (!full && !isStaleSidebar()) {
                if (typeof latestAppliedSidebarSeq === "number" && requestSeq > latestAppliedSidebarSeq) {
                    latestAppliedSidebarSeq = requestSeq;
                }
                if (ollamaStatus) {
                    ollamaStatus.textContent = "🔴 Máy chủ dịch vụ hiện không phản hồi. Vui lòng thử lại sau hoặc liên hệ người vận hành.";
                    ollamaStatus.className = "status-indicator disconnected";
                }
            }
            return (!full && isStaleSidebar()) ? "stale" : "error";
        }
    }

    async function fetchOllamaModels() {
        try {
            const res = await fetch("/api/models");
            if (res.status === 401) {
                if (ollamaStatus && !ollamaStatus.textContent.includes("Đăng nhập")) {
                    ollamaStatus.textContent = "🔒 Đăng nhập để xem trạng thái mô hình";
                    ollamaStatus.className = "status-indicator";
                }
                return;
            }
            if (!res.ok) throw new Error("Không đọc được trạng thái mô hình");
            const data = await res.json();
            const name = data.default_model;
            if (!name) throw new Error("Chưa có cấu hình mô hình văn bản");
            const usesMlx = data.default_model_backend === "mlx";
            const adapted = data.model_mode !== "unadapted_base";
            if (ollamaStatus) {
                if (data.default_model_available) {
                    modelReadyLabel = usesMlx
                        ? (adapted ? "🟢 Mô hình đã kiểm định sẵn sàng" : "🟢 Mô hình gốc sẵn sàng")
                        : `🟢 Mô hình ${name} sẵn sàng`;
                    ollamaStatus.textContent = "🟡 Đã tìm thấy tệp mô hình · Đang kiểm tra môi trường chạy";
                    ollamaStatus.className = "status-indicator";
                } else {
                    ollamaStatus.textContent = "🟡 Mô hình văn bản chưa sẵn sàng";
                    ollamaStatus.className = "status-indicator";
                }
            }
        } catch (error) {
            if (ollamaStatus) {
                ollamaStatus.textContent = "🔴 Chưa đọc được trạng thái mô hình";
                ollamaStatus.className = "status-indicator disconnected";
            }
            console.error("Model status error", error);
        }
    }
    const fetchModels = fetchOllamaModels;

    const kbTopicFilter = document.getElementById("kb-topic-filter");
    kbTopicFilter?.addEventListener("change", renderKbTable);

    function renderKbTable() {
        if (!kbTableBody) return;
        const allDocs = window.kbData || [];
        const labels = new Set(allDocs.flatMap(d => d.topic_labels || []));
        const selected = labels.has(kbTopicFilter?.value) ? kbTopicFilter.value : "";
        if (kbTopicFilter) {
            kbTopicFilter.innerHTML = '<option value="">Tất cả chủ đề</option>' +
                [...labels].sort((a, b) => a.localeCompare(b, "vi")).map(label =>
                    `<option value="${escapeHtml(label)}">${escapeHtml(label)}</option>`).join("");
            kbTopicFilter.value = selected;
            kbTopicFilter.disabled = !labels.size;
        }
        const docs = selected ? allDocs.filter(d => d.topic_labels?.includes(selected)) : allDocs;
        const watcherMap = {};
        (window.watcherItems || []).forEach(w => {
            if (w && w.filename) watcherMap[w.filename] = w;
        });
        if (docs.length === 0) {
            kbTableBody.innerHTML = '<tr><td colspan="5" style="text-align:center;">Chưa có tài liệu nào được tự động lập chỉ mục từ thư mục nguồn.</td></tr>';
            return;
        }

        let html = "";
        docs.forEach((d, idx) => {
            const w = watcherMap[d.filename] || {};
            const embStatus = d.embedding_status || w.embedding_status || "none";
            const vectorHint = d.searchable === false
                ? ""
                : (embStatus === "vectorized"
                    ? " · Vector sẵn sàng"
                    : (embStatus === "vector_pending" || embStatus === "partial"
                        ? " · Chờ vector cục bộ"
                        : " · Chỉ từ khóa"));
            let statusBadge = `<span class="badge-status indexed">Đã lập chỉ mục${vectorHint}</span>`;

            if (w.status === "missing_source") {
                statusBadge = `<span class="badge-status error" title="Tệp gốc không còn trong thư mục nguồn">Thiếu tệp nguồn</span>`;
            } else if (w.status === "needs_update") {
                statusBadge = `<span class="badge-status scanned" title="Tệp nguồn đã thay đổi so với bản đã lập chỉ mục">Nguồn đã đổi · chờ cập nhật</span>`;
            } else if (w.status === "ocr_running") {
                const cap = w.ocr_pages_captured || d.ocr_captured_pages || 0;
                statusBadge = `<span class="badge-status scanned">Đang chạy OCR (${cap}/${d.total_pages || 0} trang)</span>`;
            } else if (d.status === "error" || w.status === "error") {
                statusBadge = `<span class="badge-status error" title="${escapeHtml(d.error_message || w.message || '')}">Lỗi trích xuất</span>`;
            } else if (d.is_scanned) {
                const captured = d.ocr_captured_pages || w.ocr_pages_captured || 0;
                const automatic = d.ocr_auto_accepted_pages || 0;
                const reviewed = automatic + (d.ocr_reviewed_pages ?? w.ocr_pages_reviewed ?? 0);
                const holdPages = w.ocr_pages_hold || 0;
                let label = captured
                    ? `Đã chụp OCR ${captured}/${d.total_pages} · đã duyệt ${reviewed}`
                    : "Cần OCR cục bộ";
                if (holdPages > 0) label += ` · HOLD ${holdPages}`;
                if (d.status === "ocr_partial_reviewed") {
                    label = `Tìm được phần đã duyệt (${reviewed}/${d.total_pages})${vectorHint}`;
                } else if (d.status === "indexed" && (d.chunk_count || 0) > 0) {
                    label = `Đã duyệt OCR (${reviewed}/${d.total_pages})${vectorHint}`;
                }
                if (automatic) {
                    label = `OCR tự động đạt ${automatic} trang · đã duyệt thủ công ${reviewed - automatic} · chờ duyệt ${captured - reviewed}${vectorHint}`;
                    if (holdPages > 0) label += ` · HOLD ${holdPages}`;
                }
                const actionBtn = (captured > reviewed || holdPages > 0)
                    ? ` <button type="button" class="btn btn-sm btn-outline btn-kb-open-ocr" data-filename="${escapeHtml(d.filename)}" style="margin-left:6px;padding:1px 6px;font-size:0.75rem;">Duyệt OCR</button>`
                    : "";
                const cls = d.status === "indexed" ? "indexed" : "scanned";
                statusBadge = `<span class="badge-status ${cls}" title="Bản OCR thô cần đối chiếu; phần đã duyệt mới được tìm kiếm">${label}</span>${actionBtn}`;
            } else if (d.status === "scanned_unocred") {
                statusBadge = `<span class="badge-status scanned">Chờ OCR / kiểm duyệt nguồn</span>`;
            }

            html += `
                <tr>
                    <td>${idx + 1}</td>
                    <td>
                        <strong>${escapeHtml(d.clean_title)}</strong>
                        ${d.topic_labels?.length ? `<div class="text-sm">${escapeHtml(d.topic_labels.join(" · "))}</div>` : ""}
                        <div class="text-sm text-muted">${escapeHtml(d.filename)}</div>
                    </td>
                    <td>${d.total_pages || 0}</td>
                    <td>${d.extracted_pages_count || 0}</td>
                    <td>${statusBadge}</td>
                </tr>
            `;
        });
        kbTableBody.innerHTML = html;
        if (typeof kbTableBody.querySelectorAll === "function") {
            kbTableBody.querySelectorAll(".btn-kb-open-ocr").forEach(btn => {
                btn.addEventListener("click", () => {
                    if (!btn.dataset.filename || !ocrModal) return;
                    if (kbModal) {
                        kbModal.classList.remove("active");
                    }
                    openOcrReviews(btn.dataset.filename);
                });
            });
        }
    }

    function scrollToBottom() {
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    function escapeHtml(str) {
        if (!str) return "";
        return str
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    function renderMarkdown(md) {
        if (!md) return "";
        let text = escapeHtml(md);

        // Bold
        text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        // Italic
        text = text.replace(/\*(.*?)\*/g, '<em>$1</em>');
        // Inline code
        text = text.replace(/`([^`]+)`/g, '<code>$1</code>');
        // Block headers
        text = text.replace(/^### (.*$)/gim, '<h4>$1</h4>');
        text = text.replace(/^## (.*$)/gim, '<h3>$1</h3>');
        text = text.replace(/^# (.*$)/gim, '<h2>$1</h2>');
        // Bullet points
        text = text.replace(/^\s*•\s+(.*$)/gim, '<li>$1</li>');
        text = text.replace(/^\s*\*\s+(.*$)/gim, '<li>$1</li>');
        text = text.replace(/^\s*-\s+(.*$)/gim, '<li>$1</li>');
        // Numbered list
        text = text.replace(/^\s*(\d+)\.\s+(.*$)/gim, '<li value="$1">$2</li>');

        // Line breaks
        text = text.replace(/\n\n+/g, '</p><p>');
        text = text.replace(/\n/g, '<br/>');

        return `<p>${text}</p>`;
    }

    // OCR Review Elements & Handlers
    const btnOpenOcrReview = document.getElementById("btn-open-ocr-review");
    const ocrModal = document.getElementById("ocr-modal");
    const btnCloseOcrModal = document.getElementById("btn-close-ocr-modal");
    const btnRefreshOcrList = document.getElementById("btn-refresh-ocr-list");
    const ocrTableBody = document.getElementById("ocr-table-body");
    const ocrEditorPane = document.getElementById("ocr-editor-pane");
    const ocrEditorDocinfo = document.getElementById("ocr-editor-docinfo");
    const ocrEditorText = document.getElementById("ocr-editor-text");
    const ocrEditorReviewer = document.getElementById("ocr-editor-reviewer");
    const ocrEditorNotes = document.getElementById("ocr-editor-notes");
    const btnCancelOcrEdit = document.getElementById("btn-cancel-ocr-edit");
    const btnSaveOcrReview = document.getElementById("btn-save-ocr-review");
    const ocrReviewStatus = document.getElementById("ocr-review-status");

    let currentOcrKey = null;

    let ocrReviewSource = "";
    let ocrListRequest = 0;

    function openOcrReviews(filename = "") {
        ocrReviewSource = filename;
        currentOcrKey = null;
        ocrModal.classList.add("active");
        ocrModal.style.display = "flex";
        loadOcrReviews();
        const select = document.getElementById("ocr-run-filename");
        if (select && filename) {
            const option = document.createElement("option");
            option.value = option.textContent = filename;
            select.replaceChildren(option);
        } else {
            populateOcrDocDropdown();
        }
    }

    if (btnOpenOcrReview && ocrModal) {
        btnOpenOcrReview.addEventListener("click", () => openOcrReviews());
        if (btnCloseOcrModal) {
            btnCloseOcrModal.addEventListener("click", () => {
                ocrModal.classList.remove("active");
                ocrModal.style.display = "none";
            });
        }
        window.addEventListener("click", (e) => {
            if (e.target === ocrModal) {
                ocrModal.classList.remove("active");
                ocrModal.style.display = "none";
            }
        });
        window.addEventListener("keydown", (e) => {
            if (e.key === "Escape" && ocrModal.classList.contains("active")) {
                ocrModal.classList.remove("active");
                ocrModal.style.display = "none";
            }
        });
        if (btnRefreshOcrList) {
            btnRefreshOcrList.addEventListener("click", loadOcrReviews);
        }
        if (btnCancelOcrEdit) {
            btnCancelOcrEdit.addEventListener("click", () => {
                ocrEditorPane.style.display = "none";
                currentOcrKey = null;
            });
        }
        if (btnSaveOcrReview) {
            btnSaveOcrReview.addEventListener("click", saveOcrReview);
        }
    }

    async function loadOcrReviews() {
        if (!ocrTableBody) return;
        const request = ++ocrListRequest;
        const source = ocrReviewSource;
        const query = source ? "?" + new URLSearchParams({ needs_review: "true", source_relpath: source }) : "";
        ocrTableBody.innerHTML = '<tr><td colspan="5" style="text-align: center;">Đang tải danh sách...</td></tr>';
        if (ocrEditorPane) ocrEditorPane.style.display = "none";
        try {
            const res = await fetch("/api/ocr/reviews" + query);
            if (!res.ok) throw new Error("Lỗi tải danh sách OCR");
            const data = await res.json();
            if (request !== ocrListRequest) return;
            let records = data.records || [];
            if (source) {
                records = records.filter(r => r.source_relpath === source && r.needs_review === true)
                    .sort((a, b) => a.page_num - b.page_num);
            }
            if (records.length === 0) {
                ocrTableBody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted);">' + (source ? "Không còn trang cần duyệt trong tài liệu này." : "Chưa có bản ghi OCR nào trong bộ nhớ tạm.") + '</td></tr>';
                return;
            }
            let html = "";
            records.forEach(r => {
                const hasPendingRegions = Array.isArray(r.pending_region_ids) && r.pending_region_ids.length > 0;
                let statusBadge = '<span class="badge" style="background:#fef7e0;color:#b06000;" title="Bản chép đã chụp OCR, cần đối chiếu trang gốc trước khi đưa vào tìm kiếm">Đã chụp · Cần duyệt</span>';
                const automatic = r.status === "AUTO_RETRIEVAL" && r.needs_review === false && !r.is_verified;
                if (automatic) {
                    statusBadge = '<span class="badge">OCR tự động đạt · chỉ dùng để tra cứu</span>';
                } else if (r.has_uncertainty || hasPendingRegions) {
                    statusBadge = '<span class="badge" style="background:#fdecea;color:#b3261e;" title="Có vùng chữ khó đọc/chưa xác nhận đang giữ HOLD">HOLD · Cần kiểm tra</span>';
                } else if (r.is_verified && !r.needs_review) {
                    statusBadge = r.is_blank
                        ? '<span class="badge" style="background:#e6f4ea;color:#137333;">Đã xác minh (trang trống)</span>'
                        : '<span class="badge" style="background:#e6f4ea;color:#137333;">Đã xác minh</span>';
                }
                html += `
                    <tr>
                        <td><strong>${escapeHtml(r.source_relpath || "N/A")}</strong></td>
                        <td>Trang ${r.page_num || 1}</td>
                        <td><code>${escapeHtml(r.backend || "")}</code></td>
                        <td>${statusBadge}</td>
                        <td>
                            ${automatic ? "" : `<button class="btn btn-sm btn-outline btn-review-ocr" data-key="${escapeHtml(r.cache_key)}">
                                ${r.is_verified ? "Xem lại" : "✏️ Soát lỗi & Duyệt"}
                            </button>`}
                        </td>
                    </tr>
                `;
            });
            ocrTableBody.innerHTML = html;
            ocrTableBody.querySelectorAll(".btn-review-ocr").forEach(btn => {
                btn.addEventListener("click", () => {
                    const key = btn.dataset.key;
                    const rec = records.find(item => item.cache_key === key);
                    if (rec) openOcrEditor(rec);
                });
            });
        } catch (e) {
            if (request !== ocrListRequest) return;
            ocrTableBody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: red;">${escapeHtml(e.message)}</td></tr>`;
        }
    }

    function openOcrEditor(rec) {
        currentOcrKey = rec.cache_key;
        if (ocrEditorDocinfo) {
            ocrEditorDocinfo.textContent = `Tài liệu: ${rec.source_relpath || "N/A"} - Trang ${rec.page_num || 1} (Hash: ${rec.source_hash ? rec.source_hash.slice(0, 12) + "..." : "N/A"})`;
        }
        const ocrPreviewImg = document.getElementById("ocr-preview-img");
        if (ocrPreviewImg && rec.source_relpath) {
            ocrPreviewImg.src = `/api/ocr/page-image?filename=${encodeURIComponent(rec.source_relpath)}&page_num=${rec.page_num || 1}`;
        }
        if (ocrEditorText) ocrEditorText.value = rec.text || rec.raw_text || "";
        if (ocrEditorReviewer) ocrEditorReviewer.value = rec.verified_by || "";
        if (ocrEditorNotes) ocrEditorNotes.value = rec.verification_notes || "";
        if (ocrReviewStatus) ocrReviewStatus.textContent = "";
        if (ocrEditorPane) {
            ocrEditorPane.style.display = "block";
            ocrEditorText.focus();
        }
    }

    async function populateOcrDocDropdown() {
        const select = document.getElementById("ocr-run-filename");
        if (!select) return;
        try {
            const res = await fetch("/api/status");
            if (!res.ok) return;
            const data = await res.json();
            if (ocrReviewSource) return;
            const docs = (data.knowledge_base && data.knowledge_base.documents) || [];
            select.innerHTML = "";
            docs.forEach(d => {
                const opt = document.createElement("option");
                opt.value = d.filename;
                opt.textContent = `${d.clean_title || d.filename} (${d.filename})`;
                select.appendChild(opt);
            });
        } catch (err) {
            console.error("Lỗi nạp danh sách tài liệu OCR:", err);
        }
    }

    const ocrRunForm = document.getElementById("ocr-run-page-form");
    const ocrRunStatusMsg = document.getElementById("ocr-run-status-msg");
    if (ocrRunForm) {
        ocrRunForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const filename = document.getElementById("ocr-run-filename").value;
            const pageNum = parseInt(document.getElementById("ocr-run-page").value || "1", 10);
            const btnRun = document.getElementById("btn-run-ocr");
            if (btnRun) btnRun.disabled = true;
            if (ocrRunStatusMsg) ocrRunStatusMsg.textContent = "⏳ Đang chạy OCR bằng mô hình thị giác cục bộ...";
            try {
                const res = await fetch("/api/ocr/run-page", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        filename: filename,
                        page_num: pageNum,
                        backend: "ollama_vision",
                    }),
                });
                const data = await res.json();
                if (!res.ok) throw new Error(data.detail || "Lỗi chạy OCR");
                if (ocrRunStatusMsg) {
                    ocrRunStatusMsg.textContent = (data.record && data.record.has_uncertainty)
                        ? "⚠️ Đã chụp OCR ở trạng thái HOLD — cần đối chiếu trước khi đưa vào tìm kiếm."
                        : "✅ Đã chụp OCR — chờ rà soát và duyệt trước khi đưa vào tìm kiếm.";
                }
                loadOcrReviews();
                if (typeof fetchStatus === "function") fetchStatus();
                if (data.record) openOcrEditor(data.record);
            } catch (err) {
                if (ocrRunStatusMsg) ocrRunStatusMsg.textContent = `❌ ${err.message}`;
            } finally {
                if (btnRun) btnRun.disabled = false;
            }
        });
    }

    async function saveOcrReview() {
        if (!currentOcrKey || !ocrEditorText || !ocrEditorReviewer) return;
        const text = ocrEditorText.value.trim();
        const reviewer = ocrEditorReviewer.value.trim();
        const notes = (ocrEditorNotes ? ocrEditorNotes.value : "").trim();
        if (!text) {
            if (ocrReviewStatus) {
                ocrReviewStatus.textContent = "❌ Văn bản OCR không được để trống.";
                ocrReviewStatus.style.color = "red";
            }
            return;
        }
        if (!reviewer) {
            if (ocrReviewStatus) {
                ocrReviewStatus.textContent = "❌ Vui lòng nhập tên người thẩm định.";
                ocrReviewStatus.style.color = "red";
            }
            return;
        }
        if (ocrReviewStatus) {
            ocrReviewStatus.textContent = "Đang lưu xác minh...";
            ocrReviewStatus.style.color = "var(--text-muted)";
        }
        btnSaveOcrReview.disabled = true;
        try {
            const res = await fetch("/api/ocr/review", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    cache_key: currentOcrKey,
                    corrected_text: text,
                    reviewer_name: reviewer,
                    notes: notes,
                })
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Lỗi lưu xác minh");
            if (ocrReviewStatus) {
                const indexed = data.index_update && data.index_update.status === "success";
                ocrReviewStatus.textContent = indexed ? "✅ Đã lưu bản duyệt và cập nhật tra cứu." : `⚠️ Đã lưu bản duyệt; chưa cập nhật tra cứu: ${(data.index_update && data.index_update.error) || "chưa tìm thấy tài liệu trong chỉ mục"}`;
                ocrReviewStatus.style.color = indexed ? "green" : "var(--text-muted)";
            }
            if (typeof fetchStatus === "function") {
                fetchStatus();
            }
            setTimeout(() => {
                loadOcrReviews();
            }, 400);
        } catch (e) {
            if (ocrReviewStatus) {
                ocrReviewStatus.textContent = `❌ ${e.message}`;
                ocrReviewStatus.style.color = "red";
            }
        } finally {
            btnSaveOcrReview.disabled = false;
        }
    }

    // =========================================================================
    // STUDY MATERIALS (UPLOAD, QUIZ & 3D FLASHCARDS) INTEGRATION (YC-207)
    // =========================================================================
    const btnChatAttach = document.getElementById("btn-chat-attach");
    const attachPopupMenu = document.getElementById("attach-popup-menu");
    const btnAttachUpload = document.getElementById("btn-attach-upload");
    const btnAttachLibrary = document.getElementById("btn-attach-library");
    const materialFileInput = document.getElementById("material-file-input");

    // Modals
    const libraryPickerModal = document.getElementById("library-picker-modal");
    const btnCloseLibraryPicker = document.getElementById("btn-close-library-picker");
    const librarySearchInput = document.getElementById("library-search-input");
    const libraryPickerTableBody = document.getElementById("library-picker-table-body");

    const studyMaterialModal = document.getElementById("study-material-modal");
    const btnCloseStudyMaterial = document.getElementById("btn-close-study-material");
    const studyMaterialTitle = document.getElementById("study-material-title");
    const studyMaterialSubtitle = document.getElementById("study-material-subtitle");
    const studyMaterialWarningBanner = document.getElementById("study-material-warning-banner");

    const studyLoadingModal = document.getElementById("study-loading-modal");
    const studyLoadingTitle = document.getElementById("study-loading-title");
    const studyLoadingStep = document.getElementById("study-loading-step");

    // Study Tabs
    const tabBtnQuiz = document.getElementById("tab-btn-quiz");
    const tabBtnFlashcards = document.getElementById("tab-btn-flashcards");
    const tabBtnSources = document.getElementById("tab-btn-sources");
    const panelQuiz = document.getElementById("study-panel-quiz");
    const panelFlashcards = document.getElementById("study-panel-flashcards");
    const panelSources = document.getElementById("study-panel-sources");
    const quizBadgeCount = document.getElementById("quiz-badge-count");
    const cardBadgeCount = document.getElementById("card-badge-count");

    // Quiz UI
    const quizProgressText = document.getElementById("quiz-progress-text");
    const quizScoreText = document.getElementById("quiz-score-text");
    const quizProgressFill = document.getElementById("quiz-progress-fill");
    const quizQuestionText = document.getElementById("quiz-question-text");
    const quizChoicesContainer = document.getElementById("quiz-choices-container");
    const quizFeedbackBox = document.getElementById("quiz-feedback-box");
    const quizFeedbackHeader = document.getElementById("quiz-feedback-header");
    const quizFeedbackIcon = document.getElementById("quiz-feedback-icon");
    const quizFeedbackTitle = document.getElementById("quiz-feedback-title");
    const quizExplanationText = document.getElementById("quiz-explanation-text");
    const quizCitationPage = document.getElementById("quiz-citation-page");
    const quizCitationQuote = document.getElementById("quiz-citation-quote");
    const btnQuizPrev = document.getElementById("btn-quiz-prev");
    const btnQuizNext = document.getElementById("btn-quiz-next");
    const btnQuizRestart = document.getElementById("btn-quiz-restart");
    const btnStudyExportPdf = document.getElementById("btn-study-export-pdf");
    const quizBubbles = document.getElementById("quiz-bubbles");

    // Flashcard UI
    const flashcardCard = document.getElementById("flashcard-card");
    const flashcardInner = document.getElementById("flashcard-inner");
    const cardFrontText = document.getElementById("card-front-text");
    const cardBackText = document.getElementById("card-back-text");
    const cardCitationPage = document.getElementById("card-citation-page");
    const cardCitationQuote = document.getElementById("card-citation-quote");
    const cardCounterText = document.getElementById("card-counter-text");
    const cardFrontIndicator = document.getElementById("card-front-indicator");
    const cardBackIndicator = document.getElementById("card-back-indicator");
    const cardMasteredCount = document.getElementById("card-mastered-count");
    const cardLearningCount = document.getElementById("card-learning-count");
    const btnCardPrev = document.getElementById("btn-card-prev");
    const btnCardNext = document.getElementById("btn-card-next");
    const btnCardFlip = document.getElementById("btn-card-flip");
    const btnCardMastered = document.getElementById("btn-card-mastered");
    const btnCardUnmastered = document.getElementById("btn-card-unmastered");
    const btnCardShuffle = document.getElementById("btn-card-shuffle");

    // Sources UI
    const sourceDocName = document.getElementById("source-doc-name");
    const sourcePageCount = document.getElementById("source-page-count");
    const sourceDocType = document.getElementById("source-doc-type");
    const sourceProcessedAt = document.getElementById("source-processed-at");
    const sourceTextPreview = document.getElementById("source-text-preview");
    const chatAttachmentPreviewTray = document.getElementById("chat-attachment-preview-tray");
    const btnCreateQuizFlashcard = document.getElementById("btn-create-quiz-flashcard");
    const btnStudyToolUpload = document.getElementById("btn-study-tool-upload");
    const btnStudyToolLibrary = document.getElementById("btn-study-tool-library");
    const studyToolFileInput = document.getElementById("study-tool-file-input");
    const studyToolActiveFilename = document.getElementById("study-tool-active-filename");
    const studyToolStatus = document.getElementById("study-tool-status");
    const btnOpenGeneratedStudySet = document.getElementById("btn-open-generated-study-set");

    // Document Content Viewer Modal UI
    const documentContentModal = document.getElementById("document-content-modal");
    const docContentModalTitle = document.getElementById("doc-content-modal-title");
    const docContentModalMeta = document.getElementById("doc-content-modal-meta");
    const docContentSrcBadge = document.getElementById("doc-content-src-badge");
    const docContentSearchInput = document.getElementById("doc-content-search-input");
    const docContentImageBox = document.getElementById("doc-content-image-box");
    const docContentImagePreview = document.getElementById("doc-content-image-preview");
    const docContentPagesList = document.getElementById("doc-content-pages-list");
    const btnDocContentGenerate = document.getElementById("btn-doc-content-generate");
    const btnCloseDocContentModal = document.getElementById("btn-close-doc-content-modal");

    // State
    let currentStudyMaterial = null;
    let currentInspectedAttachment = null;
    let currentQuizIndex = 0;
    let quizUserAnswers = {};
    let currentCardIndex = 0;
    let cardOrder = [];
    let cardMastery = {};
    let isCardFlipped = false;
    let cachedLibraryDocs = [];
    const attachmentPreviewRegistry = new Map();

    function syncGenerateButtonState() {
        const allAttached = Array.from(attachmentPreviewRegistry.values());
        const activeEntry = currentInspectedAttachment || (allAttached.length ? allAttached[allAttached.length - 1] : null);

        if (studyToolActiveFilename) {
            if (activeEntry && activeEntry.filename) {
                studyToolActiveFilename.innerHTML = `<strong>${escapeHtml(activeEntry.filename)}</strong> (${activeEntry.total_pages || 1} trang)`;
            } else {
                studyToolActiveFilename.textContent = "Chưa chọn tài liệu nào. Vui lòng bấm \"Tải tệp mới lên\" để thêm tài liệu ôn luyện.";
            }
        }

        if (btnCreateQuizFlashcard) {
            btnCreateQuizFlashcard.classList.toggle("has-active-file", Boolean(activeEntry && activeEntry.filename));
        }

        if (btnOpenGeneratedStudySet) {
            btnOpenGeneratedStudySet.style.display = currentStudyMaterial ? "inline-flex" : "none";
        }
    }

    function getFileBadgeMeta(filename) {
        const lower = String(filename || "").toLowerCase();
        if (lower.endsWith(".pdf")) {
            return { cls: "icon-pdf", label: "PDF" };
        }
        if (lower.endsWith(".pptx") || lower.endsWith(".ppt")) {
            return { cls: "icon-ppt", label: "P" };
        }
        if (lower.endsWith(".png") || lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".webp")) {
            return { cls: "icon-img", label: "🖼" };
        }
        return { cls: "icon-doc", label: "≡" };
    }

    function upsertAttachmentPreviewCard({ cardKey, filename, isImage = false, imageDataUrl = "", material = null, loading = false }) {
        if (!chatAttachmentPreviewTray) return null;
        const key = cardKey || filename || `att-${Date.now()}`;
        chatAttachmentPreviewTray.hidden = false;

        let cardEl = chatAttachmentPreviewTray.querySelector(`[data-attachment-key="${CSS.escape(key)}"]`);
        if (!cardEl) {
            cardEl = document.createElement("div");
            cardEl.className = "chat-attachment-card";
            cardEl.setAttribute("data-attachment-key", key);
            chatAttachmentPreviewTray.appendChild(cardEl);
        }

        if (material) {
            const entry = {
                ...material,
                cardKey: key,
                isImage: Boolean(isImage),
                imageDataUrl: imageDataUrl || (attachmentPreviewRegistry.get(key)?.imageDataUrl || ""),
            };
            attachmentPreviewRegistry.set(key, entry);
            currentInspectedAttachment = entry;
        }
        syncGenerateButtonState();

        const badge = getFileBadgeMeta(filename);
        cardEl.innerHTML = `
            <button type="button" class="attachment-card-open" title="${escapeHtml(filename)}">
                <span class="attachment-file-icon ${badge.cls}" aria-hidden="true">${badge.label}</span>
                <span class="attachment-file-name">${escapeHtml(filename)}</span>
                <span class="attachment-file-status">${loading ? "Đang xử lý…" : "Mở tệp"}</span>
            </button>
            <button type="button" class="attachment-card-remove" title="Xóa tệp đính kèm" aria-label="Xóa tệp đính kèm">&times;</button>
        `;
        cardEl.setAttribute("aria-busy", String(loading));

        const btnRemove = cardEl.querySelector(".attachment-card-remove");
        btnRemove?.addEventListener("click", (ev) => {
            ev.stopPropagation();
            removeAttachmentPreviewCard(key);
        });

        cardEl.querySelector(".attachment-card-open").onclick = () => {
            const storedEntry = attachmentPreviewRegistry.get(key) || material;
            if (storedEntry) {
                openDocumentContentViewer(storedEntry);
            }
        };

        return cardEl;
    }

    function removeAttachmentPreviewCard(cardKey) {
        if (!chatAttachmentPreviewTray) return;
        const cardEl = chatAttachmentPreviewTray.querySelector(`[data-attachment-key="${CSS.escape(cardKey)}"]`);
        if (cardEl) {
            cardEl.remove();
        }
        attachmentPreviewRegistry.delete(cardKey);
        if (currentInspectedAttachment && currentInspectedAttachment.cardKey === cardKey) {
            const remaining = Array.from(attachmentPreviewRegistry.values());
            currentInspectedAttachment = remaining.length ? remaining[remaining.length - 1] : null;
        }
        syncGenerateButtonState();
        if (chatAttachmentPreviewTray.children.length === 0) {
            chatAttachmentPreviewTray.hidden = true;
        }
    }

    // --- Canvas Document Viewer Logic (Styled after ChatGPT / Gemini Canvas - Image 3) ---
    let currentCanvasZoom = 1.0;
    const canvasZoomLabel = document.getElementById("canvas-zoom-label");
    const btnCanvasZoomIn = document.getElementById("btn-canvas-zoom-in");
    const btnCanvasZoomOut = document.getElementById("btn-canvas-zoom-out");
    const canvasDocSheet = document.getElementById("canvas-doc-sheet");
    const btnCanvasDownload = document.getElementById("btn-canvas-download");
    const btnCanvasExpand = document.getElementById("btn-canvas-expand");
    const canvasSearchCount = document.getElementById("canvas-search-count");

    function applyCanvasZoom(zoom) {
        currentCanvasZoom = Math.max(0.5, Math.min(2.0, Math.round(zoom * 100) / 100));
        if (canvasZoomLabel) {
            canvasZoomLabel.textContent = `${Math.round(currentCanvasZoom * 100)}%`;
        }
        if (canvasDocSheet) {
            canvasDocSheet.style.transform = `scale(${currentCanvasZoom})`;
            canvasDocSheet.style.transformOrigin = "top center";
        }
    }

    btnCanvasZoomIn?.addEventListener("click", () => {
        applyCanvasZoom(currentCanvasZoom + 0.1);
    });

    btnCanvasZoomOut?.addEventListener("click", () => {
        applyCanvasZoom(currentCanvasZoom - 0.1);
    });

    btnCanvasExpand?.addEventListener("click", () => {
        if (documentContentModal) {
            documentContentModal.classList.toggle("fullscreen");
        }
    });

    btnCanvasDownload?.addEventListener("click", () => {
        if (!currentInspectedAttachment) return;
        const entry = currentInspectedAttachment;
        const fname = entry.filename || "document.docx";
        const params = new URLSearchParams();
        if (entry.filename) params.set("filename", entry.filename);
        if (entry.material_id || entry.id) params.set("material_id", String(entry.material_id || entry.id));
        if (entry.doc_id) params.set("document_id", String(entry.doc_id));
        const downloadUrl = `/api/materials/download?${params.toString()}`;
        const a = document.createElement("a");
        a.href = downloadUrl;
        a.download = fname;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    });

    function formatCanvasBlock(text, pageNum, isFirstPage, filterQuery = "", showPageDivider = false) {
        const rawLines = text.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
        if (!rawLines.length) return "";

        let html = "";
        if (showPageDivider && !isFirstPage) {
            html += `<div class="canvas-page-divider" data-page="${pageNum}"><span class="canvas-page-badge">Trang ${pageNum}</span></div>`;
        }

        const highlight = (str) => {
            let escaped = escapeHtml(str);
            escaped = escaped.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            if (!filterQuery) return escaped;
            const safeQ = filterQuery.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
            const re = new RegExp(`(${safeQ})`, "gi");
            return escaped.replace(re, '<mark class="canvas-mark">$1</mark>');
        };

        for (let i = 0; i < rawLines.length; i++) {
            const line = rawLines[i];

            // 0. Detect Blockquotes / Callout Boxes starting with '> '
            if (line.startsWith("> ") || line === ">") {
                const calloutLines = [];
                while (i < rawLines.length && (rawLines[i].startsWith("> ") || rawLines[i] === ">")) {
                    calloutLines.push(rawLines[i].replace(/^>\s?/, ""));
                    i++;
                }
                i--; // Step back after loop
                const calloutContent = calloutLines.map(highlight).join("<br>");
                html += `<div class="canvas-callout-box">${calloutContent}</div>`;
                continue;
            }

            // 1. Detect Markdown Table
            if (line.startsWith("|") && line.endsWith("|")) {
                const tableLines = [];
                while (i < rawLines.length && rawLines[i].startsWith("|") && rawLines[i].endsWith("|")) {
                    tableLines.push(rawLines[i]);
                    i++;
                }
                i--; // Step back after loop
                if (tableLines.length >= 2) {
                    const parseRow = l => l.replace(/^\||\|$/g, "").split("|").map(c => c.trim());
                    const headers = parseRow(tableLines[0]);
                    const bodyRows = tableLines.slice(2).map(parseRow);
                    let tbl = '<div class="canvas-table-wrapper"><table class="canvas-table"><thead><tr>';
                    headers.forEach(h => { tbl += `<th>${highlight(h)}</th>`; });
                    tbl += '</tr></thead><tbody>';
                    bodyRows.forEach(r => {
                        tbl += '<tr>';
                        r.forEach((c, idx) => {
                            if (idx < headers.length) {
                                tbl += `<td>${highlight(c)}</td>`;
                            }
                        });
                        tbl += '</tr>';
                    });
                    tbl += '</tbody></table></div>';
                    html += tbl;
                    continue;
                }
            }

            // 2. Markdown Headings
            if (line.startsWith("# ")) {
                html += `<h1 class="canvas-h1">${highlight(line.slice(2))}</h1>`;
                continue;
            }
            if (line.startsWith("## ")) {
                html += `<h2 class="canvas-h2">${highlight(line.slice(3))}</h2>`;
                continue;
            }
            if (line.startsWith("### ")) {
                html += `<h3 class="canvas-h3">${highlight(line.slice(4))}</h3>`;
                continue;
            }
            if (line.startsWith("#### ")) {
                html += `<h4 class="canvas-h3" style="font-size: 14.5px;">${highlight(line.slice(5))}</h4>`;
                continue;
            }

            // 3. Detect Main Document Title (H1) on first page
            if (isFirstPage && i === 0 && (line.length < 90 || line === line.toUpperCase()) && !line.startsWith("-") && !line.startsWith("•")) {
                html += `<h1 class="canvas-h1">${highlight(line)}</h1>`;
                continue;
            }

            // 4. Detect Subtitle
            if (isFirstPage && (i === 1 || i === 2) && (line.toLowerCase().startsWith("tóm tắt") || line.toLowerCase().startsWith("hệ thống") || line.toLowerCase().startsWith("chủ biên"))) {
                html += `<div class="canvas-subtitle">${highlight(line)}</div>`;
                continue;
            }

            // 5. Detect Major Sections (H2: CHỦ ĐỀ, CHƯƠNG, BÀI, PHẦN)
            if (/^(?:chủ\s*đề|chương|phần|bài)\s*\d+/i.test(line) || (line.length < 80 && line === line.toUpperCase() && !line.startsWith("-") && !line.startsWith("•"))) {
                html += `<h2 class="canvas-h2">${highlight(line)}</h2>`;
                continue;
            }

            // 6. Detect Subsections (H3: 1., 2., A., I.)
            if (/^(?:\d+|[A-Z]|[I|V|X]+)\.\s+/.test(line)) {
                html += `<h3 class="canvas-h3">${highlight(line)}</h3>`;
                continue;
            }

            // 7. Detect Bullet items
            if (/^[•\-\*\+]\s+/.test(line)) {
                const cleanContent = line.replace(/^[•\-\*\+]\s+/, "");
                html += `<div class="canvas-bullet-line"><span class="canvas-bullet-dot">•</span><span class="canvas-bullet-text">${highlight(cleanContent)}</span></div>`;
                continue;
            }

            // 8. Detect Formula / Callout Box
            if (/^(?:định luật|công thức|quy ước|lưu ý|chú ý|định nghĩa|nguyên lý|phản ứng hóa học|đặc điểm trọng tâm|dãy điện hóa)/i.test(line)) {
                html += `<div class="canvas-callout-box">${highlight(line)}</div>`;
                continue;
            }

            // Regular paragraph
            html += `<p class="canvas-p">${highlight(line)}</p>`;
        }
        return html;
    }

    function renderDocumentContentPages(entry, filterQuery = "") {
        if (!docContentPagesList) return;
        let pages = (entry && Array.isArray(entry.pages))
            ? entry.pages
            : (entry && Array.isArray(entry.extracted_pages))
            ? entry.extracted_pages
            : [];
        const q = (filterQuery || "").toLowerCase().trim();
        const fname = String(entry?.filename || "").toLowerCase();
        const isPdf = fname.endsWith(".pdf");
        const isPptx = fname.endsWith(".pptx");
        const isDocx = fname.endsWith(".docx");
        const documentId = Number(entry?.doc_id);
        const showOriginalPages = isPdf && Number.isSafeInteger(documentId) && documentId > 0;
        const showPptxSlides = isPptx && Number.isSafeInteger(documentId) && documentId > 0;

        // Text extraction may omit diagrams, formulas, or entire pages. For a
        // library PDF or PPTX deck, the physical pages/slides are the primary reading surface.
        if (showOriginalPages || showPptxSlides) {
            const totalPages = Number(entry.total_pages);
            if (Number.isSafeInteger(totalPages) && totalPages > 0 && totalPages <= 100000) {
                const textByPage = new Map(pages.map(p => [Number(p.page_num), p]));
                pages = Array.from({ length: totalPages }, (_, index) =>
                    textByPage.get(index + 1) || { page_num: index + 1, text: "" }
                );
            }
        }

        const filteredPages = q
            ? pages.filter(p => String(p.text || "").toLowerCase().includes(q) || `trang ${p.page_num}`.includes(q) || `slide ${p.page_num}`.includes(q) || `phần ${p.page_num}`.includes(q))
            : pages;

        if (canvasSearchCount) {
            if (q) {
                canvasSearchCount.hidden = false;
                let count = 0;
                pages.forEach(p => {
                    const matches = (String(p.text || "").toLowerCase().match(new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "g")) || []).length;
                    count += matches + (`trang ${p.page_num}`.includes(q) || `slide ${p.page_num}`.includes(q) || `phần ${p.page_num}`.includes(q) ? 1 : 0);
                });
                canvasSearchCount.textContent = `${count} kết quả`;
            } else {
                canvasSearchCount.hidden = true;
            }
        }

        if (!filteredPages.length) {
            docContentPagesList.innerHTML = `
                <div class="canvas-empty-state">
                    ${q ? `Không tìm thấy đoạn nội dung nào khớp với từ khóa "${escapeHtml(filterQuery)}".` : "Không có nội dung văn bản trong tài liệu này."}
                </div>
            `;
            return;
        }

        let fullHtml = "";
        filteredPages.forEach((p, idx) => {
            const pageText = String(p.text || "").trim();
            const pageNumber = Number(p.page_num);
            if (showOriginalPages && Number.isSafeInteger(pageNumber) && pageNumber > 0) {
                const originalUrl = `/api/documents/${documentId}/pdf#page=${pageNumber}`;
                const imageUrl = `/api/documents/${documentId}/pages/${pageNumber}/image`;
                fullHtml += `<section class="canvas-original-page" data-page="${pageNumber}">
                    <div class="canvas-original-page-heading"><span>Trang ${pageNumber}</span>
                    <a href="${originalUrl}" target="_blank" rel="noopener noreferrer">Mở trang gốc</a></div>
                    <img class="canvas-original-page-image" src="${imageUrl}" alt="Trang gốc ${pageNumber}" loading="lazy" decoding="async">
                    ${pageText ? `<details class="canvas-extracted-text"${q && pageText.toLowerCase().includes(q) ? " open" : ""}>
                        <summary>Văn bản trích xuất (có thể thiếu công thức hoặc hình ảnh)</summary>
                        ${formatCanvasBlock(pageText, pageNumber, idx === 0, q, false)}
                    </details>` : ""}
                </section>`;
            } else if (showPptxSlides && Number.isSafeInteger(pageNumber) && pageNumber > 0) {
                const originalUrl = `/api/documents/${documentId}/original`;
                const imageUrl = `/api/documents/${documentId}/pages/${pageNumber}/image`;
                fullHtml += `<section class="canvas-original-page" data-page="${pageNumber}">
                    <div class="canvas-original-page-heading"><span>Slide ${pageNumber}</span>
                    <a href="${originalUrl}" target="_blank" rel="noopener noreferrer" download>Tải bài giảng gốc (.pptx)</a></div>
                    <img class="canvas-original-page-image" src="${imageUrl}" alt="Slide ${pageNumber}" loading="lazy" decoding="async" onerror="this.style.display='none'; this.nextElementSibling?.removeAttribute('hidden');">
                    <div class="canvas-render-unavailable text-muted" style="padding: 12px; font-size: 13px;" hidden>⚠️ Máy chủ chưa thể hiển thị ảnh slide gốc (cần LibreOffice để kết xuất slide gốc). Hãy tải bài giảng gốc để xem chi tiết.</div>
                    ${pageText ? `<details class="canvas-extracted-text"${q && pageText.toLowerCase().includes(q) ? " open" : ""}>
                        <summary>Văn bản trích xuất từ slide</summary>
                        ${formatCanvasBlock(pageText, pageNumber, idx === 0, q, false)}
                    </details>` : ""}
                </section>`;
            } else if (pageText) {
                const isDocxWithId = isDocx && Number.isSafeInteger(documentId) && documentId > 0;
                if (isDocxWithId) {
                    const originalUrl = `/api/documents/${documentId}/original`;
                    fullHtml += `<section class="canvas-document-section" data-section="${p.page_num || (idx + 1)}">
                        <div class="canvas-original-page-heading"><span>Phần ${p.page_num || (idx + 1)} (phân đoạn đọc)</span>
                        <a href="${originalUrl}" target="_blank" rel="noopener noreferrer" download>Tải tài liệu Word gốc (.docx)</a></div>
                        ${formatCanvasBlock(pageText, p.page_num || (idx + 1), idx === 0, q, false)}
                    </section>`;
                } else {
                    fullHtml += formatCanvasBlock(pageText, p.page_num || (idx + 1), idx === 0, q, isPdf);
                }
            }
        });
        docContentPagesList.innerHTML = fullHtml || `<div class="canvas-empty-state">Không có nội dung văn bản.</div>`;

        // If search query is active and there's a match, scroll into view
        if (q) {
            const firstMark = docContentPagesList.querySelector(".canvas-mark");
            firstMark?.scrollIntoView({ behavior: "smooth", block: "center" });
        }
    }

    let docContentPreviousActiveElement = null;
    let docContentOpenerCardKey = null;

    function isDocViewerModalOpen() {
        return Boolean(
            documentContentModal &&
            (documentContentModal.classList?.contains?.("active") || documentContentModal.style?.display === "flex")
        );
    }

    function isDocViewerTopmostModal() {
        if (!isDocViewerModalOpen()) return false;
        const practiceDialog = document.getElementById("practice-dialog");
        if (practiceDialog && (practiceDialog.open === true || practiceDialog.hasAttribute?.("open"))) {
            return false;
        }
        if (typeof document.querySelectorAll === "function") {
            const dialogs = document.querySelectorAll("dialog");
            for (const dlg of dialogs) {
                if (dlg && dlg.tagName === "DIALOG" && (dlg.open === true || dlg.hasAttribute?.("open"))) {
                    return false;
                }
            }
        }
        return true;
    }

    function isDocViewerVisibleFocusable(el) {
        if (!el || typeof el.focus !== "function") return false;
        if (el === document.body || el === document.documentElement) return false;
        if ("isConnected" in el && !el.isConnected) return false;
        if (el.disabled || el.hasAttribute?.("disabled")) return false;
        if (el.getAttribute?.("tabindex") === "-1") return false;
        if (el.tagName === "INPUT" && (el.getAttribute?.("type") || "").toLowerCase() === "hidden") {
            return false;
        }

        let prev = null;
        let cur = el;
        while (cur && cur !== document.body && cur !== document.documentElement) {
            if (cur.hidden === true || cur.hasAttribute?.("hidden")) return false;
            if (cur.getAttribute?.("aria-hidden") === "true") return false;
            if (cur.style?.display === "none" || cur.style?.visibility === "hidden") return false;
            if (prev && cur.tagName === "DETAILS" && cur.open !== true && !cur.hasAttribute?.("open")) {
                if (!(prev.tagName === "SUMMARY" && prev.parentElement === cur)) {
                    return false;
                }
            }
            if (typeof window !== "undefined" && typeof window.getComputedStyle === "function") {
                try {
                    const cs = window.getComputedStyle(cur);
                    if (cs && (cs.display === "none" || cs.visibility === "hidden")) return false;
                } catch (_) {}
            }
            prev = cur;
            cur = cur.parentElement;
        }

        if (typeof el.getClientRects === "function" && el.getClientRects().length === 0) {
            return false;
        }
        return true;
    }

    function getDocViewerFocusables() {
        if (!documentContentModal || typeof documentContentModal.querySelectorAll !== "function") {
            return [];
        }
        let candidates = Array.from(
            documentContentModal.querySelectorAll("a[href], button, input, select, textarea, summary, [tabindex]")
        );
        if (!candidates.length) {
            candidates = [docContentSearchInput, btnDocContentGenerate, btnCloseDocContentModal].filter(Boolean);
        }
        return candidates.filter((el) => isDocViewerVisibleFocusable(el));
    }

    function focusFirstDocViewerElement() {
        if (!documentContentModal) return;
        if (isDocViewerVisibleFocusable(docContentSearchInput)) {
            try { docContentSearchInput.focus(); } catch (_) {}
            return;
        }
        const focusables = getDocViewerFocusables();
        if (focusables.length > 0) {
            try { focusables[0].focus(); } catch (_) {}
            return;
        }
        if (typeof documentContentModal.focus === "function") {
            try { documentContentModal.focus(); } catch (_) {}
        }
    }

    function restoreDocViewerFocus() {
        let target = null;
        if (
            docContentPreviousActiveElement &&
            (!documentContentModal || !documentContentModal.contains?.(docContentPreviousActiveElement)) &&
            isDocViewerVisibleFocusable(docContentPreviousActiveElement)
        ) {
            target = docContentPreviousActiveElement;
        } else if (
            docContentOpenerCardKey &&
            typeof chatAttachmentPreviewTray !== "undefined" &&
            chatAttachmentPreviewTray &&
            typeof chatAttachmentPreviewTray.querySelector === "function" &&
            typeof CSS !== "undefined" &&
            typeof CSS.escape === "function"
        ) {
            const cardBtn = chatAttachmentPreviewTray.querySelector(
                `[data-attachment-key="${CSS.escape(docContentOpenerCardKey)}"] .attachment-card-open`
            );
            if (isDocViewerVisibleFocusable(cardBtn)) {
                target = cardBtn;
            }
        }
        if (!target) {
            const fallbackIds = ["user-input", "btn-chat-attach", "btn-open-sidebar", "btn-account-trigger"];
            for (const id of fallbackIds) {
                const candidate = document.getElementById(id);
                if (
                    candidate &&
                    (!documentContentModal || !documentContentModal.contains?.(candidate)) &&
                    isDocViewerVisibleFocusable(candidate)
                ) {
                    target = candidate;
                    break;
                }
            }
        }
        docContentPreviousActiveElement = null;
        docContentOpenerCardKey = null;
        if (target && typeof target.focus === "function") {
            try { target.focus(); } catch (_) {}
        }
    }

    function openDocumentContentViewer(entry) {
        if (!entry || !documentContentModal) return;
        if (!isDocViewerModalOpen()) {
            const activeEl = document.activeElement;
            docContentPreviousActiveElement =
                activeEl &&
                activeEl !== document.body &&
                !documentContentModal.contains?.(activeEl)
                    ? activeEl
                    : null;
            docContentOpenerCardKey = entry.cardKey ? String(entry.cardKey) : null;
        }
        currentInspectedAttachment = entry;

        const fname = entry.filename || "Tài liệu đính kèm";
        const totalPages = entry.total_pages || (entry.pages ? entry.pages.length : 1) || 1;
        const totalChars = entry.total_chars || (entry.pages || []).reduce((acc, p) => acc + String(p.text || "").length, 0);
        const srcPath = entry.src_path || `src/${fname}`;

        if (docContentModalTitle) {
            docContentModalTitle.textContent = `📄 ${fname}`;
        }
        if (docContentModalMeta) {
            let unit = "phần";
            if (/\.pdf$/i.test(fname)) unit = "trang";
            else if (/\.pptx$/i.test(fname)) unit = "slide";
            docContentModalMeta.textContent = `${totalPages} ${unit} · ${totalChars.toLocaleString("vi-VN")} ký tự`;
        }
        if (docContentSrcBadge) {
            const docId = Number(entry?.doc_id);
            if (Number.isSafeInteger(docId) && docId > 0) {
                docContentSrcBadge.innerHTML = `📂 ${escapeHtml(srcPath)} · <a href="/api/documents/${docId}/original" target="_blank" rel="noopener noreferrer" download style="color: inherit; text-decoration: underline;">Tải tệp gốc</a>`;
            } else {
                docContentSrcBadge.textContent = `📂 ${srcPath}`;
            }
        }
        if (docContentSearchInput) {
            docContentSearchInput.value = "";
        }
        if (canvasSearchCount) {
            canvasSearchCount.hidden = true;
        }

        applyCanvasZoom(1.0);

        if (docContentImageBox && docContentImagePreview) {
            if (entry.isImage && entry.imageDataUrl) {
                docContentImagePreview.src = entry.imageDataUrl;
                docContentImageBox.style.display = "block";
            } else if (entry.isImage) {
                docContentImagePreview.src = `/api/materials/download?filename=${encodeURIComponent(entry.filename || "")}&material_id=${encodeURIComponent(entry.id || entry.material_id || "")}`;
                docContentImageBox.style.display = "block";
            } else {
                docContentImagePreview.src = "";
                docContentImageBox.style.display = "none";
            }
        }

        renderDocumentContentPages(entry, "");

        documentContentModal.style.display = "flex";
        documentContentModal.classList.add("active");
        documentContentModal.setAttribute?.("aria-hidden", "false");
        focusFirstDocViewerElement();
    }

    function closeDocumentContentViewer() {
        const wasOpen = isDocViewerModalOpen();
        if (documentContentModal) {
            documentContentModal.style.display = "none";
            documentContentModal.classList.remove("active");
            documentContentModal.classList.remove("fullscreen");
            documentContentModal.setAttribute?.("aria-hidden", "true");
        }
        if (wasOpen) {
            restoreDocViewerFocus();
        }
    }

    btnCloseDocContentModal?.addEventListener("click", closeDocumentContentViewer);

    document.addEventListener("keydown", (e) => {
        if (!isDocViewerTopmostModal()) return;
        if (e.key === "Escape") {
            e.preventDefault?.();
            e.stopPropagation?.();
            e.stopImmediatePropagation?.();
            closeDocumentContentViewer();
            return;
        }
        if (e.key === "Tab") {
            const focusables = getDocViewerFocusables();
            if (!focusables.length) {
                e.preventDefault?.();
                e.stopPropagation?.();
                if (typeof documentContentModal.focus === "function") {
                    try { documentContentModal.focus(); } catch (_) {}
                }
                return;
            }
            const first = focusables[0];
            const last = focusables[focusables.length - 1];
            const active = document.activeElement;
            if (!documentContentModal.contains?.(active)) {
                e.preventDefault?.();
                e.stopPropagation?.();
                try { (e.shiftKey ? last : first).focus(); } catch (_) {}
                return;
            }
            if (e.shiftKey && (active === first || active === documentContentModal)) {
                e.preventDefault?.();
                e.stopPropagation?.();
                try { last.focus(); } catch (_) {}
            } else if (!e.shiftKey && active === last) {
                e.preventDefault?.();
                e.stopPropagation?.();
                try { first.focus(); } catch (_) {}
            }
            return;
        }
        if (e.key === "Enter") {
            const target = e.target || document.activeElement;
            if (target && !documentContentModal.contains?.(target)) {
                e.preventDefault?.();
                e.stopPropagation?.();
                e.stopImmediatePropagation?.();
                focusFirstDocViewerElement();
            }
        }
    }, true);

    docContentSearchInput?.addEventListener("input", (e) => {
        if (currentInspectedAttachment) {
            renderDocumentContentPages(currentInspectedAttachment, e.target.value || "");
        }
    });

    btnDocContentGenerate?.addEventListener("click", () => {
        closeDocumentContentViewer();
        generateStudySetForActiveAttachment();
    });

    btnCreateQuizFlashcard?.addEventListener("click", () => {
        generateStudySetForActiveAttachment();
    });

    btnStudyToolLibrary?.addEventListener("click", () => {
        openLibraryPicker();
    });

    btnStudyToolUpload?.addEventListener("click", () => {
        if (studyToolFileInput) {
            studyToolFileInput.value = "";
            studyToolFileInput.click();
        } else if (materialFileInput) {
            materialFileInput.value = "";
            materialFileInput.click();
        }
    });

    btnOpenGeneratedStudySet?.addEventListener("click", () => {
        if (currentStudyMaterial) {
            openStudyMaterial(currentStudyMaterial);
        }
    });

    async function generateStudySetForActiveAttachment() {
        const allAttached = Array.from(attachmentPreviewRegistry.values());
        const activeEntry = currentInspectedAttachment || (allAttached.length ? allAttached[allAttached.length - 1] : null);

        if (!activeEntry || !activeEntry.filename) {
            if (studyToolStatus) {
                studyToolStatus.textContent = "Chưa có tài liệu được chọn. Vui lòng bấm \"Tải tệp mới lên\" để thêm tài liệu ôn luyện.";
            }
            if (studyToolFileInput) {
                studyToolFileInput.value = "";
                studyToolFileInput.click();
            }
            return;
        }

        await generateFromLibraryDocument(activeEntry.filename);
    }

    // --- Attach Menu Controls ---
    function toggleAttachMenu() {
        if (!attachPopupMenu) return;
        const isHidden = Boolean(attachPopupMenu.hidden);
        attachPopupMenu.hidden = !isHidden;
        if (btnChatAttach) {
            btnChatAttach.setAttribute("aria-expanded", String(isHidden));
        }
    }

    function closeAttachMenu() {
        if (attachPopupMenu) attachPopupMenu.hidden = true;
        if (btnChatAttach) btnChatAttach.setAttribute("aria-expanded", "false");
    }

    btnChatAttach?.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleAttachMenu();
    });

    document.addEventListener("click", (e) => {
        if (e.target && !e.target.closest?.("#chat-attach-wrapper")) {
            closeAttachMenu();
        }
    });

    btnAttachUpload?.addEventListener("click", () => {
        closeAttachMenu();
        if (materialFileInput) {
            materialFileInput.value = "";
            materialFileInput.click();
        }
    });

    btnAttachLibrary?.addEventListener("click", () => {
        closeAttachMenu();
        openLibraryPicker();
    });

    // --- Loading Modal Helpers (UX04 Leave-Waiting, Escape & Request-Owned In-Flight Handling) ---
    let nextStudyRequestId = 0;
    const activeGenerationRequests = new Map(); // requestId -> reqState
    const inFlightGenerationFiles = new Set();  // Set of filenames currently generating
    let currentModalRequestId = null;           // requestId currently displayed in studyLoadingModal
    const completedMaterialsRegistry = new Map(); // filename -> material
    let fallbackLastFocusedElement = null;

    if (typeof window !== "undefined") {
        window.completedMaterialsRegistry = completedMaterialsRegistry;
    }

    function showStudyLoading(arg1, arg2, arg3) {
        let requestId = null;
        let title = "";
        let step = "";
        if (typeof arg1 === "number") {
            requestId = arg1;
            title = arg2;
            step = arg3;
        } else {
            title = arg1;
            step = arg2;
        }

        currentModalRequestId = requestId;
        const req = requestId ? activeGenerationRequests.get(requestId) : null;
        if (req) {
            req.initiatorElement = document.activeElement;
            req.isExplicitlyWaiting = true;
        } else {
            fallbackLastFocusedElement = document.activeElement;
        }

        if (studyLoadingTitle) studyLoadingTitle.textContent = title || "Đang xử lý tài liệu...";
        if (studyLoadingStep) studyLoadingStep.textContent = step || "Vui lòng chờ...";
        if (studyLoadingModal) {
            studyLoadingModal.style.display = "flex";
            studyLoadingModal.classList.add("active");
            const leaveBtn = document.getElementById("btn-leave-study-loading");
            if (leaveBtn) {
                try { leaveBtn.focus(); } catch (_) {}
            }
        }
    }

    function dismissStudyLoading() {
        if (!currentModalRequestId && (!studyLoadingModal || !studyLoadingModal.classList.contains("active"))) return;

        const dismissedReqId = currentModalRequestId;
        const dismissedReq = dismissedReqId ? activeGenerationRequests.get(dismissedReqId) : null;
        if (dismissedReq) {
            dismissedReq.isExplicitlyWaiting = false;
        }

        hideStudyLoading(dismissedReqId);
        updateStudyToolStatusForInFlight();
    }

    function hideStudyLoading(requestId) {
        if (requestId !== undefined && requestId !== null && currentModalRequestId && currentModalRequestId !== requestId) {
            return; // Do NOT hide another request's modal!
        }

        const owningReqId = currentModalRequestId;
        const req = owningReqId ? activeGenerationRequests.get(owningReqId) : null;
        currentModalRequestId = null;

        if (studyLoadingModal) {
            studyLoadingModal.style.display = "none";
            studyLoadingModal.classList.remove("active");
        }

        const targetFocusEl = (req && req.initiatorElement) || fallbackLastFocusedElement;
        if (targetFocusEl && typeof targetFocusEl.focus === "function") {
            try {
                targetFocusEl.focus();
            } catch (_) {}
        }
        fallbackLastFocusedElement = null;
    }

    function updateStudyToolStatusForInFlight() {
        if (!studyToolStatus) return;
        const inFlightNames = Array.from(inFlightGenerationFiles);
        if (inFlightNames.length > 0) {
            const namesStr = inFlightNames.map(f => `"${escapeHtml(f)}"`).join(", ");
            studyToolStatus.textContent = `⏳ Đang tiếp tục xử lý ${namesStr} trong nền... Bạn có thể tiếp tục sử dụng ứng dụng (yêu cầu duy trì tab trình duyệt này; làm mới trang sẽ ngắt kết nối tiến trình).`;
        }
    }

    function renderCompletedMaterialsStatus(justCompletedFilename, material) {
        if (!studyToolStatus) return;
        const actualCount = (material.quiz || []).length;
        const flashCount = (material.flashcards || []).length;
        const inFlightNames = Array.from(inFlightGenerationFiles).filter(f => f !== justCompletedFilename);

        let html = `✅ Đã tạo xong ${actualCount} câu trắc nghiệm & ${flashCount} flashcards cho "${escapeHtml(justCompletedFilename)}".`;

        const completedFiles = Array.from(completedMaterialsRegistry.keys());
        const orderedFiles = [justCompletedFilename, ...completedFiles.filter(f => f !== justCompletedFilename)];

        const buttonsHtml = orderedFiles.map(fn => {
            const safeKey = fn.replace(/[^a-zA-Z0-9_-]/g, "_");
            const label = orderedFiles.length === 1 ? "📖 Mở xem kết quả" : `📖 Mở xem kết quả (${escapeHtml(fn)})`;
            return `<button type="button" class="btn btn-sm btn-outline btn-open-completed-material" id="btn-open-completed-${safeKey}" data-filename="${escapeHtml(fn)}" style="margin-left: 8px; padding: 2px 8px;">${label}</button>`;
        }).join(" ");

        html += ` ${buttonsHtml}`;

        if (inFlightNames.length > 0) {
            const pendingStr = inFlightNames.map(f => `"${escapeHtml(f)}"`).join(", ");
            html += ` <span style="margin-left: 10px; font-size: 0.85rem; color: var(--text-muted);">(⏳ Đang tiếp tục xử lý ${pendingStr} trong nền...)</span>`;
        }

        studyToolStatus.innerHTML = html;

        orderedFiles.forEach(fn => {
            const safeKey = fn.replace(/[^a-zA-Z0-9_-]/g, "_");
            const btn = document.getElementById(`btn-open-completed-${safeKey}`);
            if (btn) {
                btn.addEventListener("click", () => {
                    const mat = completedMaterialsRegistry.get(fn);
                    if (mat) {
                        openStudyMaterial(mat);
                    }
                });
            }
        });
    }

    document.getElementById("btn-leave-study-loading")?.addEventListener("click", dismissStudyLoading);
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && studyLoadingModal && (studyLoadingModal.classList.contains("active") || studyLoadingModal.style.display === "flex")) {
            e.preventDefault();
            dismissStudyLoading();
        }
    });

    // --- File Upload Handler (Ingests into src/ & attaches preview card without auto-opening Quiz/Flashcards) ---
    const ALLOWED_STUDY_EXTS = [".pdf", ".docx", ".pptx", ".txt", ".md", ".markdown", ".png", ".jpg", ".jpeg", ".webp"];

    async function handleMaterialFileUpload(file, inputEl) {
        if (!file) return;
        if (typeof canUseProtectedApis === "function" && !canUseProtectedApis()) {
            if (inputEl) inputEl.value = "";
            window.StudyAccount?.openAuthModal?.();
            return;
        }

        if (file.size === 0) {
            if (inputEl) inputEl.value = "";
            alert("Tệp tin rỗng (0 bytes). Vui lòng chọn tệp hợp lệ.");
            return;
        }

        if (file.size > 100 * 1024 * 1024) {
            if (inputEl) inputEl.value = "";
            alert("Tệp vượt quá kích thước cho phép (tối đa 100MB). Vui lòng chọn tệp nhỏ hơn.");
            return;
        }

        const dotIdx = file.name.lastIndexOf(".");
        const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
        if (!ALLOWED_STUDY_EXTS.includes(ext)) {
            if (inputEl) inputEl.value = "";
            alert(`Định dạng tệp "${ext || "không xác định"}" không được hỗ trợ. Vui lòng chọn PDF, Word, PowerPoint, TXT, Markdown hoặc Ảnh (PNG, JPG, WebP).`);
            return;
        }

        const isImageFile = [".png", ".jpg", ".jpeg", ".webp"].includes(ext);
        const previewKey = `upload-${file.name}`;
        let base64Data = "";

        try {
            base64Data = await readFileAsBase64(file);
            upsertAttachmentPreviewCard({
                cardKey: previewKey,
                filename: file.name,
                isImage: isImageFile,
                imageDataUrl: isImageFile ? base64Data : "",
                material: null,
                loading: true
            });

            const isInstantStudyToolUpload = Boolean(inputEl && studyToolFileInput && inputEl === studyToolFileInput);
            if (studyToolStatus) {
                studyToolStatus.textContent = isInstantStudyToolUpload
                    ? `⚡ Đang trích xuất nhanh tệp "${file.name}" trong bộ nhớ tạm (không chờ lập chỉ mục dài hạn)...`
                    : `⏳ Đang đọc và nạp tệp "${file.name}" vào thư viện cá nhân...`;
            }

            const authCfg = typeof window !== "undefined" ? window.StudyAccount?.getConfig?.() : null;
            const activeAccount = typeof window !== "undefined" ? window.StudyAccount?.getAccount?.() : null;
            const isPrivateAccountUpload = Boolean(
                (authCfg && (authCfg.required || authCfg.accounts_required)) || activeAccount
            );

            const res = await fetch("/api/materials/upload", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    filename: file.name,
                    file_base64: base64Data,
                    generate_study_set: false,
                    persist_to_src: !isInstantStudyToolUpload && !isPrivateAccountUpload
                })
            });

            let data = {};
            try {
                data = await res.json();
            } catch (_) {
                data = {};
            }

            if (!res.ok) {
                const detailMsg = res.status === 404
                    ? "Không tìm thấy API xử lý học liệu (/api/materials/upload). Vui lòng làm mới trang hoặc kiểm tra máy chủ."
                    : (data.detail || "Không thể xử lý tài liệu tải lên.");
                throw new Error(detailMsg);
            }

            const canonicalFilename = (data.material && data.material.filename) || file.name;
            const attachedMaterial = {
                ...(data.material || {}),
                cardKey: previewKey,
                filename: canonicalFilename,
                isImage: isImageFile,
                imageDataUrl: isImageFile ? base64Data : "",
                doc_id: data.material?.doc_id,
                total_pages: data.material?.total_pages || 1,
            };
            window.sessionActiveAttachment = attachedMaterial;

            upsertAttachmentPreviewCard({
                cardKey: previewKey,
                filename: canonicalFilename,
                isImage: isImageFile,
                imageDataUrl: isImageFile ? base64Data : "",
                material: attachedMaterial,
                loading: false
            });

            refreshKnowledgeBaseStatus({ explicit: true });
            syncGenerateButtonState();

            const pagesCount = (data.material && data.material.total_pages) || 1;
            const chunksCount = (data.material && data.material.chunks_indexed) || 0;
            const isKeywordOnly = Boolean(data.material && data.material.vectors_ready === false);
            if (chatStatus) {
                if (chunksCount === 0) {
                    chatStatus.textContent = `⚠️ Đã nạp tệp "${canonicalFilename}" nhưng tài liệu chưa có đoạn nội dung tra cứu.`;
                } else if (isKeywordOnly) {
                    chatStatus.textContent = `✅ Sẵn sàng hỏi đáp (từ khóa): Đã nạp "${canonicalFilename}" (${pagesCount} trang, ${chunksCount} đoạn). Tìm kiếm ngữ nghĩa tạm ngắt kết nối.`;
                } else {
                    chatStatus.textContent = `✅ Sẵn sàng hỏi đáp: Đã nạp "${canonicalFilename}" (${pagesCount} trang, ${chunksCount} đoạn). Bạn có thể đặt câu hỏi hoặc yêu cầu tóm tắt tài liệu ngay!`;
                }
            }
            if (studyToolStatus) {
                if (isInstantStudyToolUpload) {
                    studyToolStatus.textContent = `⚡ Đã trích xuất nhanh "${canonicalFilename}" (${pagesCount} trang) trong bộ nhớ tạm. Nhấn "⚡ Tạo Trắc nghiệm & Flashcard" để tạo ngay lập tức!`;
                } else if (chunksCount === 0) {
                    studyToolStatus.textContent = `⚠️ Đã nạp "${canonicalFilename}" nhưng chưa có đoạn trích xuất khả dụng trong chỉ mục.`;
                } else if (isKeywordOnly) {
                    studyToolStatus.textContent = `✅ Đã nạp thành công "${canonicalFilename}" (${pagesCount} trang, chế độ tra cứu từ khóa) vào thư viện cá nhân. Sẵn sàng hỏi đáp và ôn luyện.`;
                } else {
                    studyToolStatus.textContent = `✅ Đã nạp thành công "${canonicalFilename}" (${pagesCount} trang, ${chunksCount} đoạn) vào thư viện cá nhân. Sẵn sàng hỏi đáp và ôn luyện.`;
                }
            }
        } catch (err) {
            removeAttachmentPreviewCard(previewKey);
            if (inputEl && studyToolFileInput && inputEl === studyToolFileInput) {
                // Prevent generating against a prior upload after the user explicitly attempted a replacement upload that failed
                for (const [k] of Array.from(attachmentPreviewRegistry.entries())) {
                    if (k.startsWith("upload-")) {
                        removeAttachmentPreviewCard(k);
                    }
                }
                currentInspectedAttachment = null;
                window.sessionActiveAttachment = null;
                syncGenerateButtonState();
            }
            console.error("Upload material error:", err);
            alert(`Lỗi xử lý tài liệu: ${err.message || err}`);
            if (studyToolStatus) {
                studyToolStatus.textContent = `❌ Lỗi nạp tài liệu: ${err.message || err}`;
            }
        } finally {
            if (inputEl) {
                inputEl.value = "";
            }
        }
    }

    materialFileInput?.addEventListener("change", (e) => {
        const file = e.target.files && e.target.files[0];
        handleMaterialFileUpload(file, materialFileInput);
    });

    studyToolFileInput?.addEventListener("change", (e) => {
        const file = e.target.files && e.target.files[0];
        handleMaterialFileUpload(file, studyToolFileInput);
    });

    function readFileAsBase64(file) {
        return new Promise((resolve, reject) => {
            if (typeof FileReader === "undefined") {
                return reject(new Error("Trình duyệt không hỗ trợ FileReader"));
            }
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = error => reject(error);
            reader.readAsDataURL(file);
        });
    }

    // --- Library Picker Logic ---
    async function openLibraryPicker() {
        if (libraryPickerModal) {
            libraryPickerModal.style.display = "flex";
            libraryPickerModal.classList.add("active");
        }
        if (libraryPickerTableBody) {
            libraryPickerTableBody.innerHTML = `<tr><td colspan="4" style="text-align: center; color: var(--text-muted); padding: 18px;">⏳ Đang tải danh sách tài liệu thư viện...</td></tr>`;
        }

        try {
            const res = await fetch("/api/materials/documents");
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Lỗi tải thư viện");
            cachedLibraryDocs = data.documents || [];
            renderLibraryTable(cachedLibraryDocs);
        } catch (err) {
            if (libraryPickerTableBody) {
                libraryPickerTableBody.innerHTML = `<tr><td colspan="4" style="text-align: center; color: var(--danger); padding: 18px;">❌ ${err.message}</td></tr>`;
            }
        }
    }

    function renderLibraryTable(docs) {
        if (!libraryPickerTableBody) return;
        if (!docs || docs.length === 0) {
            libraryPickerTableBody.innerHTML = `<tr><td colspan="4" style="text-align: center; color: var(--text-muted); padding: 18px;">Không tìm thấy tài liệu nào trong thư viện.</td></tr>`;
            return;
        }

        libraryPickerTableBody.innerHTML = "";
        docs.forEach(doc => {
            const tr = document.createElement("tr");
            tr.innerHTML = `
                <td>
                    <strong style="color: var(--text-primary); display: block;">${escapeHtml(doc.clean_title || doc.filename)}</strong>
                    <small style="color: var(--text-muted); font-size: 11px;">${escapeHtml(doc.filename)}</small>
                </td>
                <td style="text-align: center; font-size: 12.5px;">${doc.page_count || doc.total_pages || 1}</td>
                <td style="text-align: center; font-size: 12.5px;">${doc.chunk_count || 1}</td>
                <td style="text-align: center; display: flex; gap: 6px; justify-content: center; flex-wrap: wrap;">
                    <button type="button" class="btn btn-sm btn-secondary btn-attach-from-doc" style="font-size: 11px; padding: 4px 8px;" data-filename="${escapeHtml(doc.filename)}">
                        ➕ Thêm tệp
                    </button>
                    <button type="button" class="btn btn-sm btn-primary btn-generate-from-doc" style="font-size: 11px; padding: 4px 8px;" data-filename="${escapeHtml(doc.filename)}">
                        ⚡ Tạo Quiz &amp; Thẻ
                    </button>
                </td>
            `;
            libraryPickerTableBody.appendChild(tr);
        });

        const attachBtns = libraryPickerTableBody.querySelectorAll(".btn-attach-from-doc");
        attachBtns.forEach(btn => {
            btn.addEventListener("click", () => {
                const filename = btn.getAttribute("data-filename");
                attachLibraryDocument(filename);
            });
        });

        const generateBtns = libraryPickerTableBody.querySelectorAll(".btn-generate-from-doc");
        generateBtns.forEach(btn => {
            btn.addEventListener("click", () => {
                const filename = btn.getAttribute("data-filename");
                generateFromLibraryDocument(filename);
            });
        });
    }

    librarySearchInput?.addEventListener("input", (e) => {
        const query = (e.target.value || "").toLowerCase().trim();
        if (!query) {
            renderLibraryTable(cachedLibraryDocs);
            return;
        }
        const filtered = cachedLibraryDocs.filter(d => 
            (d.clean_title && d.clean_title.toLowerCase().includes(query)) ||
            (d.filename && d.filename.toLowerCase().includes(query))
        );
        renderLibraryTable(filtered);
    });

    btnCloseLibraryPicker?.addEventListener("click", () => {
        if (libraryPickerModal) {
            libraryPickerModal.style.display = "none";
            libraryPickerModal.classList.remove("active");
        }
    });

    async function attachLibraryDocument(filename) {
        if (libraryPickerModal) {
            libraryPickerModal.style.display = "none";
            libraryPickerModal.classList.remove("active");
        }

        const previewKey = `lib-${filename}`;
        upsertAttachmentPreviewCard({
            cardKey: previewKey,
            filename: filename,
            isImage: false,
            imageDataUrl: "",
            material: null,
            loading: true
        });

        try {
            const res = await fetch("/api/materials/inspect-library", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ filename, persist_to_src: true })
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Không thể đọc nội dung tài liệu thư viện");

            const attachedMaterial = {
                ...(data.material || {}),
                cardKey: previewKey,
                filename: (data.material && data.material.filename) || filename,
                doc_id: data.material?.doc_id,
                total_pages: data.material?.total_pages || 1,
            };
            window.sessionActiveAttachment = attachedMaterial;

            upsertAttachmentPreviewCard({
                cardKey: previewKey,
                filename: (data.material && data.material.filename) || filename,
                isImage: false,
                imageDataUrl: "",
                material: attachedMaterial,
                loading: false
            });
            refreshKnowledgeBaseStatus({ explicit: true });
            syncGenerateButtonState();
            if (chatStatus) {
                chatStatus.textContent = `✅ Đã chọn "${filename}" từ thư viện cho cuộc trò chuyện. Nhấn vào thẻ tệp để xem nội dung hoặc tạo Trắc nghiệm & Flashcard để ôn luyện.`;
            }
            if (studyToolStatus) {
                studyToolStatus.textContent = `✅ Đã chọn tài liệu "${filename}" từ thư viện. Nhấn "⚡ Tạo Trắc nghiệm & Flashcard" để bắt đầu ôn luyện.`;
            }
        } catch (err) {
            removeAttachmentPreviewCard(previewKey);
            console.error("Attach library doc error:", err);
            alert(`Lỗi thêm tài liệu: ${err.message || err}`);
        }
    }

    async function generateFromLibraryDocument(filename, options = {}) {
        if (typeof options !== "object" || options === null) {
            options = {};
        }
        // 1. Resolve quiz count
        let rawQuiz = options.quiz_count !== undefined ? options.quiz_count : null;
        if (rawQuiz === null) {
            const isLibPickerActive = libraryPickerModal && (libraryPickerModal.classList.contains("active") || libraryPickerModal.style.display === "flex" || libraryPickerModal.style.display === "block");
            const libQuizInput = document.getElementById("lib-picker-quiz-count");
            const studyQuizInput = document.getElementById("study-quiz-count");
            const learnCountInput = document.getElementById("learning-count");
            if (isLibPickerActive && libQuizInput && libQuizInput.value.trim()) {
                rawQuiz = libQuizInput.value.trim();
            } else if (studyQuizInput && studyQuizInput.value.trim()) {
                rawQuiz = studyQuizInput.value.trim();
            } else if (learnCountInput && learnCountInput.value.trim()) {
                rawQuiz = learnCountInput.value.trim();
            } else {
                rawQuiz = "3";
            }
        }
        const quizStr = String(rawQuiz).trim();
        const quizNum = Number(quizStr);
        if (!/^\d+$/.test(quizStr) || !Number.isInteger(quizNum) || quizNum < 0 || quizNum > 10) {
            const msg = `Số câu trắc nghiệm phải là số nguyên từ 0 đến 10 (nhận được: "${quizStr}"). Vui lòng kiểm tra lại.`;
            if (studyToolStatus) studyToolStatus.textContent = `❌ ${msg}`;
            alert(msg);
            return;
        }
        const quizCount = quizNum;

        // 2. Resolve flashcard count (0-15, default 5, separate from quiz count)
        let rawFlash = options.flashcard_count !== undefined ? options.flashcard_count : null;
        if (rawFlash === null) {
            const isLibPickerActive = libraryPickerModal && (libraryPickerModal.classList.contains("active") || libraryPickerModal.style.display === "flex" || libraryPickerModal.style.display === "block");
            const libFlashInput = document.getElementById("lib-picker-flashcard-count");
            const studyFlashInput = document.getElementById("study-flashcard-count");
            if (isLibPickerActive && libFlashInput && libFlashInput.value.trim()) {
                rawFlash = libFlashInput.value.trim();
            } else if (studyFlashInput && studyFlashInput.value.trim()) {
                rawFlash = studyFlashInput.value.trim();
            } else {
                rawFlash = "5";
            }
        }
        const flashStr = String(rawFlash).trim();
        const flashNum = Number(flashStr);
        if (!/^\d+$/.test(flashStr) || !Number.isInteger(flashNum) || flashNum < 0 || flashNum > 15) {
            const msg = `Số thẻ flashcard phải là số nguyên từ 0 đến 15 (nhận được: "${flashStr}"). Vui lòng kiểm tra lại.`;
            if (studyToolStatus) studyToolStatus.textContent = `❌ ${msg}`;
            alert(msg);
            return;
        }
        const flashcardCount = flashNum;
        if (quizCount + flashcardCount < 1) {
            const msg = "Cần yêu cầu ít nhất 1 câu trắc nghiệm hoặc 1 thẻ ghi nhớ.";
            if (studyToolStatus) studyToolStatus.textContent = `❌ ${msg}`;
            alert(msg);
            return;
        }

        // 3. Resolve difficulty
        let difficulty = options.difficulty;
        if (!difficulty) {
            const isLibPickerActive = libraryPickerModal && (libraryPickerModal.classList.contains("active") || libraryPickerModal.style.display === "flex" || libraryPickerModal.style.display === "block");
            const libDiffSelect = document.getElementById("lib-picker-difficulty");
            const studyDiffSelect = document.getElementById("study-difficulty");
            const learnDiffSelect = document.getElementById("learning-difficulty");
            if (isLibPickerActive && libDiffSelect && libDiffSelect.value) {
                difficulty = libDiffSelect.value;
            } else if (studyDiffSelect && studyDiffSelect.value) {
                difficulty = studyDiffSelect.value;
            } else if (learnDiffSelect && learnDiffSelect.value) {
                difficulty = learnDiffSelect.value;
            } else {
                difficulty = "medium";
            }
        }
        if (!["easy", "medium", "hard"].includes(difficulty)) {
            difficulty = "medium";
        }

        if (libraryPickerModal) {
            libraryPickerModal.style.display = "none";
            libraryPickerModal.classList.remove("active");
        }

        if (inFlightGenerationFiles.has(filename)) {
            const warnMsg = `Đang xử lý tạo câu hỏi cho "${filename}". Vui lòng chờ hoàn thành trước khi gửi lại.`;
            if (studyToolStatus) studyToolStatus.textContent = `⏳ ${warnMsg}`;
            alert(warnMsg);
            return;
        }

        const requestId = ++nextStudyRequestId;
        const currentReq = {
            id: requestId,
            filename: filename,
            isExplicitlyWaiting: true,
            initiatorElement: document.activeElement,
            completed: false,
            error: null,
        };
        activeGenerationRequests.set(requestId, currentReq);
        inFlightGenerationFiles.add(filename);

        const existingUploadEntry = attachmentPreviewRegistry.get(`upload-${filename}`);
        const previewKey = existingUploadEntry ? `upload-${filename}` : `lib-${filename}`;
        upsertAttachmentPreviewCard({
            cardKey: previewKey,
            filename: filename,
            isImage: existingUploadEntry ? existingUploadEntry.isImage : false,
            imageDataUrl: existingUploadEntry ? existingUploadEntry.imageDataUrl : "",
            material: existingUploadEntry || null,
            loading: true
        });

        showStudyLoading(
            requestId,
            `Đang xử lý "${filename}"...`,
            `AI đang tổng hợp nội dung và tạo ${quizCount} câu trắc nghiệm (độ khó: ${difficulty}) & ${flashcardCount} flashcards...`
        );

        try {
            const res = await fetch("/api/materials/generate-from-library", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    filename,
                    material_id: (existingUploadEntry && !existingUploadEntry.doc_id)
                        ? (existingUploadEntry.material_id || existingUploadEntry.id || null)
                        : null,
                    quiz_count: quizCount,
                    flashcard_count: flashcardCount,
                    difficulty: difficulty,
                    page_from: options.page_from || 1,
                    page_to: options.page_to || null,
                })
            });
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || "Không thể tạo từ tài liệu thư viện");

            currentReq.completed = true;
            inFlightGenerationFiles.delete(filename);
            activeGenerationRequests.delete(requestId);
            completedMaterialsRegistry.set(filename, data.material);
            currentStudyMaterial = data.material;

            const wasWaitingExplicitly = currentReq.isExplicitlyWaiting;

            // Only hide loading modal if this request currently owns the modal!
            if (currentModalRequestId === requestId) {
                hideStudyLoading(requestId);
            }

            upsertAttachmentPreviewCard({
                cardKey: previewKey,
                filename: (data.material && data.material.filename) || filename,
                isImage: existingUploadEntry ? existingUploadEntry.isImage : false,
                imageDataUrl: existingUploadEntry ? existingUploadEntry.imageDataUrl : "",
                material: data.material,
                loading: false
            });
            appendStudyCardToChat(data.material);
            syncGenerateButtonState();

            const prov = describeStudyMaterialProvenance(data.material);
            const provNotice = ` [Nguồn: ${prov.label}]`;
            const actualCount = (data.material.quiz || []).length;
            const reqCount = data.material.requested_quiz_count ?? data.material.requested_count ?? quizCount;

            if (wasWaitingExplicitly) {
                // User remained explicitly waiting: open the study material modal directly
                openStudyMaterial(data.material);
                if (studyToolStatus) {
                    if (data.material.warning || actualCount < reqCount) {
                        studyToolStatus.textContent = `⚠️ Đã tạo ${actualCount}/${reqCount} câu trắc nghiệm (độ khó ${data.material.difficulty || difficulty}) và ${(data.material.flashcards || []).length} flashcards cho "${filename}". ${data.material.warning || "Một số câu chưa đạt kiểm định đã bị loại."}`;
                    } else {
                        studyToolStatus.textContent = `✅ Đã tạo thành công ${actualCount} câu trắc nghiệm (độ khó: ${data.material.difficulty || difficulty}) và ${(data.material.flashcards || []).length} flashcards cho "${filename}".${provNotice}`;
                    }
                }
            } else {
                // User dismissed loading or navigated away: DO NOT steal focus, DO NOT reopen modal, DO NOT change mode!
                // Only update status if no other request is currently explicitly waiting in the modal!
                if (!currentModalRequestId) {
                    renderCompletedMaterialsStatus(filename, data.material);
                }
            }
        } catch (err) {
            currentReq.error = err;
            inFlightGenerationFiles.delete(filename);
            activeGenerationRequests.delete(requestId);
            const wasWaiting = currentReq.isExplicitlyWaiting;

            if (currentModalRequestId === requestId) {
                hideStudyLoading(requestId);
            }

            if (!existingUploadEntry) {
                removeAttachmentPreviewCard(previewKey);
            } else {
                upsertAttachmentPreviewCard({
                    cardKey: previewKey,
                    filename: filename,
                    isImage: existingUploadEntry.isImage,
                    imageDataUrl: existingUploadEntry.imageDataUrl,
                    material: existingUploadEntry,
                    loading: false
                });
            }
            console.error("Library generate error:", err);
            const errMsg = err.message || err;
            if (!currentModalRequestId) {
                if (completedMaterialsRegistry.size > 0) {
                    const firstCompleted = Array.from(completedMaterialsRegistry.keys())[0];
                    renderCompletedMaterialsStatus(firstCompleted, completedMaterialsRegistry.get(firstCompleted));
                    studyToolStatus.innerHTML = `<span style="color: var(--danger); margin-right: 8px;">❌ Lỗi tạo bài học cho "${escapeHtml(filename)}": ${escapeHtml(errMsg)}</span> | ` + studyToolStatus.innerHTML;
                    Array.from(completedMaterialsRegistry.keys()).forEach(fn => {
                        const safeKey = fn.replace(/[^a-zA-Z0-9_-]/g, "_");
                        const btn = document.getElementById(`btn-open-completed-${safeKey}`);
                        if (btn) {
                            btn.addEventListener("click", () => {
                                const mat = completedMaterialsRegistry.get(fn);
                                if (mat) openStudyMaterial(mat);
                            });
                        }
                    });
                } else if (studyToolStatus) {
                    studyToolStatus.textContent = `❌ Lỗi tạo bài học cho "${filename}": ${errMsg}`;
                }
            }
            if (wasWaiting) {
                alert(`Lỗi tạo bài học: ${errMsg}`);
            }
        } finally {
            inFlightGenerationFiles.delete(filename);
            activeGenerationRequests.delete(requestId);
        }
    }

    // --- Study Material Modal Presentation ---
    function describeStudyMaterialProvenance(material) {
        const gen = (material && material.generation) || {};
        const quizGen = gen.quiz || "";
        const flashGen = gen.flashcards || "";
        const isFallback = quizGen === "extractive_fallback" || flashGen === "extractive_fallback" || Boolean(material && material.fallback_warning);
        const hasSourceProof = quizGen === "source_proof" || quizGen === "source_proof+model";
        const modelSuffix = material && material.model ? `: ${material.model}` : "";

        if (isFallback && hasSourceProof) {
            return {
                isFallback: true,
                label: "Trích xuất trực tiếp (fallback) · Chứng minh nguồn",
                badgeText: "⚠️ Trích xuất trực tiếp (fallback) · Chứng minh nguồn",
            };
        }
        if (isFallback) {
            return {
                isFallback: true,
                label: "Trích xuất trực tiếp (fallback)",
                badgeText: "⚠️ Trích xuất trực tiếp (fallback)",
            };
        }
        if (quizGen === "source_proof") {
            const cardSuffix = flashGen === "model" && material && material.model ? ` · Thẻ: ${material.model}` : "";
            return {
                isFallback: false,
                label: `Chứng minh trực tiếp từ nguồn${cardSuffix}`,
                badgeText: `✓ Chứng minh từ nguồn${cardSuffix}`,
            };
        }
        if (quizGen === "source_proof+model") {
            return {
                isFallback: false,
                label: `Chứng minh từ nguồn + Mô hình AI${modelSuffix}`,
                badgeText: `✓ Chứng minh nguồn + Mô hình AI${modelSuffix}`,
            };
        }
        return {
            isFallback: false,
            label: `Mô hình AI${modelSuffix}`,
            badgeText: `🤖 Mô hình AI${modelSuffix}`,
        };
    }

    function isStudyMaterialVerified(material) {
        if (!material) return false;
        const quiz = material.quiz || [];
        if (quiz.some(q => q && q.answer_verified === false)) {
            return false;
        }
        if (material.answers_verified === true || material.is_verified === true || material.semantically_verified === true) {
            return true;
        }
        if (quiz.length > 0 && quiz.every(q => q && (q.is_verified === true || q.answer_verified === true || q.answer_status === "source_document" || q.answer_status === "model_verified"))) {
            return true;
        }
        return false;
    }

    function isQuestionItemVerified(q, material) {
        if (!q) return false;
        if (typeof q.answer_verified === "boolean") {
            return q.answer_verified;
        }
        if (q.is_verified === true || q.answer_status === "source_document" || q.answer_status === "model_verified") {
            return true;
        }
        if (material && (material.answers_verified === true || material.is_verified === true || material.semantically_verified === true)) {
            return true;
        }
        return false;
    }

    function openStudyMaterial(material, options = {}) {
        if (!material) return;
        currentStudyMaterial = material;
        currentQuizIndex = 0;
        quizUserAnswers = {};
        currentCardIndex = 0;
        isCardFlipped = false;
        cardMastery = {};

        const totalCards = (material.flashcards || []).length;
        cardOrder = Array.from({ length: totalCards }, (_, i) => i);

        if (studyMaterialTitle) {
            studyMaterialTitle.textContent = `📖 Bộ Ôn Luyện: ${material.filename}`;
        }
        const quizCount = (material.quiz || []).length;
        const requestedQuizCount = material.requested_quiz_count ?? material.requested_count ?? quizCount;
        const prov = describeStudyMaterialProvenance(material);
        const provLabel = prov.label;

        const isVerified = isStudyMaterialVerified(material);
        const hasPartialVerified = !isVerified && (material.quiz || []).some(q => isQuestionItemVerified(q, material));
        const verifyNotice = isVerified
            ? "· Đáp án đã đối chiếu nguồn"
            : (hasPartialVerified
                ? "· Một phần đáp án đã đối chiếu nguồn (câu còn lại chưa xác minh)"
                : "· Chưa xác minh đáp án đúng (không xác minh ngữ nghĩa)");

        let subtitleText = "";
        if (requestedQuizCount && quizCount < requestedQuizCount) {
            subtitleText = `${quizCount}/${requestedQuizCount} câu trắc nghiệm (độ khó: ${material.difficulty || "mặc định"}) · ${totalCards} flashcards · ${material.total_pages || 1} trang · Nguồn: ${provLabel} ${verifyNotice}`;
        } else {
            subtitleText = `${quizCount} câu trắc nghiệm · ${totalCards} flashcards · ${material.total_pages || 1} trang · Nguồn: ${provLabel} ${verifyNotice}`;
        }
        if (studyMaterialSubtitle) {
            studyMaterialSubtitle.textContent = subtitleText;
        }

        const warnBanner = (typeof studyMaterialWarningBanner !== "undefined" && studyMaterialWarningBanner) || (typeof document !== "undefined" && typeof document.getElementById === "function" ? document.getElementById("study-material-warning-banner") : null);
        const warningMsg = material.completeness_warning || material.warning || (
            requestedQuizCount && quizCount < requestedQuizCount
                ? `⚠️ Chỉ có ${quizCount}/${requestedQuizCount} câu đạt kiểm định nguồn và độ khó ${material.difficulty || "đã chọn"}. Hệ thống không tự ý thêm câu không đạt chuẩn.`
                : null
        );
        if (warnBanner) {
            if (warningMsg) {
                warnBanner.textContent = warningMsg;
                warnBanner.style.display = "block";
            } else {
                warnBanner.style.display = "none";
            }
        }
        if (quizBadgeCount) quizBadgeCount.textContent = String(quizCount);
        if (cardBadgeCount) cardBadgeCount.textContent = String(totalCards);

        if (sourceDocName) sourceDocName.textContent = `Tài liệu: ${material.filename}`;
        if (sourcePageCount) sourcePageCount.textContent = String(material.total_pages || 1);
        if (sourceDocType) {
            const baseType = (material.filename && material.filename.endsWith(".pdf")) ? "PDF Document" : "Văn bản học tập";
            sourceDocType.textContent = `${baseType} (Phương thức: ${provLabel})`;
        }
        if (sourceProcessedAt) sourceProcessedAt.textContent = new Date().toLocaleTimeString("vi-VN");
        if (sourceTextPreview) {
            let previewText = (material.pages || []).map(p => `--- Trang ${p.page_num} ---\n${p.text}`).join("\n\n");
            const warn = material.fallback_warning || (Array.isArray(material.warnings) && material.warnings.length ? material.warnings.join("; ") : "");
            if (warn) {
                previewText = `[CẢNH BÁO MINH BẠCH NGUỒN]: ${warn}\n(Đoạn trích hợp lệ đối chiếu nguồn, không là xác minh đáp án đúng)\n\n` + previewText;
            }
            sourceTextPreview.textContent = previewText || "Không có trích đoạn văn bản thô.";
        }

        const initialTab = (options && options.initialTab) || (
            !(material.quiz && material.quiz.length) && (material.flashcards && material.flashcards.length)
                ? "flashcards"
                : "quiz"
        );
        switchStudyTab(initialTab);
        renderQuiz();
        renderFlashcards();
        const exportPdfBtn = (typeof btnStudyExportPdf !== "undefined" && btnStudyExportPdf) || (typeof document !== "undefined" && typeof document.getElementById === "function" ? document.getElementById("btn-study-export-pdf") : null);
        if (exportPdfBtn) {
            exportPdfBtn.disabled = !(material.quiz && material.quiz.length);
        }

        if (studyMaterialModal) {
            studyMaterialModal.style.display = "flex";
            studyMaterialModal.classList.add("active");
        }
    }

    if (typeof window !== "undefined") {
        window.openStudyMaterialModal = openStudyMaterial;
    }

    btnCloseStudyMaterial?.addEventListener("click", () => {
        if (studyMaterialModal) {
            studyMaterialModal.style.display = "none";
            studyMaterialModal.classList.remove("active");
        }
    });

    // --- Study Tabs Switching ---
    function switchStudyTab(tabName) {
        const tabs = [
            { name: "quiz", btn: tabBtnQuiz, panel: panelQuiz },
            { name: "flashcards", btn: tabBtnFlashcards, panel: panelFlashcards },
            { name: "sources", btn: tabBtnSources, panel: panelSources }
        ];

        tabs.forEach(t => {
            if (t.name === tabName) {
                t.btn?.classList.add("active");
                if (t.panel) t.panel.hidden = false;
            } else {
                t.btn?.classList.remove("active");
                if (t.panel) t.panel.hidden = true;
            }
        });
    }

    tabBtnQuiz?.addEventListener("click", () => switchStudyTab("quiz"));
    tabBtnFlashcards?.addEventListener("click", () => switchStudyTab("flashcards"));
    tabBtnSources?.addEventListener("click", () => switchStudyTab("sources"));

    // --- Quiz Logic ---
    function renderQuiz() {
        const quiz = (currentStudyMaterial && currentStudyMaterial.quiz) || [];
        if (!quiz.length) {
            if (quizQuestionText) quizQuestionText.textContent = "Không tìm thấy câu hỏi trắc nghiệm nào.";
            if (quizChoicesContainer) quizChoicesContainer.innerHTML = "";
            return;
        }

        renderQuizQuestion(currentQuizIndex);
        renderQuizBubbles();
        updateQuizScore();
    }

    function renderQuizQuestion(idx) {
        const quiz = (currentStudyMaterial && currentStudyMaterial.quiz) || [];
        if (idx < 0 || idx >= quiz.length) return;
        currentQuizIndex = idx;

        const q = quiz[idx];
        if (quizProgressText) quizProgressText.textContent = `Câu ${idx + 1} / ${quiz.length}`;
        if (quizProgressFill) {
            const pct = Math.round(((idx + 1) / quiz.length) * 100);
            quizProgressFill.style.width = `${pct}%`;
        }

        if (quizQuestionText) quizQuestionText.textContent = q.question;

        if (quizChoicesContainer) {
            quizChoicesContainer.innerHTML = "";
            const answered = quizUserAnswers[idx];
            const isVerified = isQuestionItemVerified(q, currentStudyMaterial);

            (q.choices || []).forEach(choice => {
                const btn = document.createElement("button");
                btn.type = "button";
                btn.className = "quiz-choice-btn";

                if (answered) {
                    btn.disabled = true;
                    if (isVerified) {
                        if (choice.label === q.correct_answer) {
                            btn.classList.add("correct");
                        }
                        if (choice.label === answered.selected && !answered.isCorrect) {
                            btn.classList.add("incorrect");
                        }
                    } else {
                        // Unverified: show truthful match or difference with proposed answer
                        if (choice.label === q.correct_answer) {
                            btn.classList.add("proposed-match");
                        }
                        if (choice.label === answered.selected && !answered.isCorrect) {
                            btn.classList.add("proposed-diff");
                        }
                    }
                    if (choice.label === answered.selected) {
                        btn.classList.add("selected");
                    }
                } else {
                    btn.addEventListener("click", () => handleQuizAnswer(idx, choice.label));
                }

                btn.innerHTML = `
                    <span class="quiz-choice-key">${escapeHtml(choice.label)}</span>
                    <span class="quiz-choice-text">${escapeHtml(choice.text)}</span>
                `;
                quizChoicesContainer.appendChild(btn);
            });
        }

        if (quizFeedbackBox) {
            const answered = quizUserAnswers[idx];
            if (answered) {
                quizFeedbackBox.hidden = false;
                const isVerified = isQuestionItemVerified(q, currentStudyMaterial);
                if (isVerified) {
                    if (answered.isCorrect) {
                        if (quizFeedbackIcon) quizFeedbackIcon.textContent = "✅";
                        if (quizFeedbackTitle) {
                            quizFeedbackTitle.textContent = "Chính xác!";
                            quizFeedbackTitle.style.color = "#10b981";
                        }
                    } else {
                        if (quizFeedbackIcon) quizFeedbackIcon.textContent = "❌";
                        if (quizFeedbackTitle) {
                            quizFeedbackTitle.textContent = `Chưa đúng! Đáp án chính xác là ${q.correct_answer}`;
                            quizFeedbackTitle.style.color = "#ef4444";
                        }
                    }
                } else {
                    // Unverified: truthful match or difference with proposed answer
                    if (answered.isCorrect) {
                        if (quizFeedbackIcon) quizFeedbackIcon.textContent = "📋";
                        if (quizFeedbackTitle) {
                            quizFeedbackTitle.textContent = `Khớp với đáp án đề xuất (${q.correct_answer}) — Chưa xác minh ngữ nghĩa`;
                            quizFeedbackTitle.style.color = "#38bdf8";
                        }
                    } else {
                        if (quizFeedbackIcon) quizFeedbackIcon.textContent = "ℹ️";
                        if (quizFeedbackTitle) {
                            quizFeedbackTitle.textContent = `Khác với đáp án đề xuất (Đáp án đề xuất: ${q.correct_answer}) — Chưa xác minh ngữ nghĩa`;
                            quizFeedbackTitle.style.color = "#f59e0b";
                        }
                    }
                }

                if (quizExplanationText) quizExplanationText.textContent = q.explanation || "Không có giải thích chi tiết.";
                if (quizCitationPage) quizCitationPage.textContent = `Trang ${q.page_num || 1}`;
                if (quizCitationQuote) {
                    const quoteText = q.evidence_quote ? `"${q.evidence_quote}"` : "(Tham khảo nội dung tổng quát từ tài liệu)";
                    quizCitationQuote.textContent = isVerified
                        ? `${quoteText} — (Đoạn trích đối chiếu nguồn đã xác minh đáp án)`
                        : `${quoteText} — (Đoạn trích đối chiếu nguồn, không khẳng định xác minh đáp án)`;
                }
            } else {
                quizFeedbackBox.hidden = true;
            }
        }

        if (btnQuizPrev) btnQuizPrev.disabled = idx === 0;
        if (btnQuizNext) {
            btnQuizNext.disabled = idx === quiz.length - 1;
            btnQuizNext.textContent = idx === quiz.length - 1 ? "Đã đến câu cuối" : "Câu tiếp theo ➡";
        }

        const allAnswered = Object.keys(quizUserAnswers).length === quiz.length;
        if (btnQuizRestart) {
            btnQuizRestart.style.display = allAnswered ? "inline-flex" : "none";
        }
    }

    function handleQuizAnswer(idx, selectedKey) {
        const quiz = (currentStudyMaterial && currentStudyMaterial.quiz) || [];
        const q = quiz[idx];
        if (!q) return;

        const isCorrect = selectedKey === q.correct_answer;
        quizUserAnswers[idx] = { selected: selectedKey, isCorrect };

        renderQuizQuestion(idx);
        renderQuizBubbles();
        updateQuizScore();
    }

    function renderQuizBubbles() {
        if (!quizBubbles) return;
        const quiz = (currentStudyMaterial && currentStudyMaterial.quiz) || [];
        quizBubbles.innerHTML = "";

        quiz.forEach((_, i) => {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "quiz-bubble";
            b.textContent = String(i + 1);

            if (i === currentQuizIndex) b.classList.add("active");
            const ans = quizUserAnswers[i];
            if (ans) {
                const isVerified = isQuestionItemVerified(quiz[i], currentStudyMaterial);
                if (isVerified) {
                    b.classList.add(ans.isCorrect ? "correct" : "wrong");
                } else {
                    b.classList.add(ans.isCorrect ? "proposed-match" : "proposed-diff");
                }
            }

            b.addEventListener("click", () => renderQuizQuestion(i));
            quizBubbles.appendChild(b);
        });
    }

    function updateQuizScore() {
        if (!quizScoreText) return;
        const total = (currentStudyMaterial && currentStudyMaterial.quiz && currentStudyMaterial.quiz.length) || 0;
        const correctCount = Object.values(quizUserAnswers).filter(a => a.isCorrect).length;
        const answeredCount = Object.keys(quizUserAnswers).length;
        const isVerified = isStudyMaterialVerified(currentStudyMaterial);
        if (isVerified) {
            quizScoreText.textContent = `Điểm: ${correctCount} / ${answeredCount} (Tổng ${total} câu)`;
        } else {
            quizScoreText.textContent = `Khớp đáp án đề xuất: ${correctCount} / ${answeredCount} (Chưa xác minh · Tổng ${total} câu)`;
        }
    }

    btnQuizPrev?.addEventListener("click", () => {
        if (currentQuizIndex > 0) renderQuizQuestion(currentQuizIndex - 1);
    });

    btnQuizNext?.addEventListener("click", () => {
        const total = (currentStudyMaterial && currentStudyMaterial.quiz && currentStudyMaterial.quiz.length) || 0;
        if (currentQuizIndex < total - 1) renderQuizQuestion(currentQuizIndex + 1);
    });

    btnQuizRestart?.addEventListener("click", () => {
        quizUserAnswers = {};
        renderQuizQuestion(0);
        renderQuizBubbles();
        updateQuizScore();
    });

    btnStudyExportPdf?.addEventListener("click", async () => {
        const quiz = (currentStudyMaterial && currentStudyMaterial.quiz) || [];
        if (!quiz.length) {
            alert("Bộ ôn luyện này chưa có câu hỏi trắc nghiệm để xuất PDF.");
            return;
        }
        const topicName = (currentStudyMaterial.topic || currentStudyMaterial.clean_title || currentStudyMaterial.filename || "On-tap-tai-lieu").trim();
        btnStudyExportPdf.disabled = true;
        try {
            const res = await fetch("/api/learning/export-pdf", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    topic: topicName,
                    difficulty: currentStudyMaterial.difficulty || "medium",
                    material_id: currentStudyMaterial.material_id || currentStudyMaterial.id || null,
                }),
            });
            if (!res.ok) {
                let errMsg = "Không thể xuất file PDF.";
                try {
                    const errJson = await res.json();
                    errMsg = errJson.detail || errMsg;
                } catch (_) {}
                throw new Error(errMsg);
            }
            const blob = await res.blob();
            const safeSlug = topicName.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || "arym-bai-tap";
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `arym-${safeSlug.slice(0, 40)}.pdf`;
            document.body.appendChild(a);
            a.click();
            a.remove();
            URL.revokeObjectURL(url);
        } catch (err) {
            alert(err.message || "Không thể xuất file PDF.");
        } finally {
            btnStudyExportPdf.disabled = !(currentStudyMaterial && currentStudyMaterial.quiz && currentStudyMaterial.quiz.length);
        }
    });

    // --- Flashcards Logic ---
    function renderFlashcards() {
        const cards = (currentStudyMaterial && currentStudyMaterial.flashcards) || [];
        if (!cards.length) {
            if (cardFrontText) cardFrontText.textContent = "Không tìm thấy flashcards nào.";
            if (cardBackText) cardBackText.textContent = "";
            return;
        }

        renderCurrentCard();
        updateCardMasteryStats();
    }

    function renderCurrentCard() {
        const cards = (currentStudyMaterial && currentStudyMaterial.flashcards) || [];
        if (!cards.length) return;

        isCardFlipped = false;
        if (flashcardInner) flashcardInner.classList.remove("is-flipped");

        const realIndex = cardOrder[currentCardIndex];
        const card = cards[realIndex];
        if (!card) return;

        const total = cards.length;
        if (cardCounterText) cardCounterText.textContent = `Thẻ ${currentCardIndex + 1} / ${total}`;
        if (cardFrontIndicator) cardFrontIndicator.textContent = `${currentCardIndex + 1} / ${total}`;
        if (cardBackIndicator) cardBackIndicator.textContent = `${currentCardIndex + 1} / ${total}`;

        if (cardFrontText) cardFrontText.textContent = card.front;
        if (cardBackText) cardBackText.textContent = card.back;
        if (cardCitationPage) cardCitationPage.textContent = `Trang ${card.page_num || 1}`;
        if (cardCitationQuote) {
            const quoteText = card.evidence_quote ? `"${card.evidence_quote}"` : "(Trích xuất từ nội dung tài liệu)";
            cardCitationQuote.textContent = `${quoteText} — (Đoạn trích hợp lệ đối chiếu nguồn, không là xác minh đáp án đúng)`;
        }
    }

    function toggleCardFlip() {
        if (!flashcardInner) return;
        isCardFlipped = !isCardFlipped;
        if (isCardFlipped) {
            flashcardInner.classList.add("is-flipped");
        } else {
            flashcardInner.classList.remove("is-flipped");
        }
    }

    flashcardCard?.addEventListener("click", toggleCardFlip);
    btnCardFlip?.addEventListener("click", toggleCardFlip);

    btnCardPrev?.addEventListener("click", () => {
        const total = cardOrder.length;
        if (total <= 0) return;
        currentCardIndex = (currentCardIndex - 1 + total) % total;
        renderCurrentCard();
    });

    btnCardNext?.addEventListener("click", () => {
        const total = cardOrder.length;
        if (total <= 0) return;
        currentCardIndex = (currentCardIndex + 1) % total;
        renderCurrentCard();
    });

    btnCardMastered?.addEventListener("click", () => {
        const realIndex = cardOrder[currentCardIndex];
        cardMastery[realIndex] = "mastered";
        updateCardMasteryStats();
        const total = cardOrder.length;
        if (total > 0) {
            currentCardIndex = (currentCardIndex + 1) % total;
            renderCurrentCard();
        }
    });

    btnCardUnmastered?.addEventListener("click", () => {
        const realIndex = cardOrder[currentCardIndex];
        cardMastery[realIndex] = "learning";
        updateCardMasteryStats();
        const total = cardOrder.length;
        if (total > 0) {
            currentCardIndex = (currentCardIndex + 1) % total;
            renderCurrentCard();
        }
    });

    btnCardShuffle?.addEventListener("click", () => {
        for (let i = cardOrder.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [cardOrder[i], cardOrder[j]] = [cardOrder[j], cardOrder[i]];
        }
        currentCardIndex = 0;
        renderCurrentCard();
    });

    function updateCardMasteryStats() {
        const mastered = Object.values(cardMastery).filter(v => v === "mastered").length;
        const learning = Object.values(cardMastery).filter(v => v === "learning").length;
        if (cardMasteredCount) cardMasteredCount.textContent = String(mastered);
        if (cardLearningCount) cardLearningCount.textContent = String(learning);
    }

    // Keyboard support
    document.addEventListener("keydown", (e) => {
        if (!studyMaterialModal || studyMaterialModal.style.display !== "flex") return;
        if (panelFlashcards && !panelFlashcards.hidden) {
            if (e.code === "Space") {
                e.preventDefault();
                toggleCardFlip();
            } else if (e.code === "ArrowLeft") {
                e.preventDefault();
                btnCardPrev?.click();
            } else if (e.code === "ArrowRight") {
                e.preventDefault();
                btnCardNext?.click();
            }
        }
    });

    // --- Assistant Message Study Card in Chat ---
    function appendStudyCardToChat(material) {
        if (!messagesContainer || !material) return;
        const quizCount = (material.quiz || []).length;
        const cardCount = (material.flashcards || []).length;
        const prov = describeStudyMaterialProvenance(material);
        const isFallback = prov.isFallback;
        const provBadge = isFallback
            ? `<span class="scope-pill" style="margin-left: 8px; font-size: 11px; background: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.3);">${escapeHtml(prov.badgeText)}</span>`
            : `<span class="scope-pill" style="margin-left: 8px; font-size: 11px; background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.3);">${escapeHtml(prov.badgeText)}</span>`;
        const isVerified = isStudyMaterialVerified(material);
        const verificationNote = isVerified
            ? "Đáp án trắc nghiệm đã được đối chiếu chứng minh trực tiếp từ tài liệu nguồn."
            : "Lưu ý: Đoạn trích hợp lệ dùng để đối chiếu nguồn, không là xác minh đáp án đúng.";
        const warningsList = (Array.isArray(material.warnings) ? material.warnings : []).filter(Boolean);
        const warningNotice = (isFallback && material.fallback_warning)
            ? `<div style="font-size: 0.82rem; color: #f59e0b; margin-top: 6px; padding: 6px 10px; background: rgba(245, 158, 11, 0.08); border-radius: 6px;">⚠️ ${escapeHtml(material.fallback_warning)}</div>`
            : (warningsList.length > 0
                ? `<div style="font-size: 0.82rem; color: #f59e0b; margin-top: 6px; padding: 6px 10px; background: rgba(245, 158, 11, 0.08); border-radius: 6px;">⚠️ ${warningsList.map(w => escapeHtml(w)).join("<br>")}</div>`
                : "");

        messagesContainer.classList.add("has-chat");

        const msgDiv = document.createElement("div");
        msgDiv.className = "message assistant study-card-message";
        msgDiv.innerHTML = `
            <div class="message-avatar">
                <img src="/static/logo.jpg" alt="AI" class="hero-avatar-img" style="width: 32px; height: 32px; border-radius: 50%;">
            </div>
            <div class="message-body">
                <div class="study-card-assistant">
                    <div class="study-card-header">
                        <span class="study-card-icon">📚</span>
                        <div class="study-card-title">Đã sẵn sàng bộ học tập cho "${escapeHtml(material.filename)}"${provBadge}</div>
                    </div>
                    <div class="study-card-details">
                        Hệ thống đã trích xuất thành công <strong>${material.total_pages || 1} trang</strong> từ tài liệu và tự động tạo:
                        <ul style="margin: 6px 0 8px 18px;">
                            <li><strong>${quizCount} câu hỏi trắc nghiệm</strong> (kèm giải thích chi tiết và trích dẫn đối chiếu từng trang).</li>
                            <li><strong>${cardCount} thẻ ghi nhớ Flashcard 3D</strong> phục vụ ghi nhớ thuật ngữ và khái niệm.</li>
                        </ul>
                        ${warningNotice}
                        <p style="font-size: 0.8rem; color: var(--text-muted); margin: 6px 0 0 0;"><em>${verificationNote}</em></p>
                    </div>
                    <div class="study-card-actions">
                        <button type="button" class="btn btn-primary btn-sm btn-reopen-study" data-material-id="${escapeHtml(material.id)}">
                            📖 Mở bộ ôn luyện (Trắc nghiệm & Flashcard)
                        </button>
                    </div>
                </div>
            </div>
        `;

        messagesContainer.appendChild(msgDiv);
        msgDiv.querySelector(".btn-reopen-study")?.addEventListener("click", (ev) => {
            ev.stopPropagation();
            openStudyMaterial(material);
        });
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
        window.addEventListener("study:account-changed", (ev) => {
            const authCfg = window.StudyAccount?.getConfig?.();
            const hasAccount = Boolean(ev?.detail?.account);
            statusAccountEpoch += 1;
            if (summaryStatusAbortController) {
                try { summaryStatusAbortController.abort(); } catch (_) {}
                summaryStatusAbortController = null;
            }
            if (fullKbStatusAbortController) {
                try { fullKbStatusAbortController.abort(); } catch (_) {}
                fullKbStatusAbortController = null;
            }
            summaryNextFlightPromise = null;
            summaryNextFlightEpoch = -1;
            pendingExplicitSummaryEpoch = -1;
            fullKbStatusInFlight = null;
            window.kbData = [];
            window.watcherItems = [];
            if (kbTableBody) kbTableBody.innerHTML = "";
            if (authCfg?.required && !hasAccount) {
                statusPollAuthBlocked = true;
                if (ollamaStatus) {
                    ollamaStatus.textContent = "🔒 Đăng nhập để xem trạng thái mô hình và thư viện";
                    ollamaStatus.className = "status-indicator";
                }
                return;
            }
            statusPollAuthBlocked = false;
            refreshKnowledgeBaseStatus({ explicit: true });
            fetchOllamaModels();
            loadSessions().catch(() => {});
        });
    }
});

