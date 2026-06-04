document.addEventListener("DOMContentLoaded", () => {
    
    // Core state
    let selectedFolderPath = null;
    let isIndexing = false;
    let indexInterval = null;
    let activeCollection = "All Collections";

    // DOM Elements
    const selectFolderBtn = document.getElementById("select-folder-btn");
    const selectedFolderText = document.getElementById("selected-folder-path");
    const indexFolderBtn = document.getElementById("index-folder-btn");
    
    const progressContainer = document.getElementById("progress-container");
    const progressBarFill = document.getElementById("progress-bar-fill");
    const progressText = document.getElementById("progress-text");
    
    const collectionsList = document.getElementById("collections-list");
    const refreshStatusBtn = document.getElementById("refresh-status-btn");
    
    const welcomeContainer = document.getElementById("welcome-container");
    const chatFeed = document.getElementById("chat-feed");
    const chatViewport = document.getElementById("chat-viewport");
    
    const chatInput = document.getElementById("chat-input");
    const sendBtn = document.getElementById("send-btn");
    const clearChatBtn = document.getElementById("clear-chat-btn");
    const themeToggleBtn = document.getElementById("theme-toggle-btn");
    
    const selectedCollectionName = document.querySelector("#selected-collection-name span");
    const collectionBadge = document.getElementById("collection-badge");

    // Modal selectors
    const lightboxModal = document.getElementById("lightbox-modal");
    const lightboxImg = document.getElementById("lightbox-img");
    const closeLightbox = document.getElementById("close-lightbox");
    const downloadBtn = document.getElementById("download-btn");

    const helpModal = document.getElementById("help-modal");
    const helpBtn = document.getElementById("help-btn");
    const closeHelp = document.getElementById("close-help");

    // Fetch database stats on startup
    fetchStatus();

    // ==========================================================================
    // SIDEBAR ACTIONS (Folder Selection & Indexing)
    // ==========================================================================
    
    selectFolderBtn.addEventListener("click", async () => {
        try {
            selectFolderBtn.disabled = true;
            selectedFolderText.innerText = "Opening selection dialog...";
            
            const response = await fetch("/api/select-folder", { method: "POST" });
            const data = await response.json();
            
            if (data.folder_path) {
                selectedFolderPath = data.folder_path;
                selectedFolderText.innerText = selectedFolderPath;
                indexFolderBtn.disabled = false;
            } else {
                selectedFolderText.innerText = "No folder selected";
                indexFolderBtn.disabled = true;
            }
        } catch (err) {
            console.error(err);
            selectedFolderText.innerText = "Selection failed.";
        } finally {
            selectFolderBtn.disabled = false;
        }
    });

    indexFolderBtn.addEventListener("click", async () => {
        if (!selectedFolderPath || isIndexing) return;

        try {
            isIndexing = true;
            indexFolderBtn.disabled = true;
            progressContainer.classList.remove("hidden");
            
            const response = await fetch("/api/index", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ folder_path: selectedFolderPath })
            });
            
            const data = await response.json();
            if (data.status === "started" || data.status === "running") {
                // Start polling status
                indexInterval = setInterval(pollIndexStatus, 1000);
            } else {
                isIndexing = false;
                indexFolderBtn.disabled = false;
                alert(data.message || "Failed to start indexing.");
            }
        } catch (err) {
            console.error(err);
            isIndexing = false;
            indexFolderBtn.disabled = false;
            progressText.innerText = "Index failed to trigger.";
        }
    });

    async function pollIndexStatus() {
        try {
            const response = await fetch("/api/index-status");
            const data = await response.json();
            
            const pct = Math.round(data.progress * 100);
            progressBarFill.style.width = `${pct}%`;
            progressText.innerText = `${data.message} (${pct}%)`;

            if (data.status === "completed") {
                clearInterval(indexInterval);
                isIndexing = false;
                indexFolderBtn.disabled = false;
                fetchStatus(); // Refresh collection lists
                
                setTimeout(() => {
                    progressContainer.classList.add("hidden");
                }, 3000);
            } else if (data.status === "failed") {
                clearInterval(indexInterval);
                isIndexing = false;
                indexFolderBtn.disabled = false;
                progressText.innerText = "Indexing failed.";
                alert(data.message || "Error running indexing.");
            }
        } catch (err) {
            console.error("Error polling index status:", err);
        }
    }

    // ==========================================================================
    // INDEXED COLLECTIONS DISPLAY
    // ==========================================================================

    async function fetchStatus() {
        try {
            const response = await fetch("/api/status");
            const data = await response.json();
            
            renderCollections(data.collections);
        } catch (err) {
            console.error("Error getting status:", err);
        }
    }

    refreshStatusBtn.addEventListener("click", fetchStatus);

    function renderCollections(collections) {
        collectionsList.innerHTML = "";
        
        if (!collections || collections.length === 0) {
            collectionsList.innerHTML = '<div class="no-collections">No collections indexed yet.</div>';
            return;
        }

        collections.forEach(col => {
            const item = document.createElement("div");
            item.className = "collection-item";
            if (activeCollection === col.path) {
                item.classList.add("active");
            }
            
            item.innerHTML = `
                <div class="collection-info-left">
                    <div class="collection-name-row">
                        <div class="status-dot"></div>
                        <h4>${col.name}</h4>
                    </div>
                    <span>${col.count} images • Path: ${col.path}</span>
                </div>
                <i class="fa-solid fa-ellipsis-vertical" style="color: var(--text-muted);"></i>
            `;
            
            item.addEventListener("click", () => {
                // Toggle active collection selection
                document.querySelectorAll(".collection-item").forEach(el => el.classList.remove("active"));
                item.classList.add("active");
                activeCollection = col.path;
                selectedCollectionName.innerText = col.name;
                collectionBadge.classList.remove("hidden");
            });

            collectionsList.appendChild(item);
        });
    }

    // ==========================================================================
    // CHAT & SEARCH ACTIONS
    // ==========================================================================

    // Auto-grow textarea
    chatInput.addEventListener("input", () => {
        chatInput.style.height = "auto";
        chatInput.style.height = (chatInput.scrollHeight) + "px";
        
        // Enable/Disable send button based on text
        sendBtn.disabled = chatInput.value.trim() === "";
    });

    sendBtn.addEventListener("click", handleSendMessage);
    chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            handleSendMessage();
        }
    });

    async function handleSendMessage() {
        const query = chatInput.value.trim();
        if (!query) return;

        // Clear input state
        chatInput.value = "";
        chatInput.style.height = "auto";
        sendBtn.disabled = true;

        // Hide welcome viewport screen
        welcomeContainer.classList.add("hidden");

        // 1. Add User bubble to chat feed
        appendUserMessage(query);

        // 2. Add loading Bot bubble
        const botLoadingId = appendBotPlaceholder();

        // Scroll down
        chatViewport.scrollTop = chatViewport.scrollHeight;

        // 3. Make Search API call
        try {
            const response = await fetch("/api/search", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ query_text: query, limit: 3 })
            });

            if (!response.ok) {
                throw new Error("Search failed.");
            }

            const data = await response.json();
            renderBotResponse(botLoadingId, data.results);

        } catch (err) {
            console.error(err);
            updateBotPlaceholderWithError(botLoadingId, "Sorry, I encountered an error querying the database.");
        } finally {
            chatViewport.scrollTop = chatViewport.scrollHeight;
        }
    }

    function appendUserMessage(text) {
        const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        const row = document.createElement("div");
        row.className = "message-row user";
        row.innerHTML = `
            <div class="message-avatar"><i class="fa-regular fa-user"></i></div>
            <div class="message-content-wrapper">
                <div class="message-bubble">${text}</div>
                <span class="message-time">${timeStr}</span>
            </div>
        `;
        chatFeed.appendChild(row);
    }

    function appendBotPlaceholder() {
        const id = "bot-loading-" + Math.random().toString(36).substring(2, 9);
        const row = document.createElement("div");
        row.className = "message-row bot";
        row.id = id;
        row.innerHTML = `
            <div class="message-avatar"><i class="fa-solid fa-wand-magic-sparkles"></i></div>
            <div class="message-content-wrapper">
                <div class="message-bubble">Searching your photo library...</div>
            </div>
        `;
        chatFeed.appendChild(row);
        return id;
    }

    function updateBotPlaceholderWithError(id, errorText) {
        const row = document.getElementById(id);
        if (row) {
            row.querySelector(".message-bubble").innerText = errorText;
        }
    }

    function renderBotResponse(id, results) {
        const row = document.getElementById(id);
        if (!row) return;

        const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        
        let bubbleContentHtml = "";
        let resultsHtml = "";

        if (!results || results.length === 0) {
            bubbleContentHtml = "I couldn't find any matching photos in your database cache. Try indexing a folder first!";
        } else {
            // Assess match confidence
            const bestSim = results[0].similarity_pct;
            if (bestSim > 45.0) {
                bubbleContentHtml = "Here are some images similar to what you described:";
            } else {
                bubbleContentHtml = "I couldn't find a high-confidence match, but here are the closest recommendations:";
            }

            // Construct photo card row html
            resultsHtml = `
                <div class="results-container">
                    <div class="results-grid">
            `;

            results.forEach((r, idx) => {
                const rankLabels = ["1st Recommendation", "2nd Recommendation", "3rd Recommendation", "4th Recommendation"];
                const rankText = rankLabels[idx] || `${idx + 1}th Recommendation`;
                
                resultsHtml += `
                    <div class="photo-card">
                        <div class="img-container">
                `;

                if (!r.available) {
                    resultsHtml += `
                        <div class="drive-missing-box" style="margin: 0; width: 100%; height: 100%; border: none; display: flex; flex-direction: column; justify-content: center;">
                            <b>⚠️ Disconnected</b>
                        </div>
                    `;
                } else {
                    resultsHtml += `
                        <img class="photo-img" src="/api/image?path=${encodeURIComponent(r.file_path)}" alt="Photo recommendation">
                    `;
                }

                resultsHtml += `
                        </div>
                        <div class="photo-info">
                            <div class="photo-badge-row">
                                <span class="reco-rank">${rankText}</span>
                                <span class="reco-similarity">${r.similarity_pct.toFixed(1)}%</span>
                            </div>
                            <p class="photo-caption" title="${r.caption}">"${r.caption}"</p>
                            <span class="photo-path-info" title="${r.file_path}">📂 ${r.file_path}</span>
                        </div>
                    </div>
                `;
            });

            resultsHtml += `
                    </div>
                    <div class="feedback-actions">
                        <i class="fa-regular fa-copy" title="Copy reply"></i>
                        <i class="fa-regular fa-thumbs-up" title="Good match"></i>
                        <i class="fa-regular fa-thumbs-down" title="Bad match"></i>
                    </div>
                </div>
            `;
        }

        // Replace loading placeholder with content
        row.querySelector(".message-content-wrapper").innerHTML = `
            <div class="message-bubble">
                <div>${bubbleContentHtml}</div>
                ${resultsHtml}
            </div>
            <span class="message-time">${timeStr}</span>
        `;
    }

    // ==========================================================================
    // TOP BAR OPTIONS (Theme Switch, Clear chat)
    // ==========================================================================

    // Clear Chat
    clearChatBtn.addEventListener("click", () => {
        chatFeed.innerHTML = "";
        welcomeContainer.classList.remove("hidden");
    });

    // Theme Switch (Light/Dark mode)
    themeToggleBtn.addEventListener("click", () => {
        const currentTheme = document.documentElement.getAttribute("data-theme");
        const newTheme = currentTheme === "light" ? "dark" : "light";
        
        document.documentElement.setAttribute("data-theme", newTheme);
        
        // Update Sun/Moon icon representation
        const icon = themeToggleBtn.querySelector("i");
        if (newTheme === "light") {
            icon.className = "fa-regular fa-moon";
        } else {
            icon.className = "fa-regular fa-sun";
        }
    });

    // ==========================================================================
    // MODAL HANDLERS (Lightbox & Help Documentation)
    // ==========================================================================

    // 1. Lightbox functionality (Event Delegation)
    document.addEventListener("click", (e) => {
        if (e.target && e.target.classList.contains("photo-img")) {
            const imgSrc = e.target.src;
            const urlObj = new URL(imgSrc);
            const path = urlObj.searchParams.get("path");
            
            lightboxImg.src = imgSrc;
            
            // Set download href to api endpoint with download=true parameter
            downloadBtn.href = `/api/image?path=${encodeURIComponent(path)}&download=true`;
            const filename = path.split(/[/\\]/).pop();
            downloadBtn.setAttribute("download", filename || "downloaded_image.jpg");
            
            lightboxModal.classList.remove("hidden");
        }
    });

    // Close Lightbox
    closeLightbox.addEventListener("click", () => {
        lightboxModal.classList.add("hidden");
        lightboxImg.src = "";
    });

    // Close Lightbox by clicking background
    lightboxModal.addEventListener("click", (e) => {
        if (e.target === lightboxModal) {
            lightboxModal.classList.add("hidden");
            lightboxImg.src = "";
        }
    });

    // 2. Help Modal functionality
    if (helpBtn) {
        helpBtn.addEventListener("click", () => {
            helpModal.classList.remove("hidden");
        });
    }

    // Close Help Modal
    closeHelp.addEventListener("click", () => {
        helpModal.classList.add("hidden");
    });

    // Close Help Modal by clicking background
    helpModal.addEventListener("click", (e) => {
        if (e.target === helpModal) {
            helpModal.classList.add("hidden");
        }
    });
});
