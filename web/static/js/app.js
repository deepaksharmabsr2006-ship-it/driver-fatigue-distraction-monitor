/* ============================================================================
   Driver Fatigue & Distraction Safety Monitor — Frontend Controller
   Connects exclusively to genuine Flask backend APIs (zero mock/fake values).
   ============================================================================ */
(function () {
    "use strict";

    const PAGE_META = {
        monitoring: ["Main Monitoring Window", "Real-time webcam fatigue, microsleep, yawning, and head-pose distraction detection"],
        live_camera: ["Live Camera & Detection", "Expanded feed with MediaPipe landmark overlays, progress bars, and temporal timers"],
        settings: ["Detection Settings", "Configure EAR, MAR, head-pose thresholds, camera source, and audio alerts"],
        event_logs: ["Event Logs", "Genuine recorded safety events persisted in SQLite and CSV"],
        session_summary: ["Session Summary", "Post-monitoring session reports and recorded alert history"],
        model_info: ["Model & Dataset Information", "Machine learning pipeline, dataset extraction, and real evaluation metrics"],
        about: ["About Project", "Architecture, biometric formulas, and blink-safe detection logic"],
    };

    let pollTimer = null;
    let browserStream = null;
    let browserFrameTimer = null;
    let isRunning = false;
    let lastAlarmBeepTs = 0;
    let audioCtx = null;
    const isHosted = !["localhost", "127.0.0.1", "::1"].includes(window.location.hostname);

    // Elements
    const htmlEl = document.documentElement;
    const sidebar = document.getElementById("sidebar");
    const collapseBtn = document.getElementById("collapseBtn");
    const themeToggleBtn = document.getElementById("themeToggleBtn");
    const themeIcon = document.getElementById("themeIcon");
    const themeText = document.getElementById("themeText");
    const sidebarStatusPill = document.getElementById("sidebarStatusPill");

    const captureModeSelect = document.getElementById("captureModeSelect");
    const cameraIndexSelect = document.getElementById("cameraIndexSelect");
    const refreshCamsBtn = document.getElementById("refreshCamsBtn");
    const startBtn = document.getElementById("startBtn");
    const stopBtn = document.getElementById("stopBtn");
    const liveStartBtn = document.getElementById("liveStartBtn");
    const liveStopBtn = document.getElementById("liveStopBtn");
    const testAlarmBtn = document.getElementById("testAlarmBtn");

    const mainVideoImg = document.getElementById("mainVideoImg");
    const mainVideoPlaceholder = document.getElementById("mainVideoPlaceholder");
    const liveVideoImg = document.getElementById("liveVideoImg");
    const liveVideoPlaceholder = document.getElementById("liveVideoPlaceholder");
    const cameraPreviews = [
        document.getElementById("mainVideoPreview"),
        document.getElementById("liveVideoPreview"),
    ];

    // ==================== THEME & SIDEBAR ====================
    function applyTheme(theme) {
        htmlEl.setAttribute("data-theme", theme);
        localStorage.setItem("sd_theme", theme);
        if (theme === "dark") {
            themeIcon.textContent = "☀️";
            themeText.textContent = "Light Mode";
        } else {
            themeIcon.textContent = "🌙";
            themeText.textContent = "Dark Mode";
        }
    }

    let lastStatusText = "Stopped";

    function applySidebarCollapsed(collapsed) {
        sidebar.classList.toggle("collapsed", collapsed);
        collapseBtn.textContent = collapsed ? "▶" : "◀";
        sidebarStatusPill.textContent = collapsed ? "●" : `● ${lastStatusText}`;
        sidebarStatusPill.title = collapsed ? `Driver Status: ${lastStatusText}` : "";
        localStorage.setItem("sd_sidebar_collapsed", collapsed ? "1" : "0");
    }

    themeToggleBtn.addEventListener("click", () => {
        const next = htmlEl.getAttribute("data-theme") === "dark" ? "light" : "dark";
        applyTheme(next);
        fetch("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ theme: next }),
        }).catch(() => {});
    });

    collapseBtn.addEventListener("click", () => {
        const collapsed = !sidebar.classList.contains("collapsed");
        applySidebarCollapsed(collapsed);
        fetch("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sidebar_collapsed: collapsed }),
        }).catch(() => {});
    });

    // ==================== NAVIGATION ====================
    function switchPage(key) {
        document.querySelectorAll(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.page === key));
        document.querySelectorAll(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${key}`));
        const [title, sub] = PAGE_META[key] || ["", ""];
        document.getElementById("pageTitle").textContent = title;
        document.getElementById("pageSub").textContent = sub;

        if (key === "event_logs") loadEventLogs();
        if (key === "session_summary") loadSessions();
        if (key === "model_info") loadMlStatus();
        if (key === "settings") loadSettings();
    }

    document.querySelectorAll(".nav-btn").forEach((btn) => {
        btn.addEventListener("click", () => switchPage(btn.dataset.page));
    });

    // ==================== CLOCK ====================
    function updateClock() {
        const now = new Date();
        document.getElementById("topClock").textContent = now.toLocaleString();
    }
    setInterval(updateClock, 1000);
    updateClock();

    // ==================== BROWSER AUDIO FALLBACK ====================
    function playBrowserBeep(status) {
        const audioEnabled = document.getElementById("set_audio_alerts_enabled")?.checked ?? true;
        if (!audioEnabled) return;
        const now = Date.now();
        const cooldown = (parseFloat(document.getElementById("set_alert_cooldown_sec")?.value || "2.5") * 1000);
        if (now - lastAlarmBeepTs < cooldown) return;
        lastAlarmBeepTs = now;

        try {
            if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.type = "sine";
            osc.frequency.value = status === "Microsleep" ? 1040 : (status === "Drowsy" ? 880 : 660);
            gain.gain.setValueAtTime(0.18, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.35);
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.start();
            osc.stop(audioCtx.currentTime + 0.36);
        } catch (_) {}
    }

    // ==================== CAMERAS ====================
    async function refreshCameras() {
        cameraIndexSelect.innerHTML = "<option value='0'>Scanning cameras...</option>";
        try {
            const res = await fetch("/api/cameras");
            if (!res.ok) throw new Error(`Camera scan failed (${res.status}). Sign in again and retry.`);
            const data = await res.json();
            cameraIndexSelect.innerHTML = "";
            if (!data.cameras || data.cameras.length === 0) {
                const opt = document.createElement("option");
                opt.value = "0";
                opt.textContent = "No local webcam detected (Index 0)";
                cameraIndexSelect.appendChild(opt);
            } else {
                data.cameras.forEach((c) => {
                    const opt = document.createElement("option");
                    opt.value = String(c.index);
                    opt.textContent = c.name;
                    cameraIndexSelect.appendChild(opt);
                });
            }
        } catch (err) {
            cameraIndexSelect.innerHTML = "";
            const opt = document.createElement("option");
            opt.value = "0";
            opt.textContent = `Camera scan unavailable: ${err.message}`;
            cameraIndexSelect.appendChild(opt);
        }
    }

    refreshCamsBtn.addEventListener("click", refreshCameras);
    function updateCaptureModeControls() {
        const isLocal = captureModeSelect.value === "local_camera";
        cameraIndexSelect.style.display = isLocal ? "" : "none";
        refreshCamsBtn.style.display = isLocal ? "" : "none";
        if (isLocal) refreshCameras();
    }
    captureModeSelect.addEventListener("change", updateCaptureModeControls);

    // ==================== VIDEO DISPLAY HELPERS ====================
    function showPlaceholder(msg, isError = false) {
        [mainVideoImg, liveVideoImg].forEach((img) => {
            img.style.display = "none";
            img.removeAttribute("src");
        });
        cameraPreviews.forEach((video) => { video.style.display = "none"; });
        [mainVideoPlaceholder, liveVideoPlaceholder].forEach((ph) => {
            ph.style.display = "block";
            ph.textContent = msg;
            ph.classList.toggle("error", isError);
        });
    }

    function showLiveStream() {
        const url = `/video_feed?t=${Date.now()}`;
        cameraPreviews.forEach((video) => { video.style.display = "none"; });
        [mainVideoImg, liveVideoImg].forEach((img) => {
            img.src = url;
            img.style.display = "block";
        });
        [mainVideoPlaceholder, liveVideoPlaceholder].forEach((ph) => {
            ph.style.display = "none";
        });
    }

    function showAnnotatedFrameB64(b64) {
        cameraPreviews.forEach((video) => { video.style.display = "none"; });
        [mainVideoImg, liveVideoImg].forEach((img) => {
            img.src = b64;
            img.style.display = "block";
        });
        [mainVideoPlaceholder, liveVideoPlaceholder].forEach((ph) => {
            ph.style.display = "none";
        });
    }

    function showBrowserPreview(stream) {
        [mainVideoImg, liveVideoImg].forEach((img) => {
            img.style.display = "none";
            img.removeAttribute("src");
        });
        [mainVideoPlaceholder, liveVideoPlaceholder].forEach((placeholder) => {
            placeholder.style.display = "none";
        });
        cameraPreviews.forEach((video) => {
            video.srcObject = stream;
            video.style.display = "block";
            video.play().catch(() => {});
        });
    }

    // ==================== START / STOP MONITORING ====================
    function setRunningButtons(running) {
        isRunning = running;
        startBtn.disabled = running;
        liveStartBtn.disabled = running;
        stopBtn.disabled = !running;
        liveStopBtn.disabled = !running;
        captureModeSelect.disabled = running;
        cameraIndexSelect.disabled = running;
    }

    async function startMonitoring() {
        if (isRunning) return;
        const mode = captureModeSelect.value;
        const camIdx = parseInt(cameraIndexSelect.value || "0", 10);

        if (mode === "browser_camera") {
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                showPlaceholder("Browser webcam API (getUserMedia) is unavailable in this browser or non-HTTPS context.", true);
                return;
            }
            try {
                browserStream = await navigator.mediaDevices.getUserMedia({
                    audio: false,
                    video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
                });
                const vid = document.getElementById("browserCamVideo");
                vid.srcObject = browserStream;
                await vid.play();
                if (!vid.videoWidth) {
                    await new Promise((resolve, reject) => {
                        const timeout = setTimeout(() => reject(new Error("Camera opened but no video frames arrived. Check the camera privacy switch and browser permission.")), 8000);
                        vid.addEventListener("loadedmetadata", () => {
                            clearTimeout(timeout);
                            resolve();
                        }, { once: true });
                    });
                }
                showBrowserPreview(browserStream);
            } catch (err) {
                stopBrowserStream();
                showPlaceholder(`Webcam permission denied or unavailable: ${err.message}`, true);
                return;
            }
        }

        try {
            const res = await fetch("/api/monitor/start", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ mode, camera_index: camIdx }),
            });
            const data = await res.json();
            if (!res.ok || !data.ok) {
                stopBrowserStream();
                setRunningButtons(false);
                showPlaceholder(`CAMERA ERROR: ${data.message || "Unable to start webcam."}`, true);
                renderPayload(data);
                return;
            }

            setRunningButtons(true);
            if (mode === "local_camera") {
                showLiveStream();
                if (pollTimer) clearInterval(pollTimer);
                pollTimer = setInterval(pollStatus, 250);
                return;
            }

            document.getElementById("statusReason").textContent = "Camera is live. Waiting for the first analyzed frame...";
            const vid = document.getElementById("browserCamVideo");
            const canvas = document.getElementById("browserCamCanvas");
            const ctx = canvas.getContext("2d");
            if (browserFrameTimer) clearInterval(browserFrameTimer);
            let busy = false;
            let hasReportedFrameError = false;
            browserFrameTimer = setInterval(async () => {
                if (busy || !isRunning || vid.videoWidth === 0) return;
                busy = true;
                try {
                    const scale = Math.min(1, 640 / vid.videoWidth);
                    canvas.width = Math.round(vid.videoWidth * scale);
                    canvas.height = Math.round(vid.videoHeight * scale);
                    ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
                    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.72));
                    if (!blob) throw new Error("The browser could not prepare a camera frame.");

                    const fd = new FormData();
                    fd.append("frame", blob, "frame.jpg");
                    const resp = await fetch("/api/process_frame", { method: "POST", body: fd });
                    const payload = await resp.json().catch(() => ({}));
                    if (!resp.ok || payload.error) {
                        throw new Error(payload.error || `Frame processing failed (${resp.status}).`);
                    }
                    if (payload.annotated_frame_b64) showAnnotatedFrameB64(payload.annotated_frame_b64);
                    renderPayload(payload);
                } catch (err) {
                    if (hasReportedFrameError) return;
                    hasReportedFrameError = true;
                    if (browserFrameTimer) clearInterval(browserFrameTimer);
                    browserFrameTimer = null;
                    stopBrowserStream();
                    setRunningButtons(false);
                    showPlaceholder(`Camera processing stopped: ${err.message}`, true);
                    fetch("/api/monitor/stop", { method: "POST" }).catch(() => {});
                } finally {
                    busy = false;
                }
            }, 150);
        } catch (err) {
            stopBrowserStream();
            setRunningButtons(false);
            showPlaceholder(`Unable to contact the monitor service: ${err.message}. Check your sign-in and retry.`, true);
        }
    }

    function stopBrowserStream() {
        if (browserFrameTimer) {
            clearInterval(browserFrameTimer);
            browserFrameTimer = null;
        }
        if (browserStream) {
            browserStream.getTracks().forEach((t) => t.stop());
            browserStream = null;
        }
        const sourceVideo = document.getElementById("browserCamVideo");
        if (sourceVideo) {
            sourceVideo.pause();
            sourceVideo.srcObject = null;
        }
        cameraPreviews.forEach((video) => { video.srcObject = null; });
    }

    async function stopMonitoring() {
        if (pollTimer) {
            clearInterval(pollTimer);
            pollTimer = null;
        }
        stopBrowserStream();
        try {
            const res = await fetch("/api/monitor/stop", { method: "POST" });
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || `Request failed (${res.status}).`);
            setRunningButtons(false);
            showPlaceholder("Monitoring stopped. View the saved session in Session Summary.", false);
            renderPayload(data);
            if (data.report) loadSessions(data.report.session_id);
        } catch (err) {
            setRunningButtons(false);
            showPlaceholder(`Could not stop monitoring cleanly: ${err.message}`, true);
        }
    }

    startBtn.addEventListener("click", startMonitoring);
    liveStartBtn.addEventListener("click", startMonitoring);
    stopBtn.addEventListener("click", stopMonitoring);
    liveStopBtn.addEventListener("click", stopMonitoring);

    testAlarmBtn.addEventListener("click", async () => {
        playBrowserBeep("Drowsy");
        try {
            const res = await fetch("/api/alert/test", { method: "POST" });
            if (!res.ok) throw new Error(`Request failed (${res.status}).`);
        } catch (err) {
            document.getElementById("statusReason").textContent = `Test alarm request failed: ${err.message}`;
        }
    });

    async function pollStatus() {
        try {
            const res = await fetch("/api/status");
            const data = await res.json();
            renderPayload(data);
            if (!data.running && isRunning) {
                setRunningButtons(false);
                if (pollTimer) {
                    clearInterval(pollTimer);
                    pollTimer = null;
                }
                if (data.error) showPlaceholder(`CAMERA ERROR: ${data.error}`, true);
            }
        } catch (err) {
            setRunningButtons(false);
            showPlaceholder(`Live camera connection lost: ${err.message}. Check your sign-in and restart monitoring.`, true);
            if (pollTimer) {
                clearInterval(pollTimer);
                pollTimer = null;
            }
        }
    }

    // ==================== RENDER LIVE PAYLOAD ====================
    function renderPayload(data) {
        const st = data.state || {};
        const status = st.status || "Stopped";
        const sLow = status.toLowerCase().replace(/\s+/g, "");

        const banner = document.getElementById("statusBanner");
        banner.className = "status-banner";
        if (["alert", "yawning", "distracted", "drowsy", "microsleep", "error"].includes(sLow)) {
            banner.classList.add(`state-${sLow}`);
        }
        document.getElementById("statusBadge").textContent = status.toUpperCase();
        document.getElementById("statusTitle").textContent = `Driver Status: ${status}`;
        document.getElementById("statusReason").textContent = st.reason || "";
        document.getElementById("statusEngine").textContent = `Engine: ${st.detection_mode || "Rule-Based Baseline"}`;

        // Sidebar pill
        lastStatusText = status;
        const pillColors = {
            Alert: "#22C55E",
            Yawning: "#FBBF24",
            Distracted: "#F59E0B",
            Drowsy: "#EF4444",
            Microsleep: "#EF4444",
            Error: "#EF4444",
        };
        sidebarStatusPill.textContent = sidebar.classList.contains("collapsed") ? "●" : `● ${status}`;
        sidebarStatusPill.title = sidebar.classList.contains("collapsed") ? `Driver Status: ${status}` : "";
        sidebarStatusPill.style.color = pillColors[status] || "#CBD5E1";

        if (data.running && ["Microsleep", "Drowsy", "Distracted", "Yawning"].includes(status) && data.capture_mode === "browser_camera") {
            playBrowserBeep(status);
        }

        // KPI Cards
        const fpsVal = (st.fps || 0).toFixed(1);
        document.getElementById("mainFpsBadge").textContent = `FPS: ${fpsVal}`;
        document.getElementById("kpiEar").textContent = data.running ? (st.ear || 0).toFixed(3) : "--";
        document.getElementById("kpiEarSub").textContent = data.running
            ? `L: ${(st.ear_left || 0).toFixed(3)} | R: ${(st.ear_right || 0).toFixed(3)}`
            : "Left: -- | Right: --";
        document.getElementById("kpiMar").textContent = data.running ? (st.mar || 0).toFixed(3) : "--";
        document.getElementById("kpiMarSub").textContent = `Yawns: ${st.yawn_count || 0}`;
        document.getElementById("kpiPose").textContent = data.running
            ? `${(st.yaw || 0).toFixed(1)}° / ${(st.pitch || 0).toFixed(1)}°`
            : "--";
        document.getElementById("kpiRollSub").textContent = data.running
            ? `Roll: ${(st.roll || 0).toFixed(1)}°`
            : "Roll: --";
        document.getElementById("kpiFps").textContent = data.running ? fpsVal : "--";
        document.getElementById("kpiPerclosSub").textContent = data.running
            ? `PERCLOS: ${((st.perclos || 0) * 100).toFixed(1)}%`
            : "PERCLOS: --";
        document.getElementById("kpiDuration").textContent = data.duration_formatted || "00:00:00";
        document.getElementById("kpiBlinksSub").textContent = `Blinks: ${st.blink_count || 0} (${Math.round(st.blinks_per_min || 0)}/min)`;
        document.getElementById("kpiEvents").textContent = String(st.total_events || 0);
        document.getElementById("kpiEventsSub").textContent = `Microsleep: ${st.microsleep_events || 0} | Drowsy: ${st.drowsiness_events || 0}`;

        // Live Camera & Detection Page
        document.getElementById("liveFaceStatus").textContent = `Face Detected: ${st.face_detected ? "Yes" : "No"}`;
        document.getElementById("liveDriverState").textContent = `State: ${status} (${st.severity || "NORMAL"})`;
        document.getElementById("liveEarVal").textContent = (st.ear || 0).toFixed(3);
        document.getElementById("liveEarBar").style.width = `${Math.min(100, ((st.ear || 0) / 0.45) * 100)}%`;
        document.getElementById("liveMarVal").textContent = (st.mar || 0).toFixed(3);
        document.getElementById("liveMarBar").style.width = `${Math.min(100, ((st.mar || 0) / 0.90) * 100)}%`;
        const pPct = (st.perclos || 0) * 100;
        document.getElementById("livePerclosVal").textContent = `${pPct.toFixed(1)}%`;
        document.getElementById("livePerclosBar").style.width = `${Math.min(100, pPct)}%`;

        document.getElementById("livePoseLine").textContent =
            `Yaw: ${(st.yaw || 0).toFixed(1)}° | Pitch: ${(st.pitch || 0).toFixed(1)}° | Roll: ${(st.roll || 0).toFixed(1)}° | FPS: ${fpsVal}`;
        document.getElementById("liveClosedStreak").textContent = `Eye Closure Duration: ${(st.closed_streak_sec || 0).toFixed(2)} s`;
        document.getElementById("liveYawnStreak").textContent = `Yawn Duration: ${(st.yawn_streak_sec || 0).toFixed(2)} s`;
        document.getElementById("liveDistStreak").textContent = `Distraction Duration: ${(st.distraction_streak_sec || 0).toFixed(2)} s`;
        document.getElementById("liveBlinkLine").textContent =
            `Blinks: ${st.blink_count || 0} (${Math.round(st.blinks_per_min || 0)}/min) | Prolonged Closures: ${st.prolonged_closure_count || 0}`;

        document.getElementById("liveMlMode").textContent = `Mode: ${st.detection_mode || "Rule-Based Baseline"}`;
        const probs = st.ml_probabilities || {};
        const probKeys = Object.keys(probs);
        document.getElementById("liveMlProbs").textContent = probKeys.length
            ? probKeys.map((k) => `${k}: ${(probs[k] * 100).toFixed(1)}%`).join(" | ")
            : "Rule-based temporal baseline active.";

        // Recent Events Table
        const tbody = document.getElementById("recentEventsBody");
        const evs = data.recent_events || [];
        if (evs.length === 0) {
            tbody.innerHTML = '<tr><td colspan="4" class="muted">No events recorded in current session.</td></tr>';
        } else {
            tbody.innerHTML = evs.map((e) => `
                <tr>
                    <td>${(e.timestamp || "").split(" ").pop()}</td>
                    <td>${e.event_type}</td>
                    <td class="sev-${e.severity}">${e.severity}</td>
                    <td>${e.description}</td>
                </tr>
            `).join("");
        }
    }

    // ==================== VIDEO ANALYZER ====================
    document.getElementById("analyzeVideoBtn").addEventListener("click", async () => {
        const inp = document.getElementById("videoUploadInput");
        const stLbl = document.getElementById("videoAnalyzeStatus");
        if (!inp.files || !inp.files[0]) {
            stLbl.textContent = "Please choose a video file first.";
            return;
        }
        stLbl.textContent = "Analyzing video frames...";
        const fd = new FormData();
        fd.append("video", inp.files[0]);
        const res = await fetch("/api/analyze_video", { method: "POST", body: fd });
        const data = await res.json();
        if (res.ok && data.ok) {
            stLbl.textContent = `Complete! Report saved: ${data.report.session_id}`;
            loadSessions(data.report.session_id);
        } else {
            stLbl.textContent = `Error: ${data.error || "Analysis failed"}`;
        }
    });

    // ==================== OVERLAY CHECKBOXES ====================
    ["chkMesh", "chkContours", "chkPose"].forEach((id) => {
        document.getElementById(id).addEventListener("change", () => {
            fetch("/api/settings", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    draw_landmarks: document.getElementById("chkMesh").checked,
                    draw_eye_mouth_contours: document.getElementById("chkContours").checked,
                    draw_head_pose_axes: document.getElementById("chkPose").checked,
                }),
            });
        });
    });

    // ==================== SETTINGS ====================
    async function loadSettings() {
        const res = await fetch("/api/settings");
        const s = await res.json();
        applyTheme(s.theme || "light");
        applySidebarCollapsed(Boolean(s.sidebar_collapsed));

        document.getElementById("chkMesh").checked = Boolean(s.draw_landmarks);
        document.getElementById("chkContours").checked = Boolean(s.draw_eye_mouth_contours);
        document.getElementById("chkPose").checked = Boolean(s.draw_head_pose_axes);

        const numFields = [
            "ear_threshold", "blink_max_sec", "prolonged_closure_sec", "microsleep_sec",
            "perclos_window_sec", "perclos_drowsy_threshold", "mar_threshold", "yawn_min_sec",
            "yaw_threshold_deg", "pitch_down_threshold_deg", "pitch_up_threshold_deg",
            "distraction_min_sec", "missing_face_distraction_sec", "camera_index", "alert_cooldown_sec",
        ];
        numFields.forEach((k) => {
            const el = document.getElementById(`set_${k}`);
            if (el && s[k] !== undefined) el.value = s[k];
        });
        document.getElementById("set_resolution").value = `${s.camera_width || 640}x${s.camera_height || 480}`;
        document.getElementById("set_mirror_camera").checked = Boolean(s.mirror_camera);
        document.getElementById("set_audio_alerts_enabled").checked = Boolean(s.audio_alerts_enabled);
        document.getElementById("set_use_ml_if_available").checked = Boolean(s.use_ml_if_available);
    }

    document.getElementById("settingsForm").addEventListener("submit", async (e) => {
        e.preventDefault();
        const [w, h] = document.getElementById("set_resolution").value.split("x").map(Number);
        const payload = {
            ear_threshold: parseFloat(document.getElementById("set_ear_threshold").value),
            blink_max_sec: parseFloat(document.getElementById("set_blink_max_sec").value),
            prolonged_closure_sec: parseFloat(document.getElementById("set_prolonged_closure_sec").value),
            microsleep_sec: parseFloat(document.getElementById("set_microsleep_sec").value),
            perclos_window_sec: parseFloat(document.getElementById("set_perclos_window_sec").value),
            perclos_drowsy_threshold: parseFloat(document.getElementById("set_perclos_drowsy_threshold").value),
            mar_threshold: parseFloat(document.getElementById("set_mar_threshold").value),
            yawn_min_sec: parseFloat(document.getElementById("set_yawn_min_sec").value),
            yaw_threshold_deg: parseFloat(document.getElementById("set_yaw_threshold_deg").value),
            pitch_down_threshold_deg: parseFloat(document.getElementById("set_pitch_down_threshold_deg").value),
            pitch_up_threshold_deg: parseFloat(document.getElementById("set_pitch_up_threshold_deg").value),
            distraction_min_sec: parseFloat(document.getElementById("set_distraction_min_sec").value),
            missing_face_distraction_sec: parseFloat(document.getElementById("set_missing_face_distraction_sec").value),
            camera_index: parseInt(document.getElementById("set_camera_index").value, 10),
            camera_width: w,
            camera_height: h,
            mirror_camera: document.getElementById("set_mirror_camera").checked,
            audio_alerts_enabled: document.getElementById("set_audio_alerts_enabled").checked,
            alert_cooldown_sec: parseFloat(document.getElementById("set_alert_cooldown_sec").value),
            use_ml_if_available: document.getElementById("set_use_ml_if_available").checked,
        };
        const res = await fetch("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        if (res.ok) {
            document.getElementById("settingsMsg").textContent = "Settings saved and applied.";
            await loadSettings();
        }
    });

    document.getElementById("resetSettingsBtn").addEventListener("click", async () => {
        await fetch("/api/settings/reset", { method: "POST" });
        await loadSettings();
        document.getElementById("settingsMsg").textContent = "Reset to default thresholds.";
    });

    // ==================== EVENT LOGS ====================
    async function loadEventLogs() {
        const et = document.getElementById("filterEventType").value;
        const sv = document.getElementById("filterSeverity").value;
        const res = await fetch(`/api/events?event_type=${encodeURIComponent(et)}&severity=${encodeURIComponent(sv)}`);
        const data = await res.json();
        const events = data.events || [];
        document.getElementById("eventsCountLbl").textContent = `${events.length} event(s)`;
        const tbody = document.getElementById("eventLogsBody");
        if (events.length === 0) {
            tbody.innerHTML = '<tr><td colspan="9" class="muted">No recorded events found.</td></tr>';
            return;
        }
        tbody.innerHTML = events.map((e) => `
            <tr>
                <td>${e.id}</td>
                <td>${e.timestamp}</td>
                <td>${e.session_id}</td>
                <td>${e.event_type}</td>
                <td class="sev-${e.severity}">${e.severity}</td>
                <td>${Number(e.ear).toFixed(3)}</td>
                <td>${Number(e.mar).toFixed(3)}</td>
                <td>${Number(e.yaw).toFixed(1)}° / ${Number(e.pitch).toFixed(1)}°</td>
                <td>${e.description}</td>
            </tr>
        `).join("");
    }

    document.getElementById("filterEventType").addEventListener("change", loadEventLogs);
    document.getElementById("filterSeverity").addEventListener("change", loadEventLogs);
    document.getElementById("refreshLogsBtn").addEventListener("click", loadEventLogs);
    document.getElementById("clearLogsBtn").addEventListener("click", async () => {
        if (!confirm("Delete all recorded events from SQLite and CSV?")) return;
        await fetch("/api/events/clear", { method: "POST" });
        loadEventLogs();
    });

    // ==================== SESSION SUMMARY ====================
    async function loadSessions(preferSessionId = null) {
        const res = await fetch("/api/sessions");
        const data = await res.json();
        const sessions = data.sessions || [];
        const sel = document.getElementById("sessionSelect");
        sel.innerHTML = "";

        if (sessions.length === 0) {
            sel.innerHTML = '<option value="">No monitoring sessions recorded yet</option>';
            ["sumDuration", "sumDrowsy", "sumMicrosleep", "sumYawn", "sumDistract", "sumFps"].forEach((id) => {
                document.getElementById(id).textContent = "--";
            });
            document.getElementById("sumBlinks").textContent = "";
            document.getElementById("sumMeta").textContent = "Start and stop monitoring to generate a real session report.";
            document.getElementById("sumPath").textContent = "";
            document.getElementById("sessionEventsBody").innerHTML = "";
            return;
        }

        sessions.forEach((s) => {
            const opt = document.createElement("option");
            opt.value = s.session_id;
            opt.textContent = `${s.session_id} (${s.start_time} | ${Math.round(s.duration_sec)}s)`;
            sel.appendChild(opt);
        });
        if (preferSessionId) sel.value = preferSessionId;
        await loadSessionDetail(sel.value);
    }

    async function loadSessionDetail(sessionId) {
        if (!sessionId) return;
        const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
        if (!res.ok) return;
        const data = await res.json();
        const s = data.session;
        const sec = Math.max(0, Math.round(s.duration_sec || 0));
        const fmt = `${String(Math.floor(sec / 3600)).padStart(2, "0")}:${String(Math.floor((sec % 3600) / 60)).padStart(2, "0")}:${String(sec % 60).padStart(2, "0")}`;

        document.getElementById("sumDuration").textContent = fmt;
        document.getElementById("sumBlinks").textContent = `Blinks: ${s.blink_count}`;
        document.getElementById("sumDrowsy").textContent = String(s.drowsiness_events);
        document.getElementById("sumMicrosleep").textContent = String(s.microsleep_events);
        document.getElementById("sumYawn").textContent = String(s.yawning_events);
        document.getElementById("sumDistract").textContent = String(s.distraction_events);
        document.getElementById("sumFps").textContent = Number(s.average_fps || 0).toFixed(1);

        document.getElementById("sumMeta").textContent =
            `Session ${s.session_id} | Start: ${s.start_time} | End: ${s.end_time || "In Progress"} | Camera: ${s.camera_info} | Mode: ${s.detection_mode}`;
        document.getElementById("sumPath").textContent = s.report_path ? `Saved locally at: ${s.report_path}` : "";

        document.getElementById("dlTxtBtn").href = `/api/sessions/${encodeURIComponent(sessionId)}/download/txt`;
        document.getElementById("dlCsvBtn").href = `/api/sessions/${encodeURIComponent(sessionId)}/download/csv`;
        document.getElementById("dlJsonBtn").href = `/api/sessions/${encodeURIComponent(sessionId)}/download/json`;

        const tbody = document.getElementById("sessionEventsBody");
        const evs = data.events || [];
        tbody.innerHTML = evs.length
            ? evs.map((e) => `
                <tr>
                    <td>${e.timestamp}</td>
                    <td>${e.event_type}</td>
                    <td class="sev-${e.severity}">${e.severity}</td>
                    <td>${Number(e.ear).toFixed(3)}</td>
                    <td>${Number(e.mar).toFixed(3)}</td>
                    <td>${e.description}</td>
                </tr>
            `).join("")
            : '<tr><td colspan="6" class="muted">No safety alerts recorded during this session.</td></tr>';
    }

    document.getElementById("sessionSelect").addEventListener("change", (e) => loadSessionDetail(e.target.value));
    document.getElementById("refreshSessionsBtn").addEventListener("click", () => loadSessions());

    // ==================== MODEL & DATASET INFO ====================
    async function loadMlStatus() {
        const res = await fetch("/api/ml/status");
        const data = await res.json();
        document.getElementById("mlLandmarkerStatus").textContent =
            `MediaPipe FaceLandmarker: ${data.landmarker_ready ? "Ready (" + data.landmarker_name + ")" : "MISSING"}`;

        if (data.model_loaded && data.model_info) {
            document.getElementById("mlModelStatus").textContent =
                `Trained ML Classifier Loaded: ${data.model_info.model_type} | Trained: ${data.model_info.trained_at} | Classes: [${(data.model_info.class_names || []).join(", ")}]`;
        } else {
            document.getElementById("mlModelStatus").textContent =
                "Optional SVM/Random Forest: Not trained yet. Live detection uses the built-in facial-geometry rules. Upload labeled clips above to train a real classifier.";
        }

        const ds = data.dataset_status || {};
        const rawStr = (ds.raw_datasets || []).length ? ds.raw_datasets.join(", ") : "None";
        const procStr = (ds.processed_datasets || []).length ? ds.processed_datasets.join(", ") : "None";
        const distEntries = Object.entries(ds.class_distribution || {}).map(([k, v]) => `${k}: ${v}`);
        document.getElementById("mlDatasetStatus").textContent =
            `Raw Folders (data/raw/): ${rawStr} | Processed Datasets (data/processed/): ${procStr} | Total Windows: ${ds.total_processed_samples || 0} | Distribution: ${distEntries.length ? distEntries.join(", ") : "None"}`;

        document.getElementById("trainMlBtn").disabled = (ds.total_processed_samples || 0) === 0;

        const m = data.evaluation;
        const box = document.getElementById("mlMetricsBox");
        if (m) {
            box.textContent = [
                `Model Type      : ${m.model_type}`,
                `Evaluated At    : ${m.trained_at}`,
                `Train / Test    : ${m.num_train_samples} / ${m.num_test_samples} windows`,
                `Classes         : ${(m.class_names || []).join(", ")}`,
                `Accuracy        : ${(m.accuracy * 100).toFixed(2)}%`,
                `Precision (Mac) : ${(m.precision_macro * 100).toFixed(2)}%`,
                `Recall (Mac)    : ${(m.recall_macro * 100).toFixed(2)}%`,
                `F1-Score (Mac)  : ${(m.f1_macro * 100).toFixed(2)}%`,
                "",
                `Confusion Matrix: ${JSON.stringify(m.confusion_matrix)}`,
                "",
                m.classification_report_text || "",
            ].join("\n");
        } else {
            box.textContent = "No evaluation metrics available.\nNo trained dataset/model evaluation has been executed yet.\nThe application honestly uses the Rule-Based Temporal Baseline until you extract features and train a model.";
        }
    }

    document.getElementById("refreshMlBtn").addEventListener("click", loadMlStatus);

    document.getElementById("uploadAndExtractBtn").addEventListener("click", async () => {
        const input = document.getElementById("mlVideoFiles");
        const msg = document.getElementById("mlUploadMsg");
        const files = Array.from(input.files || []);
        if (!files.length) {
            msg.textContent = "Choose labeled MP4, AVI, MOV, or MKV clips first.";
            return;
        }
        msg.textContent = "Uploading labeled clips...";
        const form = new FormData();
        files.forEach((file) => form.append("videos", file, file.name));
        try {
            const uploaded = await fetch("/api/ml/upload-videos", { method: "POST", body: form });
            const uploadData = await uploaded.json();
            if (!uploaded.ok || !uploadData.ok) throw new Error(uploadData.error || `Upload failed (${uploaded.status}).`);

            msg.textContent = `Saved ${uploadData.files_saved} clip(s). Extracting face and motion features now...`;
            const extracted = await fetch("/api/ml/extract", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ folder: uploadData.folder }),
            });
            const extractData = await extracted.json();
            if (!extracted.ok || !extractData.ok) throw new Error(extractData.error || `Feature extraction failed (${extracted.status}).`);
            msg.textContent = `Extracted ${extractData.windows_extracted} real feature windows from ${uploadData.files_saved} clip(s). Choose SVM or Random Forest and train.`;
            await loadMlStatus();
        } catch (err) {
            msg.textContent = `Dataset upload failed: ${err.message}`;
        }
    });

    document.getElementById("extractFeaturesBtn").addEventListener("click", async () => {
        const folder = document.getElementById("extractFolderInput").value.trim();
        const msgEl = document.getElementById("mlTrainMsg");
        msgEl.textContent = "Extracting features...";
        const res = await fetch("/api/ml/extract", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ folder }),
        });
        const data = await res.json();
        msgEl.textContent = data.ok ? `Extracted ${data.windows_extracted} windows.` : `Error: ${data.error}`;
        loadMlStatus();
    });

    document.getElementById("trainMlBtn").addEventListener("click", async () => {
        const algo = document.getElementById("mlAlgoSelect").value;
        const msgEl = document.getElementById("mlTrainMsg");
        msgEl.textContent = "Training & evaluating classifier...";
        const res = await fetch("/api/ml/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_type: algo }),
        });
        const data = await res.json();
        msgEl.textContent = data.ok ? "Training & evaluation complete!" : `Error: ${data.error}`;
        loadMlStatus();
    });

    // ==================== INITIALIZE ====================
    if (isHosted) {
        captureModeSelect.value = "browser_camera";
        updateCaptureModeControls();
        document.getElementById("statusReason").textContent =
            "Hosted mode uses this device's browser camera and sends frames to Render for processing. Click Start Monitoring and allow camera access when asked.";
    } else {
        refreshCameras();
    }

    const savedTheme = localStorage.getItem("sd_theme");
    if (savedTheme) applyTheme(savedTheme);
    const savedCol = localStorage.getItem("sd_sidebar_collapsed");
    if (savedCol === "1") applySidebarCollapsed(true);

    loadSettings().catch((err) => {
        document.getElementById("statusReason").textContent =
            `Could not load app settings: ${err.message}. Check your sign-in and reload.`;
    });

    window.addEventListener("unhandledrejection", (event) => {
        const detail = event.reason?.message || String(event.reason || "Unknown error");
        document.getElementById("statusReason").textContent =
            `A monitor function failed: ${detail}. Check your sign-in, then try again.`;
        if (isRunning) showPlaceholder(`Monitor function failed: ${detail}`, true);
        event.preventDefault();
    });
})();
