(function () {
  "use strict";

  const el = (id) => document.getElementById(id);

  const state = {
    meta: null,
    algorithm: null,
    environment: null,
    puzzle: {
      rows: 2,
      cols: 3,
      scrambleSteps: 6,
      board: [0, 1, 2, 3, 4, 5],
      tileCanvases: [],
      sourceCanvas: null,
    },
    vision: {
      size: 5,
      grid: ["S....", ".H.H.", ".....", ".H...", "....G"],
      imageDataUrl: null,
      detections: [],
    },
    replay: {
      result: null,
      phase: "solve",
      index: -1,
      playing: false,
      timer: null,
    },
    cameraStream: null,
  };

  let lastChart = null;
  let lastBars = null;

  const ACTION_LIST = [
    { name: "up", arrow: "\u2191", label: "Up" },
    { name: "right", arrow: "\u2192", label: "Right" },
    { name: "down", arrow: "\u2193", label: "Down" },
    { name: "left", arrow: "\u2190", label: "Left" },
  ];

  const DELTAS = [
    [-1, 0],
    [0, 1],
    [1, 0],
    [0, -1],
  ];

  function getAlgorithm(id) {
    return state.meta.algorithms.find((a) => a.id === id);
  }

  function getEnvironment(id) {
    return state.meta.environments.find((e) => e.id === id);
  }

  function lerp(a, b, t) {
    return [
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t,
    ];
  }

  const RED = [254, 202, 202];
  const MID = [241, 245, 249];
  const GREEN = [134, 239, 172];

  function clamp01(t) {
    return Math.max(0, Math.min(1, t));
  }

  function valueColor(value, lo, hi) {
    if (value === null || value === undefined || !isFinite(value)) return "#0b1220";
    if (lo >= 0) {
      const t = hi > lo ? (value - lo) / (hi - lo) : 1;
      return `rgb(${lerp(MID, GREEN, clamp01(t)).map(Math.round).join(",")})`;
    }
    if (hi <= 0) {
      const t = hi > lo ? (value - lo) / (hi - lo) : 1;
      return `rgb(${lerp(RED, MID, clamp01(t)).map(Math.round).join(",")})`;
    }
    if (value >= 0) {
      const t = value / hi;
      return `rgb(${lerp(MID, GREEN, clamp01(t)).map(Math.round).join(",")})`;
    }
    const t = value / lo;
    return `rgb(${lerp(MID, RED, clamp01(t)).map(Math.round).join(",")})`;
  }

  function showError(message) {
    el("loading").hidden = true;
    el("results").hidden = true;
    const box = el("errorBox");
    box.textContent = message;
    box.hidden = false;
  }

  function hideError() {
    el("errorBox").hidden = true;
  }

  function setBusy(busy) {
    const btn = el("runBtn");
    btn.disabled = busy;
    btn.querySelector(".run-btn-label").textContent = busy ? "Training…" : "Run Experiment";
    btn.querySelector(".run-btn-spinner").hidden = !busy;
    el("resetBtn").disabled = busy;
    const solveNow = el("solveNowBtn");
    if (solveNow) solveNow.disabled = busy;
  }

  function updateTopPills() {
    const algo = getAlgorithm(state.algorithm);
    const env = getEnvironment(state.environment);
    if (algo) el("topAlgorithm").textContent = algo.name;
    if (env) el("topEnvironment").textContent = env.name;
    if (algo) el("formulaText").textContent = algo.formula;
  }

  /* ---------------- Puzzle Image & Scramble Engine ---------------- */

  function createSampleArtworkCanvas(size = 360) {
    const canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext("2d");

    const bg = ctx.createLinearGradient(0, 0, size, size);
    bg.addColorStop(0, "#1d4ed8");
    bg.addColorStop(0.5, "#0284c7");
    bg.addColorStop(1, "#0f766e");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, size, size);

    // Sun / orb
    ctx.fillStyle = "#fbbf24";
    ctx.beginPath();
    ctx.arc(size * 0.28, size * 0.28, size * 0.14, 0, Math.PI * 2);
    ctx.fill();

    // Mountains
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.moveTo(0, size * 0.85);
    ctx.lineTo(size * 0.32, size * 0.45);
    ctx.lineTo(size * 0.62, size * 0.78);
    ctx.lineTo(size * 0.84, size * 0.48);
    ctx.lineTo(size, size * 0.75);
    ctx.lineTo(size, size);
    ctx.lineTo(0, size);
    ctx.closePath();
    ctx.fill();

    // Accent diagonal ribbon
    ctx.strokeStyle = "rgba(56, 189, 248, 0.8)";
    ctx.lineWidth = 10;
    ctx.beginPath();
    ctx.moveTo(20, size - 25);
    ctx.lineTo(size - 20, 35);
    ctx.stroke();

    return canvas;
  }

  function cropToSquareCanvas(source, width, height, targetSize = 360) {
    const canvas = document.createElement("canvas");
    canvas.width = targetSize;
    canvas.height = targetSize;
    const ctx = canvas.getContext("2d");
    const side = Math.min(width, height);
    const sx = Math.floor((width - side) / 2);
    const sy = Math.floor((height - side) / 2);
    ctx.drawImage(source, sx, sy, side, side, 0, 0, targetSize, targetSize);
    return canvas;
  }

  function sliceSourceIntoTiles() {
    const { rows, cols, sourceCanvas } = state.puzzle;
    if (!sourceCanvas) return;
    const w = sourceCanvas.width;
    const h = sourceCanvas.height;
    const tileW = Math.floor(w / cols);
    const tileH = Math.floor(h / rows);
    const tiles = [];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const cnv = document.createElement("canvas");
        cnv.width = tileW;
        cnv.height = tileH;
        const ctx = cnv.getContext("2d");
        ctx.drawImage(sourceCanvas, c * tileW, r * tileH, tileW, tileH, 0, 0, tileW, tileH);
        tiles.push(cnv);
      }
    }
    state.puzzle.tileCanvases = tiles;
  }

  function scrambleBoard(rows, cols, depthLevel) {
    const n = rows * cols;
    const blank = n - 1;
    let board = Array.from({ length: n }, (_, i) => i);
    let lastAction = null;

    // Scale scramble moves with grid size (fast & full-board for 2x2, 2x3, 3x3)
    const multiplier = depthLevel <= 4 ? 1.2 : depthLevel <= 6 ? 1.8 : 2.5;
    const totalMoves = Math.min(20, Math.max(depthLevel, Math.round(n * multiplier)));

    for (let s = 0; s < totalMoves; s++) {
      const idx = board.indexOf(blank);
      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const valid = [];
      for (let a = 0; a < 4; a++) {
        if (lastAction !== null && (a + 2) % 4 === lastAction) continue;
        const nr = r + DELTAS[a][0];
        const nc = c + DELTAS[a][1];
        if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) valid.push(a);
      }
      const chosen = valid[Math.floor(Math.random() * valid.length)];
      const nidx = (r + DELTAS[chosen][0]) * cols + (c + DELTAS[chosen][1]);
      [board[idx], board[nidx]] = [board[nidx], board[idx]];
      lastAction = chosen;
    }

    const isSolved = board.every((v, i) => v === i);
    if (isSolved) {
      [board[n - 1], board[n - 2]] = [board[n - 2], board[n - 1]];
    }
    return board;
  }

  function renderPuzzleBoard(container, board, rows, cols) {
    container.innerHTML = "";
    container.style.gridTemplateColumns = `repeat(${cols}, minmax(0, 1fr))`;
    const blank = rows * cols - 1;

    board.forEach((tileId, pos) => {
      const tile = document.createElement("div");
      tile.className = "puzzle-tile";

      const src = state.puzzle.tileCanvases[tileId];
      if (src) {
        const copy = document.createElement("canvas");
        copy.width = src.width;
        copy.height = src.height;
        copy.getContext("2d").drawImage(src, 0, 0);
        tile.appendChild(copy);
      }

      if (tileId === pos) tile.classList.add("correct-pos");

      const num = document.createElement("span");
      num.className = "puzzle-tile-num";
      num.textContent = String(tileId + 1);
      tile.appendChild(num);

      if (tileId === blank) {
        tile.classList.add("agent-active");
        const pill = document.createElement("span");
        pill.className = "agent-float-pill";
        pill.setAttribute("aria-label", "RL Agent active tile");
        pill.innerHTML = `
          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <rect x="3" y="11" width="18" height="10" rx="2"></rect>
            <circle cx="12" cy="5" r="2"></circle>
            <path d="M12 7v4"></path>
          </svg>
          <span>AGENT</span>`;
        tile.appendChild(pill);
      }

      container.appendChild(tile);
    });
  }

  function refreshStudioPreview() {
    const badge = el("puzzleStateBadge");
    const isSolved = state.puzzle.board.every((v, i) => v === i);
    if (badge) {
      badge.textContent = isSolved ? "Solved" : `Scrambled (${state.puzzle.rows}×${state.puzzle.cols})`;
    }
    const preview = el("studioPuzzlePreview");
    if (preview) {
      renderPuzzleBoard(preview, state.puzzle.board, state.puzzle.rows, state.puzzle.cols);
    }
  }

  function initPuzzleStudio() {
    state.puzzle.sourceCanvas = createSampleArtworkCanvas(360);
    sliceSourceIntoTiles();
    state.puzzle.board = scrambleBoard(state.puzzle.rows, state.puzzle.cols, state.puzzle.scrambleSteps);
    refreshStudioPreview();
  }

  function handleResliceAndScramble() {
    const [r, c] = el("puzzleSizeSelect").value.split("x").map(Number);
    state.puzzle.rows = r;
    state.puzzle.cols = c;
    state.puzzle.scrambleSteps = parseInt(el("scrambleDepthSelect").value, 10) || 6;
    sliceSourceIntoTiles();
    state.puzzle.board = scrambleBoard(r, c, state.puzzle.scrambleSteps);
    refreshStudioPreview();
  }

  /* ---------------- Camera & Upload ---------------- */

  async function openCameraModal() {
    const modal = el("cameraModal");
    const video = el("cameraVideo");
    const errEl = el("cameraModalError");
    errEl.hidden = true;
    modal.hidden = false;

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      errEl.textContent = "Camera API is not available in this browser. Please use Upload Image instead.";
      errEl.hidden = false;
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment", width: { ideal: 720 }, height: { ideal: 720 } },
        audio: false,
      });
      state.cameraStream = stream;
      video.srcObject = stream;
      el("closeCameraBtn").focus();
    } catch (err) {
      errEl.textContent = "Could not access camera (" + (err.message || "permission denied") + "). Use Upload Image instead.";
      errEl.hidden = false;
    }
  }

  function closeCameraModal() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    el("cameraVideo").srcObject = null;
    el("cameraModal").hidden = true;
  }

  function captureFromCamera() {
    const video = el("cameraVideo");
    if (!video.videoWidth || !video.videoHeight) return;
    const sq = cropToSquareCanvas(video, video.videoWidth, video.videoHeight, 480);
    closeCameraModal();
    if (state.environment === "vision_maze") {
      state.vision.imageDataUrl = sq.toDataURL("image/jpeg", 0.9);
      el("visionBgImg").src = state.vision.imageDataUrl;
      el("visionBgImg").hidden = false;
      detectVisionObstacles();
    } else {
      state.puzzle.sourceCanvas = sq;
      handleResliceAndScramble();
      el("cameraStatusMsg").textContent = "Photo captured from camera and scrambled into tiles.";
    }
  }

  function handleImageUpload(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const img = new Image();
      img.onload = () => {
        const sq = cropToSquareCanvas(img, img.width, img.height, 480);
        if (state.environment === "vision_maze") {
          state.vision.imageDataUrl = sq.toDataURL("image/jpeg", 0.9);
          el("visionBgImg").src = state.vision.imageDataUrl;
          el("visionBgImg").hidden = false;
          detectVisionObstacles();
        } else {
          state.puzzle.sourceCanvas = sq;
          handleResliceAndScramble();
          el("cameraStatusMsg").textContent = `Loaded "${file.name}" and scrambled into tiles.`;
        }
      };
      img.src = reader.result;
    };
    reader.readAsDataURL(file);
    event.target.value = "";
  }

  /* ---------------- Vision Obstacle Maze ---------------- */

  function makeEmptyVisionGrid(n) {
    const rows = [];
    for (let r = 0; r < n; r++) {
      let row = "";
      for (let c = 0; c < n; c++) {
        if (r === 0 && c === 0) row += "S";
        else if (r === n - 1 && c === n - 1) row += "G";
        else row += ".";
      }
      rows.push(row);
    }
    return rows;
  }

  function renderVisionOverlayGrid() {
    const wrap = el("visionOverlayGrid");
    if (!wrap) return;
    const n = state.vision.size;
    wrap.innerHTML = "";
    wrap.style.gridTemplateColumns = `repeat(${n}, minmax(0, 1fr))`;

    state.vision.grid.forEach((rowStr, r) => {
      Array.from(rowStr).forEach((ch, c) => {
        const cell = document.createElement("button");
        cell.type = "button";
        cell.className = "v-cell";
        if (ch === "H") {
          cell.classList.add("is-hole");
          cell.textContent = "H";
        } else if (ch === "S") {
          cell.classList.add("is-start");
          cell.textContent = "S";
        } else if (ch === "G") {
          cell.classList.add("is-goal");
          cell.textContent = "G";
        }
        cell.setAttribute("aria-label", `Cell ${r + 1},${c + 1}: ${ch === "H" ? "Obstacle" : ch === "S" ? "Start" : ch === "G" ? "Goal" : "Free"}`);
        cell.addEventListener("click", () => handleVisionCellClick(r, c));
        wrap.appendChild(cell);
      });
    });

    const detWrap = el("visionDetectionsList");
    if (detWrap) {
      detWrap.innerHTML = "";
      state.vision.detections.forEach((d) => {
        const pill = document.createElement("span");
        pill.className = "det-pill";
        pill.textContent = `${d.label} (${Math.round(d.confidence * 100)}%)`;
        detWrap.appendChild(pill);
      });
    }
  }

  function handleVisionCellClick(r, c) {
    const mode = el("visionClickMode").value;
    const matrix = state.vision.grid.map((row) => Array.from(row));
    const n = matrix.length;
    if (mode === "S" || mode === "G") {
      for (let rr = 0; rr < n; rr++) {
        for (let cc = 0; cc < n; cc++) {
          if (matrix[rr][cc] === mode) matrix[rr][cc] = ".";
        }
      }
      matrix[r][c] = mode;
    } else {
      const curr = matrix[r][c];
      if (curr === "S" || curr === "G") return;
      matrix[r][c] = curr === "H" ? "." : "H";
    }
    state.vision.grid = matrix.map((row) => row.join(""));
    renderVisionOverlayGrid();
  }

  async function detectVisionObstacles() {
    if (!state.vision.imageDataUrl) {
      el("visionStatusMsg").textContent = "Please capture a camera photo or upload an image first.";
      return;
    }
    const badge = el("visionDetectBadge");
    const btn = el("detectObstaclesBtn");
    const solveBtn = el("visionSolveBtn");
    badge.textContent = "Detecting…";
    btn.disabled = true;
    if (solveBtn) solveBtn.disabled = true;

    try {
      const resp = await fetch("/api/detect-obstacles", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image: state.vision.imageDataUrl,
          rows: state.vision.size,
          cols: state.vision.size,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error(data.error || "Detection failed");
      }
      state.vision.grid = data.result.grid;
      state.vision.detections = data.result.detections || [];
      renderVisionOverlayGrid();
      const count = state.vision.detections.length;
      badge.textContent = count ? `${count} obstacle group${count > 1 ? "s" : ""}` : "Clear path";
      el("visionStatusMsg").textContent = count
        ? `Detected ${count} obstacle(s) and marked (H) on the grid. Click any cell to fine-tune, or click Train & Solve.`
        : "No obstacles detected in this photo. Click any cells to mark obstacles manually, then Train & Solve.";
    } catch (err) {
      badge.textContent = "Error";
      el("visionStatusMsg").textContent = err.message || "Obstacle detection failed.";
    } finally {
      btn.disabled = false;
      if (solveBtn) solveBtn.disabled = false;
    }
  }

  /* ---------------- Replay & Live Calculation ---------------- */

  function stopReplay() {
    state.replay.playing = false;
    if (state.replay.timer) {
      clearInterval(state.replay.timer);
      state.replay.timer = null;
    }
    updatePlayButtonUI();
  }

  function updatePlayButtonUI() {
    const playing = state.replay.playing;
    if (el("playIcon")) el("playIcon").hidden = playing;
    if (el("pauseIcon")) el("pauseIcon").hidden = !playing;
    if (el("playPauseLabel")) el("playPauseLabel").textContent = playing ? "Pause" : "Play";
  }

  function currentTraceList() {
    const res = state.replay.result;
    if (!res) return [];
    if (state.replay.phase === "train" && res.train_trace && res.train_trace.length) {
      return res.train_trace;
    }
    return res.solve_trace || [];
  }

  function renderCalculationStep(entry) {
    const panel = el("calcPanel");
    if (!entry) {
      el("calcStep").textContent = "Initial State";
      el("calcMode").textContent = "READY";
      el("calcMode").className = "calc-v badge-mode";
      el("calcAction").textContent = "—";
      el("calcReward").textContent = "—";
      el("calcTdError").textContent = "—";
      el("calcFormulaLive").textContent = "Press Play or Step to watch the agent move and inspect live Bellman updates.";
      el("calcQBars").innerHTML = "";
      return;
    }

    panel.hidden = false;
    el("calcStep").textContent = `${entry.episode} · Step ${entry.step}`;
    const modeEl = el("calcMode");
    modeEl.textContent = (entry.mode || "greedy").toUpperCase();
    modeEl.className = `calc-v badge-mode ${entry.mode || "greedy"}`;

    el("calcAction").textContent = `${entry.arrow} ${entry.action}`;
    el("calcReward").textContent = entry.reward >= 0 ? `+${entry.reward}` : String(entry.reward);
    el("calcTdError").textContent = entry.td_error >= 0 ? `+${entry.td_error.toFixed(3)}` : entry.td_error.toFixed(3);
    el("calcFormulaLive").textContent = entry.formula_eval || "";

    const qBars = el("calcQBars");
    qBars.innerHTML = "";
    const qs = entry.q_values || [0, 0, 0, 0];
    ACTION_LIST.forEach((act, i) => {
      const item = document.createElement("div");
      item.className = "q-bar-item" + (act.name === entry.action ? " chosen" : "");
      item.innerHTML = `<span>${act.arrow} ${act.label}</span><strong>${Number(qs[i]).toFixed(3)}</strong>`;
      qBars.appendChild(item);
    });

    renderStepLog();
  }

  function renderStepLog() {
    const logEl = el("calcStepLog");
    if (!logEl) return;
    const trace = currentTraceList();
    logEl.innerHTML = "";
    const upto = Math.max(0, state.replay.index);
    trace.forEach((item, i) => {
      const row = document.createElement("div");
      row.className = "log-row" + (i === state.replay.index ? " active" : "");
      row.innerHTML = `
        <span class="log-row-step">#${item.step} ${item.arrow} (R:${item.reward >= 0 ? "+" + item.reward : item.reward})</span>
        <span class="log-row-math">${item.formula_eval}</span>`;
      logEl.appendChild(row);
      if (i === upto) {
        row.scrollIntoView({ block: "nearest" });
      }
    });
  }

  function applyReplayFrame(idx) {
    const res = state.replay.result;
    if (!res) return;
    const trace = currentTraceList();
    state.replay.index = idx;

    if (res.kind === "puzzle") {
      const meta = res.environment_meta;
      let board = meta.start_board;
      let entry = null;
      if (idx >= 0 && idx < trace.length) {
        entry = trace[idx];
        board = entry.next_state.board;
      }
      renderPuzzleBoard(el("vizBody"), board, meta.rows, meta.cols);
      renderCalculationStep(entry);
    } else if (res.kind === "grid") {
      const meta = res.environment_meta;
      let agentPos = meta.start;
      let agentAction = "right";
      let entry = null;
      if (idx >= 0 && idx < trace.length) {
        entry = trace[idx];
        agentPos = entry.next_state.pos;
        agentAction = entry.action || "right";
      }
      highlightGridAgent(agentPos, agentAction);
      renderCalculationStep(entry);
    }
  }

  const ACTION_DEG = { up: 0, right: 90, down: 180, left: 270 };

  function highlightGridAgent(pos, action = "right") {
    const board = el("vizBody").querySelector(".grid-board");
    if (!board) return;
    board.querySelectorAll(".cell.agent-here").forEach((c) => c.classList.remove("agent-here"));
    board.querySelectorAll(".cell-agent-dot").forEach((d) => d.remove());
    if (!pos) return;
    const target = board.querySelector(`.cell[data-rc="${pos[0]},${pos[1]}"]`);
    if (target) {
      target.classList.add("agent-here");
      const bot = document.createElement("span");
      bot.className = "cell-agent-dot";
      const deg = ACTION_DEG[action] ?? 90;
      bot.style.transform = `rotate(${deg}deg)`;
      bot.setAttribute("aria-label", `Agent facing ${action}`);
      bot.innerHTML = `
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <polygon points="12 3 19 19 12 15 5 19 12 3" fill="currentColor"></polygon>
        </svg>`;
      target.appendChild(bot);
    }
  }

  function stepReplay() {
    const trace = currentTraceList();
    if (!trace.length) {
      stopReplay();
      return;
    }
    const next = state.replay.index + 1;
    if (next >= trace.length) {
      stopReplay();
      return;
    }
    applyReplayFrame(next);
  }

  function startReplay() {
    const trace = currentTraceList();
    if (!trace.length) return;
    if (state.replay.index >= trace.length - 1) {
      applyReplayFrame(-1);
    }
    stopReplay();
    state.replay.playing = true;
    updatePlayButtonUI();
    const delay = parseInt(el("speedSelect").value, 10) || 400;
    state.replay.timer = setInterval(stepReplay, delay);
  }

  function togglePlayPause() {
    if (state.replay.playing) {
      stopReplay();
    } else {
      startReplay();
    }
  }

  function resetReplay() {
    stopReplay();
    applyReplayFrame(-1);
  }

  /* ---------------- Standard UI Rendering ---------------- */

  function renderAlgorithms() {
    const wrap = el("algorithmList");
    wrap.innerHTML = "";
    state.meta.algorithms.forEach((algo) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "algo-btn" + (algo.id === state.algorithm ? " selected" : "");
      btn.innerHTML = `<span class="algo-name">${algo.name}</span><span class="algo-tag">${algo.tag}</span>`;
      btn.addEventListener("click", () => selectAlgorithm(algo.id));
      wrap.appendChild(btn);
    });
  }

  function renderEnvironments() {
    const algo = getAlgorithm(state.algorithm);
    const wrap = el("environmentList");
    wrap.innerHTML = "";
    const envs = state.meta.environments.filter((env) => algo.envs.includes(env.id));
    envs.forEach((env) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "env-btn" + (env.id === state.environment ? " selected" : "");
      btn.innerHTML = `
        <div class="env-top">
          <span class="env-name">${env.name}</span>
          <span class="env-family">${env.family}</span>
        </div>
        <p class="env-desc">${env.description}</p>`;
      btn.addEventListener("click", () => selectEnvironment(env.id));
      wrap.appendChild(btn);
    });
  }

  function renderParams() {
    const algo = getAlgorithm(state.algorithm);
    const form = el("paramsForm");
    form.innerHTML = "";
    algo.params.forEach((param) => {
      const field = document.createElement("div");
      field.className = "field";
      const input = document.createElement("input");
      input.type = "number";
      input.id = `param_${param.key}`;
      input.name = param.key;
      input.value = param.default;
      input.min = param.min;
      input.max = param.max;
      input.step = param.step;
      const label = document.createElement("label");
      label.htmlFor = input.id;
      label.textContent = param.label;
      field.appendChild(label);
      field.appendChild(input);
      form.appendChild(field);
    });
  }

  function readParams() {
    const algo = getAlgorithm(state.algorithm);
    const params = {};
    algo.params.forEach((param) => {
      const input = el(`param_${param.key}`);
      let value = param.type === "int" ? parseInt(input.value, 10) : parseFloat(input.value);
      if (!isFinite(value)) value = param.default;
      value = Math.max(param.min, Math.min(param.max, value));
      params[param.key] = value;
    });
    return params;
  }

  function updateStudioVisibility() {
    el("puzzleStudio").hidden = state.environment !== "image_puzzle";
    el("visionMazeStudio").hidden = state.environment !== "vision_maze";
  }

  function selectAlgorithm(id) {
    state.algorithm = id;
    const algo = getAlgorithm(id);
    const compatible = state.meta.environments.filter((env) => algo.envs.includes(env.id));
    if (!compatible.some((env) => env.id === state.environment)) {
      state.environment = compatible[0].id;
    }
    renderAlgorithms();
    renderEnvironments();
    renderParams();
    updateTopPills();
    updateStudioVisibility();
  }

  function selectEnvironment(id) {
    state.environment = id;
    renderEnvironments();
    updateTopPills();
    updateStudioVisibility();
  }

  function renderSummary(items) {
    const wrap = el("summaryCards");
    wrap.innerHTML = "";
    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "summary-card";
      card.innerHTML = `<div class="metric-label">${item.label}</div><div class="metric-value">${item.value}</div>`;
      wrap.appendChild(card);
    });
  }

  function renderGrid(result) {
    const meta = result.environment_meta;
    const values = result.values || [];
    const policy = result.policy || [];
    const pathSet = new Set((result.path || []).map((p) => `${p[0]},${p[1]}`));

    let lo = Infinity;
    let hi = -Infinity;
    values.forEach((row) =>
      row.forEach((v) => {
        if (v === null || v === undefined) return;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      })
    );
    if (!isFinite(lo)) {
      lo = 0;
      hi = 1;
    }

    const body = el("vizBody");
    body.innerHTML = "";
    const board = document.createElement("div");
    board.className = "grid-board";
    if (state.environment === "vision_maze" && state.vision.imageDataUrl) {
      board.classList.add("on-photo");
      board.style.backgroundImage = `url("${state.vision.imageDataUrl}")`;
    }
    board.style.gridTemplateColumns = `repeat(${meta.cols}, minmax(0, 1fr))`;

    const walls = new Set((meta.walls || []).map((p) => `${p[0]},${p[1]}`));
    const goals = new Set((meta.goals || []).map((p) => `${p[0]},${p[1]}`));
    const holes = new Set((meta.holes || []).map((p) => `${p[0]},${p[1]}`));
    const startKey = meta.start ? `${meta.start[0]},${meta.start[1]}` : "";

    meta.cells.forEach((row, r) => {
      row.forEach((ch, c) => {
        const key = `${r},${c}`;
        const cell = document.createElement("div");
        cell.className = "cell";
        cell.dataset.rc = key;
        if (walls.has(key)) {
          cell.classList.add("wall");
          board.appendChild(cell);
          return;
        }
        if (goals.has(key)) cell.classList.add("goal");
        else if (holes.has(key)) cell.classList.add("hole");
        else if (board.classList.contains("on-photo")) cell.style.background = "rgba(15, 23, 42, 0.22)";
        else cell.style.background = valueColor(values[r][c], lo, hi);

        if (board.classList.contains("on-photo") && holes.has(key)) {
          cell.style.background = "rgba(220, 38, 38, 0.55)";
        }

        if (key === startKey) cell.classList.add("start");
        if (pathSet.has(key) && !goals.has(key) && !holes.has(key)) cell.classList.add("path");

        if (ch === "S" || goals.has(key) || holes.has(key)) {
          const char = document.createElement("span");
          char.className = "cell-char";
          char.textContent = ch === "S" ? "S" : goals.has(key) ? "G" : "H";
          cell.appendChild(char);
        }

        const arrow = policy[r] && policy[r][c];
        if (arrow) {
          const a = document.createElement("span");
          a.className = "cell-arrow";
          a.textContent = arrow;
          cell.appendChild(a);
        }

        const value = values[r] && values[r][c];
        if (value !== null && value !== undefined) {
          const v = document.createElement("span");
          v.className = "cell-value";
          v.textContent = Math.abs(value) >= 100 ? value.toFixed(0) : value.toFixed(1);
          cell.appendChild(v);
        }

        board.appendChild(cell);
      });
    });

    body.appendChild(board);

    el("vizLegend").innerHTML = `
      <span class="legend-gradient"></span>
      <span>${lo.toFixed(2)}</span>
      <span>${hi.toFixed(2)}</span>
      <span class="legend-dot" style="background: #d97706"></span><span>Goal</span>
      <span class="legend-dot" style="background: #450a0a"></span><span>Hole</span>
      <span class="legend-dot" style="background: #22d3ee"></span><span>Learned path</span>`;
  }

  function renderChain(result) {
    const chain = result.chain;
    const values = chain.values || [];
    const maxVal = Math.max(0.001, ...values.map((v) => Math.abs(v)));

    const body = el("vizBody");
    body.innerHTML = "";
    const wrap = document.createElement("div");
    wrap.className = "chain";

    chain.labels.forEach((label, i) => {
      const isTerminal = i === 0 || i === chain.labels.length - 1;
      const stateDiv = document.createElement("div");
      stateDiv.className = "chain-state" + (isTerminal ? " terminal" : "");

      const bars = document.createElement("div");
      bars.className = "chain-bars";
      const bar = document.createElement("div");
      bar.className = "chain-bar";
      const h = isTerminal ? 0 : (Math.abs(values[i]) / maxVal) * 100;
      bar.style.height = `${Math.max(isTerminal ? 0 : 3, h)}%`;
      bars.appendChild(bar);

      const labelEl = document.createElement("div");
      labelEl.className = "chain-label";
      labelEl.textContent = label;

      const valueEl = document.createElement("div");
      valueEl.className = "chain-value";
      valueEl.innerHTML = isTerminal ? "0.00" : `<strong>${values[i].toFixed(3)}</strong>`;

      stateDiv.appendChild(bars);
      stateDiv.appendChild(labelEl);
      stateDiv.appendChild(valueEl);
      wrap.appendChild(stateDiv);
    });

    body.appendChild(wrap);

    el("vizLegend").innerHTML = `
      <span class="legend-dot" style="background: #0ea5e9"></span><span>Estimated value</span>
      <span class="legend-dot" style="background: #fcd34d"></span><span>Exact value (chart below)</span>`;
  }

  function renderResults(result) {
    stopReplay();
    hideError();
    el("emptyState").hidden = true;
    el("loading").hidden = true;
    el("results").hidden = false;

    state.replay.result = result;
    state.replay.phase = "solve";
    state.replay.index = -1;

    const algo = result.algorithm_meta;
    const env = result.environment_meta;

    el("resultTag").textContent = algo.family;
    el("resultTitle").textContent = algo.name;
    el("resultSubtitle").textContent = algo.description;
    el("resultEnvChip").textContent = env.name;

    renderSummary(result.summary || []);

    if (result.chart) {
      lastChart = result.chart;
      el("chartTitle").textContent = result.chart.title || "Learning curve";
      el("chartNote").textContent = result.chart.logY ? "log scale" : "";
      requestAnimationFrame(() => window.RLCharts.drawLineChart(el("mainChart"), result.chart));
    } else {
      lastChart = null;
    }

    const hasTrace = (result.solve_trace && result.solve_trace.length > 0) || (result.train_trace && result.train_trace.length > 0);
    el("replayControls").hidden = !hasTrace;
    el("calcPanel").hidden = !hasTrace;

    document.querySelectorAll(".phase-tab").forEach((tab) => {
      const phase = tab.dataset.phase;
      tab.classList.toggle("active", phase === "solve");
      tab.hidden = phase === "train" && (!result.train_trace || !result.train_trace.length);
    });

    if (result.kind === "puzzle") {
      el("vizTitle").textContent = "Visual Agent · Image Restoration";
      el("vizNote").textContent = result.reached_goal ? `Solved in ${result.solve_trace.length} moves` : "Did not reach goal";
      const body = el("vizBody");
      body.className = "puzzle-board";
      renderPuzzleBoard(body, env.start_board, env.rows, env.cols);
      el("vizLegend").innerHTML = `
        <span class="legend-dot" style="background: var(--accent)"></span><span>RL Agent (empty slot)</span>
        <span class="legend-dot" style="background: var(--success)"></span><span>Tile in correct position</span>`;
      if (hasTrace) startReplay();
    } else if (result.kind === "grid") {
      el("vizBody").className = "";
      el("vizTitle").textContent = "Policy, State Values & Agent";
      el("vizNote").textContent = "Arrows = greedy action";
      renderGrid(result);
      applyReplayFrame(-1);
    } else if (result.kind === "chain") {
      el("vizBody").className = "";
      el("vizTitle").textContent = "State-value chain";
      el("vizNote").textContent = "A \u2192 E, terminals at ends";
      renderChain(result);
    }

    if (result.bars) {
      lastBars = result.bars;
      el("barsCard").hidden = false;
      el("barsTitle").textContent = result.bars.title || "State values";
      requestAnimationFrame(() => window.RLCharts.drawBarChart(el("barsChart"), result.bars));
    } else {
      lastBars = null;
      el("barsCard").hidden = true;
    }

    const notes = el("notesList");
    notes.innerHTML = "";
    (result.notes || []).forEach((note) => {
      const li = document.createElement("li");
      li.textContent = note;
      notes.appendChild(li);
    });

    updateTopPills();
  }

  async function runExperiment() {
    if (!state.algorithm || !state.environment) return;
    stopReplay();
    setBusy(true);
    hideError();
    el("emptyState").hidden = true;
    el("results").hidden = true;
    el("loading").hidden = false;
    const algo = getAlgorithm(state.algorithm);
    const env = getEnvironment(state.environment);
    el("loadingText").textContent = `Running ${algo.name} on ${env.name}…`;

    const bodyPayload = {
      algorithm: state.algorithm,
      environment: state.environment,
      params: readParams(),
    };
    if (state.environment === "image_puzzle") {
      bodyPayload.env_config = {
        rows: state.puzzle.rows,
        cols: state.puzzle.cols,
        scramble_steps: state.puzzle.scrambleSteps,
        start_board: state.puzzle.board,
      };
    } else if (state.environment === "vision_maze") {
      bodyPayload.env_config = {
        grid: state.vision.grid,
      };
    }

    try {
      const response = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(bodyPayload),
      });
      const data = await response.json();
      if (!response.ok || !data.ok) {
        throw new Error(data.error || `Request failed (${response.status})`);
      }
      renderResults(data.result);
    } catch (err) {
      showError(err.message || "Something went wrong. Is the server running?");
    } finally {
      el("loading").hidden = true;
      setBusy(false);
    }
  }

  function resetDefaults() {
    renderParams();
  }

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (!el("results").hidden && lastChart) {
        window.RLCharts.drawLineChart(el("mainChart"), lastChart);
      }
      if (!el("barsCard").hidden && lastBars) {
        window.RLCharts.drawBarChart(el("barsChart"), lastBars);
      }
    }, 150);
  });

  async function init() {
    try {
      const response = await fetch("/api/meta");
      if (!response.ok) throw new Error("Failed to load metadata");
      state.meta = await response.json();
    } catch (err) {
      showError("Could not load algorithms. Make sure the Flask server is running.");
      return;
    }

    state.algorithm = state.meta.algorithms[0].id;
    const firstAlgo = getAlgorithm(state.algorithm);
    state.environment = firstAlgo.envs[0];

    initPuzzleStudio();
    renderVisionOverlayGrid();
    renderAlgorithms();
    renderEnvironments();
    renderParams();
    updateTopPills();
    updateStudioVisibility();

    el("runBtn").addEventListener("click", runExperiment);
    el("resetBtn").addEventListener("click", resetDefaults);

    // Vision Maze Studio listeners
    el("visionCameraBtn").addEventListener("click", openCameraModal);
    el("visionUploadInput").addEventListener("change", handleImageUpload);
    el("visionSizeSelect").addEventListener("change", () => {
      state.vision.size = parseInt(el("visionSizeSelect").value, 10) || 5;
      state.vision.grid = makeEmptyVisionGrid(state.vision.size);
      state.vision.detections = [];
      renderVisionOverlayGrid();
      if (state.vision.imageDataUrl) detectVisionObstacles();
    });
    el("detectObstaclesBtn").addEventListener("click", detectVisionObstacles);
    el("visionSolveBtn").addEventListener("click", runExperiment);

    // Puzzle Studio & Camera listeners
    el("openCameraBtn").addEventListener("click", openCameraModal);
    el("closeCameraBtn").addEventListener("click", closeCameraModal);
    el("capturePhotoBtn").addEventListener("click", captureFromCamera);
    el("imageUploadInput").addEventListener("change", handleImageUpload);
    el("sampleImageBtn").addEventListener("click", () => {
      state.puzzle.sourceCanvas = createSampleArtworkCanvas(360);
      handleResliceAndScramble();
      el("cameraStatusMsg").textContent = "Generated sample artwork and scrambled into tiles.";
    });
    el("puzzleSizeSelect").addEventListener("change", handleResliceAndScramble);
    el("scrambleDepthSelect").addEventListener("change", handleResliceAndScramble);
    el("scrambleBtn").addEventListener("click", handleResliceAndScramble);
    el("solveNowBtn").addEventListener("click", runExperiment);

    // Replay & Calculation listeners
    el("playPauseBtn").addEventListener("click", togglePlayPause);
    el("stepBtn").addEventListener("click", () => {
      stopReplay();
      stepReplay();
    });
    el("replayResetBtn").addEventListener("click", resetReplay);
    el("speedSelect").addEventListener("change", () => {
      if (state.replay.playing) startReplay();
    });

    document.querySelectorAll(".phase-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        stopReplay();
        state.replay.phase = tab.dataset.phase;
        document.querySelectorAll(".phase-tab").forEach((t) => t.classList.toggle("active", t === tab));
        applyReplayFrame(-1);
      });
    });

    const query = new URLSearchParams(window.location.search);
    const algoId = query.get("algo");
    const envId = query.get("env");
    if (algoId && getAlgorithm(algoId)) {
      selectAlgorithm(algoId);
      if (envId && getAlgorithm(algoId).envs.includes(envId)) {
        selectEnvironment(envId);
      }
      if (query.get("run") === "1") {
        runExperiment();
      }
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
