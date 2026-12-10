const SAMPLE_ARTICLES = {
  Business:
    "Global equity markets rallied on Thursday after central bank officials signaled a pause in interest rate hikes, boosting investor confidence across banking, retail, and manufacturing stocks.",
  Technology:
    "Semiconductor manufacturers unveiled next-generation AI accelerator chips built on a 2-nanometer process, promising double the compute efficiency for cloud data centers and edge devices.",
  Sports:
    "The national cricket team sealed a thrilling five-wicket victory in the final over of the championship match after an unbeaten century from the captain.",
  Politics:
    "Parliamentary lawmakers debated the new fiscal budget bill today, focusing on infrastructure spending, tax reforms, and renewable energy subsidies.",
  Entertainment:
    "The acclaimed independent film swept four major awards at the international cinema festival, earning praise for its screenplay and orchestral score.",
};

const apiUrlInput = document.getElementById("apiUrlInput");
const reconnectBtn = document.getElementById("reconnectBtn");
const apiStatusDot = document.getElementById("apiStatusDot");
const apiStatusText = document.getElementById("apiStatusText");

const samplePills = document.getElementById("samplePills");
const articleInput = document.getElementById("articleInput");
const wordCount = document.getElementById("wordCount");
const clearBtn = document.getElementById("clearBtn");
const classifyBtn = document.getElementById("classifyBtn");
const classifyBtnText = document.getElementById("classifyBtnText");
const errorBanner = document.getElementById("errorBanner");

const emptyState = document.getElementById("emptyState");
const resultPanel = document.getElementById("resultPanel");
const latencyBadge = document.getElementById("latencyBadge");
const predCategory = document.getElementById("predCategory");
const predConfidence = document.getElementById("predConfidence");
const predModelName = document.getElementById("predModelName");
const probBars = document.getElementById("probBars");

const refreshMetricsBtn = document.getElementById("refreshMetricsBtn");
const leaderboardBody = document.getElementById("leaderboardBody");

function getApiBase() {
  return apiUrlInput.value.trim().replace(/\/+$/, "");
}

function updateWordCount() {
  const words = articleInput.value.trim().split(/\s+/).filter(Boolean).length;
  wordCount.textContent = `${words} word${words === 1 ? "" : "s"}`;
}

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function hideError() {
  errorBanner.classList.add("hidden");
}

async function checkApiHealth() {
  apiStatusDot.className = "dot";
  apiStatusText.textContent = "Connecting...";
  try {
    const res = await fetch(`${getApiBase()}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.status === "healthy" && data.model_loaded) {
      apiStatusDot.className = "dot online";
      apiStatusText.textContent = "API Online";
    } else {
      apiStatusDot.className = "dot";
      apiStatusText.textContent = "Model Loading";
    }
  } catch {
    apiStatusDot.className = "dot offline";
    apiStatusText.textContent = "API Offline / Waking";
  }
}

async function loadLeaderboard() {
  leaderboardBody.innerHTML =
    '<tr><td colspan="8" class="table-loading">Loading benchmark metrics from API...</td></tr>';
  try {
    const res = await fetch(`${getApiBase()}/model-info`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    const runs = data.all_runs || [];
    if (!runs.length) {
      leaderboardBody.innerHTML =
        '<tr><td colspan="8" class="table-loading">No MLflow runs found.</td></tr>';
      return;
    }

    const bestName = data.best_model?.run_name;
    leaderboardBody.innerHTML = runs
      .map((r) => {
        const isBest = r.run_name === bestName;
        return `
          <tr class="${isBest ? "best-row" : ""}">
            <td><strong>${r.run_name}</strong>${isBest ? '<span class="badge-best">BEST</span>' : ""}</td>
            <td>${r.vectorizer}</td>
            <td>${r.classifier}</td>
            <td>${(r.accuracy * 100).toFixed(2)}%</td>
            <td>${(r.precision * 100).toFixed(2)}%</td>
            <td>${(r.recall * 100).toFixed(2)}%</td>
            <td>${(r.f1_weighted * 100).toFixed(2)}%</td>
            <td>${r.train_time_seconds}s</td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    leaderboardBody.innerHTML = `<tr><td colspan="8" class="table-loading">Could not load metrics (${err.message}). If Render is sleeping, click Refresh in a few seconds.</td></tr>`;
  }
}

async function classifyArticle() {
  hideError();
  const text = articleInput.value.trim();
  if (text.length < 10) {
    showError("Please enter at least 10 characters of news text.");
    return;
  }

  classifyBtn.disabled = true;
  classifyBtnText.textContent = "Classifying...";
  const t0 = performance.now();

  try {
    const res = await fetch(`${getApiBase()}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }

    const elapsedMs = Math.round(performance.now() - t0);
    latencyBadge.textContent = `${elapsedMs} ms`;
    predCategory.textContent = data.category;
    predConfidence.textContent = `${(data.confidence * 100).toFixed(1)}%`;
    predModelName.textContent = data.model_name;

    const sortedProbs = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
    probBars.innerHTML = sortedProbs
      .map(
        ([cat, prob]) => `
        <div class="prob-item">
          <div class="prob-item-head">
            <span>${cat}</span>
            <span>${(prob * 100).toFixed(1)}%</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill" style="width: ${(prob * 100).toFixed(1)}%"></div>
          </div>
        </div>
      `
      )
      .join("");

    emptyState.classList.add("hidden");
    resultPanel.classList.remove("hidden");
  } catch (err) {
    showError(`Prediction failed: ${err.message}`);
  } finally {
    classifyBtn.disabled = false;
    classifyBtnText.textContent = "Classify Article";
  }
}

// Event listeners
samplePills.addEventListener("click", (e) => {
  const btn = e.target.closest(".pill");
  if (!btn) return;
  document.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
  btn.classList.add("active");
  articleInput.value = SAMPLE_ARTICLES[btn.dataset.category] || "";
  updateWordCount();
  hideError();
});

articleInput.addEventListener("input", updateWordCount);
articleInput.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    classifyArticle();
  }
});

clearBtn.addEventListener("click", () => {
  articleInput.value = "";
  updateWordCount();
  hideError();
});

classifyBtn.addEventListener("click", classifyArticle);
reconnectBtn.addEventListener("click", () => {
  checkApiHealth();
  loadLeaderboard();
});
refreshMetricsBtn.addEventListener("click", loadLeaderboard);

// Initial load
articleInput.value = SAMPLE_ARTICLES.Business;
updateWordCount();
checkApiHealth();
loadLeaderboard();
