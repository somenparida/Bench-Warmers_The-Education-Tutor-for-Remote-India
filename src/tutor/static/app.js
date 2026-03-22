const form = document.getElementById("ask-form");
const statusEl = document.getElementById("status");
const submitBtn = document.getElementById("submit-btn");
const resultEl = document.getElementById("result");
const answerEl = document.getElementById("answer");
const chaptersWrap = document.getElementById("chapters-wrap");
const chaptersEl = document.getElementById("chapters");

const promptTokensEl = document.getElementById("prompt_tokens");
const completionTokensEl = document.getElementById("completion_tokens");
const promptBytesEl = document.getElementById("prompt_bytes");
const estimatedCostEl = document.getElementById("estimated_cost_usd");

function setLoading(isLoading) {
  submitBtn.disabled = isLoading;
  submitBtn.textContent = isLoading ? "Generating..." : "Generate Answer";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  resultEl.classList.add("hidden");
  statusEl.textContent = "Working on your question...";
  setLoading(true);

  const payload = {
    question: document.getElementById("question").value,
    mode: document.getElementById("mode").value,
    model: document.getElementById("model").value,
    top_k_chunks: Number(document.getElementById("top_k_chunks").value),
    top_n_chapters: Number(document.getElementById("top_n_chapters").value),
  };

  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Request failed");
    }

    answerEl.textContent = data.answer;

    if (data.pruned_chapters && data.pruned_chapters.length > 0) {
      chaptersWrap.classList.remove("hidden");
      chaptersEl.textContent = data.pruned_chapters.join(", ");
    } else {
      chaptersWrap.classList.add("hidden");
      chaptersEl.textContent = "";
    }

    promptTokensEl.textContent = data.usage.prompt_tokens;
    completionTokensEl.textContent = data.usage.completion_tokens;
    promptBytesEl.textContent = data.usage.prompt_bytes;
    estimatedCostEl.textContent = Number(data.usage.estimated_cost_usd).toFixed(8);

    resultEl.classList.remove("hidden");
    statusEl.textContent = "Answer generated.";
  } catch (error) {
    statusEl.textContent = `Error: ${error.message}`;
  } finally {
    setLoading(false);
  }
});
