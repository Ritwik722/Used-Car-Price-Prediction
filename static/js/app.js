const form = document.getElementById("prediction-form");
const button = document.getElementById("predict-button");
const statusText = document.getElementById("api-status");
const errorBox = document.getElementById("error-message");
const emptyState = document.getElementById("empty-state");
const resultState = document.getElementById("result-state");

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    statusText.textContent = response.ok ? "MODEL READY" : "DATASET REQUIRED";
    if (!response.ok) showError(data.message || "Add the training CSV to the data folder and restart the app.");
  } catch {
    statusText.textContent = "API OFFLINE";
  }
}
function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  resultState.classList.add("hidden");
  emptyState.classList.remove("hidden");
}
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.classList.add("hidden");
  button.disabled = true;
  button.textContent = "Calculating estimate…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        model_year: document.getElementById("model-year").value,
        milage: document.getElementById("milage").value,
        accident: document.getElementById("accident").value
      })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.details || data.error || "Prediction request failed.");
    const price = new Intl.NumberFormat("en-IN", {maximumFractionDigits: 0}).format(data.predicted_price);
    document.getElementById("predicted-price").textContent = price;
    document.getElementById("model-name").textContent = data.model_info?.selected_model || "Trained regression model";
    emptyState.classList.add("hidden");
    resultState.classList.remove("hidden");
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Estimate car price <span>↗</span>';
  }
});
checkHealth();
