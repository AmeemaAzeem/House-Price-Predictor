const API_URL = "http://localhost:5000/predict";

const form = document.getElementById("predict-form");
const resultContent = document.getElementById("result-content");
const errorBox = document.getElementById("error");

const fmt = (n) =>
  n.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  errorBox.style.display = "none";

  const payload = {
    sqft: document.getElementById("sqft").value,
    bedrooms: document.getElementById("bedrooms").value,
    bathrooms: document.getElementById("bathrooms").value,
    age_years: document.getElementById("age_years").value,
    lot_size: document.getElementById("lot_size").value,
    garage_spaces: document.getElementById("garage_spaces").value,
    location_score: document.getElementById("location_score").value,
    condition_score: document.getElementById("condition_score").value,
  };

  resultContent.innerHTML = `<p class="empty-state">— · calculating · —</p>`;

  try {
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Prediction failed");
    }

    resultContent.innerHTML = `
      <div class="price-callout">Estimated value</div>
      <div class="price-value">${fmt(data.predicted_price)}</div>
      <div class="price-range">Likely range ${fmt(data.range_low)} – ${fmt(data.range_high)}</div>
    `;
  } catch (err) {
    errorBox.textContent = `Error: ${err.message}. Is the backend running on localhost:5000?`;
    errorBox.style.display = "block";
    resultContent.innerHTML = `<p class="empty-state">— · no estimate · —</p>`;
  }
});
