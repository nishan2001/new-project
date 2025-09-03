let ratingChart = null;
let sentimentChart = null;

// Fetch restaurant names for autocomplete
async function fetchRestaurants() {
  const res = await fetch("/api/restaurants");
  const names = await res.json();
  const dl = document.querySelector("#restaurants");
  dl.innerHTML = "";
  names.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n;
    dl.appendChild(opt);
  });
}

// Ensure chart is fully reset and created
function ensureChart(ctx, type, data, options = {}) {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  if (ctx.canvas.id === "ratingChart" && ratingChart) { ratingChart.destroy(); ratingChart = null; }
  if (ctx.canvas.id === "sentimentChart" && sentimentChart) { sentimentChart.destroy(); sentimentChart = null; }

  const chart = new Chart(ctx, { type, data, options });
  if (ctx.canvas.id === "ratingChart") ratingChart = chart;
  if (ctx.canvas.id === "sentimentChart") sentimentChart = chart;
}

// Search and display data
async function search() {
  const input = document.querySelector("#restaurant");
  const status = document.querySelector("#status");
  const name = input.value.trim();
  if (!name) return;

  document.querySelector("#examplesPos").innerHTML = "";
  document.querySelector("#examplesNeg").innerHTML = "";
  status.textContent = "Loading…";

  try {
    const res = await fetch(`/api/summary?restaurant=${encodeURIComponent(name)}`);
    if (!res.ok) throw new Error("Not found");
    const data = await res.json();

    // KPIs
    document.querySelector("#displayName").textContent = data.restaurant;
    document.querySelector("#totalReviews").textContent = data.total_reviews;
    document.querySelector("#avgRating").textContent = data.average_rating;
    document.querySelector("#posCount").textContent = data.positive;
    document.querySelector("#negCount").textContent = data.negative;

    // Rating chart
    const labels = ["1","2","3","4","5"];
    const values = labels.map(k => data.rating_counts[k] || 0);
    ensureChart(
      document.getElementById("ratingChart").getContext("2d"),
      "bar",
      { labels, datasets: [{ label:"Count", data: values }] },
      { responsive:true, plugins:{ legend:{ display:false } }, scales:{ y:{ beginAtZero:true, ticks:{ precision:0 } } } }
    );

    // Sentiment chart
    ensureChart(
      document.getElementById("sentimentChart").getContext("2d"),
      "doughnut",
      { labels:["Positive","Negative"], datasets:[{ data:[data.positive,data.negative] }] },
      { responsive:true, plugins:{ legend:{ position:"bottom" } } }
    );

    // Example reviews
    const posUl = document.querySelector("#examplesPos");
    const negUl = document.querySelector("#examplesNeg");
    (data.examples.positive || []).forEach(t => { const li=document.createElement("li"); li.textContent=t; posUl.appendChild(li); });
    (data.examples.negative || []).forEach(t => { const li=document.createElement("li"); li.textContent=t; negUl.appendChild(li); });

    status.textContent = "Done";
  } catch(e) {
    status.textContent = "Not found";
    document.querySelector("#displayName").textContent = "—";
    document.querySelector("#totalReviews").textContent = "0";
    document.querySelector("#avgRating").textContent = "0.0";
    document.querySelector("#posCount").textContent = "0";
    document.querySelector("#negCount").textContent = "0";
    document.querySelector("#examplesPos").innerHTML = "";
    document.querySelector("#examplesNeg").innerHTML = "";
    if (ratingChart){ ratingChart.destroy(); ratingChart=null; }
    if (sentimentChart){ sentimentChart.destroy(); sentimentChart=null; }
  }
}

// Predict review sentiment (uses scratch SVM on server)
async function predictReview() {
  const reviewText = document.querySelector("#newReview").value.trim();
  const resultEl = document.querySelector("#predictedSentiment");
  if (!reviewText) { resultEl.textContent = "Please enter a review!"; return; }

  resultEl.textContent = "Analyzing...";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review: reviewText })
    });
    const data = await res.json();
    resultEl.textContent = data.sentiment || "Error";
  } catch(e) {
    resultEl.textContent = "Error predicting sentiment";
  }
}

// Fetch top-N recommendations
async function fetchRecommendations() {
  const res = await fetch("/api/recommend?n=5");
  const recs = await res.json();

  const list = document.querySelector("#recList");
  list.innerHTML = "";
  recs.forEach(r => {
    const li = document.createElement("li");
    li.innerHTML = `<strong>${r.restaurant}</strong> (⭐ ${r.average_rating}, 👍 ${(r.positive_ratio*100).toFixed(1)}%, Reviews: ${r.total_reviews}, Score: ${r.score})`;
    list.appendChild(li);
  });
}

// Initialize
document.addEventListener("DOMContentLoaded", async () => {
  await fetchRestaurants();
  document.querySelector("#searchBtn").addEventListener("click", search);
  document.querySelector("#restaurant").addEventListener("keydown", (e)=>{ if(e.key==="Enter") search(); });
  document.querySelector("#predictBtn").addEventListener("click", predictReview);
  document.querySelector("#recBtn").addEventListener("click", fetchRecommendations);
});
