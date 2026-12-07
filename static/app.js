"use strict";

const $ = (id) => document.getElementById(id);
const state = {meta: null, prediction: null, reportLoaded: false, busy: false};
const inr = new Intl.NumberFormat("en-IN", {style: "currency", currency: "INR", maximumFractionDigits: 0});
const decimal = new Intl.NumberFormat("en-IN", {maximumFractionDigits: 3});
const count = new Intl.NumberFormat("en-IN", {maximumFractionDigits: 0});

async function requestJSON(url, options = {}) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request could not be completed.");
  return data;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showError(id, message) {
  const node = $(id);
  node.textContent = message || "";
  node.hidden = !message;
}

function methodLabel(id) {
  return state.meta.methods.find(method => method.id === id)?.label || id;
}

function fieldHint(field) {
  if (/year/i.test(field.name)) return `Age is calculated relative to ${state.meta.reference_year}.`;
  if (/km|kilomet|distance/i.test(field.name)) return "Total distance travelled, in kilometres.";
  if (/owner/i.test(field.name)) return "Choose the ownership category in the listing.";
  if (/seller/i.test(field.name)) return "Who is selling this vehicle?";
  if (/transmission/i.test(field.name)) return "The vehicle’s gearbox type.";
  if (/fuel/i.test(field.name)) return "Choose the fuel used by the vehicle.";
  return field.description || "";
}

function buildForm() {
  const container = $("vehicle-fields");
  container.replaceChildren();
  state.meta.fields.forEach(field => {
    const wrapper = element("div", "field");
    const label = element("label", "", field.label);
    const id = `input-${field.name}`;
    label.htmlFor = id;
    const input = element(field.type === "select" ? "select" : "input");
    input.id = id;
    input.name = field.name;
    input.required = true;
    input.setAttribute("aria-describedby", `${id}-hint`);
    if (field.type === "select") {
      field.options.forEach(option => {
        const value = typeof option === "object" ? option.value : option;
        const optionNode = element("option", "", typeof option === "object" ? option.label : option);
        optionNode.value = value;
        input.append(optionNode);
      });
    } else {
      input.type = "number";
      input.inputMode = "numeric";
      input.step = field.type === "integer" ? "1" : "any";
      if (field.min !== undefined) input.min = field.min;
      if (field.max !== undefined) input.max = field.max;
    }
    input.value = field.default;
    const hint = element("p", "field-hint", fieldHint(field));
    hint.id = `${id}-hint`;
    wrapper.append(label, input, hint);
    container.append(wrapper);
  });
  const methods = $("method-options");
  methods.replaceChildren();
  state.meta.methods.forEach((method, index) => {
    const label = element("label", "method-choice");
    const input = element("input");
    input.type = "radio";
    input.name = "method";
    input.value = method.id;
    input.checked = index === 0;
    label.append(input, element("span", "", method.label));
    methods.append(label);
  });
  $("predict-button").disabled = false;
}

function getInputs() {
  const payload = {};
  state.meta.fields.forEach(field => {
    const input = $(`input-${field.name}`);
    payload[field.name] = field.type === "select" ? input.value : Number(input.value);
  });
  payload.method = document.querySelector('input[name="method"]:checked').value;
  return payload;
}

function signedINR(value) {
  if (Math.abs(value) < 0.5) return inr.format(0);
  return (value > 0 ? "+" : "−") + inr.format(Math.abs(value));
}

function renderPrediction(data, example = false) {
  state.prediction = data;
  const negative = data.prediction_inr < 0;
  document.querySelector(".estimate-panel").classList.remove("estimate-stale");
  $("estimate-heading").textContent = negative ? "Raw model output" : "Estimated selling price";
  $("price-value").textContent = `${negative ? "−" : ""}₹${Math.abs(data.prediction_lakh).toFixed(2)} lakh`;
  $("price-full").textContent = `${inr.format(data.prediction_inr)} · before any rounding to a sale price`;
  $("estimate-method").textContent = methodLabel(data.method);
  $("estimate-status").textContent = negative ? "Outside a useful price range" : example ? "Example vehicle · edit the details to explore" : "Estimate updated from your inputs";
  $("estimate-reference").textContent = `Reference year ${data.reference_year}`;
  const warnings = [...(data.warnings || [])];
  if (negative && !warnings.some(warning => /negative/i.test(warning))) warnings.unshift("The model returned a negative price. This is not a usable valuation. The raw result is displayed so the model’s limitation stays visible.");
  const warningNode = $("prediction-warning");
  warningNode.replaceChildren(...warnings.map(warning => element("p", "", warning)));
  warningNode.hidden = warnings.length === 0;
  const list = $("contribution-list");
  list.replaceChildren();
  data.contributions.forEach(contribution => {
    const isIntercept = /intercept/i.test(contribution.feature + contribution.label);
    const row = element("div", `contribution-row${isIntercept ? " intercept" : ""}`);
    const heading = element("div", "contribution-heading");
    heading.append(element("span", "contribution-name", contribution.label), element("span", `contribution-value${contribution.contribution_inr < 0 ? " negative" : ""}`, signedINR(contribution.contribution_inr)));
    row.append(heading, element("p", "contribution-explanation", contribution.explanation));
    list.append(row);
  });
  const total = element("div", "contribution-total");
  total.append(element("span", "", "Raw predicted price"), element("span", "", inr.format(data.prediction_inr)));
  list.append(total);
  $("predict-button").firstElementChild.textContent = "Calculate estimate";
}

async function calculate(example = false) {
  if (state.busy || !state.meta) return;
  state.busy = true;
  showError("form-error", "");
  $("predict-button").disabled = true;
  $("predict-button").firstElementChild.textContent = "Calculating…";
  try {
    const data = await requestJSON("/api/predict", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(getInputs())});
    renderPrediction(data, example);
  } catch (error) {
    showError("form-error", error.message);
    $("predict-button").firstElementChild.textContent = "Try estimate again";
  } finally {
    state.busy = false;
    $("predict-button").disabled = false;
  }
}

function renderMetricSummary(metrics) {
  const dataset = metrics.dataset;
  const summary = $("report-summary");
  summary.replaceChildren();
  const values = [
    [count.format(dataset.clean_rows), "Listings after cleaning"],
    [count.format(dataset.train_rows), "Training rows"],
    [count.format(dataset.test_rows), "Held-out test rows"],
    [String(dataset.reference_year), "Fixed reference year"],
  ];
  values.forEach(([value, label]) => {
    const item = element("div", "summary-item");
    item.append(element("strong", "", value), element("span", "", label));
    summary.append(item);
  });
  const labels = {normal_equation: "Normal Equation · from scratch", gradient_descent: "Gradient descent · from scratch", sklearn: "scikit-learn · benchmark", mean_baseline: "Training-mean baseline"};
  const body = $("metrics-body");
  body.replaceChildren();
  Object.entries(labels).forEach(([key, label]) => {
    if (!metrics.models[key]) return;
    const row = element("tr");
    const values = metrics.models[key].test;
    row.append(element("td", "", label));
    ["mse", "rmse", "mae", "r2"].forEach(metric => row.append(element("td", "", Number(values[metric]).toFixed(3))));
    body.append(row);
  });
  const residuals = metrics.residuals;
  const p = residuals.shapiro_wilk.p_value;
  const pText = p < 0.001 ? "below 0.001" : p.toFixed(4);
  $("residual-summary").textContent = `${residuals.normality_conclusion} The Shapiro–Wilk p-value is ${pText}. Residual skewness is ${decimal.format(residuals.skewness)} and excess kurtosis is ${decimal.format(residuals.excess_kurtosis)}. The test set contains ${count.format(residuals.negative_test_predictions)} negative raw prediction${residuals.negative_test_predictions === 1 ? "" : "s"}. Read these checks together with the plots.`;
}

function renderFigures(figures) {
  const descriptions = {
    actual_vs_predicted: ["Observed and predicted prices", "Points near the diagonal indicate smaller prediction errors. Systematic departures show where the model misses."],
    residuals_vs_fitted: ["Residuals versus fitted prices", "Look for patterns and changing error spread. A flat, roughly even band around zero supports the model assumptions."],
    residual_histogram: ["Distribution of residuals", "The histogram reveals asymmetry, heavy tails, and unusual errors."],
    residual_qq: ["Normal Q–Q plot", "If residuals were approximately Normal, the points would follow the reference line. Tail departures matter."],
    learning_curve: ["Gradient-descent loss", "The training loss should decrease and settle as the iterative solution approaches the minimum."],
    coefficients: ["Learned feature weights", "Weights describe conditional associations. Interpret each scale and reference category before comparing effects."],
  };
  const grid = $("figure-grid");
  grid.replaceChildren();
  const ordered = Object.keys(descriptions).map(key => `${key}.png`).filter(name => figures.includes(name));
  ordered.forEach(filename => {
    const key = filename.replace(/\.png$/, "");
    const [title, description] = descriptions[key];
    const card = element("figure", "figure-card");
    const img = element("img");
    img.src = `/figures/${encodeURIComponent(filename)}`;
    img.alt = `${title}. ${description}`;
    img.loading = "lazy";
    card.append(img, element("figcaption", "", title), element("p", "", description));
    grid.append(card);
  });
}

function renderCoefficients(coefficients) {
  const body = $("coefficients-body");
  body.replaceChildren();
  coefficients.forEach(coefficient => {
    const row = element("tr");
    row.append(element("td", "", coefficient.label), element("td", "", signedINR(coefficient.coefficient_inr)), element("td", "", coefficient.explanation));
    body.append(row);
  });
}

async function loadReport() {
  if (state.reportLoaded) return;
  try {
    const report = await requestJSON("/api/results");
    renderMetricSummary(report.metrics);
    renderFigures(report.figures);
    renderCoefficients(report.coefficients.normal_equation);
    $("metrics-json").textContent = JSON.stringify(report.metrics, null, 2);
    state.reportLoaded = true;
  } catch (error) {
    showError("report-error", error.message);
  }
}

function selectTab(button, moveFocus = false) {
  document.querySelectorAll('[role="tab"]').forEach(tab => {
    const active = tab === button;
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
    $(tab.getAttribute("aria-controls")).hidden = !active;
  });
  if (moveFocus) button.focus();
  if (button.dataset.panel === "report") loadReport();
}

document.querySelectorAll('[role="tab"]').forEach(button => {
  button.addEventListener("click", () => selectTab(button));
  button.addEventListener("keydown", event => {
    const tabs = [...document.querySelectorAll('[role="tab"]')];
    const current = tabs.indexOf(button);
    const indices = {ArrowRight: (current + 1) % tabs.length, ArrowLeft: (current + tabs.length - 1) % tabs.length, Home: 0, End: tabs.length - 1};
    if (event.key in indices) {
      event.preventDefault();
      selectTab(tabs[indices[event.key]], true);
    }
  });
});

$("prediction-form").addEventListener("submit", event => {
  event.preventDefault();
  calculate();
});

$("prediction-form").addEventListener("input", () => {
  if (!state.prediction) return;
  document.querySelector(".estimate-panel").classList.add("estimate-stale");
  $("estimate-status").textContent = "Previous estimate · inputs have changed";
  $("predict-button").firstElementChild.textContent = "Update estimate";
});

$("reset-button").addEventListener("click", () => {
  if (!state.meta || state.busy) return;
  buildForm();
  calculate(true);
});

async function initialise() {
  try {
    state.meta = await requestJSON("/api/meta");
    $("snapshot-note").textContent = `Historical CarDekho listings · fixed reference year ${state.meta.reference_year}. This is an educational estimate; prices in today’s market can differ.`;
    buildForm();
    await calculate(true);
  } catch (error) {
    $("snapshot-note").textContent = "The model is unavailable. See the setup guide to rebuild the saved results.";
    showError("form-error", error.message);
  }
}

initialise();
