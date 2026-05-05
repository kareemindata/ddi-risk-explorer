// DDI Risk Explorer — two-layer demo client
//
// Layer 1 (DrugBank, 86 relation types) -> POST /predict on the local API
// Layer 2 (TwoSides, multi-label SE)    -> POST /predict_side_effects
//
// In production both endpoints are served by the FastAPI app at
//   src/ddi_risk_explorer/api/main.py
// In the standalone demo we proxy to the public Hugging Face Space using its
// /gradio_api/call/predict endpoint. To keep this single-file deployable,
// the API base is configurable via the data-api-base attribute on the body.

(() => {
  const body = document.body;
  const apiBase = body.dataset.apiBase || "http://localhost:8000";
  const hfSpace = body.dataset.hfSpace || "kareem-khaled/ddi-risk-explorer";

  const PRESETS = {
    "Aspirin × Ibuprofen": ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O"],
    "Warfarin × Aspirin":  ["CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O", "CC(=O)Oc1ccccc1C(=O)O"],
    "Atorvastatin × Clarithromycin": [
      "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O",
      "CC[C@@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@@H]([C@H]2O)N(C)C)[C@](C)(OC)C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O",
    ],
    "Metformin × Lisinopril": [
      "CN(C)C(=N)NC(=N)N",
      "N[C@@H](CCCCN)C(=O)N1CCC[C@H]1C(=O)O",
    ],
  };

  // --- DOM ---------------------------------------------------------------
  const tabs = Array.from(document.querySelectorAll(".tab"));
  const layer1Panel = document.querySelector("#layer1-panel");
  const layer2Panel = document.querySelector("#layer2-panel");
  const presetButtons = document.querySelectorAll(".preset button");

  function setLayer(n) {
    body.dataset.activeLayer = String(n);
    tabs.forEach((t) => t.setAttribute("aria-selected", t.dataset.layer === String(n) ? "true" : "false"));
    layer1Panel.style.display = n === 1 ? "" : "none";
    layer2Panel.style.display = n === 2 ? "" : "none";
  }

  tabs.forEach((t) =>
    t.addEventListener("click", () => setLayer(parseInt(t.dataset.layer, 10)))
  );

  // Preset buttons fill SMILES on the active panel.
  presetButtons.forEach((b) => {
    b.addEventListener("click", () => {
      const [a, c] = PRESETS[b.dataset.preset] || [];
      if (!a || !c) return;
      const layer = parseInt(body.dataset.activeLayer, 10);
      const root = layer === 1 ? layer1Panel : layer2Panel;
      root.querySelector('input[name="smiles_a"]').value = a;
      root.querySelector('input[name="smiles_b"]').value = c;
      const labelByPreset = {
        "Aspirin × Ibuprofen": ["Aspirin", "Ibuprofen"],
        "Warfarin × Aspirin":  ["Warfarin", "Aspirin"],
        "Atorvastatin × Clarithromycin": ["Atorvastatin", "Clarithromycin"],
        "Metformin × Lisinopril": ["Metformin", "Lisinopril"],
      };
      const [na, nb] = labelByPreset[b.dataset.preset] || ["Drug A", "Drug B"];
      root.querySelector('input[name="name_a"]').value = na;
      root.querySelector('input[name="name_b"]').value = nb;
    });
  });

  // --- Layer 1: DrugBank relation type ----------------------------------
  layer1Panel.querySelector("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const root = layer1Panel;
    const result = root.querySelector(".result");
    const button = root.querySelector("button.run");

    const smiles_a = root.querySelector('input[name="smiles_a"]').value.trim();
    const smiles_b = root.querySelector('input[name="smiles_b"]').value.trim();
    const name_a = root.querySelector('input[name="name_a"]').value.trim() || "Drug A";
    const name_b = root.querySelector('input[name="name_b"]').value.trim() || "Drug B";
    const top_k = parseInt(root.querySelector('input[name="top_k"]').value, 10) || 3;

    if (!smiles_a || !smiles_b) {
      renderError(result, "Both SMILES strings are required.");
      return;
    }

    button.disabled = true;
    button.textContent = "Predicting…";
    try {
      const data = await callLayer1({ smiles_a, smiles_b, drug_name_a: name_a, drug_name_b: name_b, top_k });
      renderLayer1(result, data);
    } catch (err) {
      renderError(result, err.message);
    } finally {
      button.disabled = false;
      button.textContent = "Predict interaction type";
    }
  });

  async function callLayer1(payload) {
    // Try the local API first; fall back to the HF Space gradio call.
    try {
      const r = await fetch(`${apiBase}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (r.ok) return await r.json();
      const detail = await r.json().catch(() => ({}));
      throw new Error(detail.detail || `HTTP ${r.status}`);
    } catch (localErr) {
      return await callHFSpace(payload);
    }
  }

  function renderLayer1(root, data) {
    if (data.error) return renderError(root, data.error);
    const html = `
      <div class="result-meta">
        <span><strong>${escape(data.drug_a)}</strong> &times; <strong>${escape(data.drug_b)}</strong></span>
        <span>top ${data.top_predictions.length} of 86 classes</span>
      </div>
      <ol class="predictions">
        ${data.top_predictions.map((p) => `
          <li>
            <span class="rank">${p.rank}</span>
            <div>
              <div>${escape(p.interaction_text)}</div>
              <div class="prob-track"><div class="prob-fill" style="width: ${(p.probability * 100).toFixed(1)}%"></div></div>
            </div>
            <span class="prob-text">${(p.probability * 100).toFixed(1)}%</span>
          </li>`).join("")}
      </ol>
      <p class="disclaimer">${escape(data.disclaimer || defaultDisclaimer())}</p>
    `;
    root.innerHTML = html;
    root.classList.add("show");
  }

  // --- Layer 2: TwoSides side effects -----------------------------------
  layer2Panel.querySelector("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const root = layer2Panel;
    const result = root.querySelector(".result");
    const button = root.querySelector("button.run");

    const smiles_a = root.querySelector('input[name="smiles_a"]').value.trim();
    const smiles_b = root.querySelector('input[name="smiles_b"]').value.trim();
    const name_a = root.querySelector('input[name="name_a"]').value.trim() || "Drug A";
    const name_b = root.querySelector('input[name="name_b"]').value.trim() || "Drug B";
    const top_k = parseInt(root.querySelector('input[name="top_k"]').value, 10) || 10;
    const decision_threshold = parseFloat(root.querySelector('input[name="decision_threshold"]').value) || 0.5;

    if (!smiles_a || !smiles_b) {
      renderError(result, "Both SMILES strings are required.");
      return;
    }

    button.disabled = true;
    button.textContent = "Predicting side effects…";
    try {
      const r = await fetch(`${apiBase}/predict_side_effects`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smiles_a, smiles_b, drug_name_a: name_a, drug_name_b: name_b, top_k, decision_threshold }),
      });
      if (!r.ok) {
        const detail = await r.json().catch(() => ({}));
        if (r.status === 503) {
          throw new Error(
            "Layer 2 head is not deployed yet. The TwoSides sweep " +
            "did not promote a winning checkpoint (gate not cleared). " +
            "See artifacts/metrics/twosides_sweep.json for details."
          );
        }
        throw new Error(detail.detail || `HTTP ${r.status}`);
      }
      const data = await r.json();
      renderLayer2(result, data);
    } catch (err) {
      renderError(result, err.message);
    } finally {
      button.disabled = false;
      button.textContent = "Predict side effects";
    }
  });

  function renderLayer2(root, data) {
    if (data.error) return renderError(root, data.error);
    const html = `
      <div class="result-meta">
        <span><strong>${escape(data.drug_a)}</strong> &times; <strong>${escape(data.drug_b)}</strong></span>
        <span>training threshold ≥${data.training_threshold}</span>
        <span>${data.n_above_threshold} / ${data.label_vocab_size} SEs above ${data.decision_threshold.toFixed(2)}</span>
      </div>
      <ol class="predictions">
        ${data.top_predictions.map((p) => `
          <li>
            <span class="rank">${p.rank}</span>
            <div>
              <div><code>SE #${escape(p.side_effect_id)}</code>${p.above_threshold ? " <span style=\"color:#22c55e;\">●</span>" : ""}</div>
              <div class="prob-track"><div class="prob-fill" style="width: ${(p.probability * 100).toFixed(1)}%"></div></div>
            </div>
            <span class="prob-text">${(p.probability * 100).toFixed(1)}%</span>
          </li>`).join("")}
      </ol>
      <p class="disclaimer">${escape(data.disclaimer || defaultDisclaimer())}</p>
    `;
    root.innerHTML = html;
    root.classList.add("show");
  }

  // --- Hugging Face fallback for Layer 1 only ---------------------------
  async function callHFSpace(payload) {
    const callRes = await fetch(`https://${hfSpace.replace("/", "-")}.hf.space/gradio_api/call/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        data: [payload.smiles_a, payload.smiles_b, payload.drug_name_a, payload.drug_name_b, payload.top_k],
      }),
    });
    if (!callRes.ok) throw new Error(`HF Space call failed: HTTP ${callRes.status}`);
    const { event_id } = await callRes.json();
    if (!event_id) throw new Error("HF Space did not return event_id");

    const streamRes = await fetch(`https://${hfSpace.replace("/", "-")}.hf.space/gradio_api/call/predict/${event_id}`);
    if (!streamRes.ok) throw new Error(`HF Space stream failed: HTTP ${streamRes.status}`);
    const text = await streamRes.text();
    const match = text.match(/data: (.*)\n/);
    if (!match) throw new Error("HF Space stream returned no data");
    const parsed = JSON.parse(match[1]);
    return Array.isArray(parsed) ? parsed[0] : parsed;
  }

  // --- helpers ----------------------------------------------------------
  function renderError(root, msg) {
    root.innerHTML = `<div class="error">${escape(msg)}</div>`;
    root.classList.add("show");
  }

  function escape(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, (ch) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch])
    );
  }

  function defaultDisclaimer() {
    return "Research and educational use only. Predictions must not guide medical or clinical decisions.";
  }

  // Initialize on Layer 1
  setLayer(1);
})();
