import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

const API = "http://127.0.0.1:8000";

function App() {
  const [health, setHealth] = useState(null);
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [method, setMethod] = useState("udar");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    fetch(API + "/health")
      .then(async (response) => {
        if (!response.ok) throw new Error("Backend unavailable");
        return response.json();
      })
      .then(setHealth)
      .catch(() => setHealth({ status: "offline" }));
  }, []);

  function choose(event) {
    const selected = event.target.files && event.target.files[0];
    if (!selected) return;
    if (selected.size > 20 * 1024 * 1024) {
      setError("Image must be smaller than 20 MB.");
      return;
    }
    if (preview) URL.revokeObjectURL(preview);
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  }

  async function run() {
    if (!file) {
      setError("Please upload a rainy image first.");
      return;
    }
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const form = new FormData();
      form.append("file", file);
      form.append("method", method);
      const response = await fetch(API + "/restore", {
        method: "POST",
        body: form
      });
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(detail);
      }
      const data = await response.json();
      if (!data.restored) throw new Error("Restored image missing from API response.");
      setResult({
        restored: data.restored,
        uncertainty: data.uncertainty || null,
        device: data.device || "Unknown",
        method: data.method || method
      });
    } catch (err) {
      setError(err.message || "Restoration failed.");
    } finally {
      setBusy(false);
    }
  }

  const modelLoaded = health && health.udar_loaded === true;

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand"><i>U</i><span>UDAR<small>RESTORATION LAB</small></span></div>
        <p className="navlabel">WORKSPACE</p>
        <div className="nav active">◈ &nbsp; Image restoration</div>
        <div className="nav">▦ &nbsp; Model evaluation</div>
        <div className="nav">◉ &nbsp; Uncertainty analysis</div>
        <div className="sidefoot">Research prototype · v1.0</div>
      </aside>
      <main>
        <header>
          <div><small className="kicker">COMPUTER VISION / IMAGE RESTORATION</small>
            <h1>Restoration workspace</h1><p>Remove rain degradation and inspect model uncertainty.</p>
          </div>
          <span className={"api " + (health && health.status === "ok" ? "on" : "off")}>
            ● {health && health.status === "ok" ? "API connected" : "API disconnected"}
          </span>
        </header>
        <section className="hero">
          <div><small>UNCERTAINTY-AWARE IMAGE RESTORATION</small>
            <h2>See beyond the rain.</h2>
            <p>Run trained UDARNet or compare classical inpainting baselines. Inspect restored images and model uncertainty.</p>
            <div className="tags"><span>UDARNet</span><span>Pixel-level uncertainty</span><span>Restoration baselines</span></div>
          </div>
          <div className="orb">UDAR<small>AI</small></div>
        </section>
        <section className="card">
          <div className="secthead"><div><small className="kicker">01 / INPUT</small>
            <h3>Configure restoration</h3><p>Upload one rainy image to start an inference run.</p>
          </div></div>
          <label className="drop">
            <input type="file" accept="image/png,image/jpeg,image/webp" onChange={choose}/>
            <b>↑</b><strong>{file ? file.name : "Choose a rainy image"}</strong>
            <small>{file ? (file.size / 1048576).toFixed(2) + " MB · ready to process" : "PNG, JPG or WEBP · maximum 20 MB"}</small>
          </label>
          <div className="controls">
            <label>RESTORATION MODEL
              <select value={method} onChange={(e) => {setMethod(e.target.value); setResult(null); setError("");}}>
                <option value="udar">UDARNet — Deep Learning</option>
                <option value="v1_telea">V1 Mask + Telea</option>
                <option value="v1_ns">V1 Mask + Navier–Stokes</option>
                <option value="v2_telea">V2 Mask + Telea</option>
                <option value="v2_ns">V2 Mask + Navier–Stokes</option>
              </select>
            </label>
            <div className="model-status"><b>UDARNet model</b>
              <small>{!health || health.status !== "ok" ? "Checking backend..." :
                modelLoaded ? "Loaded · " + health.device : "Not loaded — check backend"}</small>
            </div>
            <button disabled={!file || busy || !health || health.status !== "ok"} onClick={run}>
              {busy ? "Processing..." : "Run restoration ↗"}
            </button>
          </div>
          {error && <div className="error">Restoration failed: {error}</div>}
        </section>
        <section className="results">
          <div className="secthead"><div><small className="kicker">02 / OUTPUT</small>
            <h3>Visual comparison</h3><p>Compare the input, restored image and uncertainty map.</p>
          </div>
          {result && <span className="done">✓ INFERENCE COMPLETE</span>}</div>
          <div className="images">
            <Panel title="Rainy input" src={preview} empty="Uploaded image appears here"/>
            <Panel title="Restored output" src={result && result.restored} empty="Restoration appears here"/>
            <Panel title="Predicted uncertainty" src={result && result.uncertainty}
              empty={method === "udar" ? "Uncertainty map appears here" : "Available with UDARNet"}/>
          </div>
          {result && <div className="downloads">
            <a href={result.restored} download="udar_restored.png">↓ Download restored image</a>
            {result.uncertainty && <a href={result.uncertainty} download="udar_uncertainty.png">↓ Download uncertainty map</a>}
            <span>Inference device: <b>{result.device}</b></span>
          </div>}
        </section>
        <footer>UDAR research prototype. Uncertainty maps are normalized visualizations, not calibrated probabilities. Restoration quality must be validated using appropriate image and detection metrics.</footer>
      </main>
    </div>
  );
}

function Panel({ title, src, empty }) {
  return <div className="panel"><b>{title}</b>{src ?
    <img src={src} alt={title}/> : <div className="placeholder">▧<small>{empty}</small></div>}</div>;
}

createRoot(document.getElementById("root")).render(<App />);
