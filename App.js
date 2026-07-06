import React, { useState } from "react";
import { predictCsv } from "./api";
import Papa from "papaparse";

export default function App() {
  const [file, setFile] = useState(null);
  const [preds, setPreds] = useState([]);
  const [loading, setLoading] = useState(false);

  async function onUpload(e) {
    e.preventDefault();
    if (!file) return;
    setLoading(true);
    try {
      const data = await predictCsv(file);
      setPreds(data);
    } catch (err) {
      alert("Prediction failed: " + (err?.response?.data?.detail || err.message));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ padding: 24 }}>
      <h1>Warranty Risk Predictor</h1>
      <form onSubmit={onUpload}>
        <input type="file" accept=".csv" onChange={(e) => setFile(e.target.files[0])} />
        <button type="submit" disabled={loading}>Predict CSV</button>
      </form>

      <h2>Predictions</h2>
      {preds.length === 0 && <div>No predictions yet.</div>}
      {preds.length > 0 && (
        <table border="1" cellPadding="6">
          <thead>
            <tr>
              {Object.keys(preds[0]).map((h) => <th key={h}>{h}</th>)}
            </tr>
          </thead>
          <tbody>
            {preds.map((r, i) => (
              <tr key={i}>
                {Object.values(r).map((v, j) => <td key={j}>{String(v)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}