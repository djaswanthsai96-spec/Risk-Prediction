import axios from "axios";

const API_BASE = process.env.REACT_APP_API_BASE || "http://localhost:8000";

export async function predictCsv(file) {
  const form = new FormData();
  form.append("file", file);
  const resp = await axios.post(`${API_BASE}/predict`, form, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return resp.data;
}

export async function predictRecord(record) {
  const resp = await axios.post(`${API_BASE}/predict`, record);
  return resp.data;
}