/**
 * SensingBee v2 REST API client (vanilla ES6, zero external dependencies).
 */

export class ApiError extends Error {
  constructor(message, status, detail = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    if (data && typeof data === "object") {
      if (typeof data.detail === "string") {
        message = data.detail;
      } else if (Array.isArray(data.detail)) {
        message = data.detail
          .map((item) => {
            const loc = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
            return loc ? `${loc}: ${item.msg}` : item.msg;
          })
          .join("; ");
      }
    } else if (typeof data === "string" && data.trim()) {
      message = data.trim();
    }
    throw new ApiError(message, response.status, data);
  }

  return data;
}

export async function getHealth() {
  return requestJson("/api/health", { method: "GET" });
}

export async function listDatasets() {
  return requestJson("/api/datasets", { method: "GET" });
}

export async function getDataset(datasetId) {
  return requestJson(`/api/datasets/${encodeURIComponent(datasetId)}`, {
    method: "GET",
  });
}

export async function loadNewcastleDemo() {
  return requestJson("/api/datasets/demo/newcastle", { method: "POST" });
}

export async function uploadDataset(uploadRequest) {
  return requestJson("/api/datasets/upload", {
    method: "POST",
    body: JSON.stringify(uploadRequest),
  });
}

export async function runExperiment(spec) {
  return requestJson("/api/experiments/run", {
    method: "POST",
    body: JSON.stringify(spec),
  });
}

export async function getExperiment(experimentId) {
  return requestJson(`/api/experiments/${encodeURIComponent(experimentId)}`, {
    method: "GET",
  });
}

export async function getExperimentGeoJSON(experimentId) {
  return requestJson(
    `/api/experiments/${encodeURIComponent(experimentId)}/geojson`,
    { method: "GET" }
  );
}
