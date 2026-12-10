import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  CheckCircle2,
  ImagePlus,
  ScanLine,
  ShieldAlert,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { apiRequest } from "../api/client";
import KZPlateBadge from "../components/KZPlateBadge";

export default function TestPage() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [cvHealth, setCvHealth] = useState(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    apiRequest("/api/gate/cv-health")
      .then((data) => setCvHealth(data))
      .catch(() => setCvHealth({ reachable: false }));
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  function handleFileSelected(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setError("Please select an image file (JPG, PNG, WEBP, or BMP).");
      return;
    }
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setError("");
    setResult(null);
  }

  function handleClear() {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl("");
    setError("");
    setResult(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  async function handleRunTest(e) {
    e.preventDefault();
    if (!selectedFile || loading) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const data = await apiRequest("/api/gate/test-image", {
        method: "POST",
        body: formData,
      });
      setResult(data);
    } catch (err) {
      setError(err.message || "Failed to analyze the image.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      {/* Header Card */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-600">
              <ScanLine className="h-3.5 w-3.5 text-emerald-600" />
              CV Gate Simulation (In-Memory Only)
            </div>
            <h1 className="text-2xl font-bold text-slate-900">
              Test Number Plate Recognition
            </h1>
            <p className="max-w-2xl text-sm text-slate-500">
              Attach a vehicle or license plate photo to test the Computer Vision service
              against your household&apos;s active registered plates. Neither the backend nor the
              CV service stores uploaded images or creates access log entries.
            </p>
          </div>

          <div className="shrink-0">
            <span
              className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold ${
                cvHealth?.reachable
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                  : cvHealth === null
                    ? "border-slate-200 bg-slate-50 text-slate-500"
                    : "border-amber-200 bg-amber-50 text-amber-700"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  cvHealth?.reachable
                    ? "bg-emerald-500"
                    : cvHealth === null
                      ? "bg-slate-400"
                      : "bg-amber-500"
                }`}
              />
              {cvHealth?.reachable
                ? "CV Service Online"
                : cvHealth === null
                  ? "Checking CV Service..."
                  : "CV Service Offline"}
            </span>
          </div>
        </div>
      </section>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Upload Form */}
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs lg:col-span-6">
          <h2 className="mb-4 text-base font-bold text-slate-900">
            1. Attach Vehicle Image
          </h2>

          <form onSubmit={handleRunTest} className="space-y-4">
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const dropped = e.dataTransfer.files?.[0];
                if (dropped) handleFileSelected(dropped);
              }}
              onClick={() => fileInputRef.current?.click()}
              className={`flex min-h-[240px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-5 text-center transition ${
                isDragging
                  ? "border-emerald-500 bg-emerald-50/60"
                  : "border-slate-200 bg-slate-50 hover:border-slate-300 hover:bg-slate-100/70"
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => handleFileSelected(e.target.files?.[0])}
              />

              {previewUrl ? (
                <div className="w-full space-y-3">
                  <img
                    src={previewUrl}
                    alt="Uploaded vehicle preview"
                    className="mx-auto max-h-56 rounded-xl border border-slate-200 object-contain shadow-xs"
                  />
                  <div className="flex items-center justify-center gap-2 text-xs text-slate-600">
                    <span className="font-medium">{selectedFile?.name}</span>
                    <span className="text-slate-400">
                      ({((selectedFile?.size || 0) / 1024).toFixed(1)} KB)
                    </span>
                  </div>
                </div>
              ) : (
                <div className="space-y-2.5">
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-white text-slate-600 shadow-xs">
                    <ImagePlus className="h-6 w-6" />
                  </div>
                  <div>
                    <p className="text-sm font-semibold text-slate-800">
                      Click to choose an image or drag and drop
                    </p>
                    <p className="mt-1 text-xs text-slate-500">
                      Supports JPG, PNG, WEBP, or BMP (max 15 MB)
                    </p>
                  </div>
                </div>
              )}
            </div>

            {error && (
              <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <div className="flex items-center gap-3">
              <button
                type="submit"
                disabled={!selectedFile || loading}
                className="flex flex-1 items-center justify-center gap-2 rounded-xl bg-emerald-600 px-5 py-3 text-sm font-bold text-white shadow-xs transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Upload className="h-4 w-4" />
                {loading ? "Recognizing Plate..." : "Check Plate & Test Gate"}
              </button>

              {selectedFile && (
                <button
                  type="button"
                  onClick={handleClear}
                  disabled={loading}
                  className="flex items-center gap-1.5 rounded-xl border border-slate-200 px-4 py-3 text-sm font-medium text-slate-600 transition hover:bg-slate-50 disabled:opacity-50"
                >
                  <Trash2 className="h-4 w-4" />
                  Clear
                </button>
              )}
            </div>
          </form>
        </section>

        {/* Result Panel */}
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs lg:col-span-6">
          <h2 className="mb-4 text-base font-bold text-slate-900">
            2. Recognition &amp; Gate Decision
          </h2>

          {!result && !loading && (
            <div className="flex min-h-[240px] flex-col items-center justify-center rounded-2xl border border-dashed border-slate-200 bg-slate-50/70 p-6 text-center">
              <Sparkles className="mb-2.5 h-7 w-7 text-slate-400" />
              <p className="text-sm font-medium text-slate-700">
                No test run yet
              </p>
              <p className="mt-1 max-w-sm text-xs text-slate-500">
                Upload a photo on the left and click{" "}
                <strong>Check Plate &amp; Test Gate</strong> to see whether the gate
                would open.
              </p>
            </div>
          )}

          {loading && (
            <div className="flex min-h-[240px] flex-col items-center justify-center rounded-2xl border border-slate-200 bg-slate-50 p-6 text-center">
              <div className="mb-3 h-8 w-8 animate-spin rounded-full border-3 border-emerald-600 border-t-transparent" />
              <p className="text-sm font-semibold text-slate-800">
                Analyzing license plate...
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Sending image in memory to the CV service
              </p>
            </div>
          )}

          {result && !loading && (
            <div className="space-y-4">
              {/* Access Verdict Banner */}
              <div
                className={`rounded-2xl border p-5 ${
                  result.access_granted
                    ? "border-emerald-200 bg-emerald-50"
                    : "border-rose-200 bg-rose-50"
                }`}
              >
                <div className="flex items-start gap-3">
                  {result.access_granted ? (
                    <CheckCircle2 className="mt-0.5 h-6 w-6 shrink-0 text-emerald-600" />
                  ) : (
                    <ShieldAlert className="mt-0.5 h-6 w-6 shrink-0 text-rose-600" />
                  )}
                  <div className="space-y-1">
                    <h3
                      className={`text-lg font-bold ${
                        result.access_granted ? "text-emerald-900" : "text-rose-900"
                      }`}
                    >
                      {result.access_granted
                        ? "Access is given! Opening gate (test)..."
                        : "Access denied"}
                    </h3>
                    <p
                      className={`text-sm ${
                        result.access_granted ? "text-emerald-800" : "text-rose-800"
                      }`}
                    >
                      {result.message}
                    </p>
                  </div>
                </div>
              </div>

              {/* Recognition Metadata */}
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <span className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                    Detected License Plate
                  </span>
                  {result.plate_detected ? (
                    <KZPlateBadge plateNumber={result.plate_detected} size="md" />
                  ) : (
                    <span className="rounded-lg bg-slate-200 px-2.5 py-1 text-xs font-semibold text-slate-600">
                      Not detected
                    </span>
                  )}
                </div>

                <dl className="grid grid-cols-2 gap-3 border-t border-slate-200 pt-3 text-xs">
                  <div>
                    <dt className="text-slate-500">Region</dt>
                    <dd className="mt-0.5 font-semibold text-slate-900">
                      {result.region_name || "—"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Relay Signal (Test)</dt>
                    <dd className="mt-0.5 font-mono font-semibold text-slate-900">
                      {result.relay_signal} ({result.access_granted ? "OPEN" : "CLOSED"})
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">OCR Confidence</dt>
                    <dd className="mt-0.5 font-semibold text-slate-900">
                      {result.plate_detected
                        ? `${Math.round((result.confidence || 0) * 100)}%`
                        : "—"}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Inference Time</dt>
                    <dd className="mt-0.5 font-semibold text-slate-900">
                      {result.processing_time_ms
                        ? `${result.processing_time_ms.toFixed(0)} ms`
                        : "—"}
                    </dd>
                  </div>
                  {(result.vehicle_label || result.owner_name) && (
                    <div className="col-span-2">
                      <dt className="text-slate-500">Matched Vehicle</dt>
                      <dd className="mt-0.5 font-semibold text-slate-900">
                        {[result.vehicle_label, result.owner_name]
                          .filter(Boolean)
                          .join(" • ")}
                      </dd>
                    </div>
                  )}
                </dl>
              </div>

              {!result.access_granted && (
                <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-600">
                  <span>
                    Want to authorize{" "}
                    <strong>{result.plate_detected || "this vehicle"}</strong>?
                  </span>
                  <Link
                    to="/plates"
                    className="font-semibold text-emerald-700 hover:underline"
                  >
                    Go to Number Plates &rarr;
                  </Link>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
