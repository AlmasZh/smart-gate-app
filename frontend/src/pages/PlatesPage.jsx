import { useEffect, useState } from "react";
import { Car, Plus, Trash2 } from "lucide-react";
import { apiRequest } from "../api/client";
import KZPlateBadge from "../components/KZPlateBadge";
import { previewKZPlate } from "../utils/kzPlates";

export default function PlatesPage() {
  const [plates, setPlates] = useState([]);
  const [plateNumber, setPlateNumber] = useState("");
  const [vehicleLabel, setVehicleLabel] = useState("");
  const [ownerName, setOwnerName] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const preview = previewKZPlate(plateNumber);

  async function loadPlates() {
    const data = await apiRequest("/api/plates");
    setPlates(data);
  }

  useEffect(() => {
    loadPlates().catch(console.error);
  }, []);

  async function handleAddPlate(e) {
    e.preventDefault();
    setError("");
    setSubmitting(true);

    try {
      await apiRequest("/api/plates", {
        method: "POST",
        body: JSON.stringify({
          plate_number: plateNumber,
          vehicle_label: vehicleLabel || null,
          owner_name: ownerName || null,
        }),
      });
      setPlateNumber("");
      setVehicleLabel("");
      setOwnerName("");
      await loadPlates();
    } catch (err) {
      setError(err.message || "Could not add license plate.");
    } finally {
      setSubmitting(false);
    }
  }

  async function handleToggle(plate) {
    await apiRequest(`/api/plates/${plate.id}`, {
      method: "PATCH",
      body: JSON.stringify({ is_active: !plate.is_active }),
    });
    await loadPlates();
  }

  async function handleDelete(id) {
    await apiRequest(`/api/plates/${id}`, { method: "DELETE" });
    await loadPlates();
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* Kazakhstan License Plate Form */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs lg:col-span-5">
        <div className="mb-4 flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-sky-50 text-sky-600">
            <Car className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold text-slate-900">
              Add Kazakhstan Car Plate
            </h1>
            <p className="text-xs text-slate-500">
              Supports 2012+ (123 ABC 02), corporate (123 AB 02) &amp; pre-2012 (A 553 ZYM)
            </p>
          </div>
        </div>

        {/* Live KZ Plate Preview */}
        <div className="mb-5 flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 bg-slate-50 p-4">
          <KZPlateBadge
            plateNumber={preview.normalized || "123 ABC 02"}
            size="md"
          />
          <p className="mt-2 text-xs text-slate-500">
            {preview.regionName
              ? `Detected Region: ${preview.regionName}`
              : "Type a valid KZ plate number below"}
          </p>
        </div>

        {error && (
          <div className="mb-4 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-700">
            {error}
          </div>
        )}

        <form onSubmit={handleAddPlate} className="space-y-4">
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">
              License Plate Number (KZ) *
            </label>
            <input
              type="text"
              required
              value={plateNumber}
              onChange={(e) => setPlateNumber(e.target.value.toUpperCase())}
              placeholder="e.g. 123 ABC 02"
              className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 font-mono text-sm uppercase outline-none focus:border-slate-500"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">
              Vehicle Model / Color (optional)
            </label>
            <input
              type="text"
              value={vehicleLabel}
              onChange={(e) => setVehicleLabel(e.target.value)}
              placeholder="e.g. White Toyota Camry"
              className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm outline-none focus:border-slate-500"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">
              Driver / Owner Name (optional)
            </label>
            <input
              type="text"
              value={ownerName}
              onChange={(e) => setOwnerName(e.target.value)}
              placeholder="Defaults to your name"
              className="w-full rounded-xl border border-slate-200 px-3.5 py-2.5 text-sm outline-none focus:border-slate-500"
            />
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-slate-900 py-2.5 text-sm font-semibold text-white transition hover:bg-slate-800 disabled:opacity-50"
          >
            <Plus className="h-4 w-4" />
            {submitting ? "Saving..." : "Register Vehicle"}
          </button>
        </form>
      </section>

      {/* Registered Plates List */}
      <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-2xs lg:col-span-7">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-lg font-bold text-slate-900">
            Authorized Vehicles ({plates.length})
          </h2>
        </div>

        {plates.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-200 py-12 text-center text-sm text-slate-400">
            No car plates registered yet. Add your first Kazakhstan plate on the left.
          </div>
        ) : (
          <div className="space-y-3">
            {plates.map((plate) => (
              <div
                key={plate.id}
                className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 p-4"
              >
                <div className="flex items-center gap-4">
                  <KZPlateBadge plateNumber={plate.plate_number} size="md" />
                  <div>
                    <p className="text-sm font-semibold text-slate-900">
                      {plate.vehicle_label || "Registered Vehicle"}
                    </p>
                    <p className="text-xs text-slate-500">
                      {plate.region_name || "Kazakhstan"}
                      {plate.owner_name ? ` • Driver: ${plate.owner_name}` : ""}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleToggle(plate)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                      plate.is_active
                        ? "bg-emerald-50 text-emerald-700 hover:bg-emerald-100"
                        : "bg-slate-100 text-slate-500 hover:bg-slate-200"
                    }`}
                  >
                    {plate.is_active ? "Active" : "Paused"}
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDelete(plate.id)}
                    className="rounded-lg p-2 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600"
                    aria-label="Delete plate"
                  >
                    <Trash2 className="h-4 w-4" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
