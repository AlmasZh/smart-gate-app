export default function KZPlateBadge({ plateNumber, size = "md" }) {
  const parts = (plateNumber || "").trim().split(/\s+/);
  const isSmall = size === "sm";

  return (
    <div
      className={`inline-flex items-center rounded-md border-2 border-slate-900 bg-white font-mono font-bold tracking-wider text-slate-900 shadow-xs select-none ${
        isSmall ? "h-7 text-xs" : "h-10 text-base"
      }`}
    >
      {/* Left KZ blue/gold stripe inspired by Kazakhstan plates */}
      <div
        className={`flex h-full flex-col items-center justify-center bg-sky-600 text-white ${
          isSmall ? "px-1.5 text-[9px]" : "px-2 text-[10px]"
        }`}
      >
        <span className="h-1.5 w-1.5 rounded-full bg-amber-300" />
        <span className="mt-0.5 leading-none font-sans font-extrabold">KZ</span>
      </div>

      {parts.length === 3 && /^\d{2}$/.test(parts[2]) ? (
        <div className="flex h-full items-center">
          <span className={isSmall ? "px-2" : "px-3"}>
            {parts[0]} {parts[1]}
          </span>
          <span
            className={`flex h-full items-center border-l-2 border-slate-900 bg-slate-50 ${
              isSmall ? "px-1.5" : "px-2.5"
            }`}
          >
            {parts[2]}
          </span>
        </div>
      ) : (
        <span className={isSmall ? "px-2" : "px-3"}>{plateNumber}</span>
      )}
    </div>
  );
}
