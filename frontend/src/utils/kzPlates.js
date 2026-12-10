export const KZ_REGIONS_2012 = {
  "01": "Astana",
  "02": "Almaty",
  "03": "Akmola Region (Kokshetau)",
  "04": "Aktobe Region",
  "05": "Almaty Region (Qonaev)",
  "06": "Atyrau Region",
  "07": "West Kazakhstan Region (Oral)",
  "08": "Zhambyl Region (Taraz)",
  "09": "Karaganda Region",
  "10": "Kostanay Region",
  "11": "Kyzylorda Region",
  "12": "Mangystau Region (Aktau)",
  "13": "Turkestan Region",
  "14": "Pavlodar Region",
  "15": "North Kazakhstan Region (Petropavl)",
  "16": "East Kazakhstan Region (Oskemen)",
  "17": "Shymkent",
  "18": "Abai Region (Semey)",
  "19": "Zhetysu Region (Taldykorgan)",
  "20": "Ulytau Region (Zhezkazgan)",
};

export const KZ_REGIONS_PRE2012 = {
  A: "Almaty",
  B: "Almaty Region",
  C: "Akmola Region",
  D: "Aktobe Region",
  E: "Atyrau Region",
  F: "East Kazakhstan Region",
  H: "Zhambyl Region",
  M: "Karaganda Region",
  N: "Kyzylorda Region",
  P: "North Kazakhstan Region",
  R: "Mangystau Region",
  S: "Pavlodar Region",
  X: "South Kazakhstan / Turkestan",
  Z: "Astana",
};

/**
 * Preview normalization and Kazakhstan region detection as the user types.
 */
export function previewKZPlate(raw) {
  const compact = (raw || "").replace(/[^A-Za-z0-9]/g, "").toUpperCase();
  if (!compact) {
    return { normalized: "", regionCode: null, regionName: null, valid: false };
  }

  // 2012+ standard: 123 ABC 02
  let m = compact.match(/^(\d{3})([A-Z]{3})(\d{2})$/);
  if (m) {
    const [, digits, letters, reg] = m;
    return {
      normalized: `${digits} ${letters} ${reg}`,
      regionCode: reg,
      regionName: KZ_REGIONS_2012[reg] || null,
      valid: Boolean(KZ_REGIONS_2012[reg]),
    };
  }

  // 2012+ corporate: 123 AB 02
  m = compact.match(/^(\d{3})([A-Z]{2})(\d{2})$/);
  if (m) {
    const [, digits, letters, reg] = m;
    return {
      normalized: `${digits} ${letters} ${reg}`,
      regionCode: reg,
      regionName: KZ_REGIONS_2012[reg] || null,
      valid: Boolean(KZ_REGIONS_2012[reg]),
    };
  }

  // Pre-2012: A 553 ZYM or A 204 AK
  m = compact.match(/^([A-Z])(\d{3})([A-Z]{2,3})$/);
  if (m) {
    const [, reg, digits, letters] = m;
    return {
      normalized: `${reg} ${digits} ${letters}`,
      regionCode: reg,
      regionName: KZ_REGIONS_PRE2012[reg] || null,
      valid: Boolean(KZ_REGIONS_PRE2012[reg]),
    };
  }

  return { normalized: compact, regionCode: null, regionName: null, valid: false };
}
