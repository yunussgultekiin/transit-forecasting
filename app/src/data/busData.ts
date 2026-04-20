export type BusStop = {
  id: string;
  name: string;
  sequence: number;
  lat: number;
  lng: number;
  distanceFromPrevKm: number;
};

export type BusLine = {
  id: string;
  number: string;
  route: string;
  stops: BusStop[];
};

export const SIVAS_CENTER = { lat: 39.7496, lng: 37.5029 };

export const lineColors = [
  "#FF6B6B",
  "#4ECDC4",
  "#45B7D1",
  "#FFA07A",
  "#98D8C8",
];

export const getLineColor = (id: string) => {
  const index = parseInt(id.replace(/^L0?/, ""), 10) - 1;
  return lineColors[index] ?? lineColors[0];
};

// Scale factor keeps all routes within the Sivas urban boundary (~3 km radius).
// L05 (longest, 16 stops) totals ~5.8 km after scaling — well inside the city.
const SCALE = 0.32;

const DISTANCE_PROFILES_KM: Record<string, number[]> = {
  L01: [1.1, 1.0, 1.2, 1.1, 1.3, 1.0, 1.2, 1.1, 1.0, 1.3, 1.1, 1.2, 1.0, 1.1],
  L02: [1.1, 1.0, 1.2, 1.3, 1.1, 1.0, 1.2, 1.1, 1.3, 1.0, 1.2],
  L03: [1.1, 1.2, 1.0, 1.3, 1.1, 1.2, 1.0, 1.3, 1.1],
  L04: [1.0, 1.2, 1.1, 1.3, 1.1, 1.0, 1.2, 1.1, 1.3, 1.0, 1.2, 1.1],
  L05: [1.0, 1.1, 1.2, 1.1, 1.3, 1.0, 1.1, 1.2, 1.1, 1.3, 1.0, 1.2, 1.1, 1.3, 1.0, 1.2],
};

const KM_TO_DEGREE_LAT = 1 / 111;

/**
 * Builds stops centred on SIVAS_CENTER so every route passes through the city core.
 * The SCALE factor keeps all routes within the urban boundary (no lake crossings).
 */
const buildApproximateRouteStops = (
  lineId: string,
  distancesKm: number[],
  lineIndex: number
): BusStop[] => {
  const angle = ((lineIndex * 72 - 35) * Math.PI) / 180;
  const normalAngle = angle + Math.PI / 2;
  const centerLat = SIVAS_CENTER.lat;
  const centerLng = SIVAS_CENTER.lng;

  const scaledDistances = distancesKm.map((d) => d * SCALE);
  const totalKm = scaledDistances.reduce((a, b) => a + b, 0);

  // Start so the midpoint of the route lands exactly on city centre
  let cumulativeKm = -(totalKm / 2);

  return scaledDistances.map((distanceFromPrevKm, index) => {
    if (index > 0) cumulativeKm += distanceFromPrevKm;

    const progress =
      scaledDistances.length === 1 ? 0 : index / (scaledDistances.length - 1);

    // Subtle lateral wave — proportionally smaller after scaling
    const waveKm =
      Math.sin(progress * Math.PI * 1.2 + lineIndex * 0.55) *
      (0.06 + lineIndex * 0.01);

    const northKm =
      cumulativeKm * Math.cos(angle) + waveKm * Math.cos(normalAngle);
    const eastKm =
      cumulativeKm * Math.sin(angle) + waveKm * Math.sin(normalAngle);

    const lat = centerLat + northKm * KM_TO_DEGREE_LAT;
    const lng =
      centerLng +
      eastKm * (KM_TO_DEGREE_LAT / Math.cos((centerLat * Math.PI) / 180));

    return {
      id: `STP-${lineId}-${String(index + 1).padStart(2, "0")}`,
      name: `Stop ${index + 1}`,
      sequence: index + 1,
      lat: Number(lat.toFixed(6)),
      lng: Number(lng.toFixed(6)),
      distanceFromPrevKm: Number(distanceFromPrevKm.toFixed(3)),
    };
  });
};

export const busLines: BusLine[] = [
  {
    id: "L01",
    number: "L01",
    route: "Center - University",
    stops: buildApproximateRouteStops("L01", DISTANCE_PROFILES_KM.L01, 0),
  },
  {
    id: "L02",
    number: "L02",
    route: "Industrial - Hospital",
    stops: buildApproximateRouteStops("L02", DISTANCE_PROFILES_KM.L02, 1),
  },
  {
    id: "L03",
    number: "L03",
    route: "Neighborhood - Downtown",
    stops: buildApproximateRouteStops("L03", DISTANCE_PROFILES_KM.L03, 2),
  },
  {
    id: "L04",
    number: "L04",
    route: "Area - Plaza",
    stops: buildApproximateRouteStops("L04", DISTANCE_PROFILES_KM.L04, 3),
  },
  {
    id: "L05",
    number: "L05",
    route: "Terminal - Campus",
    stops: buildApproximateRouteStops("L05", DISTANCE_PROFILES_KM.L05, 4),
  },
];