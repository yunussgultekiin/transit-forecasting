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

const DISTANCE_PROFILES_KM: Record<string, number[]> = {
  L01: [0.926, 0.367, 1.103, 1.502, 0.771, 1.705, 1.472, 1.254, 0.449, 0.986, 1.279, 1.423, 1.206, 0.415],
  L02: [0.164, 0.216, 1.024, 1.423, 1.469, 0.837, 1.201, 0.622, 1.119, 1.369, 1.68],
  L03: [0.762, 0.994, 1.696, 1.256, 1.47, 1.029, 1.154, 1.919, 1.131],
  L04: [0.182, 1.254, 1.154, 1.171, 0.953, 0.414, 1.336, 0.293, 0.111, 1.469, 1.303, 1.156],
  L05: [0.255, 0.787, 1.035, 1.101, 1.257, 1.023, 1.226, 1.869, 0.595, 1.237, 1.246, 1.576, 0.792, 1.265, 1.872, 0.618],
};

const KM_TO_DEGREE_LAT = 1 / 111;

const buildApproximateRouteStops = (
  lineId: string,
  distancesKm: number[],
  lineIndex: number
): BusStop[] => {
  const angle = ((lineIndex * 72 - 35) * Math.PI) / 180;
  const normalAngle = angle + Math.PI / 2;
  const centerLat = SIVAS_CENTER.lat;
  const centerLng = SIVAS_CENTER.lng;

  let cumulativeKm = 0;

  return distancesKm.map((distanceFromPrevKm, index) => {
    cumulativeKm += Math.max(distanceFromPrevKm, 0.12);

    const progress = distancesKm.length === 1 ? 0 : index / (distancesKm.length - 1);
    const waveKm = Math.sin(progress * Math.PI * 1.35 + lineIndex * 0.6) * (0.25 + lineIndex * 0.03);
    const alongKm = cumulativeKm * 0.82;

    const northKm =
      alongKm * Math.cos(angle) +
      waveKm * Math.cos(normalAngle) +
      Math.sin(progress * Math.PI) * 0.08;

    const eastKm =
      alongKm * Math.sin(angle) +
      waveKm * Math.sin(normalAngle) +
      Math.cos(progress * Math.PI * 1.2) * 0.05;

    const lat = centerLat + northKm * KM_TO_DEGREE_LAT;
    const lng = centerLng + eastKm * (KM_TO_DEGREE_LAT / Math.cos((centerLat * Math.PI) / 180));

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