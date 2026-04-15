export type BusStop = {
  id: string;
  name: string;
  sequence: number;
  lat: number;
  lng: number;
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

const RADIUS = 0.02;

function generateStops(hattaIndex: number, stopCount: number) {
  const angle = (hattaIndex * 72) * (Math.PI / 180);
  const stops = [];

  for (let i = 0; i < stopCount; i++) {
    const distance = (RADIUS * (i + 1)) / stopCount;
    const lat = SIVAS_CENTER.lat + distance * Math.cos(angle);
    const lng = SIVAS_CENTER.lng + distance * Math.sin(angle);

    stops.push({
      id: `STP-L0${hattaIndex + 1}-${String(i + 1).padStart(2, "0")}`,
      name: `Stop ${i + 1}`,
      sequence: i + 1,
      lat,
      lng,
    });
  }

  return stops;
}

export const busLines: BusLine[] = [
  {
    id: "L01",
    number: "L01",
    route: "Center - University",
    stops: generateStops(0, 14),
  },
  {
    id: "L02",
    number: "L02",
    route: "Industrial - Hospital",
    stops: generateStops(1, 11),
  },
  {
    id: "L03",
    number: "L03",
    route: "Neighborhood - Downtown",
    stops: generateStops(2, 9),
  },
  {
    id: "L04",
    number: "L04",
    route: "Area - Plaza",
    stops: generateStops(3, 12),
  },
  {
    id: "L05",
    number: "L05",
    route: "Terminal - Campus",
    stops: generateStops(4, 16),
  },
];
