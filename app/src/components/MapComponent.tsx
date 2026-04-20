import { useEffect } from "react";
import { MapContainer, TileLayer, Marker, Popup, Polyline, useMap } from "react-leaflet";
import L from "leaflet";
import { SIVAS_CENTER, getLineColor, type BusLine } from "../data/busData";
import type { PredictionResult } from "../services/api";
import MapLegend from "./MapLegend";

function MapResizeHandler() {
  const map = useMap();

  useEffect(() => {
    const handleResize = () => {
      map.invalidateSize();
    };

    window.addEventListener("resize", handleResize);
    handleResize();

    return () => {
      window.removeEventListener("resize", handleResize);
    };
  }, [map]);

  return null;
}

interface MapComponentProps {
  selectedLineId: string;
  selectedBoardingStop: string;
  result: PredictionResult | null;
  selectedLine?: BusLine;
  lineColor: string;
}

const createStopIcon = (color: string, isSelected: boolean = false) => {
  const size = isSelected ? 44 : 32;
  const pinSvg = `
    <svg width="${size}" height="${size * 1.3}" viewBox="0 0 32 40" xmlns="http://www.w3.org/2000/svg">
      <path d="M16 0C9.4 0 4 5.4 4 12c0 8 12 28 12 28s12-20 12-28c0-6.6-5.4-12-12-12z" fill="${color}" stroke="white" stroke-width="2"/>
      <circle cx="16" cy="12" r="5" fill="white"/>
    </svg>
  `;

  return L.divIcon({
    html: pinSvg.trim(),
    className: "",
    iconSize: [size, size * 1.3],
    popupAnchor: [0, -size * 0.6],
  });
};

const busIcon = L.divIcon({
  html: `
    <div
      style="
        position: relative;
        width: 30px;
        height: 30px;
        display: flex;
        align-items: center;
        justify-content: center;
      "
    >
      <div
        style="
          position: absolute;
          width: 30px;
          height: 30px;
          border-radius: 50%;
          background: rgba(14, 165, 233, 0.18);
          transform: scale(1.35);
        "
      ></div>

      <div
        style="
          position: relative;
          width: 30px;
          height: 30px;
          border-radius: 50%;
          background: linear-gradient(135deg, #0ea5e9, #0284c7);
          border: 3px solid #ffffff;
          box-shadow: 0 6px 14px rgba(2, 132, 199, 0.28);
        "
      ></div>
    </div>
  `,
  className: "",
  iconSize: [30, 30],
  popupAnchor: [0, -15],
});

const centerIcon = L.divIcon({
  html: `<div style="background-color: #FFD700; width: 28px; height: 28px; border-radius: 50%; border: 3px solid white; box-shadow: 0 2px 8px rgba(0,0,0,0.3);"></div>`,
  className: "",
  iconSize: [28, 28],
  popupAnchor: [0, -14],
});

export function MapComponent({
  selectedLineId,
  selectedBoardingStop,
  result,
  selectedLine,
  lineColor,
}: MapComponentProps) {
  const selectedStop = selectedLine?.stops.find((stop) => stop.id === selectedBoardingStop);

  return (
    <MapContainer
      center={[SIVAS_CENTER.lat, SIVAS_CENTER.lng]}
      zoom={13}
      style={{ position: "relative", height: "100%", width: "100%" }}
      className="rounded-lg"
    >
      <MapResizeHandler />
      <MapLegend selectedLine={selectedLine} result={result} lineColor={lineColor} />

      <TileLayer
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        attribution="&copy; OpenStreetMap contributors"
      />

      <Marker position={[SIVAS_CENTER.lat, SIVAS_CENTER.lng]} icon={centerIcon}>
        <Popup>
          <div className="text-sm font-semibold">Sivas City Center</div>
        </Popup>
      </Marker>

      {selectedLineId && selectedLine && (
        <>
          {selectedLine.stops.length > 1 &&
            selectedLine.stops.slice(0, selectedLine.stops.length - 1).map((stop, index) => {
              const nextStop = selectedLine.stops[index + 1];
              const segmentColor = getLineColor(selectedLineId);

              return (
                <Polyline
                  key={`${stop.id}-${nextStop.id}`}
                  positions={[[stop.lat, stop.lng], [nextStop.lat, nextStop.lng]]}
                  color={segmentColor}
                  weight={6}
                  opacity={0.9}
                />
              );
            })}

          {selectedLine.stops.map((stop) => (
            <Marker
              key={stop.id}
              position={[stop.lat, stop.lng]}
              icon={createStopIcon(getLineColor(selectedLineId), stop.id === selectedBoardingStop)}
            >
              <Popup>
                <div className="text-sm">
                  <div className="font-semibold">
                    {selectedLine.number} - {stop.name}
                  </div>
                  <div className="mt-1 text-xs text-slate-600">
                    Stop Sequence: {stop.sequence}
                  </div>
                  <div className="mt-1 text-xs text-slate-600">
                    Distance from previous stop: {stop.distanceFromPrevKm.toFixed(2)} km
                  </div>

                  {selectedBoardingStop === stop.id && result && (
                    <div className="mt-2 border-t border-slate-200 pt-2">
                      <div className="mb-2 text-xs font-medium text-slate-700">Bus Times:</div>
                      <div className="space-y-1">
                        {result.nextArrivals.map((arrival, idx) => (
                          <div
                            key={`${stop.id}-${idx}`}
                            className="rounded-xl bg-blue-50 px-3 py-2 text-xs"
                          >
                            <span className="font-semibold">{arrival.clockLabel}</span>
                            <span className="ml-2 text-slate-600">{arrival.etaLabel}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </Popup>
            </Marker>
          ))}
        </>
      )}

      {selectedStop && (
        <Marker position={[selectedStop.lat, selectedStop.lng]} icon={busIcon}>
          <Popup>
            {result ? (
              <div className="w-64 rounded-3xl bg-white p-4 text-sm shadow-sm">
                <div className="mb-3 text-lg font-bold text-blue-600">Bus Information</div>
                <div className="space-y-3 border-t border-slate-200 pt-3 text-slate-700">
                  <div className="flex justify-between text-sm">
                    <span>Line</span>
                    <span className="font-semibold">{selectedLine?.number}</span>
                  </div>
                  <div className="flex justify-between text-sm">
                    <span>Stop</span>
                    <span className="font-semibold">{selectedStop.name}</span>
                  </div>

                  <div className="rounded-2xl bg-slate-50 p-3 text-sm">
                    <div className="font-semibold text-slate-900">Next arrivals</div>
                    <div className="mt-2 space-y-2">
                      {result.nextArrivals.map((arrival) => (
                        <div
                          key={`${selectedStop.id}-${arrival.clockLabel}`}
                          className="flex justify-between rounded-2xl bg-white px-3 py-2 text-xs"
                        >
                          <span className="font-semibold">{arrival.clockLabel}</span>
                          <span className="text-sky-600">{arrival.etaLabel}</span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div className="rounded-2xl bg-orange-50 p-3 text-xs text-slate-700">
                      <div className="font-semibold text-orange-600">Traffic</div>
                      <div>{result.traffic}</div>
                    </div>
                    <div className="rounded-2xl bg-emerald-50 p-3 text-xs text-slate-700">
                      <div className="font-semibold text-emerald-600">Weather</div>
                      <div>{result.weather}</div>
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-sm">
                <div className="font-semibold">{selectedLine?.number}</div>
                <div className="text-xs text-slate-600">{selectedStop.name}</div>
              </div>
            )}
          </Popup>
        </Marker>
      )}
    </MapContainer>
  );
}