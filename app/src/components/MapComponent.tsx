import { useRef, useEffect, useMemo, useState } from "react";
import Map, { Marker, Source, Layer, type MapRef } from "react-map-gl/maplibre";
import "maplibre-gl/dist/maplibre-gl.css";
import { SIVAS_CENTER, getLineColor, type BusLine } from "../data/busData";
import type { PredictionResult } from "../services/api";

const MAP_STYLE = "https://tiles.openfreemap.org/styles/liberty";

const DASH_SEQ: number[][] = [
  [0, 4, 3], [0.5, 4, 2.5], [1, 4, 2], [1.5, 4, 1.5],
  [2, 4, 1], [2.5, 4, 0.5], [3, 4, 0],
  [0, 0.5, 3, 3.5], [0, 1, 3, 3], [0, 1.5, 3, 2.5],
  [0, 2, 3, 2], [0, 2.5, 3, 1.5], [0, 3, 3, 1], [0, 3.5, 3, 0.5],
];

const EMPTY_FC = { type: "FeatureCollection" as const, features: [] };

interface MapComponentProps {
  selectedLineId: string;
  selectedBoardingStop: string;
  result: PredictionResult | null;
  selectedLine?: BusLine;
  lineColor: string;
}

export function MapComponent({
  selectedLineId,
  selectedBoardingStop,
  result,
  selectedLine,
  lineColor,
}: MapComponentProps) {
  const mapRef = useRef<MapRef>(null);
  const [mapReady, setMapReady] = useState(false);
  const color = selectedLineId ? getLineColor(selectedLineId) : lineColor;
  const selectedStop = selectedLine?.stops.find((s) => s.id === selectedBoardingStop);

  useEffect(() => {
    if (!mapReady || !selectedLine || selectedLine.stops.length < 2) return;

    const lngs = selectedLine.stops.map((s) => s.lng);
    const lats = selectedLine.stops.map((s) => s.lat);

    const minLng = Math.min(...lngs);
    const maxLng = Math.max(...lngs);
    const minLat = Math.min(...lats);
    const maxLat = Math.max(...lats);

    mapRef.current?.fitBounds(
      [[minLng, minLat], [maxLng, maxLat]],
      { padding: 72, duration: 900, maxZoom: 14 }
    );
  }, [mapReady, selectedLine]);

  const routeData = useMemo(() => {
    if (!selectedLine || selectedLine.stops.length < 2) return EMPTY_FC;
    return {
      type: "FeatureCollection" as const,
      features: [
        {
          type: "Feature" as const,
          geometry: {
            type: "LineString" as const,
            coordinates: selectedLine.stops.map((s) => [s.lng, s.lat]),
          },
          properties: {},
        },
      ],
    };
  }, [selectedLine]);
  useEffect(() => {
    if (!mapReady || !selectedLineId) return;
    let step = 0;
    let last = 0;
    let id: number;

    const tick = (t: number) => {
      if (t - last > 80) {
        step = (step + 1) % DASH_SEQ.length;
        try {
          mapRef.current
            ?.getMap()
            .setPaintProperty("route-dashes", "line-dasharray", DASH_SEQ[step]);
        } catch { /* layer may not be ready for 1-2 frames */ }
        last = t;
      }
      id = requestAnimationFrame(tick);
    };

    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [mapReady, selectedLineId]);

  return (
    <div className="relative w-full h-full">
      <Map
        ref={mapRef}
        initialViewState={{
          longitude: SIVAS_CENTER.lng,
          latitude: SIVAS_CENTER.lat,
          zoom: 13,
        }}
        style={{ width: "100%", height: "100%" }}
        mapStyle={MAP_STYLE}
        onLoad={() => setMapReady(true)}
        attributionControl={false}
      >
        <Source id="route" type="geojson" data={routeData}>
          <Layer
            id="route-base"
            type="line"
            layout={{ "line-join": "round", "line-cap": "round" }}
            paint={{ "line-color": color, "line-width": 11, "line-opacity": 0.18 }}
          />
          <Layer
            id="route-dashes"
            type="line"
            layout={{ "line-join": "round", "line-cap": "round" }}
            paint={{
              "line-color": color,
              "line-width": 5,
              "line-opacity": 0.95,
              "line-dasharray": [0, 4, 3],
            }}
          />
        </Source>
        {selectedLine?.stops.map((stop) => {
          const isActive = stop.id === selectedBoardingStop;
          return (
            <Marker
              key={stop.id}
              longitude={stop.lng}
              latitude={stop.lat}
              anchor="center"
            >
              <div
                style={{
                  width: isActive ? 16 : 10,
                  height: isActive ? 16 : 10,
                  borderRadius: "50%",
                  backgroundColor: isActive ? "white" : color,
                  border: `${isActive ? 3 : 2}px solid ${isActive ? color : "white"}`,
                  boxShadow: isActive
                    ? `0 0 0 4px ${color}30, 0 2px 10px rgba(0,0,0,0.22)`
                    : "0 1px 4px rgba(0,0,0,0.18)",
                  transition: "all 0.2s",
                  flexShrink: 0,
                }}
              />
            </Marker>
          );
        })}
        {selectedStop && (
          <Marker
            longitude={selectedStop.lng}
            latitude={selectedStop.lat}
            anchor="bottom"
            offset={[0, -4]}
          >
            <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
              <div
                style={{
                  background: "white",
                  border: `2px solid ${color}`,
                  borderRadius: 14,
                  padding: "7px 12px",
                  boxShadow: "0 6px 24px rgba(0,0,0,0.14), 0 2px 6px rgba(0,0,0,0.08)",
                  minWidth: 124,
                  marginBottom: 5,
                }}
              >
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    marginBottom: 4,
                  }}
                >
                  <span
                    style={{
                      fontSize: 10,
                      fontWeight: 800,
                      color,
                      textTransform: "uppercase",
                      letterSpacing: "0.1em",
                      background: color + "14",
                      borderRadius: 5,
                      padding: "1px 5px",
                    }}
                  >
                    {selectedLine?.number}
                  </span>
                  {result && (
                    <span style={{ fontSize: 10, color: "#94a3b8", fontWeight: 500 }}>
                      {result.hour}
                    </span>
                  )}
                </div>
                <div
                  style={{
                    fontSize: 12,
                    fontWeight: 700,
                    color: "#0f172a",
                    marginBottom: result ? 6 : 0,
                    lineHeight: 1.3,
                  }}
                >
                  {selectedStop.name}
                </div>
                {result && (
                  <div
                    style={{
                      borderTop: "1px solid #f1f5f9",
                      paddingTop: 5,
                    }}
                  >
                    {result.nextArrivals.slice(0, 2).map((a, i) => (
                      <div
                        key={i}
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          marginTop: i > 0 ? 3 : 0,
                        }}
                      >
                        <span style={{ fontSize: 11, fontWeight: 600, color: "#1e293b" }}>
                          {a.clockLabel}
                        </span>
                        <span
                          style={{
                            fontSize: 10,
                            fontWeight: 600,
                            color,
                            background: color + "12",
                            borderRadius: 5,
                            padding: "1px 5px",
                          }}
                        >
                          {a.etaLabel}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
              <div
                style={{
                  width: 0,
                  height: 0,
                  borderLeft: "7px solid transparent",
                  borderRight: "7px solid transparent",
                  borderTop: `9px solid ${color}`,
                  marginBottom: 2,
                }}
              />
              <div
                style={{
                  width: 8,
                  height: 8,
                  borderRadius: "50%",
                  backgroundColor: color,
                  border: "2px solid white",
                  boxShadow: "0 1px 4px rgba(0,0,0,0.25)",
                }}
              />
            </div>
          </Marker>
        )}
      </Map>
    </div>
  );
}