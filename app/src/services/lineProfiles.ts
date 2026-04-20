export type LineId = "L01" | "L02" | "L03" | "L04" | "L05";

export type StopProfile = {
  id: string;
  stopType: string;
  sequence: number;
  demandBase: number;
  delayBase: number;
};

export type LineProfile = {
  lineId: LineId;
  numStops: number;
  headwayBase: number;
  occupancyBase: number;
  departureDelayBase: number;
  speedFactorBase: number;
  headwayPressureBase: number;
  stops: StopProfile[];
};

export const LINE_PROFILES: Record<LineId, LineProfile> = {

  L01: {
    lineId: "L01",
    numStops: 14,
    headwayBase: 18.3,
    occupancyBase: 54.1,
    departureDelayBase: 1.5,
    speedFactorBase: 0.72,
    headwayPressureBase: 0.066,
    stops: [
      { id: "STP-L01-01", stopType: "terminal",    sequence: 1,  demandBase: 52.0, delayBase: 1.0  },
      { id: "STP-L01-02", stopType: "regular",     sequence: 2,  demandBase: 10.4, delayBase: 1.7  },
      { id: "STP-L01-03", stopType: "regular",     sequence: 3,  demandBase: 10.6, delayBase: 2.9  },
      { id: "STP-L01-04", stopType: "university",  sequence: 4,  demandBase: 58.0, delayBase: 4.4  },
      { id: "STP-L01-05", stopType: "hospital",    sequence: 5,  demandBase: 36.5, delayBase: 5.1  },
      { id: "STP-L01-06", stopType: "residential", sequence: 6,  demandBase: 15.7, delayBase: 6.8  },
      { id: "STP-L01-07", stopType: "regular",     sequence: 7,  demandBase: 10.5, delayBase: 8.3  },
      { id: "STP-L01-08", stopType: "regular",     sequence: 8,  demandBase: 10.3, delayBase: 9.5  },
      { id: "STP-L01-09", stopType: "university",  sequence: 9,  demandBase: 57.0, delayBase: 10.3 },
      { id: "STP-L01-10", stopType: "regular",     sequence: 10, demandBase: 10.5, delayBase: 11.3 },
      { id: "STP-L01-11", stopType: "regular",     sequence: 11, demandBase: 10.3, delayBase: 12.6 },
      { id: "STP-L01-12", stopType: "regular",     sequence: 12, demandBase: 10.6, delayBase: 14.1 },
      { id: "STP-L01-13", stopType: "regular",     sequence: 13, demandBase: 10.5, delayBase: 15.3 },
      { id: "STP-L01-14", stopType: "terminal",    sequence: 14, demandBase: 53.7, delayBase: 16.0 },
    ],
  },

  L02: {
    lineId: "L02",
    numStops: 11,
    headwayBase: 22.1,
    occupancyBase: 54.0,
    departureDelayBase: 1.15,
    speedFactorBase: 0.72,
    headwayPressureBase: 0.053,
    stops: [
      { id: "STP-L02-01", stopType: "terminal",    sequence: 1,  demandBase: 47.4, delayBase: 0.7  },
      { id: "STP-L02-02", stopType: "market",      sequence: 2,  demandBase: 26.2, delayBase: 1.5  },
      { id: "STP-L02-03", stopType: "residential", sequence: 3,  demandBase: 13.7, delayBase: 2.4  },
      { id: "STP-L02-04", stopType: "regular",     sequence: 4,  demandBase: 9.1,  delayBase: 3.7  },
      { id: "STP-L02-05", stopType: "hospital",    sequence: 5,  demandBase: 33.0, delayBase: 5.1  },
      { id: "STP-L02-06", stopType: "residential", sequence: 6,  demandBase: 13.9, delayBase: 5.9  },
      { id: "STP-L02-07", stopType: "university",  sequence: 7,  demandBase: 54.8, delayBase: 7.1  },
      { id: "STP-L02-08", stopType: "hospital",    sequence: 8,  demandBase: 33.4, delayBase: 7.8  },
      { id: "STP-L02-09", stopType: "market",      sequence: 9,  demandBase: 27.4, delayBase: 8.8  },
      { id: "STP-L02-10", stopType: "hospital",    sequence: 10, demandBase: 33.0, delayBase: 10.2 },
      { id: "STP-L02-11", stopType: "terminal",    sequence: 11, demandBase: 47.1, delayBase: 11.8 },
    ],
  },

  L03: {
    lineId: "L03",
    numStops: 9,
    headwayBase: 16.3,
    occupancyBase: 50.2,
    departureDelayBase: 1.5,
    speedFactorBase: 0.66,
    headwayPressureBase: 0.074,
    stops: [
      { id: "STP-L03-01", stopType: "terminal",    sequence: 1, demandBase: 58.1, delayBase: 1.0  },
      { id: "STP-L03-02", stopType: "market",      sequence: 2, demandBase: 31.0, delayBase: 2.3  },
      { id: "STP-L03-03", stopType: "hospital",    sequence: 3, demandBase: 41.4, delayBase: 4.6  },
      { id: "STP-L03-04", stopType: "regular",     sequence: 4, demandBase: 11.5, delayBase: 6.3  },
      { id: "STP-L03-05", stopType: "regular",     sequence: 5, demandBase: 11.4, delayBase: 8.2  },
      { id: "STP-L03-06", stopType: "hospital",    sequence: 6, demandBase: 40.0, delayBase: 9.6  },
      { id: "STP-L03-07", stopType: "market",      sequence: 7, demandBase: 31.5, delayBase: 11.1 },
      { id: "STP-L03-08", stopType: "residential", sequence: 8, demandBase: 17.0, delayBase: 13.7 },
      { id: "STP-L03-09", stopType: "terminal",    sequence: 9, demandBase: 57.5, delayBase: 15.2 },
    ],
  },

  L04: {
    lineId: "L04",
    numStops: 12,
    headwayBase: 30.8,
    occupancyBase: 61.5,
    departureDelayBase: 2.1,
    speedFactorBase: 0.71,
    headwayPressureBase: 0.039,
    stops: [
      { id: "STP-L04-01", stopType: "terminal",    sequence: 1,  demandBase: 52.2, delayBase: 0.8  },
      { id: "STP-L04-02", stopType: "residential", sequence: 2,  demandBase: 15.7, delayBase: 2.1  },
      { id: "STP-L04-03", stopType: "university",  sequence: 3,  demandBase: 58.3, delayBase: 3.4  },
      { id: "STP-L04-04", stopType: "university",  sequence: 4,  demandBase: 57.8, delayBase: 4.6  },
      { id: "STP-L04-05", stopType: "hospital",    sequence: 5,  demandBase: 36.1, delayBase: 5.6  },
      { id: "STP-L04-06", stopType: "residential", sequence: 6,  demandBase: 16.0, delayBase: 6.4  },
      { id: "STP-L04-07", stopType: "residential", sequence: 7,  demandBase: 15.7, delayBase: 7.9  },
      { id: "STP-L04-08", stopType: "market",      sequence: 8,  demandBase: 27.7, delayBase: 8.7  },
      { id: "STP-L04-09", stopType: "market",      sequence: 9,  demandBase: 28.9, delayBase: 9.5  },
      { id: "STP-L04-10", stopType: "residential", sequence: 10, demandBase: 15.3, delayBase: 11.1 },
      { id: "STP-L04-11", stopType: "hospital",    sequence: 11, demandBase: 36.4, delayBase: 12.5 },
      { id: "STP-L04-12", stopType: "terminal",    sequence: 12, demandBase: 53.3, delayBase: 13.8 },
    ],
  },

  L05: {
    lineId: "L05",
    numStops: 16,
    headwayBase: 11.9,
    occupancyBase: 54.6,
    departureDelayBase: 1.15,
    speedFactorBase: 0.74,
    headwayPressureBase: 0.102,
    stops: [
      { id: "STP-L05-01", stopType: "terminal",    sequence: 1,  demandBase: 49.3, delayBase: 0.7  },
      { id: "STP-L05-02", stopType: "university",  sequence: 2,  demandBase: 57.0, delayBase: 1.5  },
      { id: "STP-L05-03", stopType: "university",  sequence: 3,  demandBase: 57.6, delayBase: 2.5  },
      { id: "STP-L05-04", stopType: "regular",     sequence: 4,  demandBase: 10.3, delayBase: 3.6  },
      { id: "STP-L05-05", stopType: "hospital",    sequence: 5,  demandBase: 36.4, delayBase: 4.8  },
      { id: "STP-L05-06", stopType: "market",      sequence: 6,  demandBase: 28.0, delayBase: 5.8  },
      { id: "STP-L05-07", stopType: "university",  sequence: 7,  demandBase: 57.5, delayBase: 7.0  },
      { id: "STP-L05-08", stopType: "market",      sequence: 8,  demandBase: 27.1, delayBase: 8.8  },
      { id: "STP-L05-09", stopType: "residential", sequence: 9,  demandBase: 15.4, delayBase: 9.5  },
      { id: "STP-L05-10", stopType: "university",  sequence: 10, demandBase: 56.6, delayBase: 10.7 },
      { id: "STP-L05-11", stopType: "residential", sequence: 11, demandBase: 15.0, delayBase: 11.9 },
      { id: "STP-L05-12", stopType: "university",  sequence: 12, demandBase: 56.1, delayBase: 13.5 },
      { id: "STP-L05-13", stopType: "university",  sequence: 13, demandBase: 57.3, delayBase: 14.2 },
      { id: "STP-L05-14", stopType: "market",      sequence: 14, demandBase: 26.7, delayBase: 15.5 },
      { id: "STP-L05-15", stopType: "university",  sequence: 15, demandBase: 57.1, delayBase: 17.3 },
      { id: "STP-L05-16", stopType: "terminal",    sequence: 16, demandBase: 51.0, delayBase: 18.0 },
    ],
  },
};