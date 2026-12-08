import type { DailyPoint } from "../types/api";

interface BacktestSegment {
  split: DailyPoint["split"];
  points: DailyPoint[];
}

interface MonthlyExcess {
  year: string;
  month: number;
  split: DailyPoint["split"];
  value: number;
}

export function splitBacktestDaily(daily: readonly DailyPoint[]): BacktestSegment[] {
  const segments: BacktestSegment[] = [];
  for (const point of daily) {
    const last = segments.at(-1);
    if (last?.split === point.split) {
      last.points.push(point);
    } else {
      segments.push({ split: point.split, points: [point] });
    }
  }
  return segments;
}

export function buildMonthlyExcess(segments: readonly BacktestSegment[]): MonthlyExcess[] {
  const cells: MonthlyExcess[] = [];
  for (const { split, points } of segments) {
    let previous: DailyPoint | undefined;
    let cell: MonthlyExcess | undefined;
    let startingNav = 1;
    let startingBenchmark = 1;
    for (const point of points) {
      const [year, monthStr] = point.trading_date.split("-");
      const month = Number(monthStr);
      if (!cell || cell.year !== year || cell.month !== month) {
        // Each split starts with cash NAV 1 before its first recorded trading day.
        startingNav = previous?.nav ?? 1;
        startingBenchmark = previous?.benchmark_nav ?? 1;
        cell = { year, month, split, value: 0 };
        cells.push(cell);
      }
      cell.value = (point.nav / startingNav) / (point.benchmark_nav / startingBenchmark) - 1;
      previous = point;
    }
  }
  return cells;
}

export function formatEstimatedApiCost(
  amount: number | undefined,
  requests: number | undefined,
): string {
  // Existing usage artifacts default unpriced requests to zero.
  if (amount === undefined || (amount === 0 && (requests ?? 0) > 0)) {
    return "N/A";
  }
  return amount > 0 && amount < 0.0001 ? "<$0.0001" : `$${amount.toFixed(4)}`;
}
