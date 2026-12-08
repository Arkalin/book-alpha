// Run with Node 22.18 or later: node --test tests/overviewMetrics.test.mjs
import assert from "node:assert/strict";
import test from "node:test";

import {
  buildMonthlyExcess,
  formatEstimatedApiCost,
  splitBacktestDaily,
} from "../src/utils/overviewMetrics.ts";

const point = (split, trading_date, nav, benchmark_nav, excess_return = 0) => ({
  split,
  trading_date,
  nav,
  benchmark_nav,
  excess_return,
  drawdown: 0,
  turnover: 0,
});

const days = [
  point("train", "2024-01-30", 1.2, 1.1, 0.1),
  point("train", "2024-01-31", 1.08, 1.1, -0.1),
  point("train", "2024-02-01", 1.188, 1.155, 0.05),
  point("valid", "2024-02-02", 0.9, 1.05, -0.15),
  point("valid", "2024-02-05", 0.99, 1.05, 0.1),
  point("test", "2024-03-01", 1, 1),
];

test("chart input contains separate ordered paths, including a one-day split", () => {
  const segments = splitBacktestDaily(days);
  assert.deepEqual(
    segments.map(({ split, points }) => [split, points.map((p) => p.trading_date)]),
    [
      ["train", ["2024-01-30", "2024-01-31", "2024-02-01"]],
      ["valid", ["2024-02-02", "2024-02-05"]],
      ["test", ["2024-03-01"]],
    ],
  );
});

test("monthly excess compounds net and benchmark NAV within each split", () => {
  const cells = buildMonthlyExcess(splitBacktestDaily(days));
  assert.deepEqual(
    cells.map(({ year, month, split }) => [year, month, split]),
    [
      ["2024", 1, "train"],
      ["2024", 2, "train"],
      ["2024", 2, "valid"],
      ["2024", 3, "test"],
    ],
  );
  const expected = [1.08 / 1.1 - 1, 1.1 / 1.05 - 1, 0.99 / 1.05 - 1, 0];
  for (const [i, cell] of cells.entries()) {
    assert.ok(Math.abs(cell.value - expected[i]) < 1e-12);
  }
});

test("no trading days produce no chart paths or heatmap cells", () => {
  assert.deepEqual(splitBacktestDaily([]), []);
  assert.deepEqual(buildMonthlyExcess(splitBacktestDaily([])), []);
});

test("missing or placeholder cost is distinct from no requests and priced usage", () => {
  assert.equal(formatEstimatedApiCost(undefined, undefined), "N/A");
  assert.equal(formatEstimatedApiCost(undefined, 3), "N/A");
  assert.equal(formatEstimatedApiCost(0, 3), "N/A");
  assert.equal(formatEstimatedApiCost(0, 0), "$0.0000");
  assert.equal(formatEstimatedApiCost(0.125, 3), "$0.1250");
  assert.equal(formatEstimatedApiCost(0.00003, 3), "<$0.0001");
});
