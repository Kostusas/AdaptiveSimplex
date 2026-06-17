#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/level_set_function.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace adaptive = adaptivesimplex::adaptive;
namespace core = adaptivesimplex::core;
namespace examples = adaptivesimplex::examples;

struct VertexFrame {
    double x = 0.0;
    double y = 0.0;
    double value = 0.0;
};

struct TriangleFrame {
    std::array<VertexFrame, 3> vertices;
};

struct Snapshot {
    size_t step = 0;
    std::int64_t work = 0;
    std::int64_t refinements = 0;
    double value = 0.0;
    double estimated_error = 0.0;
    double absolute_error = 0.0;
    size_t active_simplices = 0;
    size_t cached_vertices = 0;
    std::vector<TriangleFrame> triangles;
    std::vector<VertexFrame> evaluated_vertices;
};

struct FunctionGrid {
    size_t width = 0;
    size_t height = 0;
    double min_value = 0.0;
    double max_value = 0.0;
    std::vector<double> values;
};

struct RegularGridPoint {
    size_t level = 0;
    size_t samples = 0;
    double value = 0.0;
    double absolute_error = 0.0;
};

std::string option_value(int argc, char** argv, const std::string& name, std::string fallback) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (argv[index] == name) {
            return argv[index + 1];
        }
    }
    return fallback;
}

Snapshot capture_snapshot(
    const core::Geometry& geometry,
    const core::VertexCache<examples::LevelSetVertexValue>& cache,
    const examples::LevelSetIndicator2D& function,
    const adaptive::StepEvent<examples::LevelSetEstimateValue>& event) {
    Snapshot snapshot;
    snapshot.step = event.step;
    snapshot.work = event.work;
    snapshot.refinements = event.refinements;
    snapshot.value = event.value.integral;
    snapshot.estimated_error = event.error_scalar;
    snapshot.absolute_error = std::abs(event.value.integral - function.exact_integral());
    snapshot.active_simplices = geometry.simplices().n_active();
    snapshot.cached_vertices = cache.size();

    const auto active = geometry.simplices().active_simplices();
    snapshot.triangles.reserve(active.size());
    for (const auto simplex_id : active) {
        const auto& simplex = geometry.simplices().simplex(simplex_id);
        TriangleFrame triangle;
        for (auto index = size_t{0}; index < simplex.vertex_ids.size(); ++index) {
            const auto vertex_id = simplex.vertex_ids[index];
            const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
            triangle.vertices[index] = VertexFrame{
                .x = point[0],
                .y = point[1],
                .value = function(point[0], point[1]),
            };
        }
        snapshot.triangles.push_back(triangle);
    }

    snapshot.evaluated_vertices.reserve(cache.size());
    for (auto vertex_id = core::VertexId{0}; vertex_id < geometry.vertices().size(); ++vertex_id) {
        if (!cache.contains(vertex_id)) {
            continue;
        }
        const auto point = geometry.vertices().dyadic_vertex(vertex_id).to_point();
        snapshot.evaluated_vertices.push_back(VertexFrame{
            .x = point[0],
            .y = point[1],
            .value = function(point[0], point[1]),
        });
    }

    return snapshot;
}

FunctionGrid sample_function_grid(const examples::LevelSetIndicator2D& function, size_t width,
                                  size_t height) {
    FunctionGrid grid;
    grid.width = width;
    grid.height = height;
    grid.min_value = std::numeric_limits<double>::infinity();
    grid.max_value = -std::numeric_limits<double>::infinity();
    grid.values.reserve(width * height);

    for (size_t row = 0; row < height; ++row) {
        const double y = (static_cast<double>(row) + 0.5) / static_cast<double>(height);
        for (size_t column = 0; column < width; ++column) {
            const double x = (static_cast<double>(column) + 0.5) / static_cast<double>(width);
            const double value = function(x, y);
            grid.min_value = std::min(grid.min_value, value);
            grid.max_value = std::max(grid.max_value, value);
            grid.values.push_back(value);
        }
    }

    return grid;
}

double tensor_trapezoid_integral(const examples::LevelSetIndicator2D& function,
                                 size_t cells_per_axis) {
    const double h = 1.0 / static_cast<double>(cells_per_axis);
    double sum = 0.0;

    for (size_t row = 0; row <= cells_per_axis; ++row) {
        const double y = static_cast<double>(row) * h;
        const double y_weight = (row == 0 || row == cells_per_axis) ? 0.5 : 1.0;
        for (size_t column = 0; column <= cells_per_axis; ++column) {
            const double x = static_cast<double>(column) * h;
            const double x_weight = (column == 0 || column == cells_per_axis) ? 0.5 : 1.0;
            sum += x_weight * y_weight * function(x, y);
        }
    }

    return sum * h * h;
}

std::vector<RegularGridPoint> regular_grid_series(const examples::LevelSetIndicator2D& function,
                                                  double exact) {
    std::vector<RegularGridPoint> points;
    points.reserve(14);

    for (size_t level = 0; level <= 13; ++level) {
        const size_t cells_per_axis = size_t{1} << level;
        const size_t samples = (cells_per_axis + 1) * (cells_per_axis + 1);
        const double value = tensor_trapezoid_integral(function, cells_per_axis);
        points.push_back(RegularGridPoint{
            .level = level,
            .samples = samples,
            .value = value,
            .absolute_error = std::abs(value - exact),
        });
    }

    return points;
}

void write_json_number(std::ostream& out, double value) {
    out << std::setprecision(17) << value;
}

void write_function_grid_json(std::ostream& out, const FunctionGrid& grid) {
    out << "\"functionGrid\":{";
    out << "\"width\":" << grid.width << ",";
    out << "\"height\":" << grid.height << ",";
    out << "\"minValue\":";
    write_json_number(out, grid.min_value);
    out << ",\"maxValue\":";
    write_json_number(out, grid.max_value);
    out << ",\"values\":[";
    for (size_t index = 0; index < grid.values.size(); ++index) {
        write_json_number(out, grid.values[index]);
        if (index + 1 != grid.values.size()) {
            out << ",";
        }
    }
    out << "]}";
}

void write_regular_grid_json(std::ostream& out, const std::vector<RegularGridPoint>& points) {
    out << "\"regularGrid\":[";
    for (size_t index = 0; index < points.size(); ++index) {
        const auto& point = points[index];
        out << "{";
        out << "\"level\":" << point.level << ",";
        out << "\"samples\":" << point.samples << ",";
        out << "\"value\":";
        write_json_number(out, point.value);
        out << ",\"absoluteError\":";
        write_json_number(out, point.absolute_error);
        out << "}";
        if (index + 1 != points.size()) {
            out << ",";
        }
    }
    out << "]";
}

void write_visualization_json(std::ostream& out, const std::vector<Snapshot>& snapshots,
                              const FunctionGrid& function_grid,
                              const std::vector<RegularGridPoint>& regular_grid, double exact) {
    out << "{\n";
    out << "\"exact\":";
    write_json_number(out, exact);
    out << ",\n";
    write_function_grid_json(out, function_grid);
    out << ",\n";
    write_regular_grid_json(out, regular_grid);
    out << ",\n\"snapshots\":[\n";
    for (size_t snapshot_index = 0; snapshot_index < snapshots.size(); ++snapshot_index) {
        const auto& snapshot = snapshots[snapshot_index];
        out << "{";
        out << "\"step\":" << snapshot.step << ",";
        out << "\"work\":" << snapshot.work << ",";
        out << "\"refinements\":" << snapshot.refinements << ",";
        out << "\"value\":";
        write_json_number(out, snapshot.value);
        out << ",\"estimatedError\":";
        write_json_number(out, snapshot.estimated_error);
        out << ",\"absoluteError\":";
        write_json_number(out, snapshot.absolute_error);
        out << ",\"activeSimplices\":" << snapshot.active_simplices << ",";
        out << "\"cachedVertices\":" << snapshot.cached_vertices << ",";
        out << "\"evaluatedVertices\":[";
        for (size_t vertex_index = 0; vertex_index < snapshot.evaluated_vertices.size();
             ++vertex_index) {
            const auto& vertex = snapshot.evaluated_vertices[vertex_index];
            out << "[";
            write_json_number(out, vertex.x);
            out << ",";
            write_json_number(out, vertex.y);
            out << ",";
            write_json_number(out, vertex.value);
            out << "]";
            if (vertex_index + 1 != snapshot.evaluated_vertices.size()) {
                out << ",";
            }
        }
        out << "],\"triangles\":[";
        for (size_t triangle_index = 0; triangle_index < snapshot.triangles.size();
             ++triangle_index) {
            const auto& triangle = snapshot.triangles[triangle_index];
            out << "[";
            for (size_t vertex_index = 0; vertex_index < triangle.vertices.size(); ++vertex_index) {
                const auto& vertex = triangle.vertices[vertex_index];
                out << "[";
                write_json_number(out, vertex.x);
                out << ",";
                write_json_number(out, vertex.y);
                out << ",";
                write_json_number(out, vertex.value);
                out << "]";
                if (vertex_index + 1 != triangle.vertices.size()) {
                    out << ",";
                }
            }
            out << "]";
            if (triangle_index + 1 != snapshot.triangles.size()) {
                out << ",";
            }
        }
        out << "]}";
        if (snapshot_index + 1 != snapshots.size()) {
            out << ",";
        }
        out << "\n";
    }
    out << "]\n";
    out << "}";
}

void write_html(const std::string& path, const std::vector<Snapshot>& snapshots,
                const FunctionGrid& function_grid,
                const std::vector<RegularGridPoint>& regular_grid, double exact) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("could not open visualization output file");
    }

    out << R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AdaptiveSimplex Level-Set Trace</title>
<style>
:root {
  color-scheme: dark;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: #101316;
  color: #f4f0e8;
}
body {
  margin: 0;
  min-height: 100vh;
  display: grid;
  grid-template-rows: auto 1fr;
}
header {
  padding: 18px 22px 12px;
  border-bottom: 1px solid #2b3338;
  background: #151a1d;
}
h1 {
  margin: 0;
  font-size: 21px;
  font-weight: 700;
}
main {
  display: grid;
  grid-template-columns: minmax(560px, 1fr) 390px;
  min-height: 0;
}
.stage {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 1px;
  min-height: 480px;
  background: #2b3338;
}
.panel {
  position: relative;
  min-width: 0;
  background: #111518;
}
.panel-title {
  position: absolute;
  top: 12px;
  left: 14px;
  z-index: 1;
  padding: 4px 7px;
  border: 1px solid rgba(246, 240, 228, 0.24);
  border-radius: 5px;
  background: rgba(17, 21, 24, 0.72);
  color: #f4f0e8;
  font-size: 13px;
  font-weight: 650;
  pointer-events: none;
}
canvas {
  display: block;
  width: 100%;
  height: 100%;
}
aside {
  border-left: 1px solid #2b3338;
  background: #171d20;
  padding: 18px;
}
.controls {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 12px;
  align-items: center;
  margin-bottom: 16px;
}
button {
  width: 64px;
  height: 36px;
  border: 1px solid #3a464d;
  border-radius: 6px;
  color: #f4f0e8;
  background: #243037;
  font-size: 15px;
  cursor: pointer;
}
input[type="range"] {
  width: 100%;
}
.metric {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 12px;
  padding: 9px 0;
  border-bottom: 1px solid #273035;
  font-size: 14px;
}
.label {
  color: #a9b4ba;
}
.value {
  font-variant-numeric: tabular-nums;
}
.plot {
  height: 250px;
  margin-top: 8px;
  border: 1px solid #2b3338;
  border-radius: 6px;
  background: #111518;
}
.plot-legend {
  display: flex;
  gap: 14px;
  align-items: center;
  margin-top: 18px;
  color: #c4ced3;
  font-size: 12px;
}
.legend-item {
  display: inline-flex;
  gap: 6px;
  align-items: center;
}
.legend-line {
  width: 20px;
  height: 2px;
  border-radius: 2px;
}
@media (max-width: 840px) {
  main {
    grid-template-columns: 1fr;
  }
  .stage {
    grid-template-columns: 1fr;
  }
  aside {
    border-left: 0;
    border-top: 1px solid #2b3338;
  }
  .stage {
    min-height: 420px;
  }
}
</style>
</head>
<body>
<header><h1>AdaptiveSimplex Level-Set Trace</h1></header>
<main>
<section class="stage">
  <div class="panel">
    <div class="panel-title">AdaptiveSimplex</div>
    <canvas id="adaptive"></canvas>
  </div>
  <div class="panel">
    <div class="panel-title">Uniform tensor grid</div>
    <canvas id="uniform"></canvas>
  </div>
</section>
<aside>
<div class="controls">
  <button id="play" title="Play or pause animation">Play</button>
  <input id="scrub" type="range" min="0" value="0">
</div>
<div class="metric"><span class="label">Step</span><span class="value" id="step"></span></div>
<div class="metric"><span class="label">Integral</span><span class="value" id="integral"></span></div>
<div class="metric"><span class="label">Exact</span><span class="value" id="exact"></span></div>
<div class="metric"><span class="label">Absolute error</span><span class="value" id="absError"></span></div>
<div class="metric"><span class="label">Estimated error</span><span class="value" id="estError"></span></div>
<div class="metric"><span class="label">Refinements</span><span class="value" id="refinements"></span></div>
<div class="metric"><span class="label">Adaptive new f evals</span><span class="value" id="adaptiveSamples"></span></div>
<div class="metric"><span class="label">Uniform new f evals</span><span class="value" id="uniformSamples"></span></div>
<div class="metric"><span class="label">Uniform true error</span><span class="value" id="uniformError"></span></div>
<div class="metric"><span class="label">Active simplices</span><span class="value" id="active"></span></div>
<div class="plot-legend">
  <span class="legend-item"><span class="legend-line" style="background:#f7a072"></span>AdaptiveSimplex</span>
  <span class="legend-item"><span class="legend-line" style="background:#7bdff2"></span>Tensor grid</span>
</div>
<canvas class="plot" id="plot"></canvas>
</aside>
</main>
<script>
const data = )HTML";
    write_visualization_json(out, snapshots, function_grid, regular_grid, exact);
    out << R"HTML(;
const adaptiveCanvas = document.getElementById('adaptive');
const uniformCanvas = document.getElementById('uniform');
const plot = document.getElementById('plot');
const scrub = document.getElementById('scrub');
const play = document.getElementById('play');
const fields = {
  step: document.getElementById('step'),
  integral: document.getElementById('integral'),
  exact: document.getElementById('exact'),
  absError: document.getElementById('absError'),
  estError: document.getElementById('estError'),
  refinements: document.getElementById('refinements'),
  adaptiveSamples: document.getElementById('adaptiveSamples'),
  uniformSamples: document.getElementById('uniformSamples'),
  uniformError: document.getElementById('uniformError'),
  active: document.getElementById('active')
};
let frame = 0;
let playing = true;
const initialUniformLevel = 2;
const adaptivePoints = data.snapshots.map(s => ({
  samples: Math.max(1, s.work),
  error: Math.max(s.absoluteError, 1e-16)
}));
const tensorPoints = data.regularGrid.map(p => ({
  level: p.level,
  samples: Math.max(1, p.samples),
  error: Math.max(p.absoluteError, 1e-16)
}));
const maxAdaptiveSamples = Math.max(...adaptivePoints.map(p => p.samples));
const visibleTensorPoints = [];
for (const point of tensorPoints) {
  if (point.level < initialUniformLevel) continue;
  if (point.samples <= maxAdaptiveSamples) {
    visibleTensorPoints.push(point);
    continue;
  }
  visibleTensorPoints.push(point);
  break;
}
const allPlotPoints = adaptivePoints.concat(visibleTensorPoints);
const minSamples = Math.min(...allPlotPoints.map(p => p.samples));
const maxSamples = Math.max(...allPlotPoints.map(p => p.samples));
const minError = Math.min(...allPlotPoints.map(p => p.error));
const maxError = Math.max(...allPlotPoints.map(p => p.error));
scrub.max = Math.max(0, data.snapshots.length - 1);
function fitCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * scale));
  canvas.height = Math.max(1, Math.floor(rect.height * scale));
  const ctx = canvas.getContext('2d');
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  return {ctx, width: rect.width, height: rect.height};
}
function plotArea(width, height) {
  const margin = Math.min(width, height) * 0.07;
  const size = Math.min(width, height) - 2 * margin;
  return {
    left: (width - size) / 2,
    top: (height - size) / 2,
    size
  };
}
function dataToScreen(x, y, area) {
  return [area.left + x * area.size, area.top + (1 - y) * area.size];
}
function mix(left, right, t) {
  return Math.round(left + (right - left) * t);
}
function colorMapColor(value) {
  return value >= 0.5 ? [232, 119, 61] : [10, 54, 82];
}
function buildFunctionMapCanvas() {
  const grid = data.functionGrid;
  const canvas = document.createElement('canvas');
  canvas.width = grid.width;
  canvas.height = grid.height;
  const ctx = canvas.getContext('2d');
  const image = ctx.createImageData(grid.width, grid.height);
  for (let row = 0; row < grid.height; ++row) {
    const sourceRow = grid.height - 1 - row;
    for (let column = 0; column < grid.width; ++column) {
      const value = grid.values[sourceRow * grid.width + column];
      const [r, g, b] = colorMapColor(value);
      const offset = 4 * (row * grid.width + column);
      image.data[offset] = r;
      image.data[offset + 1] = g;
      image.data[offset + 2] = b;
      image.data[offset + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  return canvas;
}
const functionMapCanvas = buildFunctionMapCanvas();
function drawBoundary(ctx, area) {
  ctx.strokeStyle = 'rgba(246, 240, 228, 0.9)';
  ctx.lineWidth = 1.4;
  ctx.strokeRect(area.left, area.top, area.size, area.size);
}
function drawFunctionBackground(ctx, area) {
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(functionMapCanvas, area.left, area.top, area.size, area.size);
  drawBoundary(ctx, area);
}
function drawTriangleEdges(ctx, triangles, area) {
  ctx.strokeStyle = 'rgba(246, 240, 228, 0.68)';
  ctx.lineWidth = 1.1;
  for (const triangle of triangles) {
    const p0 = dataToScreen(triangle[0][0], triangle[0][1], area);
    const p1 = dataToScreen(triangle[1][0], triangle[1][1], area);
    const p2 = dataToScreen(triangle[2][0], triangle[2][1], area);
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.closePath();
    ctx.stroke();
  }
}
function drawEvaluatedVertices(ctx, vertices, area) {
  ctx.fillStyle = '#fff7df';
  ctx.strokeStyle = 'rgba(16, 19, 22, 0.9)';
  ctx.lineWidth = 1.2;
  for (const vertex of vertices) {
    const [x, y] = dataToScreen(vertex[0], vertex[1], area);
    ctx.beginPath();
    ctx.arc(x, y, 2.2, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
}
function drawAdaptive(index) {
  const {ctx, width, height} = fitCanvas(adaptiveCanvas);
  const snapshot = data.snapshots[index];
  const area = plotArea(width, height);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#111518';
  ctx.fillRect(0, 0, width, height);
  drawFunctionBackground(ctx, area);
  drawTriangleEdges(ctx, snapshot.triangles, area);
  drawEvaluatedVertices(ctx, snapshot.evaluatedVertices, area);
}
function uniformForBudget(evaluations) {
  let selected = data.regularGrid[Math.min(initialUniformLevel, data.regularGrid.length - 1)];
  for (const point of data.regularGrid) {
    if (point.level < initialUniformLevel) {
      continue;
    }
    if (point.samples <= evaluations) {
      selected = point;
    } else {
      break;
    }
  }
  return selected;
}
function drawUniformGridLines(ctx, area, cellsPerAxis) {
  ctx.strokeStyle = 'rgba(123, 223, 242, 0.68)';
  ctx.lineWidth = 1;
  for (let index = 0; index <= cellsPerAxis; ++index) {
    const t = index / cellsPerAxis;
    const x = area.left + t * area.size;
    const y = area.top + t * area.size;
    ctx.beginPath();
    ctx.moveTo(x, area.top);
    ctx.lineTo(x, area.top + area.size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(area.left, y);
    ctx.lineTo(area.left + area.size, y);
    ctx.stroke();
  }
}
function drawUniformVertices(ctx, area, cellsPerAxis) {
  const radius = cellsPerAxis <= 16 ? 2.3 : cellsPerAxis <= 64 ? 1.7 : 1.05;
  ctx.fillStyle = '#e8fbff';
  ctx.strokeStyle = 'rgba(16, 19, 22, 0.9)';
  ctx.lineWidth = 1;
  for (let row = 0; row <= cellsPerAxis; ++row) {
    for (let column = 0; column <= cellsPerAxis; ++column) {
      const [x, y] = dataToScreen(column / cellsPerAxis, row / cellsPerAxis, area);
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, 2 * Math.PI);
      ctx.fill();
      if (radius > 1.2) ctx.stroke();
    }
  }
}
function drawUniform(point) {
  const {ctx, width, height} = fitCanvas(uniformCanvas);
  const area = plotArea(width, height);
  const cellsPerAxis = 1 << point.level;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#111518';
  ctx.fillRect(0, 0, width, height);
  drawFunctionBackground(ctx, area);
  drawUniformGridLines(ctx, area, cellsPerAxis);
  drawUniformVertices(ctx, area, cellsPerAxis);
}
function logScale(value, min, max, start, end) {
  const logMin = Math.log10(min);
  const logMax = Math.log10(max);
  const t = (Math.log10(value) - logMin) / (logMax - logMin || 1);
  return start + t * (end - start);
}
function formatTick(value) {
  if (value >= 1000000) return `${(value / 1000000).toFixed(value >= 10000000 ? 0 : 1)}M`;
  if (value >= 1000) return `${(value / 1000).toFixed(value >= 10000 ? 0 : 1)}k`;
  if (value >= 1) return `${Math.round(value)}`;
  return value.toExponential(0);
}
function logTicks(min, max, targetCount) {
  const minPow = Math.ceil(Math.log10(min));
  const maxPow = Math.floor(Math.log10(max));
  const ticks = [];
  for (let power = minPow; power <= maxPow; ++power) {
    ticks.push(10 ** power);
  }
  if (ticks.length >= 2 && ticks.length <= targetCount + 2) return ticks;
  const result = [];
  for (let index = 0; index < targetCount; ++index) {
    const t = index / Math.max(1, targetCount - 1);
    result.push(10 ** (Math.log10(min) + t * (Math.log10(max) - Math.log10(min))));
  }
  return result;
}
function drawPlotGrid(ctx, area) {
  const xTicks = logTicks(minSamples, maxSamples, 5);
  const yTicks = logTicks(minError, maxError, 5);
  ctx.font = '11px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'center';
  ctx.fillStyle = '#a9b4ba';
  ctx.strokeStyle = 'rgba(169, 180, 186, 0.2)';
  ctx.lineWidth = 1;
  for (const tick of xTicks) {
    const x = logScale(tick, minSamples, maxSamples, area.left, area.left + area.width);
    ctx.beginPath();
    ctx.moveTo(x, area.top);
    ctx.lineTo(x, area.top + area.height);
    ctx.stroke();
    ctx.fillText(formatTick(tick), x, area.top + area.height + 15);
  }
  ctx.textAlign = 'right';
  for (const tick of yTicks) {
    const y = logScale(tick, minError, maxError, area.top + area.height, area.top);
    ctx.beginPath();
    ctx.moveTo(area.left, y);
    ctx.lineTo(area.left + area.width, y);
    ctx.stroke();
    ctx.fillText(formatTick(tick), area.left - 7, y);
  }
  ctx.strokeStyle = 'rgba(246, 240, 228, 0.55)';
  ctx.strokeRect(area.left, area.top, area.width, area.height);
  ctx.fillStyle = '#a9b4ba';
  ctx.textAlign = 'center';
  ctx.fillText('Evaluations of f(x, y)', area.left + area.width / 2, area.top + area.height + 33);
  ctx.save();
  ctx.translate(area.left - 45, area.top + area.height / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = 'center';
  ctx.fillText('True absolute error', 0, 0);
  ctx.restore();
}
function drawSeries(ctx, points, area, stroke) {
  ctx.beginPath();
  points.forEach((point, index) => {
    const x = logScale(point.samples, minSamples, maxSamples, area.left, area.left + area.width);
    const y = logScale(point.error, minError, maxError, area.top + area.height, area.top);
    if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 2;
  ctx.stroke();
}
function drawPlot(index, uniform) {
  const {ctx, width, height} = fitCanvas(plot);
  const area = {left: 64, top: 18, width: Math.max(1, width - 84), height: Math.max(1, height - 70)};
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#111518';
  ctx.fillRect(0, 0, width, height);
  drawPlotGrid(ctx, area);
  drawSeries(ctx, visibleTensorPoints, area, '#7bdff2');
  drawSeries(ctx, adaptivePoints, area, '#f7a072');
  const current = adaptivePoints[index];
  const x = logScale(current.samples, minSamples, maxSamples, area.left, area.left + area.width);
  const y = logScale(current.error, minError, maxError, area.top + area.height, area.top);
  ctx.fillStyle = '#f4f0e8';
  ctx.beginPath();
  ctx.arc(x, y, 4, 0, 2 * Math.PI);
  ctx.fill();
  const uniformX = logScale(uniform.samples, minSamples, maxSamples, area.left, area.left + area.width);
  const uniformY = logScale(Math.max(uniform.absoluteError, 1e-16), minError, maxError, area.top + area.height, area.top);
  ctx.strokeStyle = '#f4f0e8';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(uniformX, uniformY, 5, 0, 2 * Math.PI);
  ctx.stroke();
}
function render(index) {
  frame = Math.max(0, Math.min(data.snapshots.length - 1, index));
  const snapshot = data.snapshots[frame];
  const uniform = uniformForBudget(snapshot.work);
  scrub.value = frame;
  fields.step.textContent = `${snapshot.step} / ${data.snapshots.length - 1}`;
  fields.integral.textContent = snapshot.value.toExponential(8);
  fields.exact.textContent = data.exact.toExponential(8);
  fields.absError.textContent = snapshot.absoluteError.toExponential(3);
  fields.estError.textContent = snapshot.estimatedError.toExponential(3);
  fields.refinements.textContent = snapshot.refinements;
  fields.adaptiveSamples.textContent = snapshot.work;
  fields.uniformSamples.textContent = uniform.samples;
  fields.uniformError.textContent = uniform.absoluteError.toExponential(3);
  fields.active.textContent = snapshot.activeSimplices;
  drawAdaptive(frame);
  drawUniform(uniform);
  drawPlot(frame, uniform);
}
function tick() {
  if (playing) {
    render((frame + 1) % data.snapshots.length);
  }
  window.setTimeout(tick, 120);
}
play.addEventListener('click', () => {
  playing = !playing;
  play.textContent = playing ? 'Pause' : 'Play';
});
scrub.addEventListener('input', () => {
  playing = false;
  play.textContent = 'Play';
  render(Number(scrub.value));
});
window.addEventListener('resize', () => render(frame));
play.textContent = 'Pause';
render(0);
tick();
</script>
</body>
</html>
)HTML";
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto output_path =
            option_value(argc, argv, "--output", "level_set_visualization.html");

        auto function = examples::LevelSetIndicator2D{};
        auto geometry = examples::level_set_geometry();
        auto cache = core::VertexCache<examples::LevelSetVertexValue>{};
        auto integrand = examples::LevelSetIntegrand{cache, function};
        auto options = examples::level_set_options();

        std::vector<Snapshot> snapshots;
        const auto observer = [&](const adaptive::StepEvent<examples::LevelSetEstimateValue>& event) {
            snapshots.push_back(capture_snapshot(geometry, cache, function, event));
        };

        const auto result = adaptive::run(geometry, integrand, options, observer);
        if (!result.converged) {
            return 1;
        }

        const double exact = function.exact_integral();
        const auto function_grid = sample_function_grid(function, 300, 300);
        const auto regular_grid = regular_grid_series(function, exact);

        write_html(output_path, snapshots, function_grid, regular_grid, exact);
        std::cout << "wrote " << output_path << "\n";
        std::cout << "frames = " << snapshots.size() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
