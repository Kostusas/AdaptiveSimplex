#include "adaptivesimplex/adaptive/adaptive_loop.h"
#include "adaptivesimplex_examples/two_peak_function.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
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
};

std::string option_value(int argc, char** argv, const std::string& name, std::string fallback) {
    for (int index = 1; index + 1 < argc; ++index) {
        if (argv[index] == name) {
            return argv[index + 1];
        }
    }
    return fallback;
}

Snapshot capture_snapshot(const core::Geometry& geometry, const core::VertexCache<double>& cache,
                          const examples::TwoPeakFunction2D& function,
                          const adaptive::StepEvent<double>& event) {
    Snapshot snapshot;
    snapshot.step = event.step;
    snapshot.work = event.work;
    snapshot.refinements = event.refinements;
    snapshot.value = event.value;
    snapshot.estimated_error = event.error_scalar;
    snapshot.absolute_error = std::abs(event.value - function.exact_integral());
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
                .value =
                    cache.contains(vertex_id) ? cache.get(vertex_id) : function(point[0], point[1]),
            };
        }
        snapshot.triangles.push_back(triangle);
    }

    return snapshot;
}

void write_json_number(std::ostream& out, double value) {
    out << std::setprecision(17) << value;
}

void write_snapshots_json(std::ostream& out, const std::vector<Snapshot>& snapshots, double exact) {
    out << "{\n";
    out << "\"exact\":";
    write_json_number(out, exact);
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
        out << "\"triangles\":[";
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

void write_html(const std::string& path, const std::vector<Snapshot>& snapshots, double exact) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("could not open visualization output file");
    }

    out << R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AdaptiveSimplex Two-Peak Trace</title>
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
  grid-template-columns: minmax(360px, 1fr) 330px;
  min-height: 0;
}
.stage {
  position: relative;
  min-height: 480px;
  background: #111518;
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
  height: 150px;
  margin-top: 20px;
  border: 1px solid #2b3338;
  border-radius: 6px;
  background: #111518;
}
@media (max-width: 840px) {
  main {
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
<header><h1>AdaptiveSimplex Two-Peak Trace</h1></header>
<main>
<section class="stage"><canvas id="mesh"></canvas></section>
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
<div class="metric"><span class="label">Work</span><span class="value" id="work"></span></div>
<div class="metric"><span class="label">Active simplices</span><span class="value" id="active"></span></div>
<canvas class="plot" id="plot"></canvas>
</aside>
</main>
<script>
const data = )HTML";
    write_snapshots_json(out, snapshots, exact);
    out << R"HTML(;
const mesh = document.getElementById('mesh');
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
  work: document.getElementById('work'),
  active: document.getElementById('active')
};
let frame = 0;
let playing = true;
const values = data.snapshots.flatMap(s => s.triangles.flatMap(t => t.map(v => v[2])));
const minValue = Math.min(...values);
const maxValue = Math.max(...values);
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
function color(value) {
  const t = Math.max(0, Math.min(1, (value - minValue) / (maxValue - minValue || 1)));
  const r = Math.round(34 + 221 * t);
  const g = Math.round(97 + 109 * Math.sin(t * Math.PI));
  const b = Math.round(122 + 79 * (1 - t));
  return `rgb(${r},${g},${b})`;
}
function point(v, width, height) {
  const margin = Math.min(width, height) * 0.07;
  const size = Math.min(width, height) - 2 * margin;
  const left = (width - size) / 2;
  const top = (height - size) / 2;
  return [left + v[0] * size, top + (1 - v[1]) * size];
}
function drawMesh(index) {
  const {ctx, width, height} = fitCanvas(mesh);
  const snapshot = data.snapshots[index];
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#111518';
  ctx.fillRect(0, 0, width, height);
  for (const triangle of snapshot.triangles) {
    const avg = (triangle[0][2] + triangle[1][2] + triangle[2][2]) / 3;
    const p0 = point(triangle[0], width, height);
    const p1 = point(triangle[1], width, height);
    const p2 = point(triangle[2], width, height);
    ctx.beginPath();
    ctx.moveTo(p0[0], p0[1]);
    ctx.lineTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.closePath();
    ctx.fillStyle = color(avg);
    ctx.globalAlpha = 0.72;
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.strokeStyle = 'rgba(246, 240, 228, 0.32)';
    ctx.lineWidth = 0.7;
    ctx.stroke();
  }
}
function drawPlot(index) {
  const {ctx, width, height} = fitCanvas(plot);
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = '#111518';
  ctx.fillRect(0, 0, width, height);
  const errors = data.snapshots.map(s => Math.max(s.absoluteError, 1e-16));
  const estimates = data.snapshots.map(s => Math.max(s.estimatedError, 1e-16));
  const all = errors.concat(estimates);
  const minLog = Math.log10(Math.min(...all));
  const maxLog = Math.log10(Math.max(...all));
  const x = i => 12 + i * (width - 24) / Math.max(1, data.snapshots.length - 1);
  const y = v => height - 12 - (Math.log10(v) - minLog) * (height - 24) / (maxLog - minLog || 1);
  function line(series, stroke) {
    ctx.beginPath();
    series.forEach((v, i) => {
      const px = x(i);
      const py = y(v);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  line(estimates, '#7bdff2');
  line(errors, '#f7a072');
  ctx.fillStyle = '#f4f0e8';
  ctx.beginPath();
  ctx.arc(x(index), y(errors[index]), 4, 0, 2 * Math.PI);
  ctx.fill();
}
function render(index) {
  frame = Math.max(0, Math.min(data.snapshots.length - 1, index));
  const snapshot = data.snapshots[frame];
  scrub.value = frame;
  fields.step.textContent = `${snapshot.step} / ${data.snapshots.length - 1}`;
  fields.integral.textContent = snapshot.value.toExponential(8);
  fields.exact.textContent = data.exact.toExponential(8);
  fields.absError.textContent = snapshot.absoluteError.toExponential(3);
  fields.estError.textContent = snapshot.estimatedError.toExponential(3);
  fields.refinements.textContent = snapshot.refinements;
  fields.work.textContent = snapshot.work;
  fields.active.textContent = snapshot.activeSimplices;
  drawMesh(frame);
  drawPlot(frame);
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
            option_value(argc, argv, "--output", "two_peak_visualization.html");

        auto function = examples::TwoPeakFunction2D{};
        auto geometry = examples::two_peak_geometry();
        auto cache = core::VertexCache<double>{};
        auto integrand = examples::TwoPeakIntegrand{cache, function};
        auto options = examples::two_peak_options();
        options.target_error = 1e-3;
        options.max_refinements = 2048;
        options.min_refinement_batch_size = 1;
        options.max_refinement_batch_size = 1;

        std::vector<Snapshot> snapshots;
        const auto observer = [&](const adaptive::StepEvent<double>& event) {
            snapshots.push_back(capture_snapshot(geometry, cache, function, event));
        };

        const auto result = adaptive::run(geometry, integrand, options, observer);
        if (!result.converged) {
            return 1;
        }

        write_html(output_path, snapshots, function.exact_integral());
        std::cout << "wrote " << output_path << "\n";
        std::cout << "frames = " << snapshots.size() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
