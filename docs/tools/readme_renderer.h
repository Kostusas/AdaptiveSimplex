#pragma once

#include "comparison_trace.h"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace adaptivesimplex::docs {

enum class ReadmeCaseKind {
    level_set,
    two_peak,
};

enum class InsetCorner {
    top_left,
    bottom_right,
};

struct Rgb {
    std::uint8_t r = 0;
    std::uint8_t g = 0;
    std::uint8_t b = 0;
};

inline constexpr Rgb adaptive_color{247, 160, 114};
inline constexpr Rgb adaptive_edge{232, 132, 82};
inline constexpr Rgb adaptive_point{255, 212, 178};
inline constexpr Rgb trapezoid_color{123, 223, 242};
inline constexpr Rgb trapezoid_grid{79, 177, 196};
inline constexpr Rgb trapezoid_point{212, 250, 255};

struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

class PpmImage {
public:
    PpmImage(int width, int height, Rgb background)
        : width_(width), height_(height), pixels_(static_cast<size_t>(width * height), background) {
        if (width <= 0 || height <= 0) {
            throw std::runtime_error("PpmImage: invalid dimensions");
        }
    }

    int width() const noexcept {
        return width_;
    }
    int height() const noexcept {
        return height_;
    }

    void set(int x, int y, Rgb color) {
        if (x < 0 || y < 0 || x >= width_ || y >= height_) {
            return;
        }
        pixels_[static_cast<size_t>(y * width_ + x)] = color;
    }

    Rgb get(int x, int y) const {
        if (x < 0 || y < 0 || x >= width_ || y >= height_) {
            return {};
        }
        return pixels_[static_cast<size_t>(y * width_ + x)];
    }

    void blend(int x, int y, Rgb color, double alpha) {
        if (x < 0 || y < 0 || x >= width_ || y >= height_) {
            return;
        }
        const auto base = get(x, y);
        set(x, y, Rgb{
                     .r = static_cast<std::uint8_t>(
                         std::clamp((1.0 - alpha) * base.r + alpha * color.r, 0.0, 255.0)
                     ),
                     .g = static_cast<std::uint8_t>(
                         std::clamp((1.0 - alpha) * base.g + alpha * color.g, 0.0, 255.0)
                     ),
                     .b = static_cast<std::uint8_t>(
                         std::clamp((1.0 - alpha) * base.b + alpha * color.b, 0.0, 255.0)
                     ),
                 });
    }

    void write(const std::string& path) const {
        std::ofstream out(path, std::ios::binary);
        if (!out) {
            throw std::runtime_error("PpmImage: could not open output");
        }
        out << "P6\n" << width_ << " " << height_ << "\n255\n";
        for (const auto pixel : pixels_) {
            const char bytes[3] = {
                static_cast<char>(pixel.r),
                static_cast<char>(pixel.g),
                static_cast<char>(pixel.b),
            };
            out.write(bytes, 3);
        }
    }

private:
    int width_ = 0;
    int height_ = 0;
    std::vector<Rgb> pixels_;
};

inline Rgb mix(Rgb left, Rgb right, double t) {
    t = std::clamp(t, 0.0, 1.0);
    return Rgb{
        .r = static_cast<std::uint8_t>(std::round(left.r + (right.r - left.r) * t)),
        .g = static_cast<std::uint8_t>(std::round(left.g + (right.g - left.g) * t)),
        .b = static_cast<std::uint8_t>(std::round(left.b + (right.b - left.b) * t)),
    };
}

inline Rgb function_color(ReadmeCaseKind kind, const FunctionGrid& grid, double value) {
    if (kind == ReadmeCaseKind::level_set) {
        return value >= 0.5 ? Rgb{204, 197, 178} : Rgb{36, 43, 45};
    }

    const double span = std::max(1e-30, grid.max_value - grid.min_value);
    const double t = std::clamp((value - grid.min_value) / span, 0.0, 1.0);
    if (t < 0.5) {
        return mix(Rgb{7, 50, 77}, Rgb{244, 223, 132}, t / 0.5);
    }
    return mix(Rgb{244, 223, 132}, Rgb{215, 76, 45}, (t - 0.5) / 0.5);
}

inline void fill_rect(PpmImage& image, Rect rect, Rgb color) {
    for (int y = rect.y; y < rect.y + rect.height; ++y) {
        for (int x = rect.x; x < rect.x + rect.width; ++x) {
            image.set(x, y, color);
        }
    }
}

inline void blend_rect(PpmImage& image, Rect rect, Rgb color, double alpha) {
    for (int y = rect.y; y < rect.y + rect.height; ++y) {
        for (int x = rect.x; x < rect.x + rect.width; ++x) {
            image.blend(x, y, color, alpha);
        }
    }
}

inline void draw_line(PpmImage& image, double x0, double y0, double x1, double y1, Rgb color,
                      int thickness = 1) {
    const int steps = std::max(1, static_cast<int>(std::ceil(std::hypot(x1 - x0, y1 - y0))));
    for (int step = 0; step <= steps; ++step) {
        const double t = static_cast<double>(step) / static_cast<double>(steps);
        const int x = static_cast<int>(std::round(x0 + (x1 - x0) * t));
        const int y = static_cast<int>(std::round(y0 + (y1 - y0) * t));
        for (int dy = -thickness / 2; dy <= thickness / 2; ++dy) {
            for (int dx = -thickness / 2; dx <= thickness / 2; ++dx) {
                image.set(x + dx, y + dy, color);
            }
        }
    }
}

inline void stroke_rect(PpmImage& image, Rect rect, Rgb color, int thickness = 1) {
    for (int offset = 0; offset < thickness; ++offset) {
        draw_line(image, rect.x + offset, rect.y + offset, rect.x + rect.width - 1 - offset,
                  rect.y + offset, color);
        draw_line(image, rect.x + offset, rect.y + rect.height - 1 - offset,
                  rect.x + rect.width - 1 - offset, rect.y + rect.height - 1 - offset, color);
        draw_line(image, rect.x + offset, rect.y + offset, rect.x + offset,
                  rect.y + rect.height - 1 - offset, color);
        draw_line(image, rect.x + rect.width - 1 - offset, rect.y + offset,
                  rect.x + rect.width - 1 - offset, rect.y + rect.height - 1 - offset, color);
    }
}

inline void fill_circle(PpmImage& image, double cx, double cy, double radius, Rgb color) {
    const int left = static_cast<int>(std::floor(cx - radius));
    const int right = static_cast<int>(std::ceil(cx + radius));
    const int top = static_cast<int>(std::floor(cy - radius));
    const int bottom = static_cast<int>(std::ceil(cy + radius));
    for (int y = top; y <= bottom; ++y) {
        for (int x = left; x <= right; ++x) {
            const double dx = static_cast<double>(x) - cx;
            const double dy = static_cast<double>(y) - cy;
            if (dx * dx + dy * dy <= radius * radius) {
                image.set(x, y, color);
            }
        }
    }
}

inline const char* glyph(char c, int row) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    switch (c) {
    case 'a': { static const char* p[]{"01110","10001","10001","11111","10001","10001","10001"}; return p[row]; }
    case 'b': { static const char* p[]{"11110","10001","10001","11110","10001","10001","11110"}; return p[row]; }
    case 'c': { static const char* p[]{"01111","10000","10000","10000","10000","10000","01111"}; return p[row]; }
    case 'd': { static const char* p[]{"11110","10001","10001","10001","10001","10001","11110"}; return p[row]; }
    case 'e': { static const char* p[]{"11111","10000","10000","11110","10000","10000","11111"}; return p[row]; }
    case 'f': { static const char* p[]{"11111","10000","10000","11110","10000","10000","10000"}; return p[row]; }
    case 'g': { static const char* p[]{"01111","10000","10000","10111","10001","10001","01111"}; return p[row]; }
    case 'h': { static const char* p[]{"10001","10001","10001","11111","10001","10001","10001"}; return p[row]; }
    case 'i': { static const char* p[]{"11111","00100","00100","00100","00100","00100","11111"}; return p[row]; }
    case 'j': { static const char* p[]{"00111","00010","00010","00010","00010","10010","01100"}; return p[row]; }
    case 'k': { static const char* p[]{"10001","10010","10100","11000","10100","10010","10001"}; return p[row]; }
    case 'l': { static const char* p[]{"10000","10000","10000","10000","10000","10000","11111"}; return p[row]; }
    case 'm': { static const char* p[]{"10001","11011","10101","10101","10001","10001","10001"}; return p[row]; }
    case 'n': { static const char* p[]{"10001","11001","10101","10011","10001","10001","10001"}; return p[row]; }
    case 'o': { static const char* p[]{"01110","10001","10001","10001","10001","10001","01110"}; return p[row]; }
    case 'p': { static const char* p[]{"11110","10001","10001","11110","10000","10000","10000"}; return p[row]; }
    case 'q': { static const char* p[]{"01110","10001","10001","10001","10101","10010","01101"}; return p[row]; }
    case 'r': { static const char* p[]{"11110","10001","10001","11110","10100","10010","10001"}; return p[row]; }
    case 's': { static const char* p[]{"01111","10000","10000","01110","00001","00001","11110"}; return p[row]; }
    case 't': { static const char* p[]{"11111","00100","00100","00100","00100","00100","00100"}; return p[row]; }
    case 'u': { static const char* p[]{"10001","10001","10001","10001","10001","10001","01110"}; return p[row]; }
    case 'v': { static const char* p[]{"10001","10001","10001","10001","10001","01010","00100"}; return p[row]; }
    case 'w': { static const char* p[]{"10001","10001","10001","10101","10101","10101","01010"}; return p[row]; }
    case 'x': { static const char* p[]{"10001","10001","01010","00100","01010","10001","10001"}; return p[row]; }
    case 'y': { static const char* p[]{"10001","10001","01010","00100","00100","00100","00100"}; return p[row]; }
    case 'z': { static const char* p[]{"11111","00001","00010","00100","01000","10000","11111"}; return p[row]; }
    case '0': { static const char* p[]{"01110","10001","10011","10101","11001","10001","01110"}; return p[row]; }
    case '1': { static const char* p[]{"00100","01100","00100","00100","00100","00100","01110"}; return p[row]; }
    case '2': { static const char* p[]{"01110","10001","00001","00010","00100","01000","11111"}; return p[row]; }
    case '3': { static const char* p[]{"11110","00001","00001","01110","00001","00001","11110"}; return p[row]; }
    case '4': { static const char* p[]{"00010","00110","01010","10010","11111","00010","00010"}; return p[row]; }
    case '5': { static const char* p[]{"11111","10000","10000","11110","00001","00001","11110"}; return p[row]; }
    case '6': { static const char* p[]{"01110","10000","10000","11110","10001","10001","01110"}; return p[row]; }
    case '7': { static const char* p[]{"11111","00001","00010","00100","01000","01000","01000"}; return p[row]; }
    case '8': { static const char* p[]{"01110","10001","10001","01110","10001","10001","01110"}; return p[row]; }
    case '9': { static const char* p[]{"01110","10001","10001","01111","00001","00001","01110"}; return p[row]; }
    case '.': { static const char* p[]{"00000","00000","00000","00000","00000","01100","01100"}; return p[row]; }
    case '-': { static const char* p[]{"00000","00000","00000","11111","00000","00000","00000"}; return p[row]; }
    case '+': { static const char* p[]{"00000","00100","00100","11111","00100","00100","00000"}; return p[row]; }
    case '/': { static const char* p[]{"00001","00010","00010","00100","01000","01000","10000"}; return p[row]; }
    case ':': { static const char* p[]{"00000","01100","01100","00000","01100","01100","00000"}; return p[row]; }
    case '#': { static const char* p[]{"01010","01010","11111","01010","11111","01010","01010"}; return p[row]; }
    default: { static const char* p[]{"00000","00000","00000","00000","00000","00000","00000"}; return p[row]; }
    }
}

inline int glyph_width(char c) {
    if (c == ' ') {
        return 3;
    }
    int width = 0;
    for (int row = 0; row < 7; ++row) {
        const char* bits = glyph(c, row);
        for (int column = 0; column < 5; ++column) {
            if (bits[column] == '1') {
                width = std::max(width, column + 1);
            }
        }
    }
    return std::max(width, 2);
}

inline int text_width(const std::string& text, int scale) {
    int width = 0;
    for (const char c : text) {
        width += (glyph_width(c) + 1) * scale;
    }
    return std::max(0, width - scale);
}

inline void draw_text(PpmImage& image, int x, int y, const std::string& text, Rgb color,
                      int scale = 1) {
    int cursor = x;
    for (const char c : text) {
        if (c == ' ') {
            cursor += (glyph_width(c) + 1) * scale;
            continue;
        }
        for (int row = 0; row < 7; ++row) {
            const char* bits = glyph(c, row);
            for (int column = 0; column < 5; ++column) {
                if (bits[column] != '1') {
                    continue;
                }
                fill_rect(image,
                          Rect{
                              .x = cursor + column * scale,
                              .y = y + row * scale,
                              .width = scale,
                              .height = scale,
                          },
                          color);
            }
        }
        cursor += (glyph_width(c) + 1) * scale;
    }
}

inline void draw_text_shadow(PpmImage& image, int x, int y, const std::string& text, Rgb color,
                             int scale = 1) {
    draw_text(image, x + 1, y + 1, text, Rgb{3, 6, 8}, scale);
    draw_text(image, x, y, text, color, scale);
}

inline void draw_centered_text_shadow(PpmImage& image, Rect rect, int y,
                                      const std::string& text, Rgb color, int scale = 1) {
    draw_text_shadow(image, rect.x + (rect.width - text_width(text, scale)) / 2, y, text, color,
                     scale);
}

inline Rect data_square(Rect panel) {
    const int label_space = 30;
    const int margin = std::max(14, panel.width / 28);
    const int available_width = panel.width - 2 * margin;
    const int available_height = panel.height - label_space - 2 * margin;
    const int size = std::max(1, std::min(available_width, available_height));
    return Rect{
        .x = panel.x + (panel.width - size) / 2,
        .y = panel.y + label_space + (panel.height - label_space - size) / 2,
        .width = size,
        .height = size,
    };
}

inline std::pair<double, double> to_screen(double x, double y, Rect area) {
    return {
        static_cast<double>(area.x) + x * static_cast<double>(area.width - 1),
        static_cast<double>(area.y + area.height - 1) - y * static_cast<double>(area.height - 1),
    };
}

inline void draw_function_grid(PpmImage& image, Rect area, const FunctionGrid& grid,
                               ReadmeCaseKind kind) {
    for (int py = 0; py < area.height; ++py) {
        const double y = 1.0 - (static_cast<double>(py) + 0.5) / static_cast<double>(area.height);
        const size_t row = std::min(grid.height - 1, static_cast<size_t>(y * grid.height));
        for (int px = 0; px < area.width; ++px) {
            const double x = (static_cast<double>(px) + 0.5) / static_cast<double>(area.width);
            const size_t column = std::min(grid.width - 1, static_cast<size_t>(x * grid.width));
            const double value = grid.values[row * grid.width + column];
            image.set(area.x + px, area.y + py, function_color(kind, grid, value));
        }
    }
}

inline void draw_triangles(PpmImage& image, const Snapshot& snapshot, Rect area) {
    for (const auto& triangle : snapshot.triangles) {
        const auto p0 = to_screen(triangle.vertices[0].x, triangle.vertices[0].y, area);
        const auto p1 = to_screen(triangle.vertices[1].x, triangle.vertices[1].y, area);
        const auto p2 = to_screen(triangle.vertices[2].x, triangle.vertices[2].y, area);
        draw_line(image, p0.first, p0.second, p1.first, p1.second, adaptive_edge);
        draw_line(image, p1.first, p1.second, p2.first, p2.second, adaptive_edge);
        draw_line(image, p2.first, p2.second, p0.first, p0.second, adaptive_edge);
    }
}

inline void draw_vertices(PpmImage& image, const std::vector<VertexFrame>& vertices, Rect area) {
    for (const auto& vertex : vertices) {
        const auto point = to_screen(vertex.x, vertex.y, area);
        fill_circle(image, point.first, point.second, 2.6, Rgb{18, 22, 24});
        fill_circle(image, point.first, point.second, 1.8, adaptive_point);
    }
}

inline void draw_uniform_grid(PpmImage& image, Rect area, const RegularGridPoint& uniform) {
    const size_t cells = size_t{1} << uniform.level;
    const size_t stride = std::max<size_t>(1, (cells + 128 - 1) / 128);
    for (size_t index = 0; index <= cells; index += stride) {
        const double t = static_cast<double>(index) / static_cast<double>(cells);
        const double x = area.x + t * static_cast<double>(area.width - 1);
        const double y = area.y + t * static_cast<double>(area.height - 1);
        draw_line(image, x, area.y, x, area.y + area.height - 1, trapezoid_grid);
        draw_line(image, area.x, y, area.x + area.width - 1, y, trapezoid_grid);
    }

    const double radius = cells <= 16 ? 2.1 : cells <= 64 ? 1.4 : 0.9;
    const size_t point_stride = std::max<size_t>(1, (cells + 96 - 1) / 96);
    for (size_t row = 0; row <= cells; row += point_stride) {
        for (size_t column = 0; column <= cells; column += point_stride) {
            const auto point = to_screen(static_cast<double>(column) / static_cast<double>(cells),
                                         static_cast<double>(row) / static_cast<double>(cells),
                                         area);
            fill_circle(image, point.first, point.second, radius, trapezoid_point);
        }
    }
}

inline double log_scale(double value, double min_value, double max_value, double start,
                        double end) {
    const double log_min = std::log10(min_value);
    const double log_max = std::log10(max_value);
    const double denominator = std::max(1e-30, log_max - log_min);
    const double t = (std::log10(value) - log_min) / denominator;
    return start + t * (end - start);
}

inline std::string compact_number(double value) {
    if (value >= 1'000'000.0) {
        return std::to_string(static_cast<int>(std::round(value / 1'000'000.0))) + "m";
    }
    if (value >= 1'000.0) {
        return std::to_string(static_cast<int>(std::round(value / 1'000.0))) + "k";
    }
    if (value >= 1.0) {
        return std::to_string(static_cast<int>(std::round(value)));
    }
    const int exponent = static_cast<int>(std::floor(std::log10(std::max(value, 1e-99))));
    return "1e" + std::to_string(exponent);
}

inline std::vector<double> log_ticks(double min_value, double max_value) {
    std::vector<double> all_ticks;
    const int first = static_cast<int>(std::ceil(std::log10(min_value)));
    const int last = static_cast<int>(std::floor(std::log10(max_value)));
    for (int power = first; power <= last; ++power) {
        all_ticks.push_back(std::pow(10.0, power));
    }
    if (all_ticks.empty()) {
        all_ticks.push_back(min_value);
        all_ticks.push_back(max_value);
    }
    if (all_ticks.size() <= 3) {
        return all_ticks;
    }

    std::vector<double> ticks;
    ticks.push_back(all_ticks.front());
    ticks.push_back(all_ticks[all_ticks.size() / 2]);
    ticks.push_back(all_ticks.back());
    return ticks;
}

inline void draw_series(PpmImage& image, const std::vector<std::pair<double, double>>& points,
                        Rect area, double min_samples, double max_samples, double min_error,
                        double max_error, Rgb color) {
    for (size_t index = 1; index < points.size(); ++index) {
        const auto& left = points[index - 1];
        const auto& right = points[index];
        const double x0 = log_scale(left.first, min_samples, max_samples, area.x,
                                    area.x + area.width - 1);
        const double y0 = log_scale(left.second, min_error, max_error,
                                    area.y + area.height - 1, area.y);
        const double x1 = log_scale(right.first, min_samples, max_samples, area.x,
                                    area.x + area.width - 1);
        const double y1 = log_scale(right.second, min_error, max_error,
                                    area.y + area.height - 1, area.y);
        draw_line(image, x0, y0, x1, y1, color, 2);
    }
}

inline void draw_error_inset(PpmImage& image, Rect square, InsetCorner corner,
                             std::span<const Snapshot> snapshots,
                             std::span<const RegularGridPoint> visible_regular,
                             const RegularGridPoint& current_uniform, size_t frame_index) {
    const int inset_width = std::max(145, square.width * 40 / 100);
    const int inset_height = std::max(98, square.height * 30 / 100);
    const int inset_margin_x = square.width * 4 / 100;
    const int inset_margin_y = square.height * 4 / 100;
    const int inset_x = corner == InsetCorner::top_left
                            ? square.x + inset_margin_x
                            : square.x + square.width - inset_width - inset_margin_x;
    const int inset_y = corner == InsetCorner::top_left
                            ? square.y + inset_margin_y
                            : square.y + square.height - inset_height - inset_margin_y;
    const Rect inset{inset_x, inset_y, inset_width, inset_height};
    blend_rect(image, inset, Rgb{10, 15, 18}, 0.88);
    stroke_rect(image, inset, Rgb{72, 83, 89});

    std::vector<std::pair<double, double>> adaptive_points;
    adaptive_points.reserve(snapshots.size());
    std::vector<std::pair<double, double>> regular_points;
    regular_points.reserve(visible_regular.size());

    for (const auto& snapshot : snapshots) {
        adaptive_points.push_back({
            static_cast<double>(std::max<std::int64_t>(1, snapshot.evaluations)),
            std::max(snapshot.absolute_error, 1e-16),
        });
    }
    for (const auto& point : visible_regular) {
        regular_points.push_back({
            static_cast<double>(std::max<size_t>(1, point.samples)),
            std::max(point.absolute_error, 1e-16),
        });
    }

    double min_samples = std::numeric_limits<double>::infinity();
    double max_samples = 0.0;
    double min_error = std::numeric_limits<double>::infinity();
    double max_error = 0.0;
    const auto include = [&](const std::pair<double, double>& point) {
        min_samples = std::min(min_samples, point.first);
        max_samples = std::max(max_samples, point.first);
        min_error = std::min(min_error, point.second);
        max_error = std::max(max_error, point.second);
    };
    for (const auto& point : adaptive_points) {
        include(point);
    }
    for (const auto& point : regular_points) {
        include(point);
    }

    const Rect plot{
        .x = inset.x + 39,
        .y = inset.y + 34,
        .width = std::max(1, inset.width - 49),
        .height = std::max(1, inset.height - 62),
    };

    for (const double tick : log_ticks(min_samples, max_samples)) {
        const double x = log_scale(tick, min_samples, max_samples, plot.x, plot.x + plot.width - 1);
        draw_line(image, x, plot.y, x, plot.y + plot.height - 1, Rgb{41, 50, 55});
        const auto label = compact_number(tick);
        draw_text_shadow(image, static_cast<int>(x) - text_width(label, 1) / 2,
                         plot.y + plot.height + 4, label, Rgb{166, 176, 181});
    }
    for (const double tick : log_ticks(min_error, max_error)) {
        const double y = log_scale(tick, min_error, max_error, plot.y + plot.height - 1, plot.y);
        draw_line(image, plot.x, y, plot.x + plot.width - 1, y, Rgb{41, 50, 55});
        draw_text_shadow(image, plot.x - 34, static_cast<int>(y) - 4, compact_number(tick),
                         Rgb{166, 176, 181});
    }
    stroke_rect(image, plot, Rgb{98, 108, 113});
    draw_text_shadow(image, plot.x, inset.y + 7, "Error", Rgb{210, 216, 218});
    const int legend_x = inset.width >= 170 ? inset.x + inset.width - 67 : inset.x + inset.width - 35;
    const int legend_y = inset.y + 8;
    draw_line(image, legend_x, legend_y + 4, legend_x + 14, legend_y + 4, adaptive_color, 2);
    draw_line(image, legend_x, legend_y + 15, legend_x + 14, legend_y + 15, trapezoid_color, 2);
    if (inset.width >= 170) {
        draw_text_shadow(image, legend_x + 18, legend_y, "adapt", Rgb{210, 216, 218});
        draw_text_shadow(image, legend_x + 18, legend_y + 11, "grid", Rgb{210, 216, 218});
    }
    const std::string x_label = "# func evals";
    draw_text_shadow(image, plot.x + (plot.width - text_width(x_label, 1)) / 2,
                     inset.y + inset.height - 11, x_label, Rgb{210, 216, 218});

    draw_series(image, regular_points, plot, min_samples, max_samples, min_error, max_error,
                trapezoid_color);
    draw_series(image, adaptive_points, plot, min_samples, max_samples, min_error, max_error,
                adaptive_color);

    const auto& current = adaptive_points[frame_index];
    const double ax = log_scale(current.first, min_samples, max_samples, plot.x,
                                plot.x + plot.width - 1);
    const double ay = log_scale(current.second, min_error, max_error, plot.y + plot.height - 1,
                                plot.y);
    fill_circle(image, ax, ay, 3.5, Rgb{248, 244, 232});

    const double ux = log_scale(static_cast<double>(current_uniform.samples), min_samples,
                                max_samples, plot.x, plot.x + plot.width - 1);
    const double uy = log_scale(std::max(current_uniform.absolute_error, 1e-16), min_error,
                                max_error, plot.y + plot.height - 1, plot.y);
    fill_circle(image, ux, uy, 4.5, Rgb{18, 22, 24});
    fill_circle(image, ux, uy, 2.4, Rgb{248, 244, 232});
}

inline void render_readme_frame(const std::string& path, ReadmeCaseKind kind,
                                const FunctionGrid& grid, std::span<const Snapshot> snapshots,
                                std::span<const RegularGridPoint> regular_grid,
                                std::span<const RegularGridPoint> visible_regular,
                                size_t frame_index, size_t min_uniform_level,
                                const std::string& title, InsetCorner inset_corner, int width,
                                int height) {
    PpmImage image(width, height, Rgb{14, 18, 21});
    fill_rect(image, Rect{0, 0, width, 30}, Rgb{18, 24, 28});
    draw_centered_text_shadow(image, Rect{0, 0, width, 30}, 8, title, Rgb{244, 240, 232}, 2);

    const int panel_top = 30;
    const int panel_height = height - panel_top;
    const Rect left_panel{0, panel_top, width / 2, panel_height};
    const Rect right_panel{width / 2, panel_top, width - width / 2, panel_height};
    fill_rect(image, left_panel, Rgb{15, 20, 23});
    fill_rect(image, right_panel, Rgb{15, 20, 23});
    fill_rect(image, Rect{width / 2 - 1, panel_top, 2, panel_height}, Rgb{39, 48, 53});

    const Rect left_square = data_square(left_panel);
    const Rect right_square = data_square(right_panel);
    draw_centered_text_shadow(image, Rect{left_square.x, left_panel.y, left_square.width, 30},
                              left_panel.y + 10, "AdaptiveSimplex", Rgb{244, 240, 232}, 2);
    draw_centered_text_shadow(image, Rect{right_square.x, right_panel.y, right_square.width, 30},
                              right_panel.y + 10, "Trapezoidal Rule Grid",
                              Rgb{244, 240, 232}, 2);

    draw_function_grid(image, left_square, grid, kind);
    draw_function_grid(image, right_square, grid, kind);
    stroke_rect(image, left_square, Rgb{216, 214, 203}, 1);
    stroke_rect(image, right_square, Rgb{216, 214, 203}, 1);

    const auto& snapshot = snapshots[frame_index];
    draw_triangles(image, snapshot, left_square);
    draw_vertices(image, snapshot.evaluated_vertices, left_square);

    const auto uniform = uniform_for_budget(regular_grid, snapshot.evaluations, min_uniform_level);
    draw_uniform_grid(image, right_square, uniform);
    draw_error_inset(image, right_square, inset_corner, snapshots, visible_regular, uniform,
                     frame_index);

    image.write(path);
}

}  // namespace adaptivesimplex::docs
