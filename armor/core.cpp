#include "core.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>
#ifndef BOOTSTRAP
#include "pose.h"
#include "weights.h"
#endif

namespace {
using std::abs;
using std::max;
using std::min;
using Byte = uint8_t;
struct Point {
    float x, y;
    Point operator+(Point p) const { return {x + p.x, y + p.y}; }
    Point operator-(Point p) const { return {x - p.x, y - p.y}; }
    Point operator*(float a) const { return {x * a, y * a}; }
    float len() const { return std::sqrt(x * x + y * y); }
};

struct Image {
    const Byte *data;
    int w, h, stride;
    const Byte *at(int x, int y) const { return data + y * stride + 3 * x; }
    // Chroma distinguishes team, luminance retains bright LED cores.
    float value(int x, int y, int team) const {
        if (unsigned(x) >= unsigned(w) || unsigned(y) >= unsigned(h))
            return 0;
        const Byte *p = at(x, y);
        int c = p[team + 1], o = p[1 - team];
        return max(0.f, min(2.1f * (c - o) + .62f * (c - p[1]),
                            .41f * (c - o) + .59f * c + .25f * p[1] - 43.f));
    }
    float sample(float x, float y, int team) const {
        if (!(x >= 0 && y >= 0 && x < w - 1 && y < h - 1))
            return 0;
        int i = int(x), j = int(y);
        float a = x - i, b = y - j;
        return (1 - b) * ((1 - a) * value(i, j, team) + a * value(i + 1, j, team)) +
               b * ((1 - a) * value(i, j + 1, team) + a * value(i + 1, j + 1, team));
    }
};

// Sparse horizontal runs, with a one-sample gap for holes between LEDs.
struct Box {
    int x0, y0, x1, y1, team, n, parent;
};
struct Run {
    int a, b, id;
};
int root(std::vector<Box> &boxes, int k) {
    while (k != boxes[k].parent) {
        boxes[k].parent = boxes[boxes[k].parent].parent;
        k = boxes[k].parent;
    }
    return k;
}
void merge(std::vector<Box> &boxes, int a, int b) {
    auto &u = boxes[a];
    auto &v = boxes[b];
    u.x0 = min(u.x0, v.x0);
    u.x1 = max(u.x1, v.x1);
    u.y0 = min(u.y0, v.y0);
    u.y1 = max(u.y1, v.y1);
    u.n += v.n;
    v.parent = a;
}
void components(Image im, std::vector<Box> &boxes) {
    std::vector<Run> prev, cur;
    boxes.clear();
    boxes.reserve(512);
    for (int y = 0; y < im.h; y += 2) {
        const Byte *p = im.at(0, y);
        int j = 0;
        cur.clear();
        for (int x = 0; x < im.w; x += 2, p += 6) {
            int d = p[2] - p[0];
            if (abs(d) < 48)
                continue;
            int c = max(p[2], p[0]);
            if (c < 80 || c < int(p[1]) + (d > 0 ? 44 : 29))
                continue;
            int t = d > 0 ? 1 : -1;
            int id;
            if (!cur.empty() && x - cur.back().b <= 4 && boxes[cur.back().id].team == t) {
                cur.back().b = x;
                id = root(boxes, cur.back().id);
                boxes[id].x1 = max(boxes[id].x1, x);
                ++boxes[id].n;
            } else {
                id = int(boxes.size());
                boxes.push_back({x, y, x, y, t, 1, id});
                cur.push_back({x, x, id});
            }
            while (j < int(prev.size()) && prev[j].b < x - 2)
                ++j;
            for (int k = j; k < int(prev.size()) && prev[k].a <= x + 2; ++k) {
                int r = root(boxes, prev[k].id);
                if (r != id && boxes[r].team == t) {
                    merge(boxes, r, id);
                    id = r;
                }
            }
        }
        cur.swap(prev);
    }
}

// Robust least squares for a normal offset as a function of distance along an edge.
struct Line {
    float d = 0, s = 0;
    float at(float x) const { return d + x * s; }
};
struct Samples {
    float x[128], y[128], weight[128];
    int n = 0;
    void add(float u, float v, float w = 1) {
        if (n < 128) {
            x[n] = u;
            y[n] = v;
            weight[n++] = w;
        }
    }
    Line fit(float tol) const {
        Line l;
        for (int k = 0; k < 3; ++k) {
            float sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
            for (int i = 0; i < n; ++i) {
                float w = weight[i];
                if (k) {
                    float r = (y[i] - l.at(x[i])) / tol;
                    w /= 1 + r * r;
                }
                sw += w;
                sx += w * x[i];
                sy += w * y[i];
                sxx += w * x[i] * x[i];
                sxy += w * x[i] * y[i];
            }
            float det = sw * sxx - sx * sx;
            if (det > 1.e-5f) {
                l.s = (sw * sxy - sx * sy) / det;
                l.d = (sy - l.s * sx) / sw;
            }
        }
        return l;
    }
};

bool seed(Image im, Box b, Point *p) {
    float cx = .5f * (b.x0 + b.x1), cy = .5f * (b.y0 + b.y1);
    float w = b.x1 - b.x0 + 2, h = b.y1 - b.y0 + 2;
    Line lr[2], tb[2];
    for (int i = 0; i < 2; ++i) {
        int s = i ? 1 : -1;
        Samples a;
        for (int y = int(cy - .34f * h); y <= cy + .34f * h; ++y) {
            float peak = 0;
            int pos = 0;
            for (int x = int(cx + s * (w * .5f)); s * (x - cx) >= -w * .13f; x -= s) {
                float v = im.value(x, y, b.team);
                if (unsigned(x) < unsigned(im.w) && unsigned(y) < unsigned(im.h)) {
                    const Byte *q = im.at(x, y);
                    if (q[1 + b.team] - q[1] < (b.team > 0 ? 51 : 23))
                        v *= .25f;
                }
                if (v > peak) {
                    peak = v;
                    pos = x;
                }
                if (peak > 84 && v < peak * .89f)
                    break;
            }
            if (peak > 31)
                a.add(y - cy, pos - cx, min(1.f, peak / 90));
        }
        if (a.n < 4)
            return false;
        lr[i] = a.fit(max(1.2f, .035f * h));
    }
    // At grazing angles one vertical row of LEDs disappears behind the bezel.
    // Estimate the hidden side from the span of both horizontal rows after de-skew.
    if (w < h * 1.14f) {
        int near = lr[0].s + lr[1].s > 0 ? 0 : 1;
        Line &far = lr[1 - near];
        float slope = lr[near].s, sign = near ? -1.f : 1.f;
        float ext[2] = {0, 0};
        for (int y = b.y0; y <= b.y1; ++y) {
            if (abs(y - cy) < .23f * h)
                continue;
            for (int x = b.x0; x <= b.x1; ++x) {
                auto px = im.at(x, y);
                int c = px[1 + b.team];
                if (c - px[1 - b.team] < 62 || c - px[1] < 30 || c < 95)
                    continue;
                int k = y > cy;
                ext[k] = max(ext[k], sign * (x - cx - slope * (y - cy)));
            }
        }
        float e = min(ext[0], ext[1]) - max(0.f, h * .015f - .3f);
        if (e > sign * far.d + max(1.25f, h * .055f) && abs(slope) < .46f) {
            far = {sign * e, slope};
        }
    }
    float width = lr[1].d - lr[0].d;
    if (width < 5 || width / h < .22f || width / h > 1.65f || abs(lr[0].s - lr[1].s) > .27f)
        return false;
    if (abs(lr[0].s) > .60f || abs(lr[1].s) > .60f)
        return false;
    for (int i = 0; i < 2; ++i) {
        int s = i ? 1 : -1;
        Samples a;
        int n = min(70, max(6, int(width * .7f)));
        for (int k = 0; k < n; ++k) {
            float t = .15f + .7f * k / (n - 1);
            float start = lr[0].d + width * t, slope = lr[0].s * (1 - t) + lr[1].s * t;
            float peak = 0;
            int pos = 0;
            for (int y = int(cy + s * (h * .5f)); s * (y - cy) > .12f * h; y -= s) {
                int x = int(cx + start + slope * (y - cy) + .5f);
                float v = im.value(x, y, b.team);
                if (unsigned(x) < unsigned(im.w) && unsigned(y) < unsigned(im.h)) {
                    const Byte *q = im.at(x, y);
                    if (q[1 + b.team] - q[1] < (b.team > 0 ? 51 : 23))
                        v *= .25f;
                }
                if (v > peak) {
                    peak = v;
                    pos = y;
                }
                if (peak > 84 && v < peak * .89f)
                    break;
            }
            if (peak > 31)
                a.add(start + slope * (pos - cy), pos - cy, min(1.f, peak / 90));
        }
        if (a.n < 3)
            return false;
        tb[i] = a.fit(max(1.f, .03f * h));
    }
    for (int k = 0; k < 4; ++k) {
        Line x = lr[k == 1 || k == 2], y = tb[k > 1];
        if (abs(y.s) > 1.2f)
            return false;
        float dx = (x.d + x.s * y.d) / (1 - x.s * y.s);
        p[k] = {cx + dx, cy + y.at(dx)};
    }
    return true;
}

float cross(Point a, Point b) { return a.x * b.y - b.x * a.y; }
bool valid(Point *p, Armor &a) {
    Point d[4];
    float l[4];
    for (int i = 0; i < 4; ++i) {
        d[i] = p[(i + 1) % 4] - p[i];
        l[i] = d[i].len();
        if (!(l[i] > 4 && l[i] < 600))
            return false;
    }
    for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        if (cross(d[i], d[j]) < .44f * l[i] * l[j])
            return false;
    }
    a.width = (l[0] + l[2]) * .5f;
    a.height = (l[1] + l[3]) * .5f;
    return d[0].x > 0 && d[1].y > 0 && a.height >= 9 && a.width >= 5 && a.width > .22f * a.height &&
           a.width < 1.75f * a.height && abs(l[0] - l[2]) < .32f * a.width &&
           abs(l[1] - l[3]) < .32f * a.height;
}

// Refine four independent LED ridges, then intersect them. Ignore the chamfers.
bool refine(Image im, Point *p, Armor &a) {
    if (!valid(p, a))
        return false;
    Point origin[4], direction[4];
    float total = 0, weakest = 1;
    for (int i = 0; i < 4; ++i) {
        Point mid = (p[i] + p[(i + 1) % 4]) * .5f;
        Point tangent = p[(i + 1) % 4] - p[i];
        float len = tangent.len();
        tangent = tangent * (1.f / len);
        Point normal = {-tangent.y, tangent.x};
        float span = i % 2 ? a.width : a.height;
        int radius = min(10, max(2, int(.064f * span + 1.1f)));
        int n = min(30, max(6, int(len * .78f)));
        Samples pts;
        float support = 0;
        for (int j = 0; j < n; ++j) {
            float x = len * (.76f * j / (n - 1) - .38f);
            Point center = mid + tangent * x;
            float sw = 0, sy = 0, peak = 0;
            for (int k = -radius; k <= radius; ++k) {
                Point t = center + normal * float(k);
                float v = im.sample(t.x, t.y, int(a.team));
                peak = max(peak, v);
                float w = max(v - 15.f, 0.f);
                w *= w;
                sw += w;
                sy += k * w;
            }
            if (peak > 27) {
                float w = min(1.f, (peak - 27) / 60.f);
                pts.add(x, sy / sw, w);
                support += w;
            }
        }
        if (pts.n < 3) {
            if (i % 2 == 0 || a.width > a.height * .91f)
                return false;
            origin[i] = mid;
            direction[i] = tangent;
            a.support[i] = 0;
            weakest = 0;
            continue;
        }
        Line l = pts.fit(.8f);
        origin[i] = mid + normal * l.d;
        direction[i] = tangent + normal * l.s;
        a.support[i] = support / n;
        total += support / n;
        weakest = min(weakest, support / n);
    }
    for (int i = 0; i < 4; ++i) {
        int j = (i + 3) % 4;
        float den = cross(direction[i], direction[j]);
        if (abs(den) < .25f)
            return false;
        p[i] = origin[i] + direction[i] * (cross(origin[j] - origin[i], direction[j]) / den);
    }
    a.quality = .18f * total + .28f * weakest;
    return valid(p, a);
}

void patch(Image im, const Point *p, int team, float *out) {
    // One sample outside each edge. 18 x 16 LED grid, mapped to 20 x 20.
    float maxv = 60;
    for (int y = 0; y < 20; ++y) {
        float v = (y - 1) / 17.f;
        Point left = p[0] * (1 - v) + p[3] * v, right = p[1] * (1 - v) + p[2] * v;
        for (int x = 0; x < 20; ++x) {
            Point q = left + (right - left) * ((x - 1) / 17.f);
            float a = im.sample(q.x, q.y, team);
            out[y * 20 + x] = a;
            maxv = max(maxv, a);
        }
    }
    for (int i = 0; i < 400; ++i)
        out[i] /= maxv;
}
#ifndef BOOTSTRAP
template <int N, int M>
void dense(const float *x, const float (&weight)[N][M], const float (&bias)[M], float *y,
           bool relu) {
    std::copy(bias, bias + M, y);
    for (int i = 0; i < N; ++i)
        if (x[i] > 0)
            for (int j = 0; j < M; ++j)
                y[j] += x[i] * weight[i][j];
    if (relu)
        for (int j = 0; j < M; ++j)
            y[j] = max(0.f, y[j]);
}
template <int S, int I, int O>
void conv3(const float *input, float *out, const float (&weight)[9 * I][O],
           const float (&bias)[O]) {
    for (int y = 0; y < S; y += 2)
        for (int x = 0; x < S; x += 2, out += O) {
            std::copy(bias, bias + O, out);
            for (int row = y ? 0 : 1; row < 3; ++row) {
                int start = x ? 0 : I;
                const float *v = input + ((y + row - 1) * S + x - 1) * I + start;
                for (int k = start; k < 3 * I; ++k, ++v) {
                    const float *f = weight[row * 3 * I + k];
                    for (int j = 0; j < O; ++j)
                        out[j] += *v * f[j];
                }
            }
            for (int j = 0; j < O; ++j)
                out[j] = max(0.f, out[j]);
        }
}
bool predict(Image im, Box b, Point *p, float *logits) {
    float cx = (b.x0 + b.x1) * .5f, cy = (b.y0 + b.y1) * .5f;
    float h = b.y1 - b.y0 + 2, w = max(float(b.x1 - b.x0 + 2), .56f * h);
    alignas(16) float crop[24 * 24 * 2], a[12 * 12 * 16], c[6 * 6 * 24], d[3 * 3 * 32], z[96];
    float *dst = crop;
    for (int row = 0; row < 24; ++row)
        for (int col = 0; col < 24; ++col) {
            float u = std::clamp(cx + w * (col - 11.5f) * .06f, 0.f, float(im.w - 2));
            float v = std::clamp(cy + h * (row - 11.5f) * .06f, 0.f, float(im.h - 2));
            int x = int(u), y = int(v);
            float dx = u - x, dy = v - y;
            const Byte *q = im.at(x, y);
            for (int j : {1 + b.team, 1 - b.team}) {
                *dst++ = ((q[j] * (1 - dx) + q[j + 3] * dx) * (1 - dy) +
                          (q[j + im.stride] * (1 - dx) + q[j + 3 + im.stride] * dx) * dy) *
                         (1.f / 255.f);
            }
        }
    conv3<24, 2, 16>(crop, a, P0, C0);
    conv3<12, 16, 24>(a, c, P1, C1);
    conv3<6, 24, 32>(c, d, P2, C2);
    dense(d, P3, C3, z, true);
    dense(z, P4, C4, logits, false);
    if (logits[0] > *std::max_element(logits + 1, logits + 7) + 1.5f)
        return false;
    for (int k = 0; k < 4; ++k)
        p[k] = {cx + w * logits[8 + 2 * k], cy + h * logits[9 + 2 * k]};
    return true;
}
void classify(const float *x, float *prob, const float *logits) {
    float h1[64], h2[32];
    dense(x, W0, B0, h1, true);
    dense(h1, W1, B1, h2, true);
    dense(h2, W2, B2, prob, false);
    if (logits)
        for (int i = 0; i < 7; ++i)
            prob[i] = prob[i] * .65f + logits[i] * .54f;
    float m = *std::max_element(prob, prob + 7), z = 0;
    for (int i = 0; i < 7; ++i)
        z += (prob[i] = std::exp((prob[i] - m) / 1.35f));
    for (int i = 0; i < 7; ++i)
        prob[i] /= z;
}
#endif
} // namespace

// Extract normalized component crops for training the corner regressor.
extern "C" ARMOR_API int armor_boxes(const Byte *data, int w, int h, int stride, float *output,
                                     int cap) {
    Image im{data, w, h, stride};
    std::vector<Box> boxes;
    components(im, boxes);
    int count = 0;
    for (int i = 0; i < int(boxes.size()) && count < cap; ++i) {
        const Box &b = boxes[i];
        if (b.parent != i || b.n < 11)
            continue;
        int bw = b.x1 - b.x0 + 2, bh = b.y1 - b.y0 + 2;
        if (bh < 10 || bh > 496 || bw < 6 || bw < bh * .22f || bw > bh * 1.85f ||
            b.n * 4 < bh * bw * .073f)
            continue;
        float *p = output + count * 5;
        p[0] = (b.x0 + b.x1) * .5f;
        p[1] = (b.y0 + b.y1) * .5f;
        p[2] = float(bw);
        p[3] = float(bh);
        p[4] = float(b.team);
        count++;
    }
    return count;
}
int armor_propose(const Byte *data, int w, int h, int stride, Armor *out, int cap, float *patches,
                  int seeded) {
    if (!data || !out || w < 1 || h < 1 || w > 32768 || h > 32768 || stride < 3 * w || seeded < 0 ||
        cap < seeded)
        return -1;
    Image im{data, w, h, stride};
    int count = 0;
    auto process = [&](Point *p, int team, const float *logits = nullptr) {
        Armor a = {};
        a.team = float(team);
        if (!refine(im, p, a))
            return;
        if (a.quality < .28f)
            return;
        if (!refine(im, p, a))
            return;
        float local[400];
        float *q = patches ? patches + count * 400 : local;
        patch(im, p, team, q);
        for (int j = 0; j < 4; ++j) {
            a.xy[2 * j] = p[j].x;
            a.xy[2 * j + 1] = p[j].y;
        }
#ifndef BOOTSTRAP
        classify(q, a.prob, logits);
#endif
        out[count++] = a;
    };
    if (seeded) {
        for (int i = 0; i < seeded; ++i) {
            Point p[4];
            for (int j = 0; j < 4; ++j)
                p[j] = {out[i].xy[2 * j], out[i].xy[2 * j + 1]};
            process(p, out[i].team > 0 ? 1 : -1);
        }
    } else {
        std::vector<Box> boxes;
        components(im, boxes);
        for (int i = 0; i < int(boxes.size()) && count < cap; ++i) {
            const Box &b = boxes[i];
            if (b.parent != i || b.n < 11)
                continue;
            int bw = b.x1 - b.x0 + 2, bh = b.y1 - b.y0 + 2;
            if (bh < 10 || bh > 496 || bw < 6 || bw < bh * .22f || bw > bh * 1.85f ||
                b.n * 4 < bh * bw * .073f)
                continue;
            Point p[4];
#ifdef BOOTSTRAP
            if (seed(im, b, p))
                process(p, b.team);
#else
            float logits[16];
            if (predict(im, b, p, logits))
                process(p, b.team, logits);
#endif
        }
    }
    return count;
}
int armor_detect(const Byte *data, int w, int h, int stride, Armor *out, int cap, float threshold) {
    int n = armor_propose(data, w, h, stride, out, cap, nullptr, 0);
    if (n < 0)
        return n;
    int k = 0;
    for (int i = 0; i < n; ++i) {
        Armor &a = out[i];
        const float *best = std::max_element(a.prob + 1, a.prob + 7);
        // At grazing angles the shorter crossbar of "1" can resemble "7".
        bool ambiguous = (best == a.prob + 1 || best == a.prob + 4) && a.width < .52f * a.height;
        float limit = ambiguous ? max(threshold, .993f) : threshold;
        if (a.quality >= .42f && *best >= limit)
            out[k++] = a;
    }
    return k;
}
