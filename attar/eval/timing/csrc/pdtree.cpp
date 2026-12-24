// OpenROAD's estimate-parasitics Steiner tree (stt::SteinerTreeBuilder, alpha 0.3 -> pdr::primDijkstra) for nets of
// any size, and the RC moments of the tree of pi segments OpenSTA reduces it with (attar.eval.timing.sta.tree_elmore), on the CPU.
//
// Exact port of OpenROAD src/stt/src/pdr/src/neighbors.cpp and pd.cpp, including what decides ties:
//   - getNearestNeighbors: the column sweep with a row max-tree;
//   - buildSpanningTree: boost's mutable d_ary_heap on (weight, parent id, node id), a queued node's entry changed in
//     place when a new weight is <= and sifted up only (boost increase());
//   - steinerize: lemon::ListGraph incidence order (new arcs first, changeU / changeV move an arc to the front of the
//     new node's list, NodeIt newest first) and boost::heap::d_ary_heap<arity 2, mutable> sift rules, so candidates
//     with equal (gain, x, y) pop in OpenROAD's order;
//   - splitDegree4Nodes adds zero-length edges: electrically nothing, skipped.
// Pins are sorted by (x, y) first (EstimateParasitics::makeSteinerTree; equal locations keep their input order),
// except in attar_pd_edges with sort = 0 (global routing passes its pins unsorted).
// Built by attar/eval/timing/steiner_big.py with g++ -O3 -fopenmp -shared; a C ABI for ctypes.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <vector>

namespace {

using std::vector;

// ---------------------------------------------------------------- neighbors.cpp
class RowMaxTree {
 public:
  explicit RowMaxTree(int num_rows) {
    while (size_ < num_rows) size_ *= 2;
    max_x_.assign(2 * (size_t)size_, std::numeric_limits<int>::min());
  }
  int x(int row) const { return max_x_[size_ + row]; }
  void set(int row, int x) {
    size_t node = size_ + row;
    max_x_[node] = x;
    for (node /= 2; node > 0; node /= 2) max_x_[node] = std::max(max_x_[2 * node], max_x_[2 * node + 1]);
  }
  int first(int lo, int hi, int min_x) const { return lo >= hi ? -1 : first(1, 0, size_, lo, hi, min_x); }
  int last(int lo, int hi, int min_x) const { return lo >= hi ? -1 : last(1, 0, size_, lo, hi, min_x); }

 private:
  int first(int node, int node_lo, int node_hi, int lo, int hi, int min_x) const {
    if (node_hi <= lo || hi <= node_lo || max_x_[node] <= min_x) return -1;
    if (node_hi - node_lo == 1) return node_lo;
    int mid = (node_lo + node_hi) / 2;
    int row = first(2 * node, node_lo, mid, lo, hi, min_x);
    return row >= 0 ? row : first(2 * node + 1, mid, node_hi, lo, hi, min_x);
  }
  int last(int node, int node_lo, int node_hi, int lo, int hi, int min_x) const {
    if (node_hi <= lo || hi <= node_lo || max_x_[node] <= min_x) return -1;
    if (node_hi - node_lo == 1) return node_lo;
    int mid = (node_lo + node_hi) / 2;
    int row = last(2 * node + 1, mid, node_hi, lo, hi, min_x);
    return row >= 0 ? row : last(2 * node, node_lo, mid, lo, hi, min_x);
  }
  int size_ = 1;
  vector<int> max_x_;
};

vector<vector<int>> nearest_neighbors(const vector<int>& X, const vector<int>& Y) {
  const int n = X.size();
  vector<vector<int>> nb(n);
  auto link = [&nb](int a, int b) { nb[a].push_back(b); nb[b].push_back(a); };
  vector<int> sorted(n);
  std::iota(sorted.begin(), sorted.end(), 0);
  std::sort(sorted.begin(), sorted.end(), [&](int i, int j) {
    return std::make_tuple(X[i], Y[i], i) < std::make_tuple(X[j], Y[j], j);
  });
  vector<int> uniq;
  uniq.reserve(n);
  for (int pt : sorted) {
    if (!uniq.empty() && X[uniq.back()] == X[pt] && Y[uniq.back()] == Y[pt]) link(uniq.back(), pt);
    else uniq.push_back(pt);
  }
  vector<int> row_ys;
  for (int pt : uniq) row_ys.push_back(Y[pt]);
  std::sort(row_ys.begin(), row_ys.end());
  row_ys.erase(std::unique(row_ys.begin(), row_ys.end()), row_ys.end());
  const int num_rows = row_ys.size();
  auto row_of = [&](int y) { return (int)(std::lower_bound(row_ys.begin(), row_ys.end(), y) - row_ys.begin()); };
  RowMaxTree swept(num_rows);
  vector<int> row_pt(num_rows, -1), col_rows;
  const int uc = uniq.size();
  for (int cb = 0; cb < uc;) {
    const int col_x = X[uniq[cb]];
    int ce = cb;
    col_rows.clear();
    while (ce < uc && X[uniq[ce]] == col_x) { col_rows.push_back(row_of(Y[uniq[ce]])); ++ce; }
    for (int k = cb; k < ce; ++k) {
      const int pt = uniq[k], row = col_rows[k - cb];
      const bool has_below = k > cb, has_above = k + 1 < ce;
      const int lo_row = has_below ? col_rows[k - cb - 1] + 1 : 0;
      const int hi_row = has_above ? col_rows[k - cb + 1] : num_rows;
      if (has_above) link(pt, uniq[k + 1]);
      int min_x = std::numeric_limits<int>::min();
      for (int r = swept.first(row, hi_row, min_x); r >= 0; r = swept.first(r + 1, hi_row, min_x)) {
        link(pt, row_pt[r]);
        min_x = swept.x(r);
      }
      min_x = swept.x(row);
      for (int r = swept.last(lo_row, row, min_x); r >= 0; r = swept.last(lo_row, r, min_x)) {
        link(pt, row_pt[r]);
        min_x = swept.x(r);
      }
    }
    for (int k = cb; k < ce; ++k) {
      swept.set(col_rows[k - cb], col_x);
      row_pt[col_rows[k - cb]] = uniq[k];
    }
    cb = ce;
  }
  for (auto& v : nb) std::sort(v.begin(), v.end());
  return nb;
}

// ---------------------------------------------------------------- lemon::ListGraph (undirected), as used by pd.cpp
struct Graph {
  struct NodeT { int first_out; };
  struct ArcT { int target, next_out, prev_out; };
  vector<NodeT> nodes;
  vector<ArcT> arcs;
  int addNode() { nodes.push_back({-1}); return (int)nodes.size() - 1; }
  int addEdge(int u, int v) {
    int n = arcs.size();
    arcs.push_back({}); arcs.push_back({});
    arcs[n].target = u; arcs[n | 1].target = v;
    arcs[n].next_out = nodes[v].first_out;
    if (nodes[v].first_out != -1) arcs[nodes[v].first_out].prev_out = n;
    arcs[n].prev_out = -1; nodes[v].first_out = n;
    arcs[n | 1].next_out = nodes[u].first_out;
    if (nodes[u].first_out != -1) arcs[nodes[u].first_out].prev_out = (n | 1);
    arcs[n | 1].prev_out = -1; nodes[u].first_out = (n | 1);
    return n / 2;
  }
  int u(int e) const { return arcs[2 * e].target; }
  int v(int e) const { return arcs[2 * e + 1].target; }
  int opposite(int node, int e) const { return u(e) == node ? v(e) : u(e); }
  void changeV(int e, int n) {
    ArcT& a = arcs[2 * e];
    if (a.next_out != -1) arcs[a.next_out].prev_out = a.prev_out;
    if (a.prev_out != -1) arcs[a.prev_out].next_out = a.next_out;
    else nodes[arcs[(2 * e) | 1].target].first_out = a.next_out;
    if (nodes[n].first_out != -1) arcs[nodes[n].first_out].prev_out = 2 * e;
    arcs[(2 * e) | 1].target = n;
    arcs[2 * e].prev_out = -1;
    arcs[2 * e].next_out = nodes[n].first_out;
    nodes[n].first_out = 2 * e;
  }
  void changeU(int e, int n) {
    ArcT& a = arcs[(2 * e) | 1];
    if (a.next_out != -1) arcs[a.next_out].prev_out = a.prev_out;
    if (a.prev_out != -1) arcs[a.prev_out].next_out = a.next_out;
    else nodes[arcs[2 * e].target].first_out = a.next_out;
    if (nodes[n].first_out != -1) arcs[nodes[n].first_out].prev_out = ((2 * e) | 1);
    arcs[2 * e].target = n;
    arcs[(2 * e) | 1].prev_out = -1;
    arcs[(2 * e) | 1].next_out = nodes[n].first_out;
    nodes[n].first_out = ((2 * e) | 1);
  }
  // IncEdgeIt: arc a of the node's list; its edge a / 2, running node v(e) if a is odd else u(e)
  int running(int a) const { return (a & 1) ? v(a / 2) : u(a / 2); }
};

// ---------------------------------------------------------------- pd.cpp
struct Cand {
  int gain = 0;
  int node = -1, e1 = -1, e2 = -1;
  int sx = 0, sy = 0;   // odb::Point() is (0, 0) for gain-0 candidates
};

// (A pair with a neighbor at the node's own location has gain 0 (the Steiner point is the node), which never replaces
// the best (gain > best.gain >= 0): those neighbors are left out of the pairs, in list order otherwise, the same
// result. Pins stacked at one location (an unplaced design) hang off one node, whose pairs are otherwise quadratic.)
Cand best_steiner_for_node(const Graph& g, int node, const vector<int>& PX, const vector<int>& PY) {
  const int nx = PX[node], ny = PY[node];
  Cand best;
  thread_local vector<int> arcs;
  arcs.clear();
  for (int a = g.nodes[node].first_out; a != -1; a = g.arcs[a].next_out) {
    const int m = g.running(a);
    if (PX[m] != nx || PY[m] != ny) arcs.push_back(a);
  }
  const size_t na = arcs.size();
  for (size_t i1 = 0; i1 < na; ++i1) {
    const int a1 = arcs[i1];
    const int n1 = g.running(a1);
    for (size_t i2 = i1 + 1; i2 < na; ++i2) {
      const int a2 = arcs[i2];
      const int n2 = g.running(a2);
      int sx = nx, sy = ny;
      if (std::min(PX[n1], PX[n2]) > nx) sx = std::min(PX[n1], PX[n2]);
      else if (std::max(PX[n1], PX[n2]) < nx) sx = std::max(PX[n1], PX[n2]);
      if (std::min(PY[n1], PY[n2]) > ny) sy = std::min(PY[n1], PY[n2]);
      else if (std::max(PY[n1], PY[n2]) < ny) sy = std::max(PY[n1], PY[n2]);
      const int gain = std::abs(sx - nx) + std::abs(sy - ny);
      if (gain > best.gain) best = {gain, node, a1 / 2, a2 / 2, sx, sy};
    }
  }
  return best;
}

// boost::heap::d_ary_heap<T, arity<2>, mutable_<true>, compare<Less>> (boost/heap/d_ary_heap.hpp): a max-heap under
// Less with boost's sift rules (siftup on strictly less, siftdown on not less, the first largest child), so entries
// that compare equal, and keys changed in place, come out in OpenROAD's order.
template <class T, class Less>
struct MutHeap {
  vector<T> ent;          // entries by handle
  vector<int> q, pos;     // heap of handles; handle -> heap index
  bool lt(int i, int j) const { return Less()(ent[q[i]], ent[q[j]]); }
  void swp(int i, int j) { std::swap(q[i], q[j]); pos[q[i]] = i; pos[q[j]] = j; }
  void siftup(int i) {
    while (i != 0) {
      int p = (i - 1) / 2;
      if (lt(p, i)) { swp(p, i); i = p; } else return;
    }
  }
  void siftdown(int i) {
    const int n = q.size();
    while (2 * i + 1 < n) {
      int c = 2 * i + 1;                                     // std::max_element: the first largest child
      if (c + 1 < n && lt(c, c + 1)) c = c + 1;
      if (!lt(c, i)) { swp(c, i); i = c; } else return;
    }
  }
  int push(const T& c) {
    int h = ent.size();
    ent.push_back(c); pos.push_back(q.size()); q.push_back(h);
    siftup(q.size() - 1);
    return h;
  }
  const T& top() const { return ent[q[0]]; }
  void pop() {
    swp(0, q.size() - 1);
    pos[q.back()] = -1; q.pop_back();
    if (q.empty()) return;
    siftdown(0);
  }
  void update(int h) {
    int i = pos[h];
    if (i == 0) { siftdown(0); return; }
    if (lt((i - 1) / 2, i)) siftup(i); else siftdown(i);
  }
  void increase(int h) { siftup(pos[h]); }   // boost: siftup only, whatever the change
  bool empty() const { return q.empty(); }
};

// steinerize's CmpCandidate: (gain, x, y)
struct CandLess {
  bool operator()(const Cand& a, const Cand& b) const {
    return std::make_tuple(a.gain, a.sx, a.sy) < std::make_tuple(b.gain, b.sx, b.sy);
  }
};
using CandHeap = MutHeap<Cand, CandLess>;

// buildSpanningTree's SearchEdge and CmpEdge: a min-heap on (weight, parent id, node id), INVALID parent = -1
struct SearchEdge {
  float weight;
  int path_length, parent, node;
};
struct EdgeLess {
  bool operator()(const SearchEdge& a, const SearchEdge& b) const {
    return std::tie(a.weight, a.parent, a.node) > std::tie(b.weight, b.parent, b.node);
  }
};

// The tree: graph and node points after buildSpanningTree and steinerize. Pins are nodes 0..n-1.
// pal (nullable): per point its own alpha (the point joining the tree weighs len + pal[point] x path length).
void pd_tree(const vector<int>& X, const vector<int>& Y, int driver, float alpha, Graph& g, vector<int>& PX,
             vector<int>& PY, const vector<float>* pal = nullptr) {
  const int n = X.size();
  PX = X; PY = Y;
  for (int i = 0; i < n; ++i) g.addNode();
  const auto nn = nearest_neighbors(X, Y);
  // buildSpanningTree. A queued node's key changes in place (weight <= its old one, a new parent) and only sifts up,
  // as boost's increase(): with an equal weight and a larger parent id the heap is no longer ordered by its key, and
  // what pops next is the heap's, not the smallest key's (a sorted set differs on ~3% of grt's nets).
  vector<char> visited(n, 0);
  vector<int> sh(n, -1);
  MutHeap<SearchEdge, EdgeLess> heap;
  sh[driver] = heap.push({0.f, 0, -1, driver});
  int num_visited = 0;
  while (!heap.empty()) {
    const SearchEdge e = heap.top();
    heap.pop();
    visited[e.node] = 1;
    ++num_visited;
    if (e.parent != -1) g.addEdge(e.parent, e.node);
    if (num_visited == n) break;
    for (int nb : nn[e.node]) {
      if (visited[nb]) continue;
      const int len = std::abs(X[nb] - X[e.node]) + std::abs(Y[nb] - Y[e.node]);
      const int npl = len + e.path_length;
      const float nw = len + (pal ? (*pal)[nb] : alpha) * e.path_length;
      if (sh[nb] < 0) {
        sh[nb] = heap.push({nw, npl, e.node, nb});
      } else if (nw <= heap.ent[sh[nb]].weight) {
        SearchEdge& h = heap.ent[sh[nb]];
        h.weight = nw; h.path_length = npl; h.parent = e.node;
        heap.increase(sh[nb]);
      }
    }
  }
  // steinerize
  CandHeap heap2;
  vector<int> handle(n, -1);
  for (int node = (int)g.nodes.size() - 1; node >= 0; --node)   // lemon NodeIt: newest first
    handle[node] = heap2.push(best_steiner_for_node(g, node, PX, PY));
  while (!heap2.empty()) {
    const Cand best = heap2.top();
    heap2.pop();
    if (best.gain == 0) break;
    const int opp1 = g.opposite(best.node, best.e1), opp2 = g.opposite(best.node, best.e2);
    bool new_node = false;
    int st;
    if (best.sx == PX[opp1] && best.sy == PY[opp1]) st = opp1;
    else if (best.sx == PX[opp2] && best.sy == PY[opp2]) st = opp2;
    else {
      st = g.addNode(); PX.push_back(best.sx); PY.push_back(best.sy); handle.push_back(-1);
      new_node = true;
    }
    if (st != opp1) { if (g.u(best.e1) == best.node) g.changeU(best.e1, st); else g.changeV(best.e1, st); }
    if (st != opp2) { if (g.u(best.e2) == best.node) g.changeU(best.e2, st); else g.changeV(best.e2, st); }
    if (new_node) {
      g.addEdge(st, best.node);
      handle[st] = heap2.push(best_steiner_for_node(g, st, PX, PY));
    }
    handle[best.node] = heap2.push(best_steiner_for_node(g, best.node, PX, PY));
    for (int node : {opp1, opp2}) {
      heap2.ent[handle[node]] = best_steiner_for_node(g, node, PX, PY);
      heap2.update(handle[node]);
    }
  }
}

}  // namespace

extern "C" {

// Per net (CSR ptr over pins): pin locations (dbu), the driver's index in the net, per pin V capacitances and its via
// resistance. Writes per pin its Elmore delay (V), per net the driver's pi model (V x 3: near C, R, far C) and the
// tree's wire length (um). r, c: wire RC per um. Returns 0.
int attar_pd_rc(int n_nets, const int64_t* ptr, const int64_t* drv, const int32_t* x, const int32_t* y, int V,
                const float* cap, const float* rv, double r, double c, double dbu, float alpha, float* elm, float* pi,
                float* len, int threads) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (int k = 0; k < n_nets; ++k) {
    const int64_t b = ptr[k];
    const int n = (int)(ptr[k + 1] - b);
    if (n < 2) { len[k] = 0.f; continue; }
    // pins sorted by (x, y), equal locations in input order
    vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int i, int j) {
      return std::make_pair(x[b + i], y[b + i]) < std::make_pair(x[b + j], y[b + j]);
    });
    vector<int> X(n), Y(n);
    int driver = 0;
    for (int i = 0; i < n; ++i) {
      X[i] = x[b + ord[i]]; Y[i] = y[b + ord[i]];
      if (ord[i] == drv[k]) driver = i;
    }
    Graph g;
    vector<int> PX, PY;
    pd_tree(X, Y, driver, alpha, g, PX, PY);
    const int N = g.nodes.size();
    // the tree from the driver: parent and order (BFS)
    vector<int> parent(N, -1), order;
    vector<double> el(N, 0.0);
    vector<char> seen(N, 0);
    order.reserve(N);
    order.push_back(driver); seen[driver] = 1;
    for (size_t h = 0; h < order.size(); ++h) {
      const int u = order[h];
      for (int a = g.nodes[u].first_out; a != -1; a = g.arcs[a].next_out) {
        const int w = g.running(a);
        if (!seen[w]) {
          seen[w] = 1; parent[w] = u; order.push_back(w);
          el[w] = (std::abs(PX[w] - PX[u]) + std::abs(PY[w] - PY[u])) / dbu;
        }
      }
    }
    double total = 0.0;
    vector<double> cw(N, 0.0);
    for (int w = 0; w < N; ++w) {
      total += el[w];
      if (parent[w] >= 0) { cw[w] += c * el[w] / 2; cw[parent[w]] += c * el[w] / 2; }
    }
    len[k] = (float)total;
    const double rd = rv[b + ord[driver]];
    for (int v = 0; v < V; ++v) {
      vector<double> cp(N, 0.0), rp(N, 0.0), cn(N), sub(N), m1(N), m1p(N), qq(N), m2(N);
      for (int i = 0; i < n; ++i) { cp[i] = cap[(b + ord[i]) * V + v]; rp[i] = rv[b + ord[i]]; }
      double y1 = 0.0;
      for (int w = 0; w < N; ++w) { cn[w] = cw[w] + cp[w]; y1 += cn[w]; }
      // subtree sums (reverse BFS), then root-to-node sums of R x subtree (BFS)
      auto moments = [&](const vector<double>& val, double base, vector<double>& out) {
        for (int w = 0; w < N; ++w) sub[w] = val[w];
        for (int h = N - 1; h > 0; --h) { const int w = order[h]; sub[parent[w]] += sub[w]; }
        out[driver] = base;
        for (int h = 1; h < N; ++h) { const int w = order[h]; out[w] = out[parent[w]] + r * el[w] * sub[w]; }
      };
      moments(cn, rd * y1, m1);
      double sq = 0.0;
      for (int w = 0; w < N; ++w) { m1p[w] = m1[w] + rp[w] * cp[w]; qq[w] = cw[w] * m1[w] + cp[w] * m1p[w]; sq += qq[w]; }
      moments(qq, rd * sq, m2);
      double y3 = 0.0;
      for (int w = 0; w < N; ++w) y3 += cw[w] * m2[w] + cp[w] * (m2[w] + rp[w] * cp[w] * m1p[w]);
      const double y2 = -sq;
      const bool ok = (y3 > 1e-12) && (y2 < -1e-12);
      double c2 = ok ? y2 * y2 / y3 : 0.0;
      const double rr = ok ? -y3 * y3 / (y2 * y2 * y2) : 0.0;
      c2 = std::min(c2, y1);
      float* pk = pi + ((int64_t)k * V + v) * 3;
      pk[0] = (float)(y1 - c2); pk[1] = (float)rr; pk[2] = (float)c2;
      for (int i = 0; i < n; ++i) elm[(b + ord[i]) * V + v] = (float)m1p[i];
    }
  }
  return 0;
}

// Per net (CSR ptr over points): the Prim-Dijkstra tree's edges (steinerized, alpha) between the points and its
// Steiner points, as (x0, y0, x1, y1), from the root outward: the net's point drv[k] (attar_pd_rc's driver: the same
// tree), or its first point when drv is null. sort: the points sorted by (x, y) first as estimate-parasitics does
// (attar_pd_rc's order); 0 keeps the given order, as global routing (FastRoute -> SteinerTreeBuilder) passes its pins.
// Pass 1 (out == nullptr): counts per net into cnt; pass 2: writes the edges at the offsets the caller made from cnt.
// Zero-length edges are dropped.
// check (pass 1, nullable): per net 1 where stt::SteinerTreeBuilder::checkTree rejects the tree (two non-adjacent edges
// whose boxes intersect without sharing a corner; trees over more than 100 points pass), on which OpenROAD's
// makeSteinerTree falls back to FLUTE.
// palpha (nullable): per point its own alpha (alpha ignored), e.g. by the criticality of the point's sinks.
int attar_pd_edges(int n_nets, const int64_t* ptr, const int32_t* x, const int32_t* y, float alpha, int64_t* cnt,
                   const int64_t* off, int32_t* out, int threads, const int64_t* drv, int sort, int8_t* check,
                   const float* palpha) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
  for (int k = 0; k < n_nets; ++k) {
    const int64_t b = ptr[k];
    const int n = (int)(ptr[k + 1] - b);
    if (n < 2) { if (!out) cnt[k] = 0; if (check) check[k] = 0; continue; }
    vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    if (sort)
      std::stable_sort(ord.begin(), ord.end(), [&](int i, int j) {
        return std::make_pair(x[b + i], y[b + i]) < std::make_pair(x[b + j], y[b + j]);
      });
    vector<int> X(n), Y(n);
    vector<float> pal(palpha ? n : 0);
    int root = 0;
    const int64_t want = drv ? drv[k] : 0;
    for (int i = 0; i < n; ++i) {
      X[i] = x[b + ord[i]]; Y[i] = y[b + ord[i]];
      if (palpha) pal[i] = palpha[b + ord[i]];
      if (ord[i] == want) root = i;
    }
    Graph g;
    vector<int> PX, PY;
    pd_tree(X, Y, root, alpha, g, PX, PY, palpha ? &pal : nullptr);
    const int N = g.nodes.size();
    vector<char> seen(N, 0);
    vector<int> order, seen_at(N, N);
    order.reserve(N);
    order.push_back(root); seen[root] = 1; seen_at[root] = 0;
    int64_t m = 0;
    int32_t* o = out ? out + 4 * off[k] : nullptr;
    for (size_t h = 0; h < order.size(); ++h) {
      const int u = order[h];
      for (int a = g.nodes[u].first_out; a != -1; a = g.arcs[a].next_out) {
        const int w = g.running(a);
        if (seen[w]) continue;
        seen[w] = 1; seen_at[w] = order.size(); order.push_back(w);
        if (PX[w] == PX[u] && PY[w] == PY[u]) continue;
        if (o) { o[4 * m] = PX[u]; o[4 * m + 1] = PY[u]; o[4 * m + 2] = PX[w]; o[4 * m + 3] = PY[w]; }
        ++m;
      }
    }
    if (!out) cnt[k] = m;
    if (check && !out) {
      // checkTree over the tree's branches (zero-length ones are points: never a failure)
      int8_t bad = 0;
      if (n <= 100) {
        vector<std::array<int, 4>> R;
        for (size_t h = 1; h < order.size(); ++h) {
          const int w = order[h];
          int u = -1;
          for (int a = g.nodes[w].first_out; a != -1; a = g.arcs[a].next_out) {
            const int v = g.running(a);
            if (seen_at[v] < seen_at[w]) { u = v; break; }
          }
          R.push_back({std::min(PX[u], PX[w]), std::min(PY[u], PY[w]), std::max(PX[u], PX[w]), std::max(PY[u], PY[w])});
        }
        auto point = [](const std::array<int, 4>& r) { return r[0] == r[2] && r[1] == r[3]; };
        auto corner = [](const std::array<int, 4>& r, int cx, int cy) {
          return (cx == r[0] || cx == r[2]) && (cy == r[1] || cy == r[3]);
        };
        for (size_t i = 0; i < R.size() && !bad; ++i)
          for (size_t j = i + 1; j < R.size() && !bad; ++j) {
            const auto &a = R[i], &b = R[j];
            if (point(a) || point(b)) continue;
            if (a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3] &&
                !(corner(a, b[0], b[1]) || corner(a, b[0], b[3]) || corner(a, b[2], b[1]) || corner(a, b[2], b[3])))
              bad = 1;
          }
      }
      check[k] = bad;
    }
  }
  return 0;
}

}  // extern "C"
