// Subset bounds, nondominated elementary routes and exact route covers.
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

using Mask = unsigned;
using Path = vector<int>;
constexpr double INF = 1e40;
constexpr double EPS = 1e-8;
int bit(Mask x) { return __builtin_ctz(x); }
int count(Mask x) { return __builtin_popcount(x); }
struct Route {
    Mask visits;
    double km, excess;
    Path path;
};

struct Network {
    int n, fleet;
    Mask all;
    double range, payload, rate, power, scale;
    bool plateau;
    double d[23][23]{}, q[23]{}, direct[23]{}, floor_loss = 0;
    vector<double> path, cycle, load;
    vector<int> end;
    double loss(int i, double u) const {
        double t = u / scale;
        if (plateau) t = min(t, 1.);
        return rate * q[i] * (power == 3 ? t * t * t : pow(t, power));
    }
    Network() {
        cin >> n >> fleet >> range >> payload >> rate >> power >> scale >> plateau;
        if (!cin || n < 1 || n > 21 || fleet < 1 || power <= 0 || scale <= 0)
            throw runtime_error("invalid instance");
        all = (1u << n) - 1;
        for (int j = 0; j < n; j++) cin >> q[j];
        // The depot is node n in the input and has no undelivered demand.
        for (int i = 0; i <= n; i++)
            for (int j = 0; j <= n; j++) cin >> d[i][j];
        if (!cin) throw runtime_error("incomplete instance");
        for (int i = 0; i < n; i++) {
            direct[i] = loss(i, d[n][i]);
            floor_loss += direct[i];
        }
    }
    double H(Mask s, int j) const { return path[size_t(s)*n+j]; }
    void tours() {
        path.resize(size_t(all+1)*n);
        cycle.assign(all+1, INF);
        load.resize(all+1);
        end.resize(all+1);
        cycle[0] = 0;
        for (Mask s = 1; s <= all; ++s) {
            load[s] = load[s & (s-1)] + q[bit(s)];
            for (Mask t = s; t; t &= t-1) {
                int i = bit(t);
                Mask sub = s ^ (1u << i);
                double val = sub ? INF : d[n][i];
                for (Mask k = sub; k; k &= k-1) {
                    int j = bit(k);
                    val = min(val, H(sub,j) + d[j][i]);
                }
                path[size_t(s)*n+i] = val;
                if (val + d[i][n] < cycle[s]) {
                    cycle[s] = val + d[i][n];
                    end[s] = i;
                }
            }
        }
    }
    Path tour(Mask s, int i=-1) const {
        Path route;
        if (i<0) i = end[s];
        while (s) {
            route.push_back(i);
            s ^= 1u << i;
            double best = INF;
            int prev = -1;
            for (Mask t = s; t; t &= t-1) {
                int j = bit(t);
                if (H(s,j) + d[j][i] < best) {
                    best = H(s,j) + d[j][i];
                    prev = j;
                }
            }
            i = prev;
        }
        return route;
    }
};

void show(const vector<Path>& routes) {
    cout << "[";
    bool first = true;
    for (const auto& r : routes) {
        cout << (first ? "[" : ",[");
        first = false;
        for (size_t j = 0; j < r.size(); j++) cout << (j ? "," : "") << r[j];
        cout << "]";
    }
    cout << "]" << endl;
}

// A tour through all remaining points lower-bounds any collection of sorties.
struct Distance {
    const Network& g;
    vector<Mask> solution, stack;
    double best = INF;
    void extend(Mask left, int max_routes, double cost) {
        if (!left) {
            if (cost < best) { best = cost; solution = stack; }
            return;
        }
        if (!max_routes || cost + g.cycle[left] > best + EPS ||
            g.load[left] > max_routes * g.payload) return;
        if (g.cycle[left] <= g.range && g.load[left] <= g.payload) {
            stack.push_back(left);
            extend(0, 0, cost + g.cycle[left]);
            stack.pop_back();
            return;
        }
        if (max_routes == 1) return;
        // The subset containing the first remaining hospital is unique.
        Mask seed = left & -left, more = left ^ seed;
        for (Mask a = more; ; a = (a-1) & more) {
            Mask r = a | seed, rem = left ^ r;
            if (g.cycle[r] <= g.range && g.load[r] <= g.payload &&
                cost + g.cycle[r] + g.cycle[rem] <= best + EPS) {
                stack.push_back(r);
                extend(rem, max_routes-1, cost + g.cycle[r]);
                stack.pop_back();
            }
            if (!a) break;
        }
    }
    vector<Path> solve() {
        // For total payload <= Q and k routes, two of them have length
        // sum <= 2D/k. If this is <= range they can be joined by shortcutting.
        for (int k = 1; k <= g.fleet; k++) {
            extend(g.all, k, 0);
            if (g.load[g.all] <= g.payload && 2*best <= (k+1)*g.range) break;
            if (best < INF && k >= 2 && g.payload < g.load[g.all]) {
                // For smaller capacities the general search is needed.
                extend(g.all, g.fleet, 0);
                break;
            }
        }
        vector<Path> paths;
        for (auto s : solution) paths.push_back(g.tour(s));
        return paths;
    }
};

// Route interiors are a forest with |S|-k edges. Removing the degree and
// resource constraints gives a maximum spanning forest in the savings graph.
struct Fleets {
    const Network& g;
    vector<double> lower;
    vector<Mask> solution, stack;
    unordered_map<unsigned,double> seen;
    double best, max_km, capacity;
    int width;
    Fleets(const Network& net):g(net),width(net.fleet+1) {
        lower.assign(size_t(width)*(g.all+1), INF);
        struct Edge { int i,j; double saving; Mask mask; };
        vector<Edge> edges;
        for (int i=0; i<g.n; i++) for (int j=0; j<i; j++)
            edges.push_back({i,j,g.d[g.n][i]+g.d[g.n][j]-g.d[i][j],(1u<<i)|(1u<<j)});
        sort(edges.begin(), edges.end(), [](Edge a,Edge b) {return a.saving>b.saving;});
        lower[0] = 0;
        for (Mask s=1; s<=g.all; ++s) {
            int rep[22];
            double bound=0;
            for (Mask t=s;t;t &= t-1) {
                int i=bit(t);
                bound+=2*g.d[g.n][i];
                rep[i]=i;
            }
            int groups=count(s);
            if (groups < width) lower[s*width+groups]=max(bound,g.cycle[s]);
            for (auto e:edges) if ((s&e.mask)==e.mask) {
                int a=e.i,b=e.j;
                while (a!=rep[a]) a=rep[a];
                while (b!=rep[b]) b=rep[b];
                if (a==b) continue;
                rep[a]=b;
                bound-=e.saving;
                --groups;
                if (groups < width) lower[s*width+groups]=max(bound,g.cycle[s]);
                if (groups==1) break;
            }
        }
    }
    void extend(Mask s, int k, double cost) {
        if (g.load[s] > k*capacity || cost + lower[s*width+k] > best+EPS) return;
        if (k==1) {
            if (g.cycle[s] <= max_km && cost+g.cycle[s] < best) {
                best=cost+g.cycle[s]; solution=stack; solution.push_back(s);
            }
            return;
        }
        auto p=seen.emplace(s*width+k,cost);
        if (!p.second) {
            if (p.first->second <= cost) return;
            p.first->second=cost;
        }
        Mask seed = s & -s, more=s^seed;
        for (Mask rem=more; rem; rem=(rem-1)&more) {
            Mask r=s^rem;
            if (g.cycle[r] > max_km || g.load[r]>capacity) continue;
            double d=cost+g.cycle[r];
            if (d+lower[rem*width+k-1] > best+EPS) continue;
            stack.push_back(r);
            extend(rem,k-1,d);
            stack.pop_back();
        }
    }
    vector<Path> solve(int k, double limit, double cap, double ceiling) {
        solution.clear(); seen.clear(); best=ceiling; max_km=limit; capacity=cap;
        for (int f=1; f<=g.fleet; f++)
            if (!k || k==f) extend(g.all,f,0.);
        if (solution.empty()) throw runtime_error("infeasible or increase distance ceiling");
        vector<Path> routes;
        for (auto s:solution) routes.push_back(g.tour(s));
        return routes;
    }
};

using Labels = vector<pair<double,double>>;
bool insert_label(Labels& labels, double km, double excess) {
    for (auto x : labels) if (x.first <= km && x.second <= excess) return false;
    labels.erase(remove_if(labels.begin(), labels.end(), [=](auto x) {
        return km <= x.first && excess <= x.second;
    }), labels.end());
    labels.emplace_back(km, excess);
    return true;
}

// For a fixed visited set and final stop the shortest prefix also
// maximizes the stop time tolerated by the delivery horizon.
struct StopBudget {
    const Network& g;
    double cap, horizon, best = -1., distance = INF;
    struct Choice { Mask visits; int last; double km, slack; };
    vector<vector<Choice>> through;
    vector<Choice> stack, answer;
    vector<int> order;
    unordered_map<unsigned, Labels> seen;

    void partition(Mask left, int k, double km, double slack) {
        if (slack <= best || km + g.cycle[left] > cap + EPS) return;
        if (!left) {
            best = slack;
            distance = km;
            answer = stack;
            return;
        }
        if (!k || !insert_label(seen[left*(g.fleet+1)+k],km,-slack)) return;
        int i = *find_if(order.begin(),order.end(),[=](int j) {return left & (1u<<j);});
        for (const Choice& r : through[i]) {
            if (r.slack <= best) break;
            if ((left & r.visits) != r.visits) continue;
            if (k == 1 && left != r.visits) continue;
            stack.push_back(r);
            partition(left ^ r.visits, k-1, km+r.km, min(slack,r.slack));
            stack.pop_back();
        }
    }
    vector<Path> solve() {
        through.resize(g.n);
        for (Mask s=1; s<=g.all; ++s) {
            const auto lower = g.cycle[g.all ^ s];
            if (g.load[s]>g.payload || g.cycle[s]>g.range || g.cycle[s]+lower>cap+EPS) continue;
            for (Mask t=s; t; t &= t-1) {
                int j = bit(t);
                double leg = g.H(s,j), total = leg + g.d[j][g.n];
                if (leg>horizon || total>g.range || total+lower>cap+EPS) continue;
                double slack = count(s)>1 ? (horizon-leg)/(count(s)-1) : INF;
                for (Mask z=s; z; z &= z-1)
                    through[bit(z)].push_back({s,j,total,slack});
            }
        }
        for (int i=0; i<g.n; i++) {
            order.push_back(i);
            sort(through[i].begin(),through[i].end(),[](const Choice& a,const Choice& b) {
                return a.slack>b.slack;
            });
        }
        sort(order.begin(),order.end(),[&](int i,int j){return through[i].size()<through[j].size();});
        partition(g.all,g.fleet,0,INF);
        vector<Path> result;
        for (const auto& r:answer) {
            auto path = g.tour(r.visits,r.last);
            reverse(path.begin(),path.end());
            result.push_back(path);
        }
        return result;
    }
};

struct Loss {
    const Network& g;
    double cap, best;
    bool limited;
    struct Point { double km, extra; vector<Path> paths; };
    bool frontier = false;
    double wait = 0, deadline = INF;
    vector<Point> points;
    bool dominated(double km, double extra) const {
        for (const auto& p : points)
            if (p.km <= km && p.extra <= extra) return true;
        return false;
    }
    void retain(double km, double extra) {
        if (dominated(km, extra)) return;
        points.erase(remove_if(points.begin(), points.end(), [=](const Point& p) {
            return km <= p.km && extra <= p.extra;
        }), points.end());
        points.push_back({km,extra,stack});
    }
    unordered_map<unsigned, Labels> prefix, cover;
    unordered_map<Mask, vector<Route>> closed;
    vector<vector<const Route*>> by_city;
    vector<Path> solution, stack;
    Path current;
    vector<int> order;
    double distance = INF;
    Loss(const Network& net, double limit, double ceiling):
        g(net), cap(limit), best(ceiling - net.floor_loss), limited(limit < INF),
        by_city(net.n) {}

    void enumerate(Mask s, int i, double km, double extra, double load) {
        Mask rest = g.all ^ s;
        const double back = km + g.d[i][g.n];
        if (km + (count(s)-1)*wait > deadline + EPS) return;
        if (back > g.range || extra > best + EPS || load > g.payload) return;
        if (limited && km + g.H(rest | (1u << i), i) > cap + EPS) return;
        if (!insert_label(prefix[s*g.n+i], km, extra)) return;
        current.push_back(i);
        if (!limited || back + g.cycle[rest] <= cap + EPS) {
            auto& list = closed[s];
            auto dominates = [&](double a, double b, double x, double y) {
                return (a <= x && b <= y) || (!limited && b < y);
            };
            if (none_of(list.begin(), list.end(), [&](const auto& r) {
                return dominates(r.km, r.excess, back, extra);
            })) {
                list.erase(remove_if(list.begin(), list.end(), [&](const auto& r) {
                    return dominates(back, extra, r.km, r.excess);
                }), list.end());
                list.push_back({s, back, extra, current});
            }
        }
        for (Mask t = rest; t; t &= t-1) {
            int j = bit(t);
            double arrival = km + g.d[i][j];
            enumerate(s | (1u << j), j, arrival,
                      extra + max(0., g.loss(j,arrival+count(s)*wait)-g.direct[j]), load+g.q[j]);
        }
        current.pop_back();
    }

    void partition(Mask left, int k, double km, double extra) {
        if (extra > best + EPS || km > cap + EPS) return;
        if (!left) {
            if (frontier) { retain(km, extra); return; }
            if (extra < best || (extra == best && km < distance)) {
                best = extra; distance = km; solution = stack;
            }
            return;
        }
        if (k == 0 || (limited && km + g.cycle[left] > cap + EPS)) return;
        if (frontier && dominated(km + g.cycle[left] - EPS, extra - EPS)) return;
        if (!insert_label(cover[left*(g.fleet+1)+k], km, extra)) return;
        int i = *find_if(order.begin(), order.end(), [=](int j) { return left & (1u<<j); });
        for (const Route* r : by_city[i]) {
            if (extra + r->excess > best + EPS) break;
            if ((left & r->visits) != r->visits) continue;
            if (k == 1 && left != r->visits) continue;
            stack.push_back(r->path);
            partition(left ^ r->visits, k-1, km+r->km, extra+r->excess);
            stack.pop_back();
        }
    }

    void solve() {
        for (int i=0; i<g.n; i++) {
            enumerate(1u<<i, i, g.d[g.n][i], 0, g.q[i]);
            order.push_back(i);
        }
        for (const auto& item : closed) for (auto& r:item.second) {
            for (Mask t=r.visits; t; t &= t-1) by_city[bit(t)].push_back(&r);
        }
        for (auto& list:by_city)
            sort(list.begin(), list.end(), [](const Route* a, const Route* b) {
                return a->excess < b->excess;
            });
        sort(order.begin(), order.end(), [&](int i, int j) {
            return by_city[i].size() < by_city[j].size();
        });
        prefix.clear();
        partition(g.all, g.fleet, 0, 0);
    }
};

int main() {
    Network g;
    cout << setprecision(15);
    unique_ptr<Fleets> fleets;
    string action;
    while (cin >> action) {
        if (action == "distance") {
            if (g.cycle.empty()) g.tours();
            Distance problem{g};
            auto routes = problem.solve();
            cout << g.cycle[g.all] << " " << problem.best << " ";
            show(routes);
        } else if (action == "fleet") {
            if (g.cycle.empty()) g.tours();
            if (!fleets) fleets=make_unique<Fleets>(g);
            int k; double limit,capacity,ceiling;
            cin >> k >> limit >> capacity >> ceiling;
            auto paths=fleets->solve(k,limit,capacity,ceiling);
            cout << paths.size() << " " << fleets->best << " ";
            show(paths);
        } else if (action == "slack") {
            double cap, horizon;
            cin >> cap >> horizon;
            if (g.cycle.empty()) g.tours();
            StopBudget problem{g,cap,horizon};
            auto routes=problem.solve();
            cout << problem.best << " " << problem.distance << " ";
            show(routes);
        } else if (action == "timed") {
            double cap, ceiling, wait, deadline;
            cin >> cap >> ceiling >> wait >> deadline;
            if (g.cycle.empty()) g.tours();
            Loss problem(g,cap,ceiling);
            problem.wait = wait;
            problem.deadline = deadline;
            problem.solve();
            if (problem.solution.empty()) throw runtime_error("no timed plan within bounds");
            cout << problem.distance << " " << g.floor_loss + problem.best << " ";
            show(problem.solution);
        } else if (action == "box") {
            double cap, ceiling;
            cin >> cap >> ceiling;
            if (g.cycle.empty()) g.tours();
            Loss problem(g, cap, ceiling);
            problem.frontier = true;
            problem.solve();
            cout << problem.points.size() << endl;
            for (const auto& p : problem.points) {
                cout << p.km << " " << g.floor_loss + p.extra << " ";
                show(p.paths);
            }
        } else if (action == "loss") {
            double cap, ceiling;
            cin >> cap >> ceiling;
            if (cap <= 0) cap = INF;
            if (cap < INF && g.cycle.empty()) g.tours();
            Loss problem(g, cap, ceiling);
            problem.solve();
            if (problem.solution.empty()) throw runtime_error("increase the loss ceiling");
            cout << problem.distance << " " << g.floor_loss + problem.best << " ";
            show(problem.solution);
        } else throw runtime_error("bad command");
    }
}
