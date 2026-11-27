// ============================================================================
//  Edge-Cloud Collaborative Scheduling
//  ICPC 2026 Online Challenge 1 (powered by Huawei), Codeforces 2251 problem A
//
//  Contest announcement : https://codeforces.com/blog/entry/155646
//  Problem statement    : https://codeforces.com/contest/2251/problems
//
//  Author: Arkanil Paul (Codeforces handle: zark007)
//  Build : g++ -std=c++17 -O2 -o scheduler edge_cloud_scheduler.cpp
// ============================================================================
//
//  THE PROBLEM IN ONE PARAGRAPH
//  ----------------------------
//  LLM inference requests are split across one local "edge" computer E and
//  K remote "cloud" computers C0..C(K-1). Each request first runs an input
//  stage (prefill: P PRE on E -> upload -> P PROC on its cloud -> download
//  -> P POST on E) and then repeats an output step once per generated token
//  (decode: D PRE on E -> upload -> D PROC on the cloud -> download ->
//  D POST on E). Every computer runs one task at a time and pays a fixed
//  schedule cost S per task; uploads and downloads go through one shared
//  serial FIFO link each way. Decode steps of several requests can be
//  grouped (batched) into one task. The program is interactive: at every
//  event frame it must decide which ready work to start on every idle
//  computer. The score rewards throughput and penalises how far the mean
//  time-to-first-token (TDR) and mean time-per-output-token (TPOT) go above
//  their targets SLO1 and SLO2.
//
//  WHAT THIS FILE CONTAINS
//  -----------------------
//  The scheduler I submitted at the end of the contest, plus the ideas from
//  my earlier object-oriented line of submissions ("Phase 1"), all behind one
//  `Policy` struct. With the default policy the program behaves exactly like
//  my final submission. Every other option is an idea I implemented and
//  measured during the contest; the README tells the story of each.
//
//    Decision                          Final (default)         Other options
//    --------------------------------  ----------------------  ----------------------------
//    Which ready step runs next        SLO-normalised urgency  score-marginal (Phase 1)
//    PRE vs POST inside score mode     -                       shorter-first / uplink-aware
//    Which prefill request first       shortest job (L_in)     FIFO
//    Which cloud gets a new request    least loaded            round robin / random bag
//    How big a decode batch            everything ready        diminishing returns / DP split
//    First vs continuing decode        hold back first tokens  no holdback
//    Prefill chunking                  off (1 piece)           N pieces when contended
//
//  Compile with -DPHASE1_PRESET to switch to the choices of my best Phase 1
//  submission (score-marginal arbitration, shorter-first PRE/POST, FIFO,
//  random cloud bag, DP batch split) on top of this code base.
// ============================================================================

#include <bits/stdc++.h>
using namespace std;

// ============================================================================
//  1. Policies
// ============================================================================

// Who wins when an idle computer has more than one kind of ready work.
enum class StageArbitration {
    // Final: every lane's oldest ready member gets urgency = wait / SLO, and
    // the highest urgency wins. Dividing by the SLO puts prefill (judged by
    // SLO1) and decode (judged by SLO2) work on one comparable scale.
    URGENCY,
    // Phase 1: estimate how much the actual score's distance term would grow
    // if decode waited for prefill, and vice versa, and run whichever choice
    // hurts the score less (see impactOnTPOT / impactOnTDR below).
    SCORE_MARGINAL,
};

// Phase 1 only (used by SCORE_MARGINAL): how to choose between a PRE and a
// POST task competing for the edge computer.
enum class PrePostRule {
    SHORTER_FIRST,  // run the shorter task first
    UPLINK_AWARE,   // a PRE ends in an upload; if the uplink is busy anyway,
                    // finishing the PRE early gains nothing, so run POST first
};

// Order in which ready prefill requests are served once a prefill lane won.
enum class PrefillOrder { SHORTEST_JOB_FIRST, FIFO };

// Which cloud a newly arrived request is assigned to (fixed for its lifetime).
enum class CloudSelection {
    LEAST_LOADED,  // Final: weighted live load, cumulative busy time as tie-break
    ROUND_ROBIN,   // Phase 1 baseline
    RANDOM_BAG,    // Phase 1: random order inside each round of K, fixed seed
};

// How many ready requests go into one decode task.
enum class DecodeBatching {
    ALL_READY,            // Final: batch everything that is ready
    DIMINISHING_RETURNS,  // grow by doubling while per-item throughput still
                          // improves by > 5 %; only when w_c > w_tp
    DP_OPTIMAL_SPLIT,     // Phase 1: DP over the task-time table finds the split
                          // that minimises total busy time; split only when it
                          // also lowers the duration-weighted completion cost
};

// First-token vs continuing decode members inside one D PRE / D PROC lane.
enum class FirstDecodePolicy {
    NONE,      // dispatch every ready member together
    HOLDBACK,  // Final: if any continuing member is ready, dispatch only the
               // continuing members and hold first-token members back
};

struct Policy {
    StageArbitration  arbitration     = StageArbitration::URGENCY;
    PrePostRule       prePostRule     = PrePostRule::UPLINK_AWARE;
    PrefillOrder      prefillOrder    = PrefillOrder::SHORTEST_JOB_FIRST;
    CloudSelection    cloudSelection  = CloudSelection::LEAST_LOADED;
    DecodeBatching    decodeBatching  = DecodeBatching::ALL_READY;
    FirstDecodePolicy firstDecode     = FirstDecodePolicy::HOLDBACK;
    int               prefillPieces   = 1;    // 1 = never chunk P PROC
    unsigned          randomSeed      = 42;   // RANDOM_BAG only

    // Weights of the live cloud load used by LEAST_LOADED (tuned on the
    // judge): active requests count once, waiting prefill pieces twice, and
    // waiting decode work slightly *reduces* the load because it will be
    // batched into a single task.
    int loadActive = 1, loadPrefillQueue = 2, loadDecodeQueue = -1;
};

static Policy makePolicy() {
    Policy p;  // defaults = final submission
#ifdef PHASE1_PRESET
    p.arbitration    = StageArbitration::SCORE_MARGINAL;
    p.prePostRule    = PrePostRule::SHORTER_FIRST;
    p.prefillOrder   = PrefillOrder::FIFO;
    p.cloudSelection = CloudSelection::RANDOM_BAG;
    p.decodeBatching = DecodeBatching::DP_OPTIMAL_SPLIT;
    p.firstDecode    = FirstDecodePolicy::NONE;
#endif
    return p;
}
static const Policy POLICY = makePolicy();

// ============================================================================
//  2. System parameters and the task-time table
// ============================================================================

static int    K;                        // number of clouds
static int    numLayers;                // P PROC can be split into pieces of layers
static double S;                        // schedule cost paid by every task
static double latencyMs, bandwidthGbps;
static long long bytesPerToken;
static double SLO1, SLO2;               // TDR and TPOT targets (ms)
static double SLOPrefill;               // min(SLO1, SLO2), see prefill urgency
static double wTp, wC;                  // score weights: throughput vs SLO distance
static double now = 0.0;                // timestamp of the current frame

// Each step's (size, duration) points, sorted by size. Size is L_in for the
// three prefill steps and the group size for the three decode steps.
using Table = vector<pair<int, double>>;
static Table tblPPre, tblPProc, tblPPost, tblDPre, tblDProc, tblDPost;

// Piecewise-linear lookup exactly as the statement defines it.
static double interp(const Table &t, int size) {
    if (size <= t.front().first) return t.front().second;
    if (size >= t.back().first) return t.back().second;
    auto hi = lower_bound(t.begin(), t.end(), make_pair(size, -1e300));
    if (hi->first == size) return hi->second;
    auto lo = prev(hi);
    double f = double(size - lo->first) / double(hi->first - lo->first);
    return lo->second + f * (hi->second - lo->second);
}

// Busy time of a task: schedule cost + execution duration.
static double busyTime(const Table &t, int size) { return S + interp(t, size); }

static double transferTime(long long len) {
    return latencyMs + 8.0 * double(len) * double(bytesPerToken) / (bandwidthGbps * 1e6);
}

// ============================================================================
//  3. Request state and ready queues
// ============================================================================

struct Request {
    int    cloud        = -1;
    int    lin          = 0;     // input length, the "job size" for SJF
    int    nextLayer    = 0;     // first layer of the next P PROC piece
    bool   chunked      = false; // decided when the first P PROC piece starts
    bool   firstDecode  = true;  // next decode step produces the first token
    double arrival      = 0.0;
    double readySince   = 0.0;   // when it became ready for its pending step
};
static vector<Request> reqs;

static bool edgeFree = true;
static vector<bool> cloudFree;

// A request waits in exactly one queue between becoming ready and starting.
static deque<int> qPPre, qPPost, qDPre;   // edge lanes
static queue<int> qDPost;                 // edge lane
static vector<deque<int>> qPProc, qDProc; // per-cloud lanes

// Number of continuing (not first-token) members in qDPre / each qDProc.
static int contDPre = 0;
static vector<int> contDProc;

static vector<int>    activeOnCloud;   // unfinished requests assigned per cloud
static vector<double> cloudBusyTime;   // cumulative S + dur of finished cloud tasks

// The uplink is one serial FIFO shared by every cloud; we know exactly when
// each upload is queued (when its P PRE / D PRE finishes), so we can track
// when the link becomes free. Used only by PrePostRule::UPLINK_AWARE.
static double uplinkFreeAt = 0.0;
static void queueUpload(long long len) {
    uplinkFreeAt = max(uplinkFreeAt, now) + transferTime(len);
}

// ============================================================================
//  4. Live score tracking (Phase 1, used by SCORE_MARGINAL)
// ============================================================================
//  The score's SLO term is  dist = sqrt(excess_tdr^2 + excess_tpot^2)  where
//  excess = max(0, mean / SLO - 1). We track both means as they evolve:
//  every open TDR window (arrival -> P POST done) and every open token gap
//  (one D POST -> the next D POST of the same request) accumulates time.

struct LiveStats {
    double tdrTime = 0.0, gapTime = 0.0, lastT = 0.0;
    int openTdr = 0, arrived = 0;
    int openGaps = 0, gaps = 0;

    void advance(double t) {
        tdrTime += openTdr * (t - lastT);
        gapTime += openGaps * (t - lastT);
        lastT = t;
    }
    double meanTdr()  const { return arrived ? tdrTime / arrived : 0.0; }
    double meanTpot() const { return gaps ? gapTime / gaps : 0.0; }

    static double sq(double x) { return x * x; }

    // Growth of excess_tpot^2 if `members` continuing decode requests are
    // delayed by `delay` ms (each delay lengthens one token gap).
    double impactOnTPOT(double delay, int members) const {
        double base = meanTpot() / SLO2;
        double extra = members * delay / (SLO2 * max(1, gaps));
        return sq(max(base + extra - 1.0, 0.0)) - sq(max(base - 1.0, 0.0));
    }
    // Growth of excess_tdr^2 if one prefill request is delayed by `delay` ms.
    double impactOnTDR(double delay) const {
        double base = meanTdr() / SLO1;
        double extra = delay / (SLO1 * max(1, arrived));
        return sq(max(base + extra - 1.0, 0.0)) - sq(max(base - 1.0, 0.0));
    }
};
static LiveStats stats;

// ============================================================================
//  5. Decisions
// ============================================================================

// ---- urgency (final arbitration) -------------------------------------------
// Decode steps are urgent relative to when they became ready (each one is a
// token gap measured against SLO2). Prefill steps are urgent relative to
// arrival, because TDR runs from arrival no matter how far along the input
// stage the request is, and they use min(SLO1, SLO2) as their scale so that
// prefill is never starved when the TPOT target is the tighter of the two.
static double urgencyReady(int rid, double slo)   { return (now - reqs[rid].readySince) / slo; }
static double urgencyArrival(int rid, double slo) { return (now - reqs[rid].arrival) / slo; }

// ---- prefill member choice ---------------------------------------------------
// Whether a prefill lane runs is decided by its oldest member's urgency; once
// it runs, Shortest Job First serves the smallest L_in (ties: lowest id).
static deque<int>::iterator peekPrefill(deque<int> &q) {
    if (POLICY.prefillOrder == PrefillOrder::FIFO) return q.begin();
    auto best = q.begin();
    for (auto it = q.begin(); it != q.end(); ++it)
        if (reqs[*it].lin < reqs[*best].lin || (reqs[*it].lin == reqs[*best].lin && *it < *best))
            best = it;
    return best;
}
static int takePrefill(deque<int> &q) {
    auto it = peekPrefill(q);
    int rid = *it;
    q.erase(it);
    return rid;
}

// ---- decode batch size -------------------------------------------------------
// DP over the task-time table (Phase 1): best[n] = minimum total busy time to
// serve n requests in any number of groups, and split[n] = the largest group
// in that optimal split.
struct BatchDP {
    vector<double> best{0.0};
    vector<int> split{0};
    void extendTo(const Table &t, int n) {
        for (int i = (int)best.size(); i <= n; ++i) {
            double b = busyTime(t, i);
            int s = i;
            for (int j = 1; j <= i / 2; ++j)
                if (best[j] + best[i - j] < b) { b = best[j] + best[i - j]; s = max(split[j], split[i - j]); }
            best.push_back(b);
            split.push_back(s);
        }
    }
};
static BatchDP dpDPre, dpDProc, dpDPost;

static int chooseBatchSize(const Table &t, BatchDP &dp, int ready) {
    if (ready <= 1) return ready;
    switch (POLICY.decodeBatching) {
    case DecodeBatching::ALL_READY:
        return ready;

    case DecodeBatching::DIMINISHING_RETURNS: {
        if (wTp >= wC) return ready;
        auto eff = [&](int m) { return m / busyTime(t, m); };
        int best = 1;
        for (int c = 2; c <= ready; c *= 2) {
            if (wTp <= 0.0 ? interp(t, c) > interp(t, 1) + 1e-9 : eff(c) <= eff(best) * 1.05) break;
            best = c;
        }
        return best;
    }

    case DecodeBatching::DP_OPTIMAL_SPLIT: {
        dp.extendTo(t, ready);
        int first = dp.split[ready];
        if (first >= ready) return ready;
        // Splitting makes the remainder wait an extra round. Only split if
        // the duration-weighted completion cost actually goes down.
        int rest = ready - first;
        double dFirst = busyTime(t, first), dAll = busyTime(t, ready);
        double splitCost = dFirst * first + (dFirst + dp.best[rest]) * rest;
        return dAll * ready <= splitCost ? ready : first;
    }
    }
    return ready;
}

// With HOLDBACK, when any continuing member is ready, the group admits only
// continuing members. Holding back a first-token member costs nothing
// directly (its TDR already closed at P POST and it has no token gap yet),
// while a continuing member's token gap is ticking. The held-back first
// tokens accumulate and later launch together as one large batch.
static int applyFirstDecodePolicy(int cap, int contReady) {
    if (POLICY.firstDecode == FirstDecodePolicy::HOLDBACK && contReady > 0) return min(cap, contReady);
    return cap;
}

// Remove up to `cap` members from a decode lane and format "<n> <rid...>".
// If not everyone fits, continuing members are taken first (in queue order),
// then first-token members; the rest keep their order for next time.
static string takeDecodeGroup(deque<int> &q, int cap, int &contReady) {
    int n = min((int)q.size(), cap);
    vector<int> chosen;
    if (n < (int)q.size()) {
        deque<int> rest;
        for (int pass = 0; pass < 2; ++pass)
            for (int rid : q)
                if (reqs[rid].firstDecode == (pass == 1) && (int)chosen.size() < n) chosen.push_back(rid);
        unordered_set<int> taken(chosen.begin(), chosen.end());
        for (int rid : q) if (!taken.count(rid)) rest.push_back(rid);
        q = std::move(rest);
    } else {
        chosen.assign(q.begin(), q.end());
        q.clear();
    }
    string s = to_string(n);
    for (int rid : chosen) {
        s += ' ' + to_string(rid);
        if (!reqs[rid].firstDecode) --contReady;
    }
    return s;
}

static int countContinuing(const deque<int> &q, int n) {
    // Continuing members a group of n taken by takeDecodeGroup would contain.
    int cont = 0;
    for (int rid : q) cont += !reqs[rid].firstDecode;
    return min(cont, n);
}

// ---- cloud selection ---------------------------------------------------------
static vector<bool> bagUsed;
static int bagLeft = 0, rrNext = 0;
static mt19937 rng;

static int selectCloud() {
    switch (POLICY.cloudSelection) {
    case CloudSelection::ROUND_ROBIN: {
        int c = rrNext;
        rrNext = (rrNext + 1) % K;
        return c;
    }
    case CloudSelection::RANDOM_BAG: {
        // Each round of K arrivals visits every cloud once, in random order.
        if (bagLeft == 0) { bagUsed.assign(K, false); bagLeft = K; }
        int pick = uniform_int_distribution<int>(0, bagLeft - 1)(rng);
        for (int c = 0; c < K; ++c) {
            if (bagUsed[c]) continue;
            if (pick-- == 0) { bagUsed[c] = true; --bagLeft; return c; }
        }
        return 0;
    }
    case CloudSelection::LEAST_LOADED: {
        // Live load is the primary signal. Cumulative busy time is used only
        // to break exact ties: as a primary signal it never decays, so one
        // early long task would keep an idle cloud disfavoured forever.
        auto load = [](int k) {
            return POLICY.loadActive * activeOnCloud[k] + POLICY.loadPrefillQueue * (int)qPProc[k].size() +
                   POLICY.loadDecodeQueue * (int)qDProc[k].size();
        };
        int best = 0, bestLoad = load(0);
        for (int k = 1; k < K; ++k) {
            int l = load(k);
            if (l < bestLoad || (l == bestLoad && cloudBusyTime[k] < cloudBusyTime[best] - 1e-9)) {
                best = k;
                bestLoad = l;
            }
        }
        return best;
    }
    }
    return 0;
}

// ---- score-marginal arbitration (Phase 1) -----------------------------------
// Decode goes first when making it wait for the prefill task would grow the
// TPOT part of the distance at least as much as making the prefill task wait
// for the decode task would grow the TDR part. A decode task with no
// continuing members has no token gap to protect, so prefill goes first.
static bool decodeFirst(double prefillTime, double decodeTime, int contMembers) {
    if (contMembers == 0) return false;
    return stats.impactOnTPOT(prefillTime, contMembers) >= stats.impactOnTDR(decodeTime);
}

// Between a PRE (which ends in an upload) and a POST on the edge: true = PRE.
static bool preFirst(double preTime, double postTime) {
    if (POLICY.prePostRule == PrePostRule::SHORTER_FIRST) return preTime < postTime;
    double upWait = max(0.0, uplinkFreeAt - now);
    return max(preTime, upWait) <= max(postTime, upWait - preTime);
}

// ============================================================================
//  6. Dispatching one idle computer
// ============================================================================

enum EdgeLane { NONE = -1, D_POST = 0, P_POST = 1, D_PRE = 2, P_PRE = 3 };

static EdgeLane chooseEdgeLane() {
    bool rDPost = !qDPost.empty(), rPPost = !qPPost.empty();
    bool rDPre = !qDPre.empty(), rPPre = !qPPre.empty();

    if (POLICY.arbitration == StageArbitration::URGENCY) {
        double u[4] = {
            rDPost ? urgencyReady(qDPost.front(), SLO2) : -1.0,
            rPPost ? urgencyArrival(qPPost.front(), SLOPrefill) : -1.0,
            rDPre ? urgencyReady(qDPre.front(), SLO2) : -1.0,
            rPPre ? urgencyArrival(qPPre.front(), SLOPrefill) : -1.0,
        };
        bool ready[4] = {rDPost, rPPost, rDPre, rPPre};
        EdgeLane lane = NONE;
        double best = -1.0;
        for (int i = 0; i < 4; ++i)
            if (ready[i] && u[i] > best) { best = u[i]; lane = EdgeLane(i); }
        return lane;
    }

    // SCORE_MARGINAL: pick the best prefill candidate and the best decode
    // candidate with the PRE/POST rule, then compare them by score impact.
    EdgeLane pLane = NONE, dLane = NONE;
    double pTime = 0.0, dTime = 0.0;
    int dCont = 0;

    double pPreT = rPPre ? busyTime(tblPPre, reqs[*peekPrefill(qPPre)].lin) : 0.0;
    double pPostT = rPPost ? busyTime(tblPPost, reqs[*peekPrefill(qPPost)].lin) : 0.0;
    if (rPPre && (!rPPost || preFirst(pPreT, pPostT))) { pLane = P_PRE; pTime = pPreT; }
    else if (rPPost) { pLane = P_POST; pTime = pPostT; }

    int nPre = 0, nPost = 0;
    double dPreT = 0.0, dPostT = 0.0;
    if (rDPre) {
        nPre = applyFirstDecodePolicy(chooseBatchSize(tblDPre, dpDPre, (int)qDPre.size()), contDPre);
        dPreT = busyTime(tblDPre, nPre);
    }
    if (rDPost) {
        nPost = chooseBatchSize(tblDPost, dpDPost, (int)qDPost.size());
        dPostT = busyTime(tblDPost, nPost);
    }
    if (rDPre && (!rDPost || preFirst(dPreT, dPostT))) {
        dLane = D_PRE; dTime = dPreT; dCont = countContinuing(qDPre, nPre);
    } else if (rDPost) {
        // Every member of a D POST group is about to emit a token.
        dLane = D_POST; dTime = dPostT; dCont = nPost;
    }

    if (pLane == NONE) return dLane;
    if (dLane == NONE) return pLane;
    return decodeFirst(pTime, dTime, dCont) ? dLane : pLane;
}

static void dispatchEdge(vector<string> &out) {
    switch (chooseEdgeLane()) {
    case NONE:
        return;
    case D_POST: {
        int n = chooseBatchSize(tblDPost, dpDPost, (int)qDPost.size());
        string s = to_string(n);
        for (int i = 0; i < n; ++i) { s += ' ' + to_string(qDPost.front()); qDPost.pop(); }
        out.push_back("E D POST -1 " + s);
        break;
    }
    case P_POST: {
        int rid = takePrefill(qPPost);
        out.push_back("E P POST " + to_string(reqs[rid].cloud) + " " + to_string(rid));
        break;
    }
    case D_PRE: {
        int cap = applyFirstDecodePolicy(chooseBatchSize(tblDPre, dpDPre, (int)qDPre.size()), contDPre);
        out.push_back("E D PRE -1 " + takeDecodeGroup(qDPre, cap, contDPre));
        break;
    }
    case P_PRE: {
        int rid = takePrefill(qPPre);
        int c = selectCloud();
        activeOnCloud[c]++;
        reqs[rid].cloud = c;
        out.push_back("E P PRE " + to_string(c) + " " + to_string(rid));
        break;
    }
    }
    edgeFree = false;
}

static void dispatchCloud(int k, vector<string> &out) {
    bool rDProc = !qDProc[k].empty(), rPProc = !qPProc[k].empty();
    if (!rDProc && !rPProc) return;

    bool runDecode;
    if (!rDProc || !rPProc) {
        runDecode = rDProc;
    } else if (POLICY.arbitration == StageArbitration::URGENCY) {
        // Ties go to decode.
        runDecode = urgencyReady(qDProc[k].front(), SLO2) >= urgencyArrival(qPProc[k].front(), SLOPrefill);
    } else {
        int rid = *peekPrefill(qPProc[k]);
        int n = applyFirstDecodePolicy(chooseBatchSize(tblDProc, dpDProc, (int)qDProc[k].size()), contDProc[k]);
        double pTime = busyTime(tblPProc, reqs[rid].lin);  // upper bound: full prefill
        runDecode = decodeFirst(pTime, busyTime(tblDProc, n), countContinuing(qDProc[k], n));
    }

    string ck = "C" + to_string(k);
    if (runDecode) {
        int cap = applyFirstDecodePolicy(chooseBatchSize(tblDProc, dpDProc, (int)qDProc[k].size()), contDProc[k]);
        out.push_back(ck + " D PROC " + to_string(k) + " " + takeDecodeGroup(qDProc[k], cap, contDProc[k]));
    } else {
        int rid = takePrefill(qPProc[k]);
        Request &r = reqs[rid];
        // Chunking: when other work is waiting on this cloud, split the
        // request's layers into prefillPieces pieces so the waiting work can
        // slip in between them. Decided once, on the first piece.
        if (r.nextLayer == 0)
            r.chunked = POLICY.prefillPieces > 1 && numLayers > 1 && (!qDProc[k].empty() || !qPProc[k].empty());
        int ls = r.nextLayer, le = numLayers;
        if (r.chunked) le = min(numLayers, ls + max(1, (numLayers + POLICY.prefillPieces - 1) / POLICY.prefillPieces));
        out.push_back(ck + " P PROC " + to_string(ls) + " " + to_string(le) + " " + to_string(k) + " " +
                      to_string(rid));
    }
    cloudFree[k] = false;
}

// ============================================================================
//  7. Reading the interactor
// ============================================================================

static vector<int> readIds(istream &in, int m) {
    vector<int> ids(m);
    for (int &x : ids) in >> x;
    return ids;
}

// Finished-task notification: "TDN <server> <task spec> <dur>".
static void onTaskDone(istream &in, const unordered_set<int> &finishing) {
    string server, group, name;
    in >> server >> group >> name;

    if (server == "E") {
        edgeFree = true;
        if (group == "P") {
            int cloud, rid; double dur;
            in >> cloud >> rid >> dur;
            if (name == "PRE") {
                queueUpload(reqs[rid].lin);
            } else {  // P POST: the input stage is complete, TDR closes
                reqs[rid].readySince = now;
                qDPre.push_back(rid);
                stats.openTdr--;
            }
        } else {
            int marker, m; in >> marker >> m;
            vector<int> ids = readIds(in, m);
            double dur; in >> dur;
            if (name == "PRE") {
                // One upload per distinct cloud, queued in cloud order.
                map<int, int> perCloud;
                for (int rid : ids) perCloud[reqs[rid].cloud]++;
                for (auto &pc : perCloud) queueUpload(pc.second);
            } else {  // D POST: every member just produced a token
                for (int rid : ids) {
                    Request &r = reqs[rid];
                    if (!r.firstDecode) { stats.openGaps--; }  // closes its gap
                    if (finishing.count(rid)) {
                        activeOnCloud[r.cloud]--;
                    } else {
                        stats.openGaps++; stats.gaps++;        // opens the next gap
                        r.readySince = now;
                        r.firstDecode = false;
                        qDPre.push_back(rid);
                        contDPre++;
                    }
                }
            }
        }
        return;
    }

    int k = stoi(server.substr(1));
    cloudFree[k] = true;
    if (group == "P") {
        int ls, le, cloud, rid; double dur;
        in >> ls >> le >> cloud >> rid >> dur;
        cloudBusyTime[k] += S + dur;
        if (le < numLayers) {  // more pieces of this prefill to run
            reqs[rid].nextLayer = le;
            reqs[rid].readySince = now;
            qPProc[k].push_back(rid);
        }
    } else {  // D PROC; its download is queued automatically
        int cloud, m; in >> cloud >> m;
        readIds(in, m);
        double dur; in >> dur;
        cloudBusyTime[k] += S + dur;
    }
}

// Transfer finished: "XDN <UP|DOWN> <cloud> <size> <PRE|DEC> <m> <rid...>".
static void onTransferDone(istream &in) {
    string dir, kind; int cloud, m; long long size;
    in >> dir >> cloud >> size >> kind >> m;
    vector<int> ids = readIds(in, m);
    for (int rid : ids) reqs[rid].readySince = now;
    if (kind == "PRE") {
        if (dir == "UP") qPProc[cloud].push_back(ids[0]);
        else             qPPost.push_back(ids[0]);
    } else if (dir == "UP") {
        for (int rid : ids) {
            qDProc[cloud].push_back(rid);
            if (!reqs[rid].firstDecode) contDProc[cloud]++;
        }
    } else {
        for (int rid : ids) qDPost.push(rid);
    }
}

// ============================================================================
//  8. Main loop
// ============================================================================

int main() {
    ios_base::sync_with_stdio(false);
    cin.tie(nullptr);

    cin >> K >> S >> latencyMs >> bandwidthGbps >> bytesPerToken >> numLayers;
    double tpUB, tpBase, distBase;  // part of the score formula, not needed here
    cin >> SLO1 >> SLO2 >> tpUB >> tpBase >> distBase >> wTp >> wC;
    SLOPrefill = min(SLO1, SLO2);

    int rows; cin >> rows;
    for (int i = 0; i < rows; ++i) {
        int size; double v[6];
        cin >> size;
        for (double &x : v) cin >> x;
        Table *cols[6] = {&tblPPre, &tblPProc, &tblPPost, &tblDPre, &tblDProc, &tblDPost};
        for (int c = 0; c < 6; ++c) if (v[c] != -1) cols[c]->push_back({size, v[c]});
    }
    for (Table *t : {&tblPPre, &tblPProc, &tblPPost, &tblDPre, &tblDProc, &tblDPost}) sort(t->begin(), t->end());

    cloudFree.assign(K, true);
    qPProc.assign(K, {});
    qDProc.assign(K, {});
    contDProc.assign(K, 0);
    activeOnCloud.assign(K, 0);
    cloudBusyTime.assign(K, 0.0);
    rng.seed(POLICY.randomSeed);

    string tok;
    while (cin >> tok && tok != "END") {
        now = stod(tok);
        stats.advance(now);
        int events; cin >> events;

        // A frame's events are read one by one, but FIN must be known while
        // handling the D POST that it belongs to, so read the frame first.
        vector<string> lines(events);
        getline(cin, tok);
        for (string &l : lines) getline(cin, l);
        unordered_set<int> finishing;
        for (const string &l : lines)
            if (l.compare(0, 3, "FIN") == 0) finishing.insert(stoi(l.substr(4)));

        for (const string &l : lines) {
            istringstream in(l);
            string head; in >> head;
            if (head == "ARR") {
                int rid, lin; in >> rid >> lin;
                if ((int)reqs.size() <= rid) reqs.resize(rid + 1);
                reqs[rid] = Request();
                reqs[rid].lin = lin;
                reqs[rid].arrival = reqs[rid].readySince = now;
                qPPre.push_back(rid);
                stats.arrived++; stats.openTdr++;
            } else if (head == "TDN") {
                onTaskDone(in, finishing);
            } else if (head == "XDN") {
                onTransferDone(in);
            }  // FIN was handled above
        }

        vector<string> out;
        if (edgeFree) dispatchEdge(out);
        for (int k = 0; k < K; ++k) if (cloudFree[k]) dispatchCloud(k, out);

        string resp = to_string(out.size()) + '\n';
        for (const string &l : out) resp += l + '\n';
        cout << resp << flush;
    }
    return 0;
}
