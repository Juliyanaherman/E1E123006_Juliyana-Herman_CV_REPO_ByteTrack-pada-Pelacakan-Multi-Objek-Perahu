"""Inti ByteTrack dari notebook penelitian (UAS_CV_ByteTrack_Perahu_fiks.ipynb).
Kode Kalman Filter, Hungarian, STrack dan ByteTrackTracker disalin TANPA perubahan algoritma."""
import numpy as np
from collections import defaultdict
from scipy.optimize import linear_sum_assignment
lap = None  # hanya dipakai solver "lap" (tidak digunakan; solver default = Hungarian buatan sendiri)

def iou_matrix_xyxy(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


class KalmanFilterXYAH:
    def __init__(self, enabled=True, std_pos=1 / 20, std_vel=1 / 160):
        self.enabled, self.wp, self.wv = enabled, std_pos, std_vel
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, 4 + i] = 1.0
        self.H = np.eye(4, 8)

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        std = [2 * self.wp * z[3], 2 * self.wp * z[3], 1e-2, 2 * self.wp * z[3],
               10 * self.wv * z[3], 10 * self.wv * z[3], 1e-5, 10 * self.wv * z[3]]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        if not self.enabled:
            return mean.copy(), cov.copy()
        sp = [self.wp * mean[3], self.wp * mean[3], 1e-2, self.wp * mean[3]]
        sv = [self.wv * mean[3], self.wv * mean[3], 1e-5, self.wv * mean[3]]
        Q = np.diag(np.square(np.r_[sp, sv]))
        return self.F @ mean, self.F @ cov @ self.F.T + Q

    def project(self, mean, cov):
        std = [self.wp * mean[3], self.wp * mean[3], 1e-1, self.wp * mean[3]]
        return self.H @ mean, self.H @ cov @ self.H.T + np.diag(np.square(std))

    def update(self, mean, cov, z):
        if not self.enabled:   # tanpa model gerak: keadaan = pengukuran terakhir
            m = np.r_[z, np.zeros(4)]
            return m, cov.copy()
        pm, pc = self.project(mean, cov)
        K = np.linalg.solve(pc, (cov @ self.H.T).T).T          # Kalman gain
        new_mean = mean + K @ (z - pm)
        new_cov = cov - K @ pc @ K.T
        return new_mean, new_cov

def hungarian_own(cost):
    """Kuhn-Munkres. Input: matriks biaya (n x m, finite). Return (row_ind, col_ind) minimisasi total biaya."""
    C = np.asarray(cost, dtype=np.float64)
    n, m = C.shape
    if n == 0 or m == 0:
        return np.array([], int), np.array([], int)
    transposed = n > m
    if transposed:
        C, n, m = C.T, m, n
    INF = np.inf
    u = np.zeros(n + 1); v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int); way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0
        minv = np.full(m + 1, INF); used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = C[i0 - 1, :] - u[i0] - v[1:]
            free = ~used[1:]
            upd = free & (cur < minv[1:])
            minv[1:][upd] = cur[upd]
            way[1:][upd] = j0
            cand = np.where(free, minv[1:], INF)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j] != 0:
            rows.append(p[j] - 1); cols.append(j - 1)
    rows, cols = np.array(rows), np.array(cols)
    if transposed:
        rows, cols = cols, rows
    o = np.argsort(rows)
    return rows[o], cols[o]

HUNGARIAN_STATS = dict(calls=0, verified=0, mismatches=0, max_abs_diff=0.0)

def _solve_core(cost, solver):
    if solver == "own":
        return hungarian_own(cost)
    if solver == "scipy":
        return linear_sum_assignment(cost)
    raise ValueError(solver)

def linear_assignment(cost, thresh, solver="own", verify=False):
    """Return (matches[(r,c)], unmatched_rows, unmatched_cols). Pasangan hanya diterima bila biaya <= thresh."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    if solver == "greedy":
        order = np.dstack(np.unravel_index(np.argsort(cost, axis=None, kind="stable"), cost.shape))[0]
        ur, uc, matches = set(range(n)), set(range(m)), []
        for r, c in order:
            if cost[r, c] > thresh:
                break
            if r in ur and c in uc:
                matches.append((int(r), int(c))); ur.discard(r); uc.discard(c)
        return matches, sorted(ur), sorted(uc)
    if solver == "lap":
        _, x, _ = lap.lapjv(cost, extend_cost=True, cost_limit=thresh)
        matches = [(i, int(j)) for i, j in enumerate(x) if j >= 0]
        mr = {r for r, _ in matches}; mc = {c for _, c in matches}
        return matches, [i for i in range(n) if i not in mr], [j for j in range(m) if j not in mc]
    # matriks diperluas (n+m)x(n+m)
    ext = np.full((n + m, n + m), thresh / 2.0)
    ext[:n, :m] = cost
    ext[n:, m:] = 0.0
    r, c = _solve_core(ext, solver)
    if solver == "own":
        HUNGARIAN_STATS["calls"] += 1
        if verify:
            rs, cs = linear_sum_assignment(ext)
            d = abs(ext[r, c].sum() - ext[rs, cs].sum())
            HUNGARIAN_STATS["verified"] += 1
            HUNGARIAN_STATS["max_abs_diff"] = max(HUNGARIAN_STATS["max_abs_diff"], float(d))
            if d > 1e-7:
                HUNGARIAN_STATS["mismatches"] += 1
    matches = [(int(i), int(j)) for i, j in zip(r, c) if i < n and j < m and cost[i, j] <= thresh]
    mr = {a for a, _ in matches}; mc = {b for _, b in matches}
    return matches, [i for i in range(n) if i not in mr], [j for j in range(m) if j not in mc]

class TrackState:
    New, Tracked, Lost, Removed = 0, 1, 2, 3

class STrack:
    def __init__(self, tlwh, score):
        self._tlwh = np.asarray(tlwh, dtype=np.float64)
        self.kf = None; self.mean = None; self.cov = None
        self.is_activated = False; self.score = float(score)
        self.state = TrackState.New; self.track_id = 0
        self.frame_id = 0; self.start_frame = 0; self.tracklet_len = 0
        self.last_tlwh = self._tlwh.copy()      # bbox pengamatan terakhir (untuk diagnostik: prediksi KF vs "diam")

    @staticmethod
    def tlwh_to_xyah(tlwh):
        r = np.asarray(tlwh, dtype=np.float64).copy()
        r[:2] += r[2:] / 2; r[2] /= max(r[3], 1e-6)
        return r

    @property
    def tlwh(self):
        if self.mean is None:
            return self._tlwh.copy()
        r = self.mean[:4].copy(); r[2] *= r[3]; r[:2] -= r[2:] / 2
        return r

    @property
    def tlbr(self):
        r = self.tlwh; r[2:] += r[:2]; return r

    def predict(self):
        m = self.mean.copy()
        if self.state != TrackState.Tracked:
            m[7] = 0
        self.mean, self.cov = self.kf.predict(m, self.cov)

    def activate(self, kf, frame_id, track_id):
        self.kf = kf; self.track_id = track_id
        self.mean, self.cov = kf.initiate(self.tlwh_to_xyah(self._tlwh))
        self.tracklet_len = 0; self.state = TrackState.Tracked
        self.is_activated = frame_id == 1
        self.frame_id = frame_id; self.start_frame = frame_id

    def re_activate(self, new, frame_id):
        self.mean, self.cov = self.kf.update(self.mean, self.cov, self.tlwh_to_xyah(new._tlwh))
        self.tracklet_len = 0; self.state = TrackState.Tracked; self.is_activated = True
        self.frame_id = frame_id; self.score = new.score; self.last_tlwh = new._tlwh.copy()

    def update(self, new, frame_id):
        self.frame_id = frame_id; self.tracklet_len += 1
        self.mean, self.cov = self.kf.update(self.mean, self.cov, self.tlwh_to_xyah(new._tlwh))
        self.state = TrackState.Tracked; self.is_activated = True
        self.score = new.score; self.last_tlwh = new._tlwh.copy()

def tlwh_to_tlbr_arr(ts):
    if not ts:
        return np.zeros((0, 4))
    return np.stack([t.tlbr for t in ts])

def iou_distance(a_tracks, b_tracks):
    if len(a_tracks) == 0 or len(b_tracks) == 0:
        return np.zeros((len(a_tracks), len(b_tracks)))
    return 1.0 - iou_matrix_xyxy(tlwh_to_tlbr_arr(a_tracks), tlwh_to_tlbr_arr(b_tracks))

def fuse_score_fn(cost, dets):
    if cost.size == 0:
        return cost
    sc = np.array([d.score for d in dets])[None, :]
    return 1.0 - (1.0 - cost) * sc

def joint_stracks(a, b):
    ex = {t.track_id for t in a}; return list(a) + [t for t in b if t.track_id not in ex]

def sub_stracks(a, b):
    ids = {t.track_id for t in b}; return [t for t in a if t.track_id not in ids]

def remove_duplicate_stracks(a, b):
    if not a or not b:
        return a, b
    pd_ = iou_distance(a, b); pa, pb = np.where(pd_ < 0.15)
    da, db = set(), set()
    for p, q in zip(pa, pb):
        if (a[p].frame_id - a[p].start_frame) > (b[q].frame_id - b[q].start_frame):
            db.add(q)
        else:
            da.add(p)
    return [t for i, t in enumerate(a) if i not in da], [t for i, t in enumerate(b) if i not in db]

DEFAULT_TRK = dict(track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                   track_buffer=30, match_thresh=0.8, fuse_score=True)

class ByteTrackTracker:
    def __init__(self, track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, track_buffer=30,
                 match_thresh=0.8, fuse_score=True, frame_rate=30.0, second_match_thresh=0.5, unconfirmed_match_thresh=0.7,
                 assigner="own", use_kalman=True, verify_hungarian=False, collect_diag=True):
        self.hi, self.lo, self.new_th = track_high_thresh, track_low_thresh, new_track_thresh
        self.match_thresh, self.fuse = match_thresh, fuse_score
        self.second_th, self.unconf_th = second_match_thresh, unconfirmed_match_thresh
        self.max_time_lost = int(frame_rate / 30.0 * track_buffer)
        self.assigner, self.verify = assigner, verify_hungarian
        self.kf = KalmanFilterXYAH(enabled=use_kalman)
        self.tracked, self.lost, self.removed = [], [], []
        self.frame_id = 0; self._next_id = 1; self.collect_diag = collect_diag
        self.diag = defaultdict(list)

    def _new_id(self):
        i = self._next_id; self._next_id += 1; return i

    def _assign(self, cost, thresh):
        return linear_assignment(cost, thresh, solver=self.assigner, verify=self.verify)

    def update(self, dets):
        """dets: array Nx5 [x1,y1,x2,y2,score]. Return list STrack aktif pada frame ini."""
        self.frame_id += 1; fid = self.frame_id
        activated, refind, lost_now, removed_now = [], [], [], []
        if len(dets):
            sc = dets[:, 4]
            tlwh = np.c_[dets[:, 0], dets[:, 1], dets[:, 2] - dets[:, 0], dets[:, 3] - dets[:, 1]]
            hi_m = sc >= self.hi
            lo_m = (sc > self.lo) & (sc < self.hi)
            d_hi = [STrack(tlwh[k], sc[k]) for k in np.where(hi_m)[0]]
            d_lo = [STrack(tlwh[k], sc[k]) for k in np.where(lo_m)[0]]
        else:
            d_hi, d_lo = [], []
        unconfirmed = [t for t in self.tracked if not t.is_activated]
        tracked = [t for t in self.tracked if t.is_activated]
        pool = joint_stracks(tracked, self.lost)
        for t in pool:                       # PREDIKSI KALMAN
            t.predict()
        # ---- Asosiasi 1: pool x deteksi high
        cost = iou_distance(pool, d_hi)
        if self.fuse:
            cost = fuse_score_fn(cost, d_hi)
        matches, u_trk, u_det = self._assign(cost, self.match_thresh)
        for it, idt in matches:
            trk, det = pool[it], d_hi[idt]
            if self.collect_diag and trk.state == TrackState.Tracked:
                pb = trk.tlbr; db = np.array([det._tlwh[0], det._tlwh[1], det._tlwh[0] + det._tlwh[2], det._tlwh[1] + det._tlwh[3]])
                lb = np.array([trk.last_tlwh[0], trk.last_tlwh[1], trk.last_tlwh[0] + trk.last_tlwh[2], trk.last_tlwh[1] + trk.last_tlwh[3]])
                cc = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
                self.diag["iou_kf"].append(float(iou_matrix_xyxy(pb[None], db[None])[0, 0]))
                self.diag["iou_static"].append(float(iou_matrix_xyxy(lb[None], db[None])[0, 0]))
                self.diag["cerr_kf"].append(float(np.linalg.norm(cc(pb) - cc(db))))
                self.diag["cerr_static"].append(float(np.linalg.norm(cc(lb) - cc(db))))
            if trk.state == TrackState.Tracked:
                trk.update(det, fid); activated.append(trk)
            else:
                trk.re_activate(det, fid); refind.append(trk)
        # ---- Asosiasi 2: track Tracked tersisa x deteksi low
        r_tracked = [pool[i] for i in u_trk if pool[i].state == TrackState.Tracked]
        cost2 = iou_distance(r_tracked, d_lo)
        matches2, u_trk2, _ = self._assign(cost2, self.second_th)
        for it, idt in matches2:
            trk, det = r_tracked[it], d_lo[idt]
            if trk.state == TrackState.Tracked:
                trk.update(det, fid); activated.append(trk)
            else:
                trk.re_activate(det, fid); refind.append(trk)
        for it in u_trk2:
            trk = r_tracked[it]
            if trk.state != TrackState.Lost:
                trk.state = TrackState.Lost; lost_now.append(trk)
        # ---- Track unconfirmed x sisa deteksi high
        d_rem = [d_hi[i] for i in u_det]
        cost3 = iou_distance(unconfirmed, d_rem)
        if self.fuse:
            cost3 = fuse_score_fn(cost3, d_rem)
        matches3, u_unc, u_det3 = self._assign(cost3, self.unconf_th)
        for it, idt in matches3:
            unconfirmed[it].update(d_rem[idt], fid); activated.append(unconfirmed[it])
        for it in u_unc:
            unconfirmed[it].state = TrackState.Removed; removed_now.append(unconfirmed[it])
        # ---- Inisialisasi track baru
        for idt in u_det3:
            trk = d_rem[idt]
            if trk.score < self.new_th:
                continue
            trk.activate(self.kf, fid, self._new_id()); activated.append(trk)
        # ---- Pembaruan state
        for t in self.lost:
            if fid - t.frame_id > self.max_time_lost:
                t.state = TrackState.Removed; removed_now.append(t)
        self.tracked = [t for t in self.tracked if t.state == TrackState.Tracked]
        self.tracked = joint_stracks(self.tracked, activated)
        self.tracked = joint_stracks(self.tracked, refind)
        self.lost = sub_stracks(self.lost, self.tracked)
        self.lost.extend(lost_now)
        self.lost = sub_stracks(self.lost, removed_now)
        self.removed.extend(removed_now)
        self.tracked, self.lost = remove_duplicate_stracks(self.tracked, self.lost)
        return [t for t in self.tracked if t.is_activated]

# --- Uji sintetis: 3 objek bergerak (2 hampir berpapasan), deteksi ber-noise & kadang skor rendah -> ID harus konsisten
def _synthetic_scene(n_frames=120, seed=1):
    rg = np.random.default_rng(seed)
    objs = [dict(p=np.array([50., 100.]), v=np.array([4., 0.]), wh=(60, 30)),
            dict(p=np.array([500., 110.]), v=np.array([-4., 0.]), wh=(60, 30)),
            dict(p=np.array([200., 300.]), v=np.array([1., -1.]), wh=(40, 20))]
    gt, dets = [], []
    for f in range(1, n_frames + 1):
        for k, o in enumerate(objs):
            o["p"] = o["p"] + o["v"]; w, h = o["wh"]
            gt.append([f, k + 1, o["p"][0], o["p"][1], w, h, 1, 1, 1])
            if rg.random() < 0.95:
                sc = 0.9 if rg.random() > 0.15 else 0.3          # 15% deteksi berskor rendah
                n = rg.normal(0, 1.0, 4)
                dets.append([f, o["p"][0] + n[0], o["p"][1] + n[1], o["p"][0] + w + n[2], o["p"][1] + h + n[3], sc])
        if rg.random() < 0.1:                                      # false positive acak berskor rendah
            x, y = rg.uniform(0, 800), rg.uniform(0, 450); dets.append([f, x, y, x + 30, y + 15, 0.2])
    return np.array(gt, float), np.array(dets, float)