//! The cores of FlightData's Table kernels (Table.splice, time slices and interpolation), on any
//! row access, so flightdata's extension (numpy views) and ScoringCore (its own windows) run the
//! same code. Outputs are row-major Vec<f64> with their widths. The row maths (np.interp, slerp)
//! is geometry-kernels'.

use geometry_kernels::{interp1, qrow_of, slerp_rows, Q};

/// Read access to a 2-D float array.
pub trait Rows {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn at(&self, r: usize, c: usize) -> f64;
}

/// A row-major matrix.
#[derive(Clone, Debug)]
pub struct Mat {
    pub data: Vec<f64>,
    pub cols: usize,
}

impl Mat {
    pub fn new(data: Vec<f64>, cols: usize) -> Self {
        Mat { data, cols }
    }
    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }
}

impl Rows for Mat {
    fn nrows(&self) -> usize {
        if self.cols == 0 { 0 } else { self.data.len() / self.cols }
    }
    fn ncols(&self) -> usize {
        self.cols
    }
    #[inline(always)]
    fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }
}

/// One row of SlerpFunction(index, q)(t) for t inside the index range.
pub fn slerp_one<R: Rows>(iv: &[f64], qv: &R, t: f64) -> Q {
    let right = iv.partition_point(|&x| x <= t);
    let left = iv.partition_point(|&x| x < t);
    let (start, stop) = (right - 1, left);
    if start == stop {
        return qrow_of(|c| qv.at(start, c));
    }
    slerp_rows(qrow_of(|c| qv.at(start, c)), qrow_of(|c| qv.at(stop, c)), (t - iv[start]) / (iv[stop] - iv[start]))
}

/// The rows and times of `Table._slice_t`: the recorded rows `istart..=istop` that lie in
/// [start, stop] (none where `istop < istart`), the interpolated start (`head`) and stop (`tail`)
/// where they fall between samples inside the table, and the times of the slice (`ts`).
pub struct Window {
    pub istart: usize,
    /// the last recorded row in the slice, -1 where there is none before it
    pub istop: isize,
    pub head: bool,
    pub tail: bool,
    pub ts: Vec<f64>,
}

impl Window {
    /// Whether the slice has a recorded row.
    pub fn has_rows(&self, n: usize) -> bool {
        self.istop >= 0 && self.istart as isize <= self.istop && self.istart < n
    }
}

/// The time the Time construct (linterp_recalculate_dt) gives at x.
fn tinterp(tv: &[f64], x: f64) -> f64 {
    interp1(x, tv, |k| tv[k])
}

/// Table._slice_t: the window of the time slice start:stop on the sorted times tv (not empty).
pub fn slice_window(tv: &[f64], start: f64, stop: f64) -> Window {
    let n = tv.len();
    // np.searchsorted, which sorts a NaN after every time: a NaN start is after the last row and a
    // NaN stop includes the last
    let istart = tv.partition_point(|&x| x < start || start.is_nan());
    let istop = tv.partition_point(|&x| x <= stop || stop.is_nan()) as isize - 1;
    let (t0, tl) = (tv[0], tv[n - 1]);
    let head = start >= t0 && start <= tl && tv[istart] != start;
    let tail = stop >= t0 && stop <= tl && tv[istop as usize] != stop;
    let mut ts = Vec::with_capacity((istop - istart as isize).max(0) as usize + 3);
    if head {
        ts.push(tinterp(tv, start));
    }
    if istop >= 0 && istart as isize <= istop {
        ts.extend_from_slice(&tv[istart..=istop as usize]);
    }
    if tail {
        ts.push(tinterp(tv, stop));
    }
    Window { istart, istop, head, tail, ts }
}

/// What Table.__getitem__ gives for a time slice.
pub struct Sliced {
    pub cons: Vec<Option<Mat>>,
    pub istart: usize,
    pub istop: usize,
    pub head: bool,
    pub tail: bool,
    pub first: f64,
    pub last: f64,
    pub lo: f64,
    pub hi: f64,
}

/// Table.__getitem__ for a time slice: the times of _slice_t, then every construct with its
/// recorded rows copied and the end rows interpolated (`_row_slice`).
/// kinds[c]: 0 time (linterp_recalculate_dt), 1 linear (linterp), 2 slerp.
///
/// Where the slice has no recorded row Table interpolates every construct at the interpolated
/// start and stop (`gap`), and the strict form (which ScoringCore uses) is None. None also where
/// the slice has no time at all, a construct does not fit its kind, or (strict) the slice starts
/// before t = 0, which Table did not slice by rows.
pub fn slice_time<R: Rows>(
    tv: &[f64],
    cons: &[Option<R>],
    kinds: &[u8],
    start: f64,
    stop: f64,
    gap: bool,
) -> Option<Sliced> {
    let n = tv.len();
    if n == 0 || kinds.len() != cons.len() {
        return None;
    }
    let window = slice_window(tv, start, stop);
    let rows = window.has_rows(n);
    let Window { istart, istop, head, tail, ts } = window;
    if ts.is_empty() {
        return None;
    }
    let (lo, hi) = ts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
    let m = ts.len();
    if !rows {
        if !gap {
            return None;
        }
        // no recorded row: every construct at the interpolated ends, as Table.interpolate
        let out = interpolate(tv, cons, kinds, &ts)?;
        return Some(Sliced { cons: out, istart: 0, istop: 0, head, tail, first: ts[0], last: ts[m - 1], lo, hi });
    }
    if !gap && ts[0] < 0.0 {
        return None;
    }
    let istop = istop as usize;
    let tinterp = |x: f64| tinterp(tv, x);

    let mut out = Vec::with_capacity(cons.len());
    for (c, con) in cons.iter().enumerate() {
        let Some(d) = con else {
            out.push(None);
            continue;
        };
        if d.nrows() != n {
            return None;
        }
        let w = d.ncols();
        let mut o = vec![0.0; m * w];
        match kinds[c] {
            0 => {
                // time interpolated at the slice times, dt recalculated
                if w != 2 {
                    return None;
                }
                for i in 0..m {
                    o[i * 2] = tinterp(ts[i]);
                }
                for i in 0..m {
                    o[i * 2 + 1] = if i + 1 < m { o[(i + 1) * 2] - o[i * 2] } else { 0.0 };
                }
            }
            1 | 2 => {
                if kinds[c] == 2 && w != 4 {
                    return None;
                }
                let mut row = 0;
                let put_interp = |o: &mut [f64], row: usize, x: f64| {
                    if kinds[c] == 1 {
                        for j in 0..w {
                            o[row * w + j] = interp1(x, tv, |k| d.at(k, j));
                        }
                    } else {
                        let q = slerp_one(tv, d, x);
                        o[row * 4..row * 4 + 4].copy_from_slice(&q);
                    }
                };
                if head {
                    put_interp(&mut o, row, ts[0]);
                    row += 1;
                }
                for r in istart..=istop {
                    for j in 0..w {
                        o[row * w + j] = d.at(r, j);
                    }
                    row += 1;
                }
                if tail {
                    put_interp(&mut o, row, ts[m - 1]);
                }
            }
            _ => return None,
        }
        out.push(Some(Mat::new(o, w)));
    }
    Some(Sliced { cons: out, istart, istop, head, tail, first: ts[0], last: ts[m - 1], lo, hi })
}

/// Table.interpolate(x) for every construct at once, where x lies inside the table's time
/// range. None otherwise, or where a construct does not fit its kind. kinds as for slice_time.
pub fn interpolate<R: Rows>(tv: &[f64], cons: &[Option<R>], kinds: &[u8], xv: &[f64]) -> Option<Vec<Option<Mat>>> {
    let n = tv.len();
    if n == 0 || kinds.len() != cons.len() {
        return None;
    }
    let (t0, tl) = (tv[0], tv[n - 1]);
    if xv.iter().any(|&v| !(v >= t0 && v <= tl)) {
        return None;
    }
    let m = xv.len();
    let mut out = Vec::with_capacity(cons.len());
    for (c, con) in cons.iter().enumerate() {
        let Some(d) = con else {
            out.push(None);
            continue;
        };
        let w = d.ncols();
        if d.nrows() != n || (kinds[c] == 0 && w != 2) || (kinds[c] == 2 && w != 4) || kinds[c] > 2 {
            return None;
        }
        let mut o = vec![0.0; m * w];
        for i in 0..m {
            let xi = xv[i];
            match kinds[c] {
                0 => o[i * 2] = interp1(xi, tv, |k| d.at(k, 0)),
                1 => {
                    for j in 0..w {
                        o[i * w + j] = interp1(xi, tv, |k| d.at(k, j));
                    }
                }
                _ => {
                    let q = slerp_one(tv, d, xi);
                    o[i * 4..i * 4 + 4].copy_from_slice(&q);
                }
            }
        }
        if kinds[c] == 0 {
            for i in 0..m {
                o[i * 2 + 1] = if i + 1 < m { o[(i + 1) * 2] - o[i * 2] } else { 0.0 };
            }
        }
        out.push(Some(Mat::new(o, w)));
    }
    Some(out)
}

/// What Table.splice gives, without the labels and extra columns.
pub struct Spliced {
    /// the spliced data of each construct, or None where any row is NaN or missing
    pub cons: Vec<Option<Mat>>,
    /// the kept rows in the concatenation of the tables
    pub keep: Vec<i64>,
    pub label_start: f64,
    pub label_stop: f64,
}

/// Table.splice: cons[c][s] is construct c of table s (construct 0 is time, columns t and dt)
/// or None. Rows of all tables are sorted by t (stably, so at a repeated time the first table's
/// row is kept) and repeated times dropped; dt is recalculated. None if the widths of a
/// construct differ between tables, time is missing or has not 2 columns, or there are no rows.
pub fn splice<R: Rows>(cons: &[Vec<Option<R>>]) -> Option<Spliced> {
    let mut widths = Vec::with_capacity(cons.len());
    for con in cons {
        let mut w: Option<usize> = None;
        for v in con.iter().flatten() {
            if w.is_some_and(|w| w != v.ncols()) {
                return None;
            }
            w = Some(v.ncols());
        }
        widths.push(w);
    }
    let times = cons.first()?;
    if times.iter().any(|t| t.is_none()) || widths[0] != Some(2) {
        return None;
    }
    let lens: Vec<usize> = times.iter().map(|t| t.as_ref().unwrap().nrows()).collect();
    let n: usize = lens.iter().sum();
    if n == 0 {
        return None;
    }
    // (table, row) of each row of the concatenation, and its time
    let mut src = Vec::with_capacity(n);
    let mut tv = Vec::with_capacity(n);
    for (s, t) in times.iter().enumerate() {
        let t = t.as_ref().unwrap();
        for r in 0..t.nrows() {
            src.push((s, r));
            tv.push(t.at(r, 0));
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| tv[a].total_cmp(&tv[b]));
    // the first row at each time (np.unique return_index on the sorted times)
    let mut rows: Vec<usize> = Vec::with_capacity(n);
    for k in 0..n {
        if k == 0 || tv[order[k]] != tv[order[k - 1]] {
            rows.push(k);
        }
    }
    let first = order[rows[0]];
    let last = order[*rows.last().unwrap()];
    let dt_last = {
        let (s, r) = src[last];
        times[s].as_ref().unwrap().at(r, 1)
    };
    let (label_start, label_stop) = (tv[first], tv[last] + dt_last);

    let keep: Vec<i64> = rows.iter().map(|&k| order[k] as i64).collect();
    let nk = keep.len();
    let mut out = Vec::with_capacity(cons.len());
    for (c, vs) in cons.iter().enumerate() {
        let Some(w) = widths[c] else {
            out.push(None);
            continue;
        };
        // NaN or missing anywhere in the construct (all rows, as Table.splice checks)
        let missing = vs.iter().any(|v| match v {
            None => true,
            Some(v) => (0..v.nrows()).any(|r| (0..v.ncols()).any(|j| v.at(r, j).is_nan())),
        });
        if missing {
            out.push(None);
            continue;
        }
        let mut o = vec![0.0; nk * w];
        for (i, &k) in keep.iter().enumerate() {
            let (s, r) = src[k as usize];
            let v = vs[s].as_ref().unwrap();
            for j in 0..w {
                o[i * w + j] = v.at(r, j);
            }
        }
        if c == 0 {
            for i in 0..nk {
                o[i * 2 + 1] = if i + 1 < nk { o[(i + 1) * 2] - o[i * 2] } else { 0.0 };
            }
        }
        out.push(Some(Mat::new(o, w)));
    }
    Some(Spliced { cons: out, keep, label_start, label_stop })
}
