//! The label model of flightdata-core and the operations of `Label`, `LabelGroup` and
//! `LabelGroups` (FCScoreFuture docs/plans/rust-engine.md, stage 1c part 2): the clipping,
//! concatenation, conversion between times and row positions, and boundary moves that
//! `flightdata.base.table.{label,labelgroup,labelgroups}` do, with their arithmetic, their order and
//! their errors, so that the results are the bits of the Python they replaced.
//!
//! A label is a name and the range `[start, stop]` where it is active, with its sublabels (groups
//! of labels nested in it); a label group is the ordered labels of one name; a table's labels are
//! the label groups (`LabelGroups`, a `&[LabelGroup]`). The name is generic: scoring reads
//! names as strings (`Arc<str>`, the default), the Python binding gives each distinct key a
//! number and keeps the Python key objects itself, so any hashable key keeps working.
//!
//! Comparisons are Python's, not `f64::max`'s: `max(a, b)` is `b` only if `b > a`, so a NaN
//! start or stop and the sign of a zero come out as they did.
//!
//! Plain Rust: no Python, threads, files or clock (rule 11).

use std::sync::Arc;

use crate::state::{Error, Res};

/// The name of a label or group as scoring has it.
pub type Name = Arc<str>;

/// A label: the range where it is active (the range is inclusive), and its sublabels.
#[derive(Clone, Debug, PartialEq)]
pub struct Label<N = Name> {
    pub name: N,
    pub start: f64,
    pub stop: f64,
    pub sub: Vec<LabelGroup<N>>,
}

/// A group of labels in order (flightdata `LabelGroup`).
#[derive(Clone, Debug, PartialEq)]
pub struct LabelGroup<N = Name> {
    pub name: N,
    pub labels: Vec<Label<N>>,
}

/// Python's `max(a, b)`: the second only if it is greater.
#[inline]
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python's `min(a, b)`: the second only if it is smaller.
#[inline]
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

impl<N> Label<N> {
    /// A label with no sublabels.
    pub fn new(name: N, start: f64, stop: f64) -> Self {
        Label { name, start, stop, sub: Vec::new() }
    }
}

impl<N: Clone> Label<N> {
    /// Label.slice(lo, hi): clipped to the range, the sublabels sliced too. Not tested for being
    /// valid: a label outside the range comes out with start > stop.
    pub fn slice(&self, lo: f64, hi: f64) -> Label<N> {
        Label {
            name: self.name.clone(),
            start: py_max(self.start, lo),
            stop: py_min(self.stop, hi),
            sub: slice_groups(&self.sub, lo, hi),
        }
    }

    /// A label with the same name and range and no sublabels.
    fn bare(&self, start: f64, stop: f64) -> Label<N> {
        Label::new(self.name.clone(), start, stop)
    }
}

impl<N: Clone> LabelGroup<N> {
    /// LabelGroup.slice(lo, hi): the labels that intersect [lo, hi], clipped to it, kept if
    /// still not empty.
    pub fn slice(&self, lo: f64, hi: f64) -> LabelGroup<N> {
        let mut labels = Vec::new();
        for l in &self.labels {
            if l.start <= hi && l.stop > lo {
                let s = l.slice(lo, hi);
                if s.start < s.stop {
                    labels.push(s);
                }
            }
        }
        LabelGroup { name: self.name.clone(), labels }
    }

    /// LabelGroup.set_boundaries(stops): the start and stop times of the labels from the stops
    /// (the start of the first label stays, a label beyond the stops keeps its stop), as bare
    /// labels: sublabels are not carried. Fewer stops than labels less one is an IndexError.
    pub fn set_boundaries(&self, stops: &[f64]) -> Res<LabelGroup<N>> {
        let mut labels = Vec::with_capacity(self.labels.len());
        for (i, l) in self.labels.iter().enumerate() {
            let start = if i > 0 {
                *stops.get(i - 1).ok_or_else(|| Error::index("index out of range"))?
            } else {
                l.start
            };
            let stop = stops.get(i).copied().unwrap_or(l.stop);
            labels.push(l.bare(start, stop));
        }
        Ok(LabelGroup { name: self.name.clone(), labels })
    }

    /// `self[index]` of a LabelGroup: the label at a position, negative from the end.
    fn at(&self, index: i64) -> Res<&Label<N>> {
        py_index(index, self.labels.len()).map(|i| &self.labels[i])
    }

    /// LabelGroup.set_boundary(key, value, min_duration): move the stop of a label (and the start
    /// of the next) to `value`, where the label keeps more than `min_duration` before and the
    /// next label more than `min_duration` after. The conditions are evaluated in Python's order
    /// (an index past the end is an IndexError where it is reached, a refused move is
    /// `REFUSED`). `index` may be negative (from the end).
    pub fn set_boundary(&self, index: i64, value: f64, min_duration: f64) -> Res<LabelGroup<N>> {
        let n = self.labels.len();
        let ok = index as f64 <= n as f64 - 1.0 - min_duration
            && self.at(index)?.start + min_duration < value
            && self.at(index + 1)?.stop - min_duration >= value;
        if !ok {
            return Err(Error::value(REFUSED));
        }
        let mut stops: Vec<f64> = self.labels.iter().map(|l| l.stop).collect();
        let at = py_index(index, n)?;
        stops[at] = value;
        self.set_boundaries(&stops)
    }
}

/// The message of a boundary move that was refused (the binding words it with the key).
pub const REFUSED: &str = "cannot set boundary";

/// A Python list index: negative from the end, an IndexError outside.
pub fn py_index(index: i64, len: usize) -> Res<usize> {
    let n = len as i64;
    let j = if index < 0 { index + n } else { index };
    if j < 0 || j >= n {
        Err(Error::index("list index out of range"))
    } else {
        Ok(j as usize)
    }
}

/// LabelGroups.slice(lo, hi): every group sliced (a group with no label left is kept).
pub fn slice_groups<N: Clone>(groups: &[LabelGroup<N>], lo: f64, hi: f64) -> Vec<LabelGroup<N>> {
    groups.iter().map(|g| g.slice(lo, hi)).collect()
}

/// Where a label of a concatenation came from, where it is a label of one table as it was: the
/// table (the position of its set), the position of the group in it, and of the label in the group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Origin {
    pub set: usize,
    pub group: usize,
    pub label: usize,
}

/// LabelGroups.concat: the groups of the tables by name in order of first appearance, and in
/// each the labels by name in order of first appearance. A label that is in one table keeps its
/// sublabels; one in several is widened to cover them all and has none.
pub fn concat_groups<N: Clone + PartialEq>(sets: &[&[LabelGroup<N>]]) -> Vec<LabelGroup<N>> {
    concat_groups_traced(sets).0
}

/// `concat_groups`, and for each label of the result its `Origin` where it is a label of one
/// table untouched (None where it was widened), so that a host that holds the labels as objects
/// can put those objects in the result instead of copies.
pub fn concat_groups_traced<N: Clone + PartialEq>(sets: &[&[LabelGroup<N>]]) -> (Vec<LabelGroup<N>>, Vec<Vec<Option<Origin>>>) {
    let mut out: Vec<LabelGroup<N>> = Vec::new();
    let mut traces: Vec<Vec<Option<Origin>>> = Vec::new();
    for (set, groups) in sets.iter().enumerate() {
        for (group, g) in groups.iter().enumerate() {
            let at = match out.iter().position(|o| o.name == g.name) {
                Some(i) => i,
                None => {
                    out.push(LabelGroup { name: g.name.clone(), labels: Vec::new() });
                    traces.push(Vec::new());
                    out.len() - 1
                }
            };
            concat_into(&mut out[at], &mut traces[at], &g.labels, |label| Origin { set, group, label });
        }
    }
    (out, traces)
}

/// LabelGroup.concat of one more group's labels. A group is mostly the same labels in the same
/// order as the one before it, so the label after the last one matched is tried first.
fn concat_into<N: Clone + PartialEq>(
    into: &mut LabelGroup<N>, trace: &mut Vec<Option<Origin>>, labels: &[Label<N>], origin: impl Fn(usize) -> Origin,
) {
    let mut hint = 0;
    for (j, l) in labels.iter().enumerate() {
        let found = match into.labels.get(hint) {
            Some(o) if o.name == l.name => Some(hint),
            _ => into.labels.iter().position(|o| o.name == l.name),
        };
        match found {
            Some(i) => {
                let o = &mut into.labels[i];
                let (start, stop) = (py_min(o.start, l.start), py_max(o.stop, l.stop));
                *o = Label::new(o.name.clone(), start, stop);
                trace[i] = None;
                hint = i + 1;
            }
            None => {
                into.labels.push(l.clone());
                trace.push(Some(origin(j)));
            }
        }
    }
}

/// LabelGroup.concat(*groups): the labels by name in order of first appearance, and where each
/// came from (the position of the group in `groups`, the label in it) if it was not widened.
pub fn concat_group<N: Clone + PartialEq>(name: N, groups: &[&LabelGroup<N>]) -> (LabelGroup<N>, Vec<Option<Origin>>) {
    let mut out = LabelGroup { name, labels: Vec::new() };
    let mut trace = Vec::new();
    for (set, g) in groups.iter().enumerate() {
        concat_into(&mut out, &mut trace, &g.labels, |label| Origin { set, group: 0, label });
    }
    (out, trace)
}

// ------------------------------------------------------------------------------ time and rows

/// Where a time is in an array: at a sample (`Exact`: the first or last one that equals it, as
/// numpy's argwhere gives it), or between two (`Frac`: the row position, interpolated).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Index {
    Exact(usize),
    Frac(f64),
}

impl Index {
    pub fn as_f64(self) -> f64 {
        match self {
            Index::Exact(i) => i as f64,
            Index::Frac(f) => f,
        }
    }
}

/// A time looked up at a row position: the sample itself (`Sample`: an element of the array, so
/// of its type), or interpolated between two samples (`Interpolated`, a float).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Sample(f64),
    Interpolated(f64),
}

impl Value {
    pub fn as_f64(self) -> f64 {
        match self {
            Value::Sample(v) | Value::Interpolated(v) => v,
        }
    }
}

/// numpy's pairwise summation of a contiguous float64 array (`np.add.reduce`).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = -0.0;
        for &x in a {
            res += x;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for (j, rj) in r.iter_mut().enumerate() {
                *rj += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// An array of times (or any monotonic values) to look values up in, with what is worked out
/// once for all the lookups (`geometry.utils.get_index`'s inputs).
pub struct Lookup<'a> {
    arr: &'a [f64],
    /// the array is increasing: `np.sign(np.diff(arr).mean()) > 0`
    increasing: bool,
    /// no NaN and never decreasing, so that a binary search finds what a scan does
    sorted: bool,
    min: f64,
    max: f64,
}

/// np.max / np.min of a non-empty array: NaN if there is one.
fn extremes(arr: &[f64]) -> (f64, f64) {
    let (mut lo, mut hi) = (arr[0], arr[0]);
    for &x in arr {
        if x.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if x < lo {
            lo = x;
        }
        if x > hi {
            hi = x;
        }
    }
    (lo, hi)
}

impl<'a> Lookup<'a> {
    pub fn new(arr: &'a [f64]) -> Self {
        let n = arr.len();
        let sorted = arr.windows(2).all(|w| w[0] <= w[1]);
        if n == 0 {
            return Lookup { arr, increasing: false, sorted, min: f64::NAN, max: f64::NAN };
        }
        if sorted && arr[0].is_finite() && arr[n - 1].is_finite() {
            // every difference is >= 0, so the mean is > 0 exactly when the last is above the first
            return Lookup { arr, increasing: arr[n - 1] > arr[0], sorted, min: arr[0], max: arr[n - 1] };
        }
        let diffs: Vec<f64> = arr.windows(2).map(|w| w[1] - w[0]).collect();
        // np.sign(mean) > 0 is mean > 0, and the mean has the sign of the sum
        let increasing = !diffs.is_empty() && pairwise_sum(&diffs) > 0.0;
        let (min, max) = extremes(arr);
        Lookup { arr, increasing, sorted, min, max }
    }

    /// `get_index(arr, value)` of `geometry.utils`, for a number: the index of the first sample
    /// that equals it (the last, `backward`), else the row position between the samples
    /// either side. ValueError outside the array's range, IndexError where it has no neighbour.
    pub fn get_index(&self, value: f64, backward: bool) -> Res<Index> {
        let arr = self.arr;
        if arr.is_empty() {
            return Err(Error::value("zero-size array to reduction operation maximum which has no identity"));
        }
        let fast = self.sorted && self.increasing;
        let exact = if fast {
            let lo = arr.partition_point(|&x| x < value);
            let hi = arr.partition_point(|&x| x <= value);
            if lo < hi {
                Some(if backward { hi - 1 } else { lo })
            } else {
                None
            }
        } else if backward {
            arr.iter().rposition(|&x| x == value)
        } else {
            arr.iter().position(|&x| x == value)
        };
        if let Some(i) = exact {
            return Ok(Index::Exact(i));
        }
        if value > self.max || value < self.min {
            return Err(Error::value(format!("Time {value} is out of bounds")));
        }
        let i0 = if fast {
            arr.partition_point(|&x| x <= value).checked_sub(1)
        } else if self.increasing {
            arr.iter().rposition(|&x| x <= value)
        } else {
            arr.iter().rposition(|&x| x >= value)
        };
        let i0 = i0.ok_or_else(|| Error::index("index -1 is out of bounds for axis 0 with size 0"))?;
        let i1 = i0 + 1;
        if i1 >= arr.len() {
            return Err(Error::index(format!("index {i1} is out of bounds for axis 0 with size {}", arr.len())));
        }
        let (t0, t1) = (arr[i0], arr[i1]);
        Ok(Index::Frac(i0 as f64 + (value - t0) / (t1 - t0)))
    }

    /// `get_value(arr, index)` of `geometry.utils`: the value at a row position, interpolated
    /// between samples (negative from the end). ValueError beyond the last sample.
    pub fn get_value(&self, index: f64) -> Res<Value> {
        let arr = self.arr;
        let n = arr.len() as f64;
        if index > n - 1.0 {
            return Err(Error::value(format!("Index {index} is out of bounds")));
        }
        let index = if index < 0.0 { n + index } else { index };
        if index.is_nan() {
            return Err(Error::value("cannot convert float NaN to integer"));
        }
        let at = |i: f64| -> Res<f64> {
            if !i.is_finite() {
                return Err(Error::value("cannot convert float infinity to integer"));
            }
            let i = i as i64;
            py_index(i, arr.len()).map(|k| arr[k]).map_err(|_| {
                Error::index(format!("index {i} is out of bounds for axis 0 with size {}", arr.len()))
            })
        };
        // Python's index % 1
        let mut frac = index % 1.0;
        if frac != 0.0 && frac < 0.0 {
            frac += 1.0;
        }
        if frac == 0.0 {
            return Ok(Value::Sample(at(index.trunc())?));
        }
        let i0 = index.trunc();
        let (v0, v1) = (at(i0)?, at(i0 + 1.0)?);
        Ok(Value::Interpolated(v0 + (v1 - v0) * frac))
    }
}

/// Label.to_iloc(t): the row positions of the start and the stop (the last sample that equals it,
/// for the stop), as the two indices. The labels' sublabels are not carried.
pub fn label_to_iloc<N>(l: &Label<N>, t: &Lookup) -> Res<(Index, Index)> {
    Ok((t.get_index(l.start, false)?, t.get_index(l.stop, true)?))
}

impl<N: Clone> Label<N> {
    /// Label.to_t(t): the times at the row positions of the start and stop.
    pub fn to_t_values(&self, t: &Lookup) -> Res<(Value, Value)> {
        Ok((t.get_value(self.start)?, t.get_value(self.stop)?))
    }

    /// Label.to_t(t) as a bare label.
    pub fn to_t(&self, t: &Lookup) -> Res<Label<N>> {
        let (a, b) = self.to_t_values(t)?;
        Ok(self.bare(a.as_f64(), b.as_f64()))
    }
}

impl<N: Clone> LabelGroup<N> {
    /// LabelGroup.to_iloc(t) as the pairs of indices, label by label.
    pub fn to_iloc(&self, t: &Lookup) -> Res<Vec<(Index, Index)>> {
        self.labels.iter().map(|l| label_to_iloc(l, t)).collect()
    }

    /// LabelGroup.to_t(t) as the pairs of times, label by label.
    pub fn to_t_values(&self, t: &Lookup) -> Res<Vec<(Value, Value)>> {
        self.labels.iter().map(|l| l.to_t_values(t)).collect()
    }

    /// LabelGroup.to_t(t): every label's start and stop from row positions to times, as bare labels.
    pub fn to_t(&self, t: &Lookup) -> Res<LabelGroup<N>> {
        Ok(LabelGroup { name: self.name.clone(), labels: self.labels.iter().map(|l| l.to_t(t)).collect::<Res<_>>()? })
    }

    /// LabelGroup.step_boundary(key, steps, t, min_len): move the stop of a label and the start
    /// of the next by `steps` samples, where both keep `min_len` samples. The labels are
    /// converted to row positions, moved, and converted back to the times of each, as bare labels
    /// (the sublabels are not carried).
    pub fn step_boundary_values(&self, index: i64, steps: f64, t: &Lookup, min_len: f64) -> Res<Vec<(Value, Value)>> {
        let ilocs = self.to_iloc(t)?;
        let n = ilocs.len();
        let mut ilg: Vec<(f64, f64)> = ilocs.iter().map(|&(a, b)| (a.as_f64(), b.as_f64())).collect();
        // iboundaries = [0] + the stops; lengths between consecutive ones
        let mut prev = 0.0;
        let lengths: Vec<f64> = ilg
            .iter()
            .map(|&(_, stop)| {
                let l = stop - prev;
                prev = stop;
                l
            })
            .collect();
        // evaluated lazily, as the Python conditions are: the next label is only looked at if the
        // first keeps its length
        let at = py_index(index, n)?;
        if !(lengths[at] + steps + 1.0 >= min_len && lengths[py_index(index + 1, n)?] - steps + 1.0 >= min_len) {
            return Err(Error::value(REFUSED));
        }
        ilg[at].1 += steps;
        if index < n as i64 - 1 {
            let k = py_index(index + 1, n)?;
            ilg[k].0 += steps;
        }
        ilg.iter().map(|&(a, b)| Ok((t.get_value(a)?, t.get_value(b)?))).collect()
    }

    /// `step_boundary_values` as bare labels.
    pub fn step_boundary(&self, index: i64, steps: f64, t: &Lookup, min_len: f64) -> Res<LabelGroup<N>> {
        let values = self.step_boundary_values(index, steps, t, min_len)?;
        let labels = self.labels.iter().zip(values).map(|(l, (a, b))| l.bare(a.as_f64(), b.as_f64())).collect();
        Ok(LabelGroup { name: self.name.clone(), labels })
    }
}
