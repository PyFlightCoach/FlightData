//! The State model of flightdata-core: a flown or template State as columns, and the slicing
//! semantics of FlightData's `Table` on it (FCScoreFuture docs/plans/rust-engine.md, stage 1b).
//!
//! `State` owns its columns; `StateView` borrows them (slices of the columns and the labels), so
//! a binding can read numpy memory without copying (rule 4) and a host without Python can build
//! a `State` itself. Every operation is a method of `StateView` and returns a new `State`; it
//! follows `flightdata.base.table.Table` (and `flightdata.State`) operation by operation, on the
//! kernels of `table.rs`, so its results are the bits of the Python it replaces:
//!
//! - time slices (`Table.__getitem__` with a slice), with the labels clipped to the slice
//!   (`slice_t`, `slice_label`, and `cut_time` for a caller that sets its own labels);
//! - row selections (`Table.iloc[...]`: a list of rows, an integer slice, or fractional
//!   positions), with the label rules of `_ILocer.int_items`;
//! - interpolation at times (`Table.interpolate`, and `Table.__getitem__` with an array);
//! - splicing (`Table.splice`) and the splice of a State with rows of itself.
//!
//! What a State holds beyond Table's time and constructs:
//!
//! - `acc`, the acceleration (body frame), is a derived column: a flightdata State computes it
//!   from its velocity and time steps when it has none, so a State read for the measures that
//!   need it carries it, and an operation keeps it only where it is still what the State would
//!   compute for the result (whole rows with unchanged time steps) and drops it otherwise.
//! - `extra`, named per-sample columns that every operation carries like a construct,
//!   interpolating linearly at new times (`Table.extra`).
//! - `labels`, the label groups: group name -> ordered labels (name, start, stop). Sublabels
//!   are not modelled yet; nothing in Rust reads them.
//!
//! Plain Rust: no Python, threads, files or clock (rule 11). The optional `py` feature adds the
//! one function that reads a Python State (`py.rs`).

use std::fmt;
use std::sync::Arc;

use geometry_kernels::{interp1, Q};

use crate::table::{self as kt, Mat, Rows};

/// A point: x, y, z.
pub type P = [f64; 3];

// ------------------------------------------------------------------------------------ errors

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The input is wrong, with the message numpy or the Python code gave (an index out of
    /// bounds, an empty selection).
    Value,
    /// The kernels do not take these inputs (no recorded row in a slice, NaN rows, times
    /// outside the table); the Python code does, and a caller may fall back to it.
    Unsupported,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub kind: Kind,
    pub msg: String,
}

pub type Res<T> = Result<T, Error>;

impl Error {
    pub fn value(msg: impl Into<String>) -> Self {
        Error { kind: Kind::Value, msg: msg.into() }
    }

    pub fn unsupported(msg: impl Into<String>) -> Self {
        Error { kind: Kind::Unsupported, msg: msg.into() }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.msg)
    }
}

impl std::error::Error for Error {}

// ------------------------------------------------------------------------------------ labels

/// A label: the range where it is active (flightdata `Label`, without sublabels).
#[derive(Clone, Debug, PartialEq)]
pub struct Label {
    pub name: Arc<str>,
    pub start: f64,
    pub stop: f64,
}

/// A group of labels in order (flightdata `LabelGroup`).
#[derive(Clone, Debug, PartialEq)]
pub struct LabelGroup {
    pub name: Arc<str>,
    pub labels: Vec<Label>,
}

impl LabelGroup {
    /// LabelGroup.slice(lo, hi): the labels that intersect [lo, hi], clipped to it, kept if
    /// still not empty.
    pub fn slice(&self, lo: f64, hi: f64) -> LabelGroup {
        let labels = self
            .labels
            .iter()
            .filter(|l| l.start <= hi && l.stop > lo)
            .map(|l| Label { name: l.name.clone(), start: l.start.max(lo), stop: l.stop.min(hi) })
            .filter(|l| l.start < l.stop)
            .collect();
        LabelGroup { name: self.name.clone(), labels }
    }
}

/// LabelGroups.slice(lo, hi): every group sliced (a group with no label left is kept).
pub fn slice_groups(groups: &[LabelGroup], lo: f64, hi: f64) -> Vec<LabelGroup> {
    groups.iter().map(|g| g.slice(lo, hi)).collect()
}

/// LabelGroups.concat: the groups of the tables by name in order of first appearance, and in
/// each the labels by name in order of first appearance, a label in several tables widened to
/// cover them all.
pub fn concat_groups(sets: &[&[LabelGroup]]) -> Vec<LabelGroup> {
    let mut out: Vec<LabelGroup> = Vec::new();
    for groups in sets {
        for g in *groups {
            let at = match out.iter().position(|o| o.name == g.name) {
                Some(i) => i,
                None => {
                    out.push(LabelGroup { name: g.name.clone(), labels: Vec::new() });
                    out.len() - 1
                }
            };
            for l in &g.labels {
                match out[at].labels.iter_mut().find(|o| o.name == l.name) {
                    Some(o) => {
                        o.start = o.start.min(l.start);
                        o.stop = o.stop.max(l.stop);
                    }
                    None => out[at].labels.push(l.clone()),
                }
            }
        }
    }
    out
}

// ------------------------------------------------------------------------------------ extra

/// An extra column: named values, one row of `width` per sample (row-major). `vector`: the
/// column was a 1-D array (width 1), not an (n, 1) matrix, so that a binding gives back the
/// shape it was given.
#[derive(Clone, Debug, PartialEq)]
pub struct Extra {
    pub name: Arc<str>,
    pub width: usize,
    pub vector: bool,
    pub data: Vec<f64>,
}

/// An extra column of a view.
#[derive(Clone, Copy, Debug)]
pub struct ExtraView<'a> {
    pub name: &'a str,
    pub width: usize,
    pub vector: bool,
    pub data: &'a [f64],
}

// ------------------------------------------------------------------------------------ State

/// An owned State: time (`t`, `dt`), the constructs, and the labels (see the module docs).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct State {
    pub t: Vec<f64>,
    pub dt: Vec<f64>,
    pub pos: Vec<P>,
    pub att: Vec<Q>,
    pub vel: Vec<P>,
    pub rvel: Vec<P>,
    pub acc: Option<Vec<P>>,
    pub extra: Vec<Extra>,
    pub labels: Vec<LabelGroup>,
}

/// A borrowed State: the same fields as slices. A binding builds one over the memory of the
/// Python State, `State::view` over an owned one.
#[derive(Clone, Debug)]
pub struct StateView<'a> {
    pub t: &'a [f64],
    pub dt: &'a [f64],
    pub pos: &'a [P],
    pub att: &'a [Q],
    pub vel: &'a [P],
    pub rvel: &'a [P],
    pub acc: Option<&'a [P]>,
    pub extra: Vec<ExtraView<'a>>,
    pub labels: &'a [LabelGroup],
}

impl State {
    pub fn view(&self) -> StateView<'_> {
        StateView {
            t: &self.t,
            dt: &self.dt,
            pos: &self.pos,
            att: &self.att,
            vel: &self.vel,
            rvel: &self.rvel,
            acc: self.acc.as_deref(),
            extra: self
                .extra
                .iter()
                .map(|e| ExtraView { name: &e.name, width: e.width, vector: e.vector, data: &e.data })
                .collect(),
            labels: &self.labels,
        }
    }

    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// Table.splice(parts): the rows of the States sorted by time, a repeated time keeping the
    /// first State's row, dt recalculated, the labels concatenated and clipped to the spliced
    /// rows, the extra columns every State has carried with the rows. Unsupported where a
    /// construct has a NaN row (the State would drop or recompute it) or the widths of an extra
    /// column differ.
    pub fn splice(parts: &[StateView]) -> Res<State> {
        let unsupported = || Error::unsupported("unsupported: splice");
        let blocks: Vec<Vec<Option<Block>>> = parts.iter().map(|p| p.blocks().0).collect();
        let cons: Vec<Vec<Option<Block>>> = (0..5).map(|c| blocks.iter().map(|b| b[c]).collect()).collect();
        let r = kt::splice(&cons).ok_or_else(unsupported)?;
        let sets: Vec<&[LabelGroup]> = parts.iter().map(|p| p.labels).collect();
        let labels = slice_groups(&concat_groups(&sets), r.label_start, r.label_stop);
        let mut state = assemble(r.cons, &[], labels)?;
        // the extra columns every part has, in the first part's order (Table._common_extra)
        let mut starts = Vec::with_capacity(parts.len());
        let mut total = 0;
        for p in parts {
            starts.push(total);
            total += p.len();
        }
        for e in parts.first().map_or(&[][..], |p| &p.extra[..]) {
            let others: Vec<&ExtraView> = parts[1..].iter().filter_map(|p| p.extra.iter().find(|x| x.name == e.name)).collect();
            if others.len() + 1 != parts.len() {
                continue;
            }
            if others.iter().any(|x| x.width != e.width) {
                return Err(unsupported());
            }
            let columns: Vec<&ExtraView> = std::iter::once(e).chain(others).collect();
            let mut data = Vec::with_capacity(r.keep.len() * e.width);
            for &k in &r.keep {
                let k = k as usize;
                let s = starts.partition_point(|&x| x <= k) - 1;
                let row = k - starts[s];
                data.extend_from_slice(&columns[s].data[row * e.width..(row + 1) * e.width]);
            }
            state.extra.push(Extra { name: Arc::from(e.name), width: e.width, vector: e.vector, data });
        }
        Ok(state)
    }
}

/// Table.__getitem__ with a time slice, before the labels are set: the State of the slice (no
/// labels) and the range [lo, hi] of its times as `slice_time` has them, which clips the labels.
pub struct Cut {
    pub state: State,
    pub lo: f64,
    pub hi: f64,
}

/// What `Table.iloc[...]` takes: rows (negative from the end), or a slice of positions that may
/// be fractional (None for an open end).
#[derive(Clone, Debug)]
pub enum Iloc {
    Rows(Vec<i64>),
    Slice(Option<f64>, Option<f64>),
}

/// The rows of one construct as the kernels read them, without copying.
#[derive(Clone, Copy)]
enum Block<'a> {
    /// (n, 2): t and dt
    Time(&'a [f64], &'a [f64]),
    /// row-major, `cols` per row
    Flat(&'a [f64], usize),
}

impl Rows for Block<'_> {
    fn nrows(&self) -> usize {
        match *self {
            Block::Time(t, _) => t.len(),
            Block::Flat(d, c) => d.len().checked_div(c).unwrap_or(0),
        }
    }

    fn ncols(&self) -> usize {
        match *self {
            Block::Time(..) => 2,
            Block::Flat(_, c) => c,
        }
    }

    #[inline(always)]
    fn at(&self, r: usize, c: usize) -> f64 {
        match *self {
            Block::Time(t, dt) => {
                if c == 0 {
                    t[r]
                } else {
                    dt[r]
                }
            }
            Block::Flat(d, cols) => d[r * cols + c],
        }
    }
}

/// How each construct is interpolated (table.rs): time, then points and quaternions. The extra
/// columns are linear.
const KINDS: [u8; 5] = [0, 1, 2, 1, 1];

fn points(m: &Mat) -> Vec<P> {
    m.data.as_chunks::<3>().0.to_vec()
}

fn quats(m: &Mat) -> Vec<Q> {
    m.data.as_chunks::<4>().0.to_vec()
}

/// A State from the constructs the kernels return (time, pos, att, vel, rvel, then one for each
/// extra column of `extra`), and the labels it is given. A construct the kernels dropped for NaN
/// rows cannot be rebuilt here: the Python State would compute it, which is unsupported.
fn assemble(cons: Vec<Option<Mat>>, extra: &[ExtraView], labels: Vec<LabelGroup>) -> Res<State> {
    let mut c = cons.into_iter();
    let tm = c.next().flatten().ok_or_else(|| Error::value("time"))?;
    let mut con = |what: &str| c.next().flatten().ok_or_else(|| Error::unsupported(format!("unsupported: {what} has nan")));
    let (pos, att, vel, rvel) = (con("pos")?, con("att")?, con("vel")?, con("rvel")?);
    let n = tm.nrows();
    let extra = extra
        .iter()
        .map(|e| {
            let m = con(e.name)?;
            Ok(Extra { name: Arc::from(e.name), width: e.width, vector: e.vector, data: m.data })
        })
        .collect::<Res<Vec<Extra>>>()?;
    Ok(State {
        t: (0..n).map(|i| tm.at(i, 0)).collect(),
        dt: (0..n).map(|i| tm.at(i, 1)).collect(),
        pos: points(&pos),
        att: quats(&att),
        vel: points(&vel),
        rvel: points(&rvel),
        acc: None,
        extra,
        labels,
    })
}

impl<'a> StateView<'a> {
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// The labels of a group, none if the State has no such group.
    pub fn group(&self, name: &str) -> &'a [Label] {
        let labels: &'a [LabelGroup] = self.labels;
        labels.iter().find(|g| &*g.name == name).map_or(&[][..], |g| &g.labels[..])
    }

    /// A copy of the view as an owned State.
    pub fn to_state(&self) -> State {
        State {
            t: self.t.to_vec(),
            dt: self.dt.to_vec(),
            pos: self.pos.to_vec(),
            att: self.att.to_vec(),
            vel: self.vel.to_vec(),
            rvel: self.rvel.to_vec(),
            acc: self.acc.map(<[P]>::to_vec),
            extra: self.extra_state(),
            labels: self.labels.to_vec(),
        }
    }

    /// The extra columns, copied.
    fn extra_state(&self) -> Vec<Extra> {
        self.extra
            .iter()
            .map(|e| Extra { name: Arc::from(e.name), width: e.width, vector: e.vector, data: e.data.to_vec() })
            .collect()
    }

    /// Whether time or a construct holds a NaN (the acceleration and extra columns are not
    /// looked at: Table.splice drops a construct with a NaN row, and these do not decide it).
    pub fn has_nan(&self) -> bool {
        self.t.iter().chain(self.dt).any(|x| x.is_nan())
            || self.pos.iter().chain(self.vel).chain(self.rvel).any(|p| p.iter().any(|x| x.is_nan()))
            || self.att.iter().any(|q| q.iter().any(|x| x.is_nan()))
    }

    /// The rows of the constructs and extra columns as the kernels read them, and the way each
    /// is interpolated.
    fn blocks(&self) -> (Vec<Option<Block<'a>>>, Vec<u8>) {
        let (t, dt, pos, att, vel, rvel) = (self.t, self.dt, self.pos, self.att, self.vel, self.rvel);
        let mut blocks: Vec<Option<Block<'a>>> = Vec::with_capacity(5 + self.extra.len());
        blocks.push(Some(Block::Time(t, dt)));
        blocks.push(Some(Block::Flat(pos.as_flattened(), 3)));
        blocks.push(Some(Block::Flat(att.as_flattened(), 4)));
        blocks.push(Some(Block::Flat(vel.as_flattened(), 3)));
        blocks.push(Some(Block::Flat(rvel.as_flattened(), 3)));
        let mut kinds = KINDS.to_vec();
        for e in &self.extra {
            blocks.push(Some(Block::Flat(e.data, e.width)));
            kinds.push(1);
        }
        (blocks, kinds)
    }

    // -------------------------------------------------------------------------- time slices

    /// self[start:stop], a time slice, with no labels: the State of the slice (the recorded rows
    /// in it and the interpolated ends, `table::slice_time`) and the range of its times.
    pub fn cut_time(&self, start: f64, stop: f64) -> Res<Cut> {
        let (blocks, kinds) = self.blocks();
        let r = kt::slice_time(self.t, &blocks, &kinds, start, stop)
            .ok_or_else(|| Error::unsupported(format!("unsupported: time slice {start} to {stop}")))?;
        let (lo, hi) = (r.lo, r.hi);
        Ok(Cut { state: assemble(r.cons, &self.extra, Vec::new())?, lo, hi })
    }

    /// self[start:stop], a time slice, with the labels clipped to it (`LabelGroups.slice`).
    pub fn slice_t(&self, start: f64, stop: f64) -> Res<State> {
        let cut = self.cut_time(start, stop)?;
        let mut state = cut.state;
        state.labels = slice_groups(self.labels, cut.lo, cut.hi);
        Ok(state)
    }

    /// self.<group>[index]: the time slice of a label (Slicer.extract). Unsupported where the
    /// group has no such label.
    pub fn slice_label(&self, group: &str, index: usize) -> Res<State> {
        match self.group(group).get(index) {
            Some(l) => self.slice_t(l.start, l.stop),
            None => Err(Error::unsupported(format!("unsupported: no {group} label"))),
        }
    }

    // -------------------------------------------------------------------------- iloc

    /// Python indexing of a row (negative from the end).
    fn wrap(&self, i: i64) -> Res<usize> {
        let n = self.len() as i64;
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            Err(Error::value(format!("index {i} is out of bounds for axis 0 with size {n}")))
        } else {
            Ok(j as usize)
        }
    }

    /// The rows idx, the labels given and no acceleration: what _ILocer.int_items builds.
    fn rows(&self, idx: &[usize], labels: Vec<LabelGroup>) -> State {
        State {
            t: idx.iter().map(|&i| self.t[i]).collect(),
            dt: idx.iter().map(|&i| self.dt[i]).collect(),
            pos: idx.iter().map(|&i| self.pos[i]).collect(),
            att: idx.iter().map(|&i| self.att[i]).collect(),
            vel: idx.iter().map(|&i| self.vel[i]).collect(),
            rvel: idx.iter().map(|&i| self.rvel[i]).collect(),
            acc: None,
            extra: self
                .extra
                .iter()
                .map(|e| Extra {
                    name: Arc::from(e.name),
                    width: e.width,
                    vector: e.vector,
                    data: idx.iter().flat_map(|&i| e.data[i * e.width..(i + 1) * e.width].iter().copied()).collect(),
                })
                .collect(),
            labels,
        }
    }

    /// _ILocer.int_items for a list of rows: the rows, labels sliced to
    /// [t[min], t[max + 1 - 1] + dt[...]] with Python's negative indexing (a quirk kept).
    pub fn iloc_list(&self, raw: &[i64]) -> Res<State> {
        let idx = raw.iter().map(|&i| self.wrap(i)).collect::<Res<Vec<usize>>>()?;
        let start = *raw.iter().min().ok_or_else(|| Error::value("empty selection"))?;
        let stop = *raw.iter().max().unwrap() + 1;
        let (a, b) = (self.wrap(start)?, self.wrap(stop - 1)?);
        let labels = slice_groups(self.labels, self.t[a], self.t[b] + self.dt[b]);
        Ok(self.rows(&idx, labels))
    }

    /// _ILocer.int_items for an integer slice: the stop is kept (stop + 1), unless it is 0 or
    /// None (then to the end).
    pub fn iloc_slice(&self, start: Option<i64>, stop: Option<i64>) -> Res<State> {
        let n = self.len() as i64;
        let stop = match stop {
            Some(s) if s != 0 => Some(s + 1),
            _ => None,
        };
        let norm = |v: i64| -> i64 {
            if v < 0 {
                (v + n).max(0)
            } else {
                v.min(n)
            }
        };
        let a = norm(start.unwrap_or(0));
        let b = norm(stop.unwrap_or(n));
        let idx: Vec<usize> = (a..b.max(a)).map(|i| i as usize).collect();
        // labels: t[start] and t[stop - 1] + dt[stop - 1], start and stop as given (or 0, len)
        let ls = start.unwrap_or(0);
        let le = stop.unwrap_or(n);
        let (la, lb) = (self.wrap(ls)?, self.wrap(le - 1)?);
        let labels = slice_groups(self.labels, self.t[la], self.t[lb] + self.dt[lb]);
        Ok(self.rows(&idx, labels))
    }

    /// Time.get_value: np.interp of the row index (negative from the end) into t, nan outside.
    pub fn time_at(&self, index: f64) -> f64 {
        let n = self.len();
        let index = if index < 0.0 { n as f64 + index } else { index };
        if index < 0.0 || index > (n - 1) as f64 || index.is_nan() {
            return f64::NAN;
        }
        let xp: Vec<f64> = (0..n).map(|i| i as f64).collect();
        interp1(index, &xp, |k| self.t[k])
    }

    /// Table.iloc[selection].
    pub fn iloc(&self, sel: &Iloc) -> Res<State> {
        match sel {
            Iloc::Rows(v) => self.iloc_list(v),
            Iloc::Slice(a, b) => {
                let whole = |x: &Option<f64>| x.is_none_or(|v| v.fract() == 0.0);
                if whole(a) && whole(b) {
                    self.iloc_slice(a.map(|v| v as i64), b.map(|v| v as i64))
                } else {
                    let ta = a.map(|v| self.time_at(v)).unwrap_or(self.t[0]);
                    let tb = b.map(|v| self.time_at(v)).unwrap_or(self.t[self.len() - 1]);
                    self.slice_t(ta, tb)
                }
            }
        }
    }

    /// Table.iloc[positions] for a list of positions: whole rows, or, where any is fractional,
    /// the rows at those positions (`at_times` at their times).
    pub fn iloc_at(&self, positions: &[f64]) -> Res<State> {
        if positions.iter().all(|v| v.fract() == 0.0) {
            return self.iloc_list(&positions.iter().map(|&v| v as i64).collect::<Vec<i64>>());
        }
        let times: Vec<f64> = positions.iter().map(|&v| self.time_at(v)).collect();
        self.at_times(&times)
    }

    // -------------------------------------------------------------------------- interpolation

    /// Table.interpolate(times): every construct at the times (inside the table's range), the
    /// labels unchanged.
    pub fn interpolate(&self, times: &[f64]) -> Res<State> {
        let (blocks, kinds) = self.blocks();
        let r = kt::interpolate(self.t, &blocks, &kinds, times)
            .ok_or_else(|| Error::unsupported("unsupported: interpolation outside the table"))?;
        assemble(r, &self.extra, self.labels.to_vec())
    }

    /// Table.__getitem__ with an array of times: `interpolate`, the labels sliced to the first
    /// and last time.
    pub fn at_times(&self, times: &[f64]) -> Res<State> {
        let mut state = self.interpolate(times)?;
        let (lo, hi) = times.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
        state.labels = slice_groups(self.labels, lo, hi);
        Ok(state)
    }

    // -------------------------------------------------------------------------- splice

    /// State.splice([self, self.iloc[rows]]) for whole rows of self (no NaN): self with dt
    /// recalculated and the labels clipped to [t0, t_last + dt_last]. The acceleration is a
    /// function of the rows and dt, so it is kept where dt is unchanged (a window cut from a
    /// State has its dt recalculated already) and dropped where it is not.
    pub fn splice_own_rows(&self) -> Res<State> {
        let n = self.len();
        if n == 0 {
            return Err(Error::value("no rows to splice"));
        }
        let label_stop = self.t[n - 1] + self.dt[n - 1];
        let labels = slice_groups(self.labels, self.t[0], label_stop);
        let dt: Vec<f64> = (0..n).map(|i| if i + 1 < n { self.t[i + 1] - self.t[i] } else { 0.0 }).collect();
        let acc = if dt == self.dt { self.acc.map(<[P]>::to_vec) } else { None };
        Ok(State {
            t: self.t.to_vec(),
            dt,
            pos: self.pos.to_vec(),
            att: self.att.to_vec(),
            vel: self.vel.to_vec(),
            rvel: self.rvel.to_vec(),
            acc,
            extra: self.extra_state(),
            labels,
        })
    }
}
