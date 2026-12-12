//! The State model of flightdata-core: a flown or template State as columns, and the slicing
//! semantics of FlightData's `Table` on it (FCScoreFuture docs/plans/rust-engine.md, stages 1b
//! and 1c).
//!
//! `State` owns its columns; `StateView` borrows them (slices of the columns and the labels), so
//! a binding can read numpy memory without copying (rule 4) and a host without Python can build
//! a `State` itself. A State is a table of four constructs (`pos`, `att`, `vel`, `rvel`): every
//! operation of `StateView` is the operation of `tab::TabView` (the one implementation of
//! Table's slicing semantics, which FlightData's Python `Table` calls through `flightdata._rs`)
//! on those, so its results are the bits of the Python it replaces:
//!
//! - time slices (`Table.__getitem__` with a slice), with the labels clipped to the slice
//!   (`slice_t`, `slice_label`, and `cut_time` for a caller that sets its own labels); a slice
//!   with no recorded row is unsupported here (a Table interpolates at its ends instead);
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

use geometry_kernels::Q;

use crate::table::Mat;
use crate::tab::{ConView, Tab, TabView, LINEAR, SLERP};

/// A point: x, y, z.
pub type P = [f64; 3];

// ------------------------------------------------------------------------------------ errors

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The input is wrong, with the message numpy or the Python code gave (an index out of
    /// bounds, an empty selection).
    Value,
    /// A row index outside the table (numpy's IndexError).
    Index,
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

    pub fn index(msg: impl Into<String>) -> Self {
        Error { kind: Kind::Index, msg: msg.into() }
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
    /// rows, the extra columns every State has carried with the rows (`TabView::splice`).
    /// Unsupported where a construct has a NaN row (the State would drop or recompute it) or the
    /// widths of an extra column differ.
    pub fn splice(parts: &[StateView]) -> Res<State> {
        let tabs: Vec<TabView> = parts.iter().map(StateView::tab).collect();
        state_of(TabView::splice(&tabs)?)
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

fn points(m: &Mat) -> Vec<P> {
    m.data.as_chunks::<3>().0.to_vec()
}

fn quats(m: &Mat) -> Vec<Q> {
    m.data.as_chunks::<4>().0.to_vec()
}

/// A State from a table of its four constructs. A construct the operation dropped (or the table
/// never had) cannot be rebuilt here: the Python State would compute it, which is unsupported.
fn state_of(tab: Tab) -> Res<State> {
    let mut cons = tab.cons.into_iter();
    let mut con = |what: &str| cons.next().flatten().ok_or_else(|| Error::unsupported(format!("unsupported: {what} has nan")));
    let (pos, att, vel, rvel) = (con("pos")?, con("att")?, con("vel")?, con("rvel")?);
    Ok(State {
        t: tab.t,
        dt: tab.dt,
        pos: points(&pos),
        att: quats(&att),
        vel: points(&vel),
        rvel: points(&rvel),
        acc: None,
        extra: tab.extra,
        labels: tab.labels,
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

    /// The State as a table of its four constructs, for the operations of `tab.rs`.
    pub fn tab(&self) -> TabView<'a> {
        let con = |kind, width, rows: &'a [f64]| ConView { kind, width, data: Some(rows) };
        TabView {
            t: self.t,
            dt: self.dt,
            cons: vec![
                con(LINEAR, 3, self.pos.as_flattened()),
                con(SLERP, 4, self.att.as_flattened()),
                con(LINEAR, 3, self.vel.as_flattened()),
                con(LINEAR, 3, self.rvel.as_flattened()),
            ],
            extra: self.extra.clone(),
            labels: self.labels,
        }
    }

    // -------------------------------------------------------------------------- time slices

    /// self[start:stop], a time slice, with no labels: the State of the slice (the recorded rows
    /// in it and the interpolated ends, `table::slice_time`) and the range of its times. A slice
    /// with no recorded row is unsupported.
    pub fn cut_time(&self, start: f64, stop: f64) -> Res<Cut> {
        let cut = self.tab().cut_time(start, stop, false)?;
        Ok(Cut { state: state_of(cut.tab)?, lo: cut.lo, hi: cut.hi })
    }

    /// self[start:stop], a time slice, with the labels clipped to it (`LabelGroups.slice`).
    pub fn slice_t(&self, start: f64, stop: f64) -> Res<State> {
        state_of(self.tab().slice_t(start, stop, false)?)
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

    /// _ILocer.int_items for a list of rows (see `TabView::iloc_list`).
    pub fn iloc_list(&self, raw: &[i64]) -> Res<State> {
        state_of(self.tab().iloc_list(raw)?)
    }

    /// _ILocer.int_items for an integer slice (see `TabView::iloc_slice`).
    pub fn iloc_slice(&self, start: Option<i64>, stop: Option<i64>) -> Res<State> {
        state_of(self.tab().iloc_slice(start, stop)?)
    }

    /// Time.get_value: np.interp of the row index (negative from the end) into t, nan outside.
    pub fn time_at(&self, index: f64) -> f64 {
        self.tab().time_at(index)
    }

    /// Table.iloc[selection].
    pub fn iloc(&self, sel: &Iloc) -> Res<State> {
        state_of(self.tab().iloc(sel, false)?)
    }

    /// Table.iloc[positions] for a list of positions: whole rows, or, where any is fractional,
    /// the rows at those positions (`at_times` at their times).
    pub fn iloc_at(&self, positions: &[f64]) -> Res<State> {
        state_of(self.tab().iloc_at(positions)?)
    }

    // -------------------------------------------------------------------------- interpolation

    /// Table.interpolate(times): every construct at the times (inside the table's range), the
    /// labels unchanged.
    pub fn interpolate(&self, times: &[f64]) -> Res<State> {
        state_of(self.tab().interpolate(times)?)
    }

    /// Table.__getitem__ with an array of times: `interpolate`, the labels sliced to the first
    /// and last time.
    pub fn at_times(&self, times: &[f64]) -> Res<State> {
        state_of(self.tab().at_times(times)?)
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
