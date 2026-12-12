//! The slicing semantics of FlightData's `Table` on any table: time, any number of constructs
//! (each a block of columns, which may be missing, as a lazy construct is until it is computed),
//! extra columns and labels (FCScoreFuture docs/plans/rust-engine.md, stage 1c).
//!
//! `TabView` borrows the columns (a binding reads numpy memory without copying, rule 4), `Tab`
//! owns a result. Every operation is a method of `TabView` and follows
//! `flightdata.base.table.Table` operation by operation, on the kernels of `table.rs`, so its
//! results are the bits of the Python it replaced:
//!
//! - time slices (`Table.__getitem__` with a slice), also where the slice holds no recorded row;
//! - row selections (`Table.iloc[...]`: a list of rows, an integer slice, or fractional
//!   positions);
//! - interpolation at times (`Table.interpolate`, and `Table.__getitem__` with an array);
//! - splicing (`Table.splice`).
//!
//! `StateView` (state.rs) is the typed table of scoring: its operations are these, on its four
//! constructs. A result has the labels of the view clipped as Table does (none where the view
//! carries none: the Python Table keeps its labels as Python objects and clips them to the `span`
//! of the result with the label operations of `labels.rs`, which clip the same way).

use std::sync::Arc;

use geometry_kernels::interp1;

use crate::state::{concat_groups, slice_groups, Error, Extra, ExtraView, Iloc, LabelGroup, Res};
use crate::table::{self as kt, Mat, Rows};

/// The rows of one construct as the kernels read them, without copying.
#[derive(Clone, Copy)]
pub(crate) enum Block<'a> {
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

/// How a construct is interpolated: `LINEAR` (np.interp of each column; points, air, attack) or
/// `SLERP` (quaternions). Time is always the first construct, interpolated with its dt
/// recalculated, and the extra columns are linear.
pub const LINEAR: u8 = 1;
pub const SLERP: u8 = 2;

/// A construct of a table after time: `width` columns per row, row-major; `data` is None where
/// the table has not loaded it.
#[derive(Clone, Copy, Debug)]
pub struct ConView<'a> {
    pub kind: u8,
    pub width: usize,
    pub data: Option<&'a [f64]>,
}

/// A borrowed table: time, the constructs, the extra columns and the labels.
#[derive(Clone, Debug)]
pub struct TabView<'a> {
    pub t: &'a [f64],
    pub dt: &'a [f64],
    pub cons: Vec<ConView<'a>>,
    pub extra: Vec<ExtraView<'a>>,
    pub labels: &'a [LabelGroup],
}

/// A table as an operation computed it. A construct is None where the table had none or the
/// operation dropped it (a spliced construct with a NaN row).
#[derive(Clone, Debug, Default)]
pub struct Tab {
    pub t: Vec<f64>,
    pub dt: Vec<f64>,
    pub cons: Vec<Option<Mat>>,
    pub extra: Vec<Extra>,
    pub labels: Vec<LabelGroup>,
    /// The time range `[lo, hi]` the labels of the source were clipped to (`LabelGroups.slice`),
    /// None where the operation keeps them as they are (interpolation).
    pub span: Option<(f64, f64)>,
}

impl Tab {
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }
}

/// A time slice before the labels are set: the table and the range [lo, hi] of its times.
pub struct TabCut {
    pub tab: Tab,
    pub lo: f64,
    pub hi: f64,
}

/// A table from the constructs the kernels return (time, the constructs, then one for each extra
/// column).
fn assemble(cons: Vec<Option<Mat>>, extra: &[ExtraView], labels: Vec<LabelGroup>) -> Res<Tab> {
    let mut c = cons.into_iter();
    let tm = c.next().flatten().ok_or_else(|| Error::value("time"))?;
    let n = tm.nrows();
    let nex = extra.len();
    let mut rest: Vec<Option<Mat>> = c.collect();
    let extra_mats = rest.split_off(rest.len() - nex);
    let extra = extra
        .iter()
        .zip(extra_mats)
        .map(|(e, m)| {
            let m = m.ok_or_else(|| Error::unsupported(format!("unsupported: {} has nan", e.name)))?;
            Ok(Extra { name: Arc::from(e.name), width: e.width, vector: e.vector, data: m.data })
        })
        .collect::<Res<Vec<Extra>>>()?;
    Ok(Tab {
        t: (0..n).map(|i| tm.at(i, 0)).collect(),
        dt: (0..n).map(|i| tm.at(i, 1)).collect(),
        cons: rest,
        extra,
        labels,
        span: None,
    })
}

impl<'a> TabView<'a> {
    pub fn len(&self) -> usize {
        self.t.len()
    }

    pub fn is_empty(&self) -> bool {
        self.t.is_empty()
    }

    /// The rows of time, the constructs and the extra columns as the kernels read them, and the
    /// way each is interpolated.
    fn blocks(&self) -> (Vec<Option<Block<'a>>>, Vec<u8>) {
        let mut blocks: Vec<Option<Block<'a>>> = Vec::with_capacity(1 + self.cons.len() + self.extra.len());
        let mut kinds = Vec::with_capacity(blocks.capacity());
        blocks.push(Some(Block::Time(self.t, self.dt)));
        kinds.push(0);
        for c in &self.cons {
            blocks.push(c.data.map(|d| Block::Flat(d, c.width)));
            kinds.push(c.kind);
        }
        for e in &self.extra {
            blocks.push(Some(Block::Flat(e.data, e.width)));
            kinds.push(LINEAR);
        }
        (blocks, kinds)
    }

    // -------------------------------------------------------------------------- time slices

    /// self[start:stop], a time slice, with no labels: the table of the slice (the recorded rows
    /// in it and the interpolated ends, `table::slice_time`) and the range of its times.
    ///
    /// `gap` is Table's: where the slice holds no recorded row the table is interpolated at its
    /// ends (and a slice with no time at all is an error); without it a slice with no recorded
    /// row is unsupported, which is what scoring wants.
    pub fn cut_time(&self, start: f64, stop: f64, gap: bool) -> Res<TabCut> {
        if gap && self.t.is_empty() {
            return Err(Error::value("empty selection"));
        }
        let (blocks, kinds) = self.blocks();
        let Some(r) = kt::slice_time(self.t, &blocks, &kinds, start, stop, gap) else {
            return Err(if gap && kt::slice_window(self.t, start, stop).ts.is_empty() {
                Error::value("empty selection")
            } else {
                Error::unsupported(format!("unsupported: time slice {start} to {stop}"))
            });
        };
        let (lo, hi) = (r.lo, r.hi);
        Ok(TabCut { tab: assemble(r.cons, &self.extra, Vec::new())?, lo, hi })
    }

    /// self[start:stop], a time slice, with the labels clipped to it (`LabelGroups.slice`).
    pub fn slice_t(&self, start: f64, stop: f64, gap: bool) -> Res<Tab> {
        let cut = self.cut_time(start, stop, gap)?;
        let mut tab = cut.tab;
        tab.labels = slice_groups(self.labels, cut.lo, cut.hi);
        tab.span = Some((cut.lo, cut.hi));
        Ok(tab)
    }

    // -------------------------------------------------------------------------- iloc

    /// Python indexing of a row (negative from the end).
    fn wrap(&self, i: i64) -> Res<usize> {
        let n = self.len() as i64;
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            Err(Error::index(format!("index {i} is out of bounds for axis 0 with size {n}")))
        } else {
            Ok(j as usize)
        }
    }

    /// The rows idx, the labels given and the span they were clipped to: what _ILocer.int_items
    /// builds.
    fn rows(&self, idx: &[usize], labels: Vec<LabelGroup>, span: (f64, f64)) -> Tab {
        Tab {
            t: idx.iter().map(|&i| self.t[i]).collect(),
            dt: idx.iter().map(|&i| self.dt[i]).collect(),
            cons: self
                .cons
                .iter()
                .map(|c| {
                    c.data.map(|d| {
                        let w = c.width;
                        Mat::new(idx.iter().flat_map(|&i| d[i * w..(i + 1) * w].iter().copied()).collect(), w)
                    })
                })
                .collect(),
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
            span: Some(span),
        }
    }

    /// _ILocer.int_items for a list of rows: the rows, labels sliced to
    /// [t[min], t[max + 1 - 1] + dt[...]] with Python's negative indexing (a quirk kept).
    pub fn iloc_list(&self, raw: &[i64]) -> Res<Tab> {
        let idx = raw.iter().map(|&i| self.wrap(i)).collect::<Res<Vec<usize>>>()?;
        let start = *raw.iter().min().ok_or_else(|| Error::value("empty selection"))?;
        let stop = *raw.iter().max().unwrap() + 1;
        let (a, b) = (self.wrap(start)?, self.wrap(stop - 1)?);
        let span = (self.t[a], self.t[b] + self.dt[b]);
        Ok(self.rows(&idx, slice_groups(self.labels, span.0, span.1), span))
    }

    /// _ILocer.int_items for an integer slice: the stop is kept (stop + 1), unless it is 0 or
    /// None (then to the end).
    pub fn iloc_slice(&self, start: Option<i64>, stop: Option<i64>) -> Res<Tab> {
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
        let span = (self.t[la], self.t[lb] + self.dt[lb]);
        Ok(self.rows(&idx, slice_groups(self.labels, span.0, span.1), span))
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

    /// Table.iloc[selection]. `gap` as for `cut_time`, for a fractional slice.
    pub fn iloc(&self, sel: &Iloc, gap: bool) -> Res<Tab> {
        match sel {
            Iloc::Rows(v) => self.iloc_list(v),
            Iloc::Slice(a, b) => {
                let whole = |x: &Option<f64>| x.is_none_or(|v| v.fract() == 0.0);
                if whole(a) && whole(b) {
                    self.iloc_slice(a.map(|v| v as i64), b.map(|v| v as i64))
                } else {
                    if self.is_empty() {
                        return Err(Error::value("empty selection"));
                    }
                    let ta = a.map(|v| self.time_at(v)).unwrap_or(self.t[0]);
                    let tb = b.map(|v| self.time_at(v)).unwrap_or(self.t[self.len() - 1]);
                    self.slice_t(ta, tb, gap)
                }
            }
        }
    }

    /// Table.iloc[positions] for a list of positions: whole rows, or, where any is fractional,
    /// the rows at those positions (`at_times` at their times).
    pub fn iloc_at(&self, positions: &[f64]) -> Res<Tab> {
        if positions.iter().all(|v| v.fract() == 0.0) {
            return self.iloc_list(&positions.iter().map(|&v| v as i64).collect::<Vec<i64>>());
        }
        let times: Vec<f64> = positions.iter().map(|&v| self.time_at(v)).collect();
        self.at_times(&times)
    }

    // -------------------------------------------------------------------------- interpolation

    /// Table.interpolate(times): every construct at the times (inside the table's range), the
    /// labels unchanged.
    pub fn interpolate(&self, times: &[f64]) -> Res<Tab> {
        let (blocks, kinds) = self.blocks();
        let r = kt::interpolate(self.t, &blocks, &kinds, times)
            .ok_or_else(|| Error::unsupported("unsupported: interpolation outside the table"))?;
        assemble(r, &self.extra, self.labels.to_vec())
    }

    /// Table.__getitem__ with an array of times: `interpolate`, the labels sliced to the first
    /// and last time.
    pub fn at_times(&self, times: &[f64]) -> Res<Tab> {
        if times.is_empty() {
            return Err(Error::value("empty selection"));
        }
        let mut tab = self.interpolate(times)?;
        let (lo, hi) = times.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
        tab.labels = slice_groups(self.labels, lo, hi);
        tab.span = Some((lo, hi));
        Ok(tab)
    }

    // -------------------------------------------------------------------------- splice

    /// Table.splice(parts): the rows of the tables sorted by time, a repeated time keeping the
    /// first table's row, dt recalculated, the labels concatenated and clipped to the spliced
    /// rows, the extra columns every table has carried with the rows. A construct is None in the
    /// result where any table lacks it or has a NaN row in it. Unsupported where the widths of a
    /// construct or extra column differ between the tables, or there are no rows.
    pub fn splice(parts: &[TabView]) -> Res<Tab> {
        let unsupported = || Error::unsupported("unsupported: splice");
        let first = parts.first().ok_or_else(unsupported)?;
        if parts.iter().any(|p| p.cons.len() != first.cons.len()) {
            return Err(unsupported());
        }
        let blocks: Vec<(Vec<Option<Block>>, Vec<u8>)> = parts.iter().map(|p| p.blocks()).collect();
        let cons: Vec<Vec<Option<Block>>> =
            (0..=first.cons.len()).map(|c| blocks.iter().map(|b| b.0[c]).collect()).collect();
        let r = kt::splice(&cons).ok_or_else(unsupported)?;
        let sets: Vec<&[LabelGroup]> = parts.iter().map(|p| p.labels).collect();
        let labels = slice_groups(&concat_groups(&sets), r.label_start, r.label_stop);
        let mut tab = assemble(r.cons, &[], labels)?;
        tab.span = Some((r.label_start, r.label_stop));
        // the extra columns every part has, in the first part's order (Table._common_extra)
        let mut starts = Vec::with_capacity(parts.len());
        let mut total = 0;
        for p in parts {
            starts.push(total);
            total += p.len();
        }
        for e in &first.extra {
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
            tab.extra.push(Extra { name: Arc::from(e.name), width: e.width, vector: e.vector, data });
        }
        Ok(tab)
    }
}
