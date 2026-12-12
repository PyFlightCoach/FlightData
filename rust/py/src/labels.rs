//! The operations of flightdata-core's label model (rust/core/src/labels.rs) on Python
//! `flightdata.Label`, `LabelGroup` and `LabelGroups`, for `flightdata.base.table.label`,
//! `labelgroup` and `labelgroups` to call (FCScoreFuture docs/plans/rust-engine.md, stage 1c part
//! 2). Conversions only: a call reads the Python labels it is given (start, stop, sublabels, the
//! key of each in its dict) into the core's model, runs one operation of the core, and builds new
//! Python objects of the same classes from the result. The Python objects are the source of truth,
//! nothing is kept between calls, and nothing in the core knows a key: the core's names are
//! numbers (one for each distinct key of the call, where keys are matched, else one for each
//! label), the keys themselves stay Python objects here, so any hashable key keeps working.
//!
//! The classes (`Label`, `LabelGroup`, `LabelGroups`) are registered once, by
//! `set_label_classes`, when `flightdata.base.table` is imported.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use flightdata_core::labels::{
    concat_group, concat_groups, concat_groups_traced, slice_groups, Index, Label, LabelGroup, Lookup, Value, REFUSED,
};
use flightdata_core::state::Kind;
use numpy::PyReadonlyArray1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyFloat, PyString};

use crate::table::err;

/// The Python classes labels are built from, and numpy's scalar types for the positions and times
/// `to_iloc` and `to_t` give (they are numpy scalars in Python, and indices must stay integers).
struct Classes {
    label: Py<PyAny>,
    group: Py<PyAny>,
    groups: Py<PyAny>,
    np_int64: Py<PyAny>,
    np_float64: Py<PyAny>,
    np_asarray: Py<PyAny>,
}

static CLASSES: PyOnceLock<Classes> = PyOnceLock::new();

fn classes(py: Python<'_>) -> PyResult<&Classes> {
    CLASSES.get(py).ok_or_else(|| PyRuntimeError::new_err("flightdata label classes are not registered"))
}

/// Register the Python label classes (called once, by `flightdata.base.table`).
#[pyfunction]
fn set_label_classes(py: Python<'_>, label: Bound<'_, PyAny>, group: Bound<'_, PyAny>, groups: Bound<'_, PyAny>) -> PyResult<()> {
    let np = py.import("numpy")?;
    let classes = Classes {
        label: label.unbind(),
        group: group.unbind(),
        groups: groups.unbind(),
        np_int64: np.getattr("int64")?.unbind(),
        np_float64: np.getattr("float64")?.unbind(),
        np_asarray: np.getattr("asarray")?.unbind(),
    };
    // registering again (a reload) keeps the first classes
    let _ = CLASSES.set(py, classes);
    Ok(())
}

// ------------------------------------------------------------------------------------ reading

/// FNV-1a: a fast hash for the short keys and small numbers here (nothing hostile reaches it).
#[derive(Default)]
struct Fnv(u64);

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 { 0xcbf2_9ce4_8422_2325 } else { self.0 };
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }
}

type Fast = BuildHasherDefault<Fnv>;

/// The keys of the labels and groups of a call, by the number the core knows them by. With
/// `matched`, equal keys share a number: strings are matched here, any other key by a Python
/// dict (so a key is equal to another as it is for a dict); without, each key read gets its own.
struct Keys<'py> {
    keys: Vec<Bound<'py, PyAny>>,
    strings: Option<HashMap<String, u32, Fast>>,
    others: Option<Bound<'py, PyDict>>,
    /// the (group, label) pairs read so far, where the call concatenates
    seen: Option<HashSet<(u32, u32), Fast>>,
    /// whether sublabels are read (a concatenation that gives the labels back as they were does
    /// not need them)
    sublabels: bool,
}

impl<'py> Keys<'py> {
    fn new(py: Python<'py>, matched: bool) -> Self {
        Keys { keys: Vec::new(), strings: matched.then(HashMap::default), others: matched.then(|| PyDict::new(py)), seen: matched.then(HashSet::default), sublabels: true }
    }

    fn id(&mut self, key: Bound<'py, PyAny>) -> PyResult<u32> {
        let next = self.keys.len();
        if let (Some(strings), Some(others)) = (&mut self.strings, &self.others) {
            let text = key.cast::<PyString>().ok().and_then(|s| s.to_str().ok());
            if let Some(text) = text {
                if let Some(&id) = strings.get(text) {
                    return Ok(id);
                }
                strings.insert(text.to_owned(), next as u32);
            } else {
                if let Some(found) = others.get_item(&key)? {
                    return found.extract();
                }
                others.set_item(&key, next)?;
            }
        }
        self.keys.push(key);
        Ok(next as u32)
    }

    /// Whether this is the first time the label is read (always, where the call does not
    /// concatenate).
    fn first(&mut self, group: u32, label: u32) -> bool {
        self.seen.as_mut().is_none_or(|seen| seen.insert((group, label)))
    }

    fn key(&self, id: u32) -> &Bound<'py, PyAny> {
        &self.keys[id as usize]
    }
}

/// An attribute of an object.
fn field<'py>(obj: &Bound<'py, PyAny>, name: &Bound<'py, PyString>) -> PyResult<Bound<'py, PyAny>> {
    obj.getattr(name)
}

/// The range labels are kept in: only the labels that intersect it are read (a slice drops the
/// others, and Python never looked at their sublabels or keys).
type Window = Option<(f64, f64)>;

fn bounds(label: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    let py = label.py();
    Ok((
        field(label, pyo3::intern!(py, "start"))?.extract::<f64>()?,
        field(label, pyo3::intern!(py, "stop"))?.extract::<f64>()?,
    ))
}

fn read_sub<'py>(keys: &mut Keys<'py>, label: &Bound<'py, PyAny>, window: Window) -> PyResult<Vec<LabelGroup<u32>>> {
    if !keys.sublabels {
        return Ok(Vec::new());
    }
    read_groups(keys, &field(label, pyo3::intern!(label.py(), "sublabels"))?, window, false)
}

/// A group; `top` where it is one of the table's own (not nested in a label), the only ones a
/// concatenation matches labels in.
fn read_group<'py>(keys: &mut Keys<'py>, name: u32, group: &Bound<'py, PyAny>, window: Window, top: bool) -> PyResult<LabelGroup<u32>> {
    let py = group.py();
    let labels = field(group, pyo3::intern!(py, "labels"))?;
    let labels = labels.cast::<PyDict>()?;
    let mut read = Vec::with_capacity(labels.len());
    for (k, v) in labels.iter() {
        let (start, stop) = bounds(&v)?;
        if let Some((lo, hi)) = window {
            if !(start <= hi && stop > lo) {
                continue;
            }
        }
        let id = keys.id(k)?;
        // a label already in the concatenation is widened, which drops its sublabels
        let sub = if !top || keys.first(name, id) { read_sub(keys, &v, window)? } else { Vec::new() };
        read.push(Label { name: id, start, stop, sub });
    }
    Ok(LabelGroup { name, labels: read })
}

/// A label read whole.
fn read_whole<'py>(keys: &mut Keys<'py>, name: u32, label: &Bound<'py, PyAny>) -> PyResult<Label<u32>> {
    let (start, stop) = bounds(label)?;
    Ok(Label { name, start, stop, sub: read_sub(keys, label, None)? })
}

/// The groups of a `LabelGroups`.
fn read_groups<'py>(keys: &mut Keys<'py>, groups: &Bound<'py, PyAny>, window: Window, top: bool) -> PyResult<Vec<LabelGroup<u32>>> {
    let py = groups.py();
    let lgs = field(groups, pyo3::intern!(py, "lgs"))?;
    let lgs = lgs.cast::<PyDict>()?;
    let mut read = Vec::with_capacity(lgs.len());
    for (k, v) in lgs.iter() {
        let id = keys.id(k)?;
        read.push(read_group(keys, id, &v, window, top)?);
    }
    Ok(read)
}

/// An array of times (or row positions) as float64, and whether it held integers (a sample of
/// an integer array is an integer when it is looked up).
struct Times {
    values: Vec<f64>,
    integer: bool,
}

/// A float64 vector of an array or sequence (a time array is a strided column of the time
/// matrix, so it is copied once).
fn floats(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(a.as_array().iter().copied().collect());
    }
    let c = classes(obj.py())?;
    let a = c.np_asarray.bind(obj.py()).call1((obj, c.np_float64.bind(obj.py())))?;
    Ok(a.extract::<PyReadonlyArray1<'_, f64>>()?.as_array().iter().copied().collect())
}

fn times(obj: &Bound<'_, PyAny>) -> PyResult<Times> {
    let integer = obj.getattr("dtype").and_then(|d| d.getattr("kind")).and_then(|k| k.extract::<String>()).is_ok_and(|k| k == "i" || k == "u");
    Ok(Times { values: floats(obj)?, integer })
}

// ------------------------------------------------------------------------------------ building

fn float(py: Python<'_>, x: f64) -> Bound<'_, PyFloat> {
    PyFloat::new(py, x)
}

struct Build<'a, 'py> {
    py: Python<'py>,
    c: &'a Classes,
    keys: &'a Keys<'py>,
}

impl<'a, 'py> Build<'a, 'py> {
    fn label(&self, l: &Label<u32>) -> PyResult<Bound<'py, PyAny>> {
        let sub = self.groups(&l.sub)?;
        self.c.label.bind(self.py).call1((float(self.py, l.start), float(self.py, l.stop), sub))
    }

    /// A label with the given start and stop objects and no sublabels (Label(start, stop)).
    fn bare(&self, start: Bound<'py, PyAny>, stop: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        self.c.label.bind(self.py).call1((start, stop))
    }

    fn group(&self, g: &LabelGroup<u32>) -> PyResult<Bound<'py, PyAny>> {
        let d = PyDict::new(self.py);
        for l in &g.labels {
            d.set_item(self.keys.key(l.name), self.label(l)?)?;
        }
        self.c.group.bind(self.py).call1((d,))
    }

    fn groups(&self, gs: &[LabelGroup<u32>]) -> PyResult<Bound<'py, PyAny>> {
        let d = PyDict::new(self.py);
        for g in gs {
            d.set_item(self.keys.key(g.name), self.group(g)?)?;
        }
        self.c.groups.bind(self.py).call1((d,))
    }

    /// np.int64 or np.float64, as `get_index` gives them.
    fn index(&self, i: Index) -> PyResult<Bound<'py, PyAny>> {
        match i {
            Index::Exact(i) => self.c.np_int64.bind(self.py).call1((i,)),
            Index::Frac(f) => self.c.np_float64.bind(self.py).call1((f,)),
        }
    }

    /// A time of an array: numpy's integer where a sample of an integer array, else a float.
    fn time(&self, v: Value, integer: bool) -> PyResult<Bound<'py, PyAny>> {
        match v {
            Value::Sample(x) if integer => self.c.np_int64.bind(self.py).call1((x as i64,)),
            Value::Sample(x) | Value::Interpolated(x) => self.c.np_float64.bind(self.py).call1((x,)),
        }
    }
}

/// The reading of one object and what is needed to build the result.
fn with_one<'py, R>(
    obj: &Bound<'py, PyAny>,
    matched: bool,
    f: impl FnOnce(&mut Keys<'py>, &Classes) -> PyResult<R>,
) -> PyResult<R> {
    let mut keys = Keys::new(obj.py(), matched);
    f(&mut keys, classes(obj.py())?)
}

// ------------------------------------------------------------------------------------ slice, copy

/// Label.slice(lo, hi).
#[pyfunction]
fn label_slice<'py>(label: &Bound<'py, PyAny>, lo: f64, hi: f64) -> PyResult<Bound<'py, PyAny>> {
    with_one(label, false, |keys, c| {
        let l = read_whole(keys, 0, label)?.slice(lo, hi);
        Build { py: label.py(), c, keys }.label(&l)
    })
}

/// LabelGroup.slice(lo, hi).
#[pyfunction]
fn labelgroup_slice<'py>(group: &Bound<'py, PyAny>, lo: f64, hi: f64) -> PyResult<Bound<'py, PyAny>> {
    with_one(group, false, |keys, c| {
        let g = read_group(keys, 0, group, Some((lo, hi)), true)?.slice(lo, hi);
        Build { py: group.py(), c, keys }.group(&g)
    })
}

/// LabelGroups.slice(lo, hi).
#[pyfunction]
fn labels_slice<'py>(groups: &Bound<'py, PyAny>, lo: f64, hi: f64) -> PyResult<Bound<'py, PyAny>> {
    with_one(groups, false, |keys, c| {
        let g = slice_groups(&read_groups(keys, groups, Some((lo, hi)), true)?, lo, hi);
        Build { py: groups.py(), c, keys }.groups(&g)
    })
}

/// Label.copy(): new objects all the way down.
#[pyfunction]
fn label_copy<'py>(label: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_one(label, false, |keys, c| {
        let l = read_whole(keys, 0, label)?;
        Build { py: label.py(), c, keys }.label(&l)
    })
}

/// LabelGroup.copy().
#[pyfunction]
fn labelgroup_copy<'py>(group: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_one(group, false, |keys, c| {
        let g = read_group(keys, 0, group, None, true)?;
        Build { py: group.py(), c, keys }.group(&g)
    })
}

/// LabelGroups.copy().
#[pyfunction]
fn labels_copy<'py>(groups: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_one(groups, false, |keys, c| {
        let g = read_groups(keys, groups, None, true)?;
        Build { py: groups.py(), c, keys }.groups(&g)
    })
}

// ------------------------------------------------------------------------------------ concat

/// The Python label objects of a group, in order.
fn label_objects<'py>(group: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let labels = field(group, pyo3::intern!(group.py(), "labels"))?;
    Ok(labels.cast::<PyDict>()?.iter().map(|(_, v)| v).collect())
}

/// LabelGroup.concat(*groups). A label of one group goes into the result as the same object, as
/// it always did; a label in several is widened into a new one.
#[pyfunction]
fn labelgroup_concat<'py>(py: Python<'py>, groups: Vec<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
    let mut keys = Keys::new(py, true);
    keys.sublabels = false;
    let read = groups.iter().map(|g| read_group(&mut keys, 0, g, None, true)).collect::<PyResult<Vec<_>>>()?;
    let objects = groups.iter().map(label_objects).collect::<PyResult<Vec<_>>>()?;
    let refs: Vec<&LabelGroup<u32>> = read.iter().collect();
    let (g, trace) = concat_group(0, &refs);
    let c = classes(py)?;
    let build = Build { py, c, keys: &keys };
    let d = PyDict::new(py);
    for (l, from) in g.labels.iter().zip(&trace) {
        let obj = match from {
            Some(o) => objects[o.set][o.label].clone(),
            None => build.label(l)?,
        };
        d.set_item(keys.key(l.name), obj)?;
    }
    c.group.bind(py).call1((d,))
}

/// LabelGroups.concat(*groups), and then LabelGroups.slice(lo, hi) where a range is given. Without
/// one, a label of one table goes into the result as the same object, as it always did.
#[pyfunction]
#[pyo3(signature = (groups, span = None))]
fn labels_concat<'py>(py: Python<'py>, groups: Vec<Bound<'py, PyAny>>, span: Option<(f64, f64)>) -> PyResult<Bound<'py, PyAny>> {
    let mut keys = Keys::new(py, true);
    keys.sublabels = span.is_some();
    let read = groups.iter().map(|g| read_groups(&mut keys, g, None, true)).collect::<PyResult<Vec<_>>>()?;
    let sets: Vec<&[LabelGroup<u32>]> = read.iter().map(Vec::as_slice).collect();
    let c = classes(py)?;
    let build = Build { py, c, keys: &keys };
    if let Some((lo, hi)) = span {
        return build.groups(&slice_groups(&concat_groups(&sets), lo, hi));
    }
    let objects = groups
        .iter()
        .map(|g| {
            let lgs = field(g, pyo3::intern!(py, "lgs"))?;
            lgs.cast::<PyDict>()?.iter().map(|(_, v)| label_objects(&v)).collect::<PyResult<Vec<_>>>()
        })
        .collect::<PyResult<Vec<_>>>()?;
    let (out, traces) = concat_groups_traced(&sets);
    let d = PyDict::new(py);
    for (g, trace) in out.iter().zip(&traces) {
        let labels = PyDict::new(py);
        for (l, from) in g.labels.iter().zip(trace) {
            let obj = match from {
                Some(o) => objects[o.set][o.group][o.label].clone(),
                None => build.label(l)?,
            };
            labels.set_item(keys.key(l.name), obj)?;
        }
        d.set_item(keys.key(g.name), c.group.bind(py).call1((labels,))?)?;
    }
    c.groups.bind(py).call1((d,))
}

// ------------------------------------------------------------------------------------ to_iloc, to_t

/// Label.to_iloc(t): `Label(start, stop)` of numpy positions, no sublabels.
#[pyfunction]
fn label_to_iloc<'py>(label: &Bound<'py, PyAny>, t: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = label.py();
    let l = read_whole(&mut Keys::new(py, false), 0, label)?;
    let t = floats(t)?;
    let (a, b) = flightdata_core::labels::label_to_iloc(&l, &Lookup::new(&t)).map_err(err)?;
    let keys = Keys::new(py, false);
    let build = Build { py, c: classes(py)?, keys: &keys };
    build.bare(build.index(a)?, build.index(b)?)
}

/// LabelGroup.to_iloc(t).
#[pyfunction]
fn labelgroup_to_iloc<'py>(group: &Bound<'py, PyAny>, t: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_one(group, false, |keys, c| {
        let g = read_group(keys, 0, group, None, true)?;
        let t = floats(t)?;
        let ilocs = g.to_iloc(&Lookup::new(&t)).map_err(err)?;
        let build = Build { py: group.py(), c, keys };
        let d = PyDict::new(group.py());
        for (l, (a, b)) in g.labels.iter().zip(ilocs) {
            d.set_item(keys.key(l.name), build.bare(build.index(a)?, build.index(b)?)?)?;
        }
        c.group.bind(group.py()).call1((d,))
    })
}

/// Label.to_t(t): `Label(start, stop)` of numpy times, no sublabels.
#[pyfunction]
fn label_to_t<'py>(label: &Bound<'py, PyAny>, t: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = label.py();
    let l = read_whole(&mut Keys::new(py, false), 0, label)?;
    let t = times(t)?;
    let (a, b) = l.to_t_values(&Lookup::new(&t.values)).map_err(err)?;
    let keys = Keys::new(py, false);
    let build = Build { py, c: classes(py)?, keys: &keys };
    build.bare(build.time(a, t.integer)?, build.time(b, t.integer)?)
}

/// LabelGroup.to_t(t).
#[pyfunction]
fn labelgroup_to_t<'py>(group: &Bound<'py, PyAny>, t: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_one(group, false, |keys, c| {
        let g = read_group(keys, 0, group, None, true)?;
        let t = times(t)?;
        let values = g.to_t_values(&Lookup::new(&t.values)).map_err(err)?;
        let build = Build { py: group.py(), c, keys };
        let d = PyDict::new(group.py());
        for (l, (a, b)) in g.labels.iter().zip(values) {
            d.set_item(keys.key(l.name), build.bare(build.time(a, t.integer)?, build.time(b, t.integer)?)?)?;
        }
        c.group.bind(group.py()).call1((d,))
    })
}

// ------------------------------------------------------------------------------------ boundaries

/// The position of a label key in a group (`list(group.keys()).index(key)` for a string, the
/// number itself otherwise).
fn position<'py>(keys: &Keys<'py>, group: &LabelGroup<u32>, key: &Bound<'py, PyAny>) -> PyResult<i64> {
    if key.is_instance_of::<PyString>() {
        for (i, l) in group.labels.iter().enumerate() {
            if keys.key(l.name).eq(key)? {
                return Ok(i as i64);
            }
        }
        return Err(PyValueError::new_err(format!("{} is not in list", key.repr()?)));
    }
    key.extract::<i64>()
}

/// A boundary move the core refused, or any other error of the core.
fn refused(e: flightdata_core::state::Error, what: impl FnOnce() -> PyResult<String>) -> PyErr {
    if e.kind == Kind::Value && e.msg == REFUSED {
        match what() {
            Ok(msg) => PyValueError::new_err(msg),
            Err(e) => e,
        }
    } else {
        err(e)
    }
}

/// LabelGroup.set_boundaries(stops).
#[pyfunction]
fn labelgroup_set_boundaries<'py>(group: &Bound<'py, PyAny>, stops: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    with_one(group, false, |keys, c| {
        let g = read_group(keys, 0, group, None, true)?;
        let out = g.set_boundaries(&floats(stops)?).map_err(err)?;
        Build { py: group.py(), c, keys }.group(&out)
    })
}

/// LabelGroup.set_boundary(key, value, min_duration).
#[pyfunction]
fn labelgroup_set_boundary<'py>(
    group: &Bound<'py, PyAny>, key: &Bound<'py, PyAny>, value: &Bound<'py, PyAny>, min_duration: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_one(group, false, |keys, c| {
        let g = read_group(keys, 0, group, None, true)?;
        let index = position(keys, &g, key)?;
        let out = g.set_boundary(index, value.extract()?, min_duration).map_err(|e| {
            refused(e, || Ok(format!("Cannot set boundary to {} for label {}", value.str()?, key.str()?)))
        })?;
        Build { py: group.py(), c, keys }.group(&out)
    })
}

/// LabelGroup.step_boundary(key, steps, t, min_len).
#[pyfunction]
fn labelgroup_step_boundary<'py>(
    group: &Bound<'py, PyAny>, key: &Bound<'py, PyAny>, steps: f64, t: &Bound<'py, PyAny>, min_len: f64,
) -> PyResult<Bound<'py, PyAny>> {
    with_one(group, false, |keys, c| {
        let g = read_group(keys, 0, group, None, true)?;
        let index = position(keys, &g, key)?;
        let t = times(t)?;
        let values = g
            .step_boundary_values(index, steps, &Lookup::new(&t.values), min_len)
            .map_err(|e| refused(e, || Ok(format!("Cannot step boundary for label {}", key.str()?))))?;
        let build = Build { py: group.py(), c, keys };
        let d = PyDict::new(group.py());
        for (l, (a, b)) in g.labels.iter().zip(values) {
            d.set_item(keys.key(l.name), build.bare(build.time(a, t.integer)?, build.time(b, t.integer)?)?)?;
        }
        c.group.bind(group.py()).call1((d,))
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_label_classes, m)?)?;
    m.add_function(wrap_pyfunction!(label_slice, m)?)?;
    m.add_function(wrap_pyfunction!(labelgroup_slice, m)?)?;
    m.add_function(wrap_pyfunction!(labels_slice, m)?)?;
    m.add_function(wrap_pyfunction!(label_copy, m)?)?;
    m.add_function(wrap_pyfunction!(labelgroup_copy, m)?)?;
    m.add_function(wrap_pyfunction!(labels_copy, m)?)?;
    m.add_function(wrap_pyfunction!(labelgroup_concat, m)?)?;
    m.add_function(wrap_pyfunction!(labels_concat, m)?)?;
    m.add_function(wrap_pyfunction!(label_to_iloc, m)?)?;
    m.add_function(wrap_pyfunction!(labelgroup_to_iloc, m)?)?;
    m.add_function(wrap_pyfunction!(label_to_t, m)?)?;
    m.add_function(wrap_pyfunction!(labelgroup_to_t, m)?)?;
    m.add_function(wrap_pyfunction!(labelgroup_set_boundaries, m)?)?;
    m.add_function(wrap_pyfunction!(labelgroup_set_boundary, m)?)?;
    m.add_function(wrap_pyfunction!(labelgroup_step_boundary, m)?)?;
    Ok(())
}
