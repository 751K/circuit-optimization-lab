//! `ParamMap`: a `dict[str, float]` with Python's insertion-order semantics.
//!
//! The reference builds every numeric parameter set as a Python `dict`, whose
//! iteration order is the insertion order: assigning an existing key keeps its
//! position, `pop` + re-insert moves it to the end. That order is observable —
//! the native BSIM4 host marshals a card's parameters in the card's own
//! iteration order, and the vendored setup is not perfectly order-neutral (a
//! reordered card can move a terminal current by ~1e-10 relative). So every
//! numeric map that ends up in a device card keeps the reference's order, with
//! O(1) lookups (cards carry hundreds of parameters).

use std::collections::HashMap;
use std::ops::Index;

/// An insertion-ordered `String -> f64` map (Python `dict` semantics).
#[derive(Debug, Clone, Default)]
pub struct ParamMap {
    entries: Vec<(String, f64)>,
    index: HashMap<String, usize>,
}

impl ParamMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: Vec::with_capacity(capacity),
            index: HashMap::with_capacity(capacity),
        }
    }

    /// `d[key] = value`: an existing key keeps its position. Returns the old
    /// value, like `HashMap::insert`.
    pub fn insert(&mut self, key: String, value: f64) -> Option<f64> {
        if let Some(&slot) = self.index.get(&key) {
            let old = self.entries[slot].1;
            self.entries[slot].1 = value;
            Some(old)
        } else {
            self.index.insert(key.clone(), self.entries.len());
            self.entries.push((key, value));
            None
        }
    }

    /// `d.setdefault(key, value)`: insert only when absent; return the stored
    /// value.
    pub fn setdefault(&mut self, key: String, value: f64) -> f64 {
        if let Some(&slot) = self.index.get(&key) {
            self.entries[slot].1
        } else {
            self.insert(key, value);
            value
        }
    }

    /// `d.pop(key, None)`: later entries shift up (order preserved).
    pub fn remove(&mut self, key: &str) -> Option<f64> {
        let slot = self.index.remove(key)?;
        let (_, value) = self.entries.remove(slot);
        for (name, _) in &self.entries[slot..] {
            if let Some(position) = self.index.get_mut(name) {
                *position -= 1;
            }
        }
        Some(value)
    }

    pub fn get(&self, key: &str) -> Option<&f64> {
        self.index.get(key).map(|&slot| &self.entries[slot].1)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut f64> {
        match self.index.get(key) {
            Some(&slot) => Some(&mut self.entries[slot].1),
            None => None,
        }
    }

    pub fn contains_key(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// `(name, value)` pairs in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &f64)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.entries.iter().map(|(k, _)| k)
    }

    pub fn values(&self) -> impl Iterator<Item = &f64> {
        self.entries.iter().map(|(_, v)| v)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The entries in insertion order.
    pub fn as_slice(&self) -> &[(String, f64)] {
        &self.entries
    }

    /// An unordered copy (for consumers keyed by name only).
    pub fn to_hash_map(&self) -> HashMap<String, f64> {
        self.entries.iter().cloned().collect()
    }
}

impl PartialEq for ParamMap {
    /// Order-sensitive, like comparing `list(d.items())`.
    fn eq(&self, other: &Self) -> bool {
        self.entries == other.entries
    }
}

impl Index<&str> for ParamMap {
    type Output = f64;

    fn index(&self, key: &str) -> &f64 {
        self.get(key)
            .unwrap_or_else(|| panic!("ParamMap has no key {key:?}"))
    }
}

impl FromIterator<(String, f64)> for ParamMap {
    /// `dict(pairs)`: a repeated key keeps its first position, last value.
    fn from_iter<I: IntoIterator<Item = (String, f64)>>(iter: I) -> Self {
        let mut map = Self::new();
        for (key, value) in iter {
            map.insert(key, value);
        }
        map
    }
}

impl Extend<(String, f64)> for ParamMap {
    /// `d.update(pairs)`.
    fn extend<I: IntoIterator<Item = (String, f64)>>(&mut self, iter: I) {
        for (key, value) in iter {
            self.insert(key, value);
        }
    }
}

impl From<HashMap<String, f64>> for ParamMap {
    /// An unordered map has no reference order; keys are taken sorted so the
    /// result is at least deterministic.
    fn from(map: HashMap<String, f64>) -> Self {
        let mut entries: Vec<(String, f64)> = map.into_iter().collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        entries.into_iter().collect()
    }
}

impl<'a> IntoIterator for &'a ParamMap {
    type Item = (&'a String, &'a f64);
    type IntoIter = std::iter::Map<
        std::slice::Iter<'a, (String, f64)>,
        fn(&'a (String, f64)) -> (&'a String, &'a f64),
    >;

    fn into_iter(self) -> Self::IntoIter {
        fn pair(entry: &(String, f64)) -> (&String, &f64) {
            (&entry.0, &entry.1)
        }
        self.entries
            .iter()
            .map(pair as fn(&'a (String, f64)) -> (&'a String, &'a f64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_dict_order_semantics() {
        let mut map = ParamMap::new();
        map.insert("b".into(), 1.0);
        map.insert("a".into(), 2.0);
        map.insert("c".into(), 3.0);
        // Re-assigning keeps the position.
        assert_eq!(map.insert("b".into(), 4.0), Some(1.0));
        assert_eq!(map.keys().cloned().collect::<Vec<_>>(), ["b", "a", "c"]);
        // pop + re-insert moves to the end; lookups stay consistent.
        assert_eq!(map.remove("b"), Some(4.0));
        assert_eq!(map["c"], 3.0);
        map.insert("b".into(), 5.0);
        assert_eq!(map.keys().cloned().collect::<Vec<_>>(), ["a", "c", "b"]);
        assert_eq!(map.setdefault("a".into(), 9.0), 2.0);
        assert_eq!(map.setdefault("d".into(), 9.0), 9.0);
        assert_eq!(map.get("b"), Some(&5.0));
        assert_eq!(map.len(), 4);
    }
}
