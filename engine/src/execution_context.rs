use crate::{
    prelude::*,
    scheme::{Field, List, Scheme, SchemeMismatchError},
    types::{GetType, LhsValue, LhsValueSeed, Type, TypeMismatchError},
    ListMatcher,
};
use alloc::borrow::Cow;
use core::fmt;
use core::fmt::Debug;
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq, Serializer};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// An error that occurs when setting the field value in the [`crate::ExecutionContext`].
#[derive(Debug, PartialEq, Eq, Error)]
pub enum SetFieldValueError {
    /// An error that occurs when trying to assign a value of the wrong type to a field.
    #[error("{0}")]
    TypeMismatchError(#[source] TypeMismatchError),

    /// An error that occurs when trying to set the value of a field from a different scheme.
    #[error("{0}")]
    SchemeMismatchError(#[source] SchemeMismatchError),
}

/// An error that occurs when previously defined list gets redefined.
#[derive(Debug, PartialEq, Eq, Error)]
#[error("Invalid list matcher {matcher} for list {list}")]
pub struct InvalidListMatcherError {
    matcher: String,
    list: String,
}

/// Marker in the `field_to_slot_idx` table of an [`ExecutionContext`] for a
/// field that has not been assigned a slot yet.
const NO_SLOT: u16 = u16::MAX;

/// An execution context stores an associated [`struct@crate::Scheme`] and a
/// set of runtime values to execute [`crate::Filter`] against.
///
/// It acts as a map in terms of public API, but provides a constant-time
/// index-based access to values for a filter during execution.
///
/// Values live in a compact slot array that only holds the fields which were
/// actually set, and a per-field table maps every scheme field to its slot.
/// This keeps the size of a context proportional to the number of fields in
/// use rather than to the size of the scheme.
#[derive(Debug)]
pub struct ExecutionContext<'e, U = ()> {
    scheme: &'e Scheme,
    /// Index into `slots` for each scheme field, keyed by [`Field::index`],
    /// or [`NO_SLOT`] if the field was never set.
    field_to_slot_idx: Box<[u16]>,
    /// Values of the fields that were set, in the order they were first set.
    slots: Vec<Option<LhsValue<'e>>>,
    list_matchers: Vec<Box<dyn ListMatcher>>,
    user_data: U,
}

impl<'e, U> ExecutionContext<'e, U> {
    /// Creates an execution context associated with a given scheme.
    ///
    /// This scheme will be used for resolving any field names and indices.
    pub fn new<'s: 'e>(scheme: &'s Scheme) -> Self
    where
        U: Default,
    {
        Self::new_with(scheme, Default::default)
    }

    /// Creates an execution context associated with a given scheme.
    ///
    /// This scheme will be used for resolving any field names and indices.
    /// Storage for every field of the scheme is reserved up front, so setting
    /// values never allocates.
    pub fn new_with<'s: 'e>(scheme: &'s Scheme, f: impl FnOnce() -> U) -> Self {
        Self::new_with_capacity(scheme, scheme.field_count(), f)
    }

    /// Creates an execution context associated with a given scheme, with
    /// storage reserved for `field_capacity` field values.
    ///
    /// Callers that only ever set a small subset of the scheme's fields can
    /// pass that subset's size to keep the context small. Setting more
    /// distinct fields than reserved still works, but grows the storage.
    pub fn new_with_capacity<'s: 'e>(
        scheme: &'s Scheme,
        field_capacity: usize,
        f: impl FnOnce() -> U,
    ) -> Self {
        assert!(
            scheme.field_count() < usize::from(NO_SLOT),
            "scheme has too many fields for the slot table"
        );
        ExecutionContext {
            scheme,
            field_to_slot_idx: vec![NO_SLOT; scheme.field_count()].into_boxed_slice(),
            slots: Vec::with_capacity(field_capacity),
            list_matchers: scheme
                .lists()
                .map(|list| list.definition().new_matcher())
                .collect(),
            user_data: f(),
        }
    }

    /// Returns the associated scheme.
    pub fn scheme(&self) -> &'e Scheme {
        self.scheme
    }

    /// Sets a runtime value for a given field name.
    pub fn set_field_value<'v: 'e, V: Into<LhsValue<'v>>>(
        &mut self,
        field: Field<'e>,
        value: V,
    ) -> Result<Option<LhsValue<'e>>, SetFieldValueError> {
        if !core::ptr::eq(self.scheme, field.scheme()) {
            return Err(SetFieldValueError::SchemeMismatchError(SchemeMismatchError));
        }
        let value = value.into();

        let field_type = field.get_type();
        let value_type = value.get_type();

        if field_type == value_type {
            Ok(match self.slot_idx(field) {
                Some(slot) => self.slots[slot].replace(value),
                None => {
                    // `slots` never outgrows the scheme, so the index fits in a u16.
                    self.field_to_slot_idx[field.index()] = self.slots.len() as u16;
                    self.slots.push(Some(value));
                    None
                }
            })
        } else {
            Err(SetFieldValueError::TypeMismatchError(TypeMismatchError {
                expected: field_type.into(),
                actual: value_type,
            }))
        }
    }

    /// Clears the runtime value of a given field name.
    pub fn clear_field_value(&mut self, field: Field<'e>) -> Result<(), SetFieldValueError> {
        if !core::ptr::eq(self.scheme, field.scheme()) {
            return Err(SetFieldValueError::SchemeMismatchError(SchemeMismatchError));
        }

        if let Some(slot) = self.slot_idx(field) {
            self.slots[slot] = None;
        }
        Ok(())
    }

    /// Get the value of a field.
    pub fn get_field_value(&self, field: Field<'_>) -> Option<&LhsValue<'e>> {
        assert!(self.scheme() == field.scheme());

        self.slot_idx(field)
            .and_then(|slot| self.slots[slot].as_ref())
    }

    /// Returns the slot assigned to `field`, if the field was ever set.
    #[inline]
    fn slot_idx(&self, field: Field<'_>) -> Option<usize> {
        match self.field_to_slot_idx[field.index()] {
            NO_SLOT => None,
            slot => Some(usize::from(slot)),
        }
    }

    #[inline]
    pub(crate) fn get_list_matcher_unchecked(&self, list: List<'_>) -> &dyn ListMatcher {
        debug_assert!(self.scheme() == list.scheme());

        &*self.list_matchers[list.index()]
    }

    /// Get the list matcher object for the specified list type.
    pub fn get_list_matcher(&self, list: List<'_>) -> &dyn ListMatcher {
        assert!(self.scheme() == list.scheme());

        &*self.list_matchers[list.index()]
    }

    /// Get the list matcher object for the specified list type.
    pub fn get_list_matcher_mut(&mut self, list: List<'_>) -> &mut dyn ListMatcher {
        assert!(self.scheme() == list.scheme());

        &mut *self.list_matchers[list.index()]
    }

    /// Get immutable reference to user data stored in
    /// this execution context with [`ExecutionContext::new_with`].
    #[inline]
    pub fn get_user_data(&self) -> &U {
        &self.user_data
    }

    /// Get mutable reference to user data stored in
    /// this execution context with [`ExecutionContext::new_with`].
    #[inline]
    pub fn get_user_data_mut(&mut self) -> &mut U {
        &mut self.user_data
    }

    /// Extract all values and list data into a new [`ExecutionContext`].
    #[inline]
    pub fn take_with<T>(self, default: impl Fn(U) -> T) -> ExecutionContext<'e, T> {
        ExecutionContext {
            scheme: self.scheme,
            field_to_slot_idx: self.field_to_slot_idx,
            slots: self.slots,
            list_matchers: self.list_matchers,
            user_data: default(self.user_data),
        }
    }

    /// Temporarily borrow all values and list data into a new [`ExecutionContext`].
    #[inline]
    pub fn borrow_with<'a, 'ne, T>(
        &'a mut self,
        user_data: T,
    ) -> ExecutionContextGuard<'a, 'e, 'ne, U, T>
    where
        'e: 'ne,
    {
        ExecutionContextGuard::new(self, user_data)
    }

    /// Clears the execution context, removing all values and lists
    /// while retaining the allocated memory.
    #[inline]
    pub fn clear(&mut self) {
        self.slots.clear();
        self.field_to_slot_idx.fill(NO_SLOT);
        self.list_matchers
            .iter_mut()
            .for_each(|list_matcher| list_matcher.clear());
    }
}

impl<U: PartialEq> PartialEq for ExecutionContext<'_, U> {
    fn eq(&self, other: &Self) -> bool {
        // Compare field by field: two contexts holding the same values may
        // have assigned their slots in a different order.
        self.scheme == other.scheme
            && self
                .scheme
                .fields()
                .all(|field| self.get_field_value(field) == other.get_field_value(field))
            && self.list_matchers == other.list_matchers
            && self.user_data == other.user_data
    }
}

/// Guard over a temporarily borrowed [`ExecutionContext`].
/// When the guard is dropped, the original [`ExecutionContext`]
/// is restored.
pub struct ExecutionContextGuard<'a, 'e, 'ne, U, T> {
    old: &'a mut ExecutionContext<'e, U>,
    new: ExecutionContext<'ne, T>,
}

impl<'a, 'e, 'ne, U, T> ExecutionContextGuard<'a, 'e, 'ne, U, T>
where
    'e: 'ne,
{
    fn new(old: &'a mut ExecutionContext<'e, U>, user_data: T) -> Self {
        let scheme = old.scheme();
        let field_to_slot_idx = core::mem::take(&mut old.field_to_slot_idx);
        let slots = core::mem::take(&mut old.slots);
        let list_matchers = core::mem::take(&mut old.list_matchers);

        let new = ExecutionContext {
            scheme,
            field_to_slot_idx,
            slots,
            list_matchers,
            user_data,
        };

        Self { old, new }
    }
}

impl<'ne, U, T> core::ops::Deref for ExecutionContextGuard<'_, '_, 'ne, U, T> {
    type Target = ExecutionContext<'ne, T>;

    fn deref(&self) -> &Self::Target {
        &self.new
    }
}

impl<U, T> core::ops::DerefMut for ExecutionContextGuard<'_, '_, '_, U, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.new
    }
}

impl<U, T> Drop for ExecutionContextGuard<'_, '_, '_, U, T> {
    fn drop(&mut self) {
        // take new values
        let mut slots = core::mem::take(&mut self.new.slots);

        // clear all the actual data (in order to preserve the backing storage without encountering
        // lifetime issues)
        slots.clear();
        let converted: Vec<_> = slots.into_iter().map(|_| unreachable!()).collect();
        self.old.slots = converted;

        // every slot is free again, so no field may point at one
        self.old.field_to_slot_idx = core::mem::take(&mut self.new.field_to_slot_idx);
        self.old.field_to_slot_idx.fill(NO_SLOT);

        self.old.list_matchers = core::mem::take(&mut self.new.list_matchers);
    }
}

#[derive(Serialize, Deserialize)]
struct ListData {
    #[serde(rename = "type")]
    ty: Type,
    data: serde_json::Value,
}

impl<'de, U> DeserializeSeed<'de> for &mut ExecutionContext<'de, U> {
    type Value = ();

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ExecutionContextVisitor<'de, 'a, U>(&'a mut ExecutionContext<'de, U>);

        impl<'de, U> Visitor<'de> for ExecutionContextVisitor<'de, '_, U> {
            type Value = ();

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a map of lhs value")
            }

            fn visit_map<M>(self, mut access: M) -> Result<(), M::Error>
            where
                M: MapAccess<'de>,
            {
                while let Some(key) = access.next_key::<Cow<'_, str>>()? {
                    if key == "$lists" {
                        // Deserialize lists
                        let vec = access.next_value::<Vec<ListData>>()?;
                        for ListData { ty, data } in vec.into_iter() {
                            let list = self.0.scheme.get_list(&ty).ok_or_else(|| {
                                de::Error::custom(format!("unknown list for type: {ty:?}"))
                            })?;
                            self.0.list_matchers[list.index()] = list
                                .definition()
                                .matcher_from_json_value(ty, data)
                                .map_err(|err| {
                                    de::Error::custom(format!(
                                        "failed to deserialize list matcher: {err:?}"
                                    ))
                                })?;
                        }
                    } else {
                        let field = self
                            .0
                            .scheme
                            .get_field(&key)
                            .map_err(|_| de::Error::custom(format!("unknown field: {key}")))?;
                        let value = access
                            .next_value_seed::<LhsValueSeed<'_>>(LhsValueSeed(&field.get_type()))?;
                        let field = self
                            .0
                            .scheme()
                            .get_field(&key)
                            .map_err(|_| de::Error::custom(format!("unknown field: {key}")))?;
                        self.0.set_field_value(field, value).map_err(|e| match e {
                            SetFieldValueError::TypeMismatchError(e) => de::Error::custom(format!(
                                "invalid type: {:?}, expected {:?}",
                                e.actual, e.expected
                            )),
                            SetFieldValueError::SchemeMismatchError(_) => unreachable!(),
                        })?;
                    }
                }

                Ok(())
            }
        }

        deserializer.deserialize_map(ExecutionContextVisitor(self))
    }
}

impl<'e, U> Serialize for ExecutionContext<'e, U> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.slots.len()))?;
        for field in self.scheme().fields() {
            if let Some(value) = self.get_field_value(field) {
                map.serialize_entry(field.name(), value)?;
            }
        }

        struct ListMatcherSlice<'a>(&'a Scheme, &'a [Box<dyn ListMatcher>]);

        impl Serialize for ListMatcherSlice<'_> {
            fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
            where
                S: Serializer,
            {
                let mut seq = serializer.serialize_seq(Some(self.1.len()))?;
                for list in self.0.lists() {
                    let data = self.1[list.index()].to_json_value();
                    if data != serde_json::Value::Null {
                        seq.serialize_element(&ListData {
                            ty: list.get_type(),
                            data,
                        })?;
                    }
                }
                seq.end()
            }
        }

        if !self.list_matchers.is_empty() {
            map.serialize_entry(
                "$lists",
                &ListMatcherSlice(self.scheme, &self.list_matchers),
            )?;
        }
        map.end()
    }
}

#[test]
fn test_field_value_type_mismatch() {
    use crate::types::Type;

    let scheme = Scheme! { foo: Int };

    let mut ctx = ExecutionContext::<()>::new(&scheme);

    assert_eq!(
        ctx.set_field_value(scheme.get_field("foo").unwrap(), LhsValue::Bool(false)),
        Err(SetFieldValueError::TypeMismatchError(TypeMismatchError {
            expected: Type::Int.into(),
            actual: Type::Bool,
        }))
    );
}

#[test]
fn test_scheme_mismatch() {
    let scheme = Scheme! { foo: Bool };

    let mut ctx = ExecutionContext::<()>::new(&scheme);

    let scheme2 = Scheme! { foo: Bool };

    assert_eq!(
        ctx.set_field_value(scheme2.get_field("foo").unwrap(), LhsValue::Bool(false)),
        Err(SetFieldValueError::SchemeMismatchError(
            SchemeMismatchError {}
        ))
    );
}

#[test]
fn test_serde() {
    use crate::lhs_types::{Array, Map};
    use crate::types::Type;
    use std::net::IpAddr;
    use std::str::FromStr;

    let mut scheme = Scheme::new();
    scheme.add_field("bool", Type::Bool).unwrap();
    scheme.add_field("ip", Type::Ip).unwrap();
    scheme.add_field("str", Type::Bytes).unwrap();
    scheme.add_field("bytes", Type::Bytes).unwrap();
    scheme.add_field("num", Type::Int).unwrap();
    scheme.add_field("min_num", Type::Int).unwrap();
    scheme.add_field("max_num", Type::Int).unwrap();
    scheme.add_field("ulong", Type::Ulong).unwrap();
    scheme
        .add_field("arr", Type::Array(Type::Bool.into()))
        .unwrap();
    scheme
        .add_field("map", Type::Map(Type::Int.into()))
        .unwrap();

    let mut ctx = ExecutionContext::<'_, ()>::new(&scheme);

    assert_eq!(
        ctx.set_field_value(scheme.get_field("bool").unwrap(), LhsValue::Bool(false)),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(
            scheme.get_field("ip").unwrap(),
            LhsValue::Ip(IpAddr::from_str("127.0.0.1").unwrap())
        ),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(scheme.get_field("str").unwrap(), "a string"),
        Ok(None),
    );
    assert_eq!(
        ctx.set_field_value(scheme.get_field("bytes").unwrap(), &b"a\xFF\xFFb"[..]),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(scheme.get_field("num").unwrap(), 42),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(scheme.get_field("min_num").unwrap(), i64::MIN),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(scheme.get_field("max_num").unwrap(), i64::MAX),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(scheme.get_field("ulong").unwrap(), 0x1_0000_0000u64),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(scheme.get_field("arr").unwrap(), {
            Array::from_iter([false, true])
        }),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(scheme.get_field("map").unwrap(), {
            let mut map = Map::new(Type::Int);
            map.insert(b"leet", 1337).unwrap();
            map.insert(b"tabs", 25).unwrap();
            map
        }),
        Ok(None),
    );

    let json = assert_json!(
        ctx,
        {
            "bool": false,
            "ip": "127.0.0.1",
            "str": "a string",
            "bytes": [97, 255, 255, 98],
            "num": 42,
            "min_num": i64::MIN,
            "max_num": i64::MAX,
            "ulong": 0x1_0000_0000u64,
            "arr": [false, true],
            "map": {
                "leet": 1337,
                "tabs": 25,
            }
        }
    )
    .to_string();

    let mut ctx2 = ExecutionContext::new(&scheme);
    let mut deserializer = serde_json::Deserializer::from_str(&json);
    ctx2.deserialize(&mut deserializer).unwrap();
    assert_eq!(ctx, ctx2);

    let mut ctx2 = ExecutionContext::new(&scheme);
    let mut deserializer = serde_json::Deserializer::from_slice(json.as_bytes());
    ctx2.deserialize(&mut deserializer).unwrap();
    assert_eq!(ctx, ctx2);

    let mut ctx3 = ExecutionContext::new(&scheme);
    let mut deserializer = serde_json::Deserializer::from_reader(json.as_bytes());
    ctx3.deserialize(&mut deserializer).unwrap();
    assert_eq!(ctx, ctx3);

    assert_eq!(
        ctx.set_field_value(scheme.get_field("map").unwrap(), {
            let mut map = Map::new(Type::Int);
            map.insert(b"leet", 1337).unwrap();
            map.insert(b"tabs", 25).unwrap();
            map.insert(b"a\xFF\xFFb", 17).unwrap();
            map
        }),
        Ok(Some({
            let mut map = Map::new(Type::Int);
            map.insert(b"leet", 1337).unwrap();
            map.insert(b"tabs", 25).unwrap();
            map.into()
        })),
    );

    let json = assert_json!(
        ctx,
        {
            "bool": false,
            "ip": "127.0.0.1",
            "str": "a string",
            "bytes": [97, 255, 255, 98],
            "num": 42,
            "min_num": i64::MIN,
            "max_num": i64::MAX,
            "ulong": 0x1_0000_0000u64,
            "arr": [false, true],
            "map": [
                [[97, 255, 255, 98], 17],
                ["leet", 1337],
                ["tabs", 25]
            ]
        }
    )
    .to_string();

    let mut ctx2 = ExecutionContext::new(&scheme);
    let mut deserializer = serde_json::Deserializer::from_str(&json);
    ctx2.deserialize(&mut deserializer).unwrap();
    assert_eq!(ctx, ctx2);

    let mut ctx2 = ExecutionContext::new(&scheme);
    let mut deserializer = serde_json::Deserializer::from_slice(json.as_bytes());
    ctx2.deserialize(&mut deserializer).unwrap();
    assert_eq!(ctx, ctx2);

    let mut ctx3 = ExecutionContext::new(&scheme);
    let mut deserializer = serde_json::Deserializer::from_reader(json.as_bytes());
    ctx3.deserialize(&mut deserializer).unwrap();
    assert_eq!(ctx, ctx3);
}

#[test]
fn test_clear() {
    use crate::types::Type;
    use std::net::IpAddr;
    use std::str::FromStr;

    let mut scheme = Scheme::new();
    scheme.add_field("bool", Type::Bool).unwrap();
    scheme.add_field("ip", Type::Ip).unwrap();

    let bool_field = scheme.get_field("bool").unwrap();
    let ip_field = scheme.get_field("ip").unwrap();

    let mut ctx = ExecutionContext::<'_, ()>::new(&scheme);

    assert_eq!(
        ctx.set_field_value(bool_field, LhsValue::Bool(false)),
        Ok(None),
    );

    assert_eq!(
        ctx.set_field_value(
            ip_field,
            LhsValue::Ip(IpAddr::from_str("127.0.0.1").unwrap())
        ),
        Ok(None),
    );

    assert_eq!(
        ctx.get_field_value(bool_field),
        Some(&LhsValue::Bool(false))
    );
    assert_eq!(
        ctx.get_field_value(ip_field),
        Some(&LhsValue::Ip(IpAddr::from_str("127.0.0.1").unwrap()))
    );

    ctx.clear();

    assert_eq!(ctx.get_field_value(bool_field), None);
    assert_eq!(ctx.get_field_value(ip_field), None);
}

#[test]
fn test_field_capacity() {
    use crate::types::Type;

    let mut scheme = Scheme::new();
    scheme.add_field("a", Type::Int).unwrap();
    scheme.add_field("b", Type::Int).unwrap();
    scheme.add_field("c", Type::Int).unwrap();

    let a = scheme.get_field("a").unwrap();
    let b = scheme.get_field("b").unwrap();
    let c = scheme.get_field("c").unwrap();

    // Only two of the three fields get set, so two slots are enough.
    let mut ctx = ExecutionContext::<'_, ()>::new_with_capacity(&scheme, 2, || ());
    let capacity = ctx.slots.capacity();

    assert_eq!(ctx.set_field_value(c, 3), Ok(None));
    assert_eq!(ctx.set_field_value(a, 1), Ok(None));
    assert_eq!(ctx.set_field_value(a, 11), Ok(Some(LhsValue::Int(1))));
    assert_eq!(ctx.slots.capacity(), capacity);

    assert_eq!(ctx.get_field_value(a), Some(&LhsValue::Int(11)));
    assert_eq!(ctx.get_field_value(b), None);
    assert_eq!(ctx.get_field_value(c), Some(&LhsValue::Int(3)));

    // A third distinct field grows the storage instead of failing.
    assert_eq!(ctx.set_field_value(b, 2), Ok(None));
    assert_eq!(ctx.get_field_value(b), Some(&LhsValue::Int(2)));
    assert_eq!(ctx.slots.len(), 3);

    // Clearing one field keeps its slot, clearing the context frees them all.
    ctx.clear_field_value(a).unwrap();
    assert_eq!(ctx.get_field_value(a), None);
    assert_eq!(ctx.set_field_value(a, 111), Ok(None));
    assert_eq!(ctx.slots.len(), 3);

    ctx.clear();
    assert_eq!(ctx.slots.len(), 0);
    assert_eq!(ctx.get_field_value(a), None);
    assert_eq!(ctx.get_field_value(c), None);
}

#[test]
fn test_borrow_with_resets_slots() {
    use crate::types::Type;

    let mut scheme = Scheme::new();
    scheme.add_field("a", Type::Int).unwrap();
    scheme.add_field("b", Type::Int).unwrap();
    scheme.add_field("c", Type::Int).unwrap();

    let a = scheme.get_field("a").unwrap();
    let b = scheme.get_field("b").unwrap();
    let c = scheme.get_field("c").unwrap();

    let mut ctx = ExecutionContext::<'_, ()>::new(&scheme);
    assert_eq!(ctx.set_field_value(b, 2), Ok(None));

    {
        // The borrowed context sees the outer values and can add its own.
        let mut ctx = ctx.borrow_with(());
        assert_eq!(ctx.get_field_value(b), Some(&LhsValue::Int(2)));
        assert_eq!(ctx.set_field_value(c, 3), Ok(None));
        assert_eq!(ctx.set_field_value(a, 1), Ok(None));
        assert_eq!(ctx.slots.len(), 3);
    }

    // Dropping the guard frees every slot and every field-to-slot mapping,
    // so the outer context is empty and every field starts a fresh slot.
    assert_eq!(ctx.slots.len(), 0);
    assert!(ctx.field_to_slot_idx.iter().all(|&slot| slot == NO_SLOT));
    assert_eq!(ctx.get_field_value(a), None);
    assert_eq!(ctx.get_field_value(b), None);
    assert_eq!(ctx.get_field_value(c), None);

    assert_eq!(ctx.set_field_value(c, 30), Ok(None));
    assert_eq!(ctx.set_field_value(a, 10), Ok(None));
    assert_eq!(ctx.get_field_value(a), Some(&LhsValue::Int(10)));
    assert_eq!(ctx.get_field_value(b), None);
    assert_eq!(ctx.get_field_value(c), Some(&LhsValue::Int(30)));
    assert_eq!(ctx.slots.len(), 2);
}

#[test]
fn test_context_reuse() {
    use crate::types::Type;

    let mut scheme = Scheme::new();
    scheme.add_field("bytes", Type::Bytes).unwrap();

    let bytes_field = scheme.get_field("bytes").unwrap();

    let mut ctx = ExecutionContext::<'_, ()>::new(&scheme);
    let vec_addr = ctx.slots.as_ptr();

    {
        let bla = "example.org".to_string();
        {
            let mut ctx = ctx.borrow_with(());
            assert_eq!(ctx.slots.as_ptr(), vec_addr);

            assert_eq!(
                ctx.set_field_value(bytes_field, bla.as_str().as_bytes()),
                Ok(None),
            );
            assert_eq!(
                ctx.get_field_value(bytes_field),
                Some(&LhsValue::Bytes(bla.as_bytes().into()))
            );
        }
        let bla = "anotherone.org".to_string();
        {
            let mut ctx = ctx.borrow_with(());
            assert_eq!(ctx.slots.as_ptr(), vec_addr);

            assert_eq!(
                ctx.set_field_value(bytes_field, bla.as_str().as_bytes()),
                Ok(None),
            );
            assert_eq!(
                ctx.get_field_value(bytes_field),
                Some(&LhsValue::Bytes(bla.as_bytes().into()))
            );
        }
        assert_eq!(ctx.slots.as_ptr(), vec_addr);
        assert_eq!(ctx.get_field_value(bytes_field), None);
    }
}
