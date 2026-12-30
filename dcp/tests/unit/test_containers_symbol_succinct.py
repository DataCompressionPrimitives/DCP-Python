"""Tests for arrays, objects, iterators, symbols and succinct structures."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Iterable, Iterator
from typing import Protocol, cast

import pytest

from dcp.entities.array import Array, IndexedArray, SparseArray, SparseArraySupport
from dcp.entities.bit import BitStreamSerializable
from dcp.entities.iterator import InterleavingIterator, SlurmIterator, ZigZagIterator
from dcp.entities.object import MapSerDe, ObjectSerDe
from dcp.entities.primitives import UnsignedInteger
from dcp.entities.succinct import (
    CompressedQuerySupport,
    RankSelectBitVector,
    WaveletTree,
)
from dcp.entities.symbol import (
    StringTrie,
    Symbol,
    SymbolIterator,
    SymbolMultiton,
    SymbolSequenceCodec,
    SymbolState,
    SymbolTable,
    Trie,
)
from dcp.errors import IndexOutOfBoundsError, InvalidArgumentError
from dcp.io import BitInputStream, BitOutputStream
from dcp.io.impl import (
    ByteArrayBitInputStream,
    ByteArrayBitOutputStream,
    MockBitInputStream,
    MockBitOutputStream,
)
from dcp.util import zigzag_decode, zigzag_encode

LONG_MAX = (1 << 63) - 1
LONG_MIN = -(1 << 63)
INT_MAX = (1 << 31) - 1
INT_MIN = -(1 << 31)


class SampleSymbol(Symbol):
    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        return None


class ByteValue(BitStreamSerializable):
    def __init__(self, value: int = 0) -> None:
        self.value = value

    def read_from(self, input_stream: BitInputStream) -> ByteValue:
        return ByteValue(UnsignedInteger.read_from(input_stream, 8).value)

    def write_to(self, bit_output_stream: BitOutputStream) -> None:
        UnsignedInteger(self.value, 8).write_to(bit_output_stream)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ByteValue) and self.value == other.value

    def __hash__(self) -> int:
        return hash(self.value)


class _RoaringLike(Protocol):
    def add(self, value: int) -> None: ...

    def to_list(self) -> list[int]: ...

    def contains(self, value: int) -> bool: ...


def _u(value: int, bits: int = 8) -> UnsignedInteger:
    return UnsignedInteger(value, bits)


def _load_canonical_huffman_available() -> bool:
    try:
        module = importlib.import_module("dcp.entities.codes")
        if hasattr(module, "CanonicalHuffman"):
            return True
    except ImportError:
        pass
    try:
        submodule = importlib.import_module("dcp.entities.codes.statistical.canonical_huffman")
        return hasattr(submodule, "CanonicalHuffman")
    except ImportError:
        return False


def _load_roaring_bitmap() -> type[_RoaringLike] | None:
    module_names = (
        "dcp.entities.codes",
        "dcp.entities.codes.dictionary",
        "dcp.entities.codes.dictionary.roaring_bitmap",
    )
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        cls = getattr(module, "RoaringBitmap", None)
        if cls is not None and hasattr(cls, "to_list"):
            return cast(type[_RoaringLike], cls)
    return None


def test_array_sequence_operations_and_wire_roundtrip() -> None:
    array = Array(_u(0), [_u(1), _u(2), _u(255)])
    assert len(array) == 3
    assert array.size == 3
    assert array[1] == _u(2)
    assert array.get(2) == _u(255)
    assert array[0:2] == [_u(1), _u(2)]
    assert list(array) == [_u(1), _u(2), _u(255)]
    assert _u(2) in array
    assert [item.value for item in array.values] == [1, 2, 255]
    assert array.prototype == _u(0)

    array.append(_u(4))
    array.add(_u(5))
    assert len(array) == 5
    with pytest.raises(IndexOutOfBoundsError):
        _ = array[-1]
    with pytest.raises(IndexOutOfBoundsError):
        _ = array[99]
    with pytest.raises(InvalidArgumentError):
        Array(cast(UnsignedInteger, None), [])
    with pytest.raises(InvalidArgumentError):
        array.append(cast(UnsignedInteger, None))

    output = MockBitOutputStream()
    array.write_to(output)
    bits = output.bit_string()
    assert bits.startswith(f"{len(array):032b}")
    decoded = Array.read_from(MockBitInputStream(bits), _u(0))
    assert decoded == array
    assert list(decoded) == list(array)

    empty = Array(_u(0))
    empty_output = MockBitOutputStream()
    empty.write_to(empty_output)
    assert Array.read_from(MockBitInputStream(empty_output.bit_string()), _u(0)) == empty

    count_too_large = f"{1 << 31:032b}"
    with pytest.raises(InvalidArgumentError):
        Array.read_from(MockBitInputStream(count_too_large), _u(0))


def test_array_supports_instance_read_from_prototype() -> None:
    array = Array(ByteValue(0), [ByteValue(7), ByteValue(8)])
    output = MockBitOutputStream()
    array.write_to(output)
    decoded = Array.read_from(MockBitInputStream(output.bit_string()), ByteValue())
    assert decoded.values == [ByteValue(7), ByteValue(8)]


def test_indexed_array_mapping_and_wire_roundtrip() -> None:
    indexed: IndexedArray[UnsignedInteger] = IndexedArray(_u(0))
    indexed.put(5, _u(12))
    indexed.put(2, _u(34))
    assert len(indexed) == 2
    assert indexed.size == 2
    assert indexed.contains_index(5)
    assert indexed[5] == _u(12)
    assert indexed.get(3) is None
    assert indexed.get(3, _u(9)) == _u(9)
    assert list(indexed) == [2, 5]
    assert list(indexed.entries) == [2, 5]
    assert 5 in indexed
    assert 3 not in indexed
    assert "x" not in indexed

    indexed[7] = _u(70)
    assert indexed.remove(7) == _u(70)
    assert indexed.remove(7) is None
    indexed[7] = _u(71)
    del indexed[7]
    with pytest.raises(KeyError):
        _ = indexed[7]
    with pytest.raises(KeyError):
        del indexed[7]
    with pytest.raises(InvalidArgumentError):
        indexed.put(-1, _u(1))
    with pytest.raises(InvalidArgumentError):
        indexed.put(1 << 31, _u(1))
    with pytest.raises(InvalidArgumentError):
        indexed.put(1, cast(UnsignedInteger, None))
    with pytest.raises(InvalidArgumentError):
        IndexedArray(cast(UnsignedInteger, None))

    output = MockBitOutputStream()
    indexed.write_to(output)
    decoded = IndexedArray.read_from(MockBitInputStream(output.bit_string()), _u(0))
    assert decoded.size == 2
    assert decoded.get(5) == _u(12)
    assert decoded.get(2) == _u(34)
    assert list(decoded.entries) == [2, 5]

    malformed = f"{1:032b}{1 << 31:032b}"
    with pytest.raises(InvalidArgumentError):
        IndexedArray.read_from(MockBitInputStream(malformed), _u(0))


def test_sparse_array_set_get_entries_and_wire_roundtrip() -> None:
    default_value = _u(0)
    sparse: SparseArray[UnsignedInteger] = SparseArray(_u(0), 10, default_value)
    sparse.set(3, _u(7))
    sparse.set(5, default_value)
    sparse.set(9, _u(255))
    assert len(sparse) == 10
    assert sparse.length == 10
    assert sparse.sparse_size == 2
    assert sparse.default_value == default_value
    assert sparse.get(0) == default_value
    assert sparse.get(3) == _u(7)
    assert sparse[3] == _u(7)
    assert list(sparse.entries) == [3, 9]
    assert list(sparse) == [
        _u(0),
        _u(0),
        _u(0),
        _u(7),
        _u(0),
        _u(0),
        _u(0),
        _u(0),
        _u(0),
        _u(255),
    ]
    assert 0 in sparse
    assert 10 not in sparse

    sparse[9] = default_value
    assert sparse.sparse_size == 1
    sparse[9] = _u(255)
    with pytest.raises(IndexOutOfBoundsError):
        sparse.get(10)
    with pytest.raises(IndexOutOfBoundsError):
        sparse.get(-1)
    with pytest.raises(IndexOutOfBoundsError):
        sparse.set(10, _u(1))
    with pytest.raises(InvalidArgumentError):
        sparse.set(1, cast(UnsignedInteger, None))
    with pytest.raises(InvalidArgumentError):
        SparseArray(cast(UnsignedInteger, None))
    with pytest.raises(InvalidArgumentError):
        SparseArray(_u(0), 5, cast(UnsignedInteger, None))
    with pytest.raises(InvalidArgumentError):
        SparseArray(_u(0), -1, _u(0))
    with pytest.raises(InvalidArgumentError):
        SparseArray(_u(0), 1 << 31, _u(0))

    empty: SparseArray[UnsignedInteger] = SparseArray(_u(0))
    assert empty.length == 0
    assert empty.default_value == _u(0)
    assert empty.sparse_size == 0

    output = MockBitOutputStream()
    sparse.write_to(output)
    decoded = SparseArray.read_from(MockBitInputStream(output.bit_string()), _u(0))
    assert decoded.length == 10
    assert decoded.get(0) == default_value
    assert decoded.get(3) == _u(7)
    assert decoded.get(9) == _u(255)
    assert decoded.sparse_size == 2

    malformed_length = f"{1 << 31:032b}"
    with pytest.raises(InvalidArgumentError):
        SparseArray.read_from(MockBitInputStream(malformed_length), _u(0))
    malformed_index = f"{10:032b}{0:08b}{1:032b}{10:032b}"
    with pytest.raises(InvalidArgumentError):
        SparseArray.read_from(MockBitInputStream(malformed_index), _u(0))


def test_sparse_array_support_sorts_entries_and_validates() -> None:
    entries = {9: _u(90), 2: _u(20)}
    output = MockBitOutputStream()
    SparseArraySupport.write_entries(output, entries)
    assert output.bit_string().startswith(f"{2:032b}{2:032b}")
    decoded = SparseArraySupport.read_entries(MockBitInputStream(output.bit_string()), _u(0), 10)
    assert decoded == {2: _u(20), 9: _u(90)}
    assert list(decoded) == [2, 9]
    with pytest.raises(InvalidArgumentError):
        SparseArraySupport.write_entries(MockBitOutputStream(), cast(dict[int, UnsignedInteger], None))
    with pytest.raises(TypeError):
        SparseArraySupport()


def test_map_ser_de_preserves_order_and_roundtrips() -> None:
    mapping: MapSerDe[UnsignedInteger, UnsignedInteger] = MapSerDe(_u(0), _u(0))
    assert mapping.put(_u(2), _u(20)) is None
    assert mapping.put(_u(1), _u(10)) is None
    assert mapping.put(_u(2), _u(22)) == _u(20)
    assert len(mapping) == 2
    assert mapping.size == 2
    assert mapping.get(_u(1)) == _u(10)
    assert mapping[_u(2)] == _u(22)
    assert list(mapping) == [_u(2), _u(1)]
    assert [key.value for key in mapping] == [2, 1]
    assert mapping.entries == [(_u(2), _u(22)), (_u(1), _u(10))]
    assert _u(1) in mapping
    mapping[_u(3)] = _u(30)
    del mapping[_u(3)]
    with pytest.raises(KeyError):
        _ = mapping[_u(3)]
    with pytest.raises(KeyError):
        del mapping[_u(3)]
    with pytest.raises(InvalidArgumentError):
        mapping.put(cast(UnsignedInteger, None), _u(1))
    with pytest.raises(InvalidArgumentError):
        mapping.put(_u(1), cast(UnsignedInteger, None))
    with pytest.raises(InvalidArgumentError):
        MapSerDe(cast(UnsignedInteger, None), _u(0))
    with pytest.raises(InvalidArgumentError):
        MapSerDe(_u(0), cast(UnsignedInteger, None))

    output = MockBitOutputStream()
    mapping.write_to(output)
    assert output.bit_string().startswith(f"{2:032b}")
    decoded = MapSerDe.read_from(MockBitInputStream(output.bit_string()), _u(0), _u(0))
    assert decoded.entries == [(_u(2), _u(22)), (_u(1), _u(10))]
    assert list(decoded) == [_u(2), _u(1)]

    count_too_large = f"{1 << 31:032b}"
    with pytest.raises(InvalidArgumentError):
        MapSerDe.read_from(MockBitInputStream(count_too_large), _u(0), _u(0))


def test_object_ser_de_roundtrips_supported_values_and_tags() -> None:
    values: list[object] = [
        None,
        True,
        False,
        -123456,
        INT_MIN,
        INT_MAX,
        LONG_MIN,
        LONG_MAX,
        1 << 40,
        math.pi,
        "hello object",
        "caf\u00e9 \U0001f600",
        b"",
        bytes([1, 2, 3, 255]),
    ]
    for value in values:
        output = ByteArrayBitOutputStream()
        ObjectSerDe.write_to(output, value)
        encoded = output.to_bytes()
        decoded = ObjectSerDe.read_from(ByteArrayBitInputStream(encoded))
        assert decoded == value

    tags: list[tuple[object, str]] = [
        (None, "00000000"),
        (True, "00000001"),
        (False, "00000001"),
        (1, "00000010"),
        (1 << 40, "00000011"),
        (1.5, "00000100"),
        ("a", "00000101"),
        (b"a", "00000110"),
    ]
    for value, expected_tag in tags:
        tag_output = MockBitOutputStream()
        ObjectSerDe.write_to(tag_output, value)
        assert tag_output.bit_string().startswith(expected_tag)

    with pytest.raises(InvalidArgumentError):
        ObjectSerDe.write_to(MockBitOutputStream(), object())
    with pytest.raises(InvalidArgumentError):
        ObjectSerDe.write_to(MockBitOutputStream(), 1 << 63)
    with pytest.raises(InvalidArgumentError):
        ObjectSerDe.read_from(ByteArrayBitInputStream(b"\x63"))
    with pytest.raises(InvalidArgumentError):
        ObjectSerDe.read_from(ByteArrayBitInputStream(bytes([5, 10, 0, 0, 0, 1])))


def test_interleaving_iterator_variants_and_validation() -> None:
    first = [1, 2, 3]
    second = [4, 5, 6, 7]
    third = [8, 9, 10]

    assert list(InterleavingIterator(1, first, second)) == [
        1,
        4,
        2,
        5,
        3,
        6,
        7,
    ]
    assert list(InterleavingIterator(2, first, third)) == [
        1,
        2,
        8,
        9,
        3,
        10,
    ]
    assert list(InterleavingIterator(2, first, [])) == [1, 2, 3]
    assert list(InterleavingIterator(1)) == []
    nested_sources = cast(Iterable[int], [[1, 2], [3]])
    assert list(InterleavingIterator(1, nested_sources)) == [1, 3, 2]
    assert list(InterleavingIterator(1, (item for item in first), second)) == [
        1,
        4,
        2,
        5,
        3,
        6,
        7,
    ]

    iterator = InterleavingIterator(1, first, second)
    assert iter(iterator) is iterator
    with pytest.raises(InvalidArgumentError):
        InterleavingIterator(0, first)
    with pytest.raises(InvalidArgumentError):
        InterleavingIterator(1, cast(Iterable[int], None))
    for _ in range(7):
        next(iterator)
    with pytest.raises(StopIteration):
        next(iterator)


def test_slurm_iterator_permutation_and_validation() -> None:
    size = 10
    default_iterator = SlurmIterator(size)
    values = list(default_iterator)
    assert len(values) == size
    assert sorted(values) == list(range(size))
    assert len(set(values)) == size
    assert list(SlurmIterator(10, 3)) == [0, 3, 6, 9, 2, 5, 8, 1, 4, 7]
    assert list(SlurmIterator(0)) == []
    assert list(SlurmIterator(1)) == [0]
    assert list(SlurmIterator(0, -5)) == []

    iterator = SlurmIterator(2, 1)
    assert iter(iterator) is iterator
    assert next(iterator) == 0
    assert next(iterator) == 1
    with pytest.raises(StopIteration):
        next(iterator)
    with pytest.raises(InvalidArgumentError):
        SlurmIterator(-1)
    with pytest.raises(InvalidArgumentError):
        SlurmIterator(10, 0)
    with pytest.raises(InvalidArgumentError):
        SlurmIterator(10, 2)


def test_zigzag_iterator_sequence_and_validation() -> None:
    iterator = ZigZagIterator(8)
    assert iter(iterator) is iterator
    assert list(iterator) == [0, -1, 1, -2, 2, -3, 3, -4]
    assert list(ZigZagIterator(0)) == []
    default_iterator = ZigZagIterator()
    assert [next(default_iterator) for _ in range(6)] == [
        0,
        -1,
        1,
        -2,
        2,
        -3,
    ]
    with pytest.raises(InvalidArgumentError):
        ZigZagIterator(-1)
    for value in (0, 1, -1, 2, -2, LONG_MAX, LONG_MIN, 123456789, -123456789):
        assert zigzag_decode(zigzag_encode(value)) == value


def test_symbol_state_and_symbol_counters() -> None:
    state = SymbolState(4)
    assert state.index_value == 4
    assert state.key == 4
    assert state.number_of_occurrences == 0
    assert state.increment_and_get() == 1
    assert state.increment_and_get() == 2
    assert state.occurrences == 2
    assert state.number_of_occurences == 2

    symbol = SampleSymbol(7)
    assert symbol.index_value == 7
    assert symbol.key == 7
    assert symbol.number_of_occurrences == 0
    assert symbol.increment_and_get() == 1
    assert symbol.increment_and_get() == 2
    assert symbol.number_of_occurences == 2
    assert symbol.symbol_state is symbol.state
    assert symbol.state.index_value == 7


def test_trie_insert_lookup_codes_and_prefix() -> None:
    trie: Trie[int] = Trie()
    trie.insert(b"ab", 2, 7)
    trie.insert(b"abcd", 4, 9)
    trie.insert([98, 97], 2, 11)
    trie.insert(b"ab", 2, 7)
    assert len(trie) == 3
    assert trie.size == 3
    assert trie.contains(b"ab")
    assert b"ab" in trie
    assert trie.contains([98, 97])
    assert not trie.contains(b"abc")
    assert trie.starts_with(b"ab")
    assert not trie.starts_with(b"zz")
    assert trie.starts_with([])
    assert trie.code_for(b"ab", 2) == 7
    assert trie.code_for(b"abc", 2) == 7
    assert trie.code_for(b"abc") == -1
    assert trie.code_for(b"zz", 2) == -1
    assert trie.longest_prefix_length(b"abcde", 0) == 4
    assert trie.longest_prefix_length(b"zab", 1) == 2
    assert trie.longest_prefix_length(b"abcde") == 4
    with pytest.raises(InvalidArgumentError):
        trie.insert(b"ab", 3)
    with pytest.raises(InvalidArgumentError):
        trie.insert(b"ab", -1)
    with pytest.raises(InvalidArgumentError):
        trie.longest_prefix_length(b"abc", 4)
    with pytest.raises(InvalidArgumentError):
        trie.longest_prefix_length(b"abc", -1)
    trie.clear()
    assert len(trie) == 0
    assert not trie.contains(b"ab")
    assert not trie.starts_with(b"a")

    text_trie: Trie[str] = Trie()
    text_trie.insert("hello")
    assert "hello" in text_trie
    assert text_trie.code_for("hello") == -1


def test_string_trie_operations_serialization_and_validation() -> None:
    trie = StringTrie()
    trie.insert("car")
    trie.insert("cat")
    trie.insert("cart")
    trie.insert("dog")
    assert len(trie) == 4
    assert trie.size == 4
    assert trie.contains("car")
    assert trie.contains("cart")
    assert "car" in trie
    assert "ca" not in trie
    assert not trie.contains("ca")
    assert trie.starts_with("ca")
    assert trie.starts_with("do")
    assert not trie.starts_with("dx")
    assert trie.words == ["car", "cat", "cart", "dog"]
    assert list(trie) == ["car", "cat", "cart", "dog"]
    trie.insert("car")
    assert trie.size == 4
    with pytest.raises(InvalidArgumentError):
        trie.insert(cast(str, None))

    output = MockBitOutputStream()
    trie.write_to(output)
    decoded = StringTrie.read_from(MockBitInputStream(output.bit_string()))
    assert decoded.size == 4
    assert decoded.contains("car")
    assert decoded.contains("cat")
    assert decoded.contains("cart")
    assert decoded.contains("dog")
    assert not decoded.contains("ca")
    assert decoded.words == ["car", "cat", "cart", "dog"]

    unicode_trie = StringTrie()
    unicode_trie.insert("caf\u00e9")
    unicode_trie.insert("\U0001f600")
    unicode_output = ByteArrayBitOutputStream()
    unicode_trie.write_to(unicode_output)
    unicode_decoded = StringTrie.read_from(ByteArrayBitInputStream(unicode_output.to_bytes()))
    assert unicode_decoded.words == ["caf\u00e9", "\U0001f600"]

    trie.clear()
    assert trie.size == 0
    assert trie.words == []
    malformed = f"{1:032b}{1 << 31:032b}"
    with pytest.raises(InvalidArgumentError):
        StringTrie.read_from(MockBitInputStream(malformed))


def test_symbol_table_codes_occurrences_and_roundtrip() -> None:
    table = SymbolTable()
    assert table.add("alpha") == 0
    assert table.add("beta") == 1
    assert table.add("alpha") == 0
    assert len(table) == 2
    assert table.size == 2
    assert table.get_occurrences(0) == 2
    assert table.get_occurrences(1) == 1
    assert table.get_symbol(1) == "beta"
    assert table[0] == "alpha"
    assert table.get_code("alpha") == 0
    assert table.get_code("missing") is None
    assert table.symbols == ["alpha", "beta"]
    assert list(table) == ["alpha", "beta"]
    assert "alpha" in table
    assert "missing" not in table
    with pytest.raises(IndexOutOfBoundsError):
        table.get_symbol(-1)
    with pytest.raises(IndexOutOfBoundsError):
        table.get_symbol(2)
    with pytest.raises(IndexOutOfBoundsError):
        table.get_occurrences(2)
    with pytest.raises(InvalidArgumentError):
        table.add(cast(str, None))

    output = MockBitOutputStream()
    table.write_to(output)
    decoded = SymbolTable.read_from(MockBitInputStream(output.bit_string()))
    assert decoded.size == 2
    assert decoded.get_code("alpha") == 0
    assert decoded.get_code("beta") == 1
    assert decoded.get_occurrences(0) == 2
    assert decoded.get_occurrences(1) == 1
    assert decoded.symbols == ["alpha", "beta"]

    empty = SymbolTable()
    empty_output = MockBitOutputStream()
    empty.write_to(empty_output)
    decoded_empty = SymbolTable.read_from(MockBitInputStream(empty_output.bit_string()))
    assert decoded_empty.size == 0

    malformed = f"{1 << 31:032b}"
    with pytest.raises(InvalidArgumentError):
        SymbolTable.read_from(MockBitInputStream(malformed))


def test_symbol_multiton_bijection_and_iterator() -> None:
    multiton: SymbolMultiton[int, SampleSymbol] = SymbolMultiton(SampleSymbol)
    first = multiton.intern(3)
    assert first.index_value == 3
    assert multiton.size == 1
    assert len(multiton) == 1
    assert multiton.contains_key(3)
    assert 3 in multiton
    assert not multiton.contains_key(4)
    assert multiton.get(3) is first
    assert multiton.get(4) is None
    assert multiton.key_of(first) == 3
    assert multiton.contains(first)
    assert not multiton.contains(SampleSymbol(3))
    assert multiton.intern(3) is first
    assert multiton.symbols == [first]
    assert list(multiton) == [first]

    with pytest.raises(InvalidArgumentError):
        multiton.key_of(SampleSymbol(3))
    with pytest.raises(InvalidArgumentError):
        multiton.intern(cast(int, None))
    with pytest.raises(InvalidArgumentError):
        SymbolMultiton(cast(Callable[[int], SampleSymbol], None))

    lazy = multiton.iterator([1, 3, 2])
    assert isinstance(lazy, SymbolIterator)
    assert multiton.size == 1
    assert next(lazy).index_value == 1
    assert multiton.size == 2
    assert next(lazy).index_value == 3
    assert next(lazy).index_value == 2
    assert multiton.size == 3
    with pytest.raises(StopIteration):
        next(lazy)
    assert multiton.intern(1).index_value == 1
    assert isinstance(lazy, Iterator)


def test_symbol_multiton_creator_failures() -> None:
    shared = SampleSymbol(1)

    def reuse(key: int) -> SampleSymbol:
        return shared

    multiton: SymbolMultiton[int, SampleSymbol] = SymbolMultiton(reuse)
    assert multiton.intern(1) is shared
    with pytest.raises(InvalidArgumentError):
        multiton.intern(2)

    def none_creator(key: int) -> SampleSymbol:
        return cast(SampleSymbol, None)

    none_multiton: SymbolMultiton[int, SampleSymbol] = SymbolMultiton(none_creator)
    with pytest.raises(InvalidArgumentError):
        none_multiton.intern(1)


def test_symbol_sequence_codec_roundtrip_when_codes_available() -> None:
    if not _load_canonical_huffman_available():
        pytest.skip("dcp.entities.codes.CanonicalHuffman is not available yet")

    def factory(key: int) -> SampleSymbol:
        return SampleSymbol(key)

    codec = SymbolSequenceCodec(factory)
    symbols = [SampleSymbol(2), SampleSymbol(1), SampleSymbol(2), SampleSymbol(2), SampleSymbol(1)]
    output = ByteArrayBitOutputStream()
    codec.write_to(output, symbols)
    decoded: list[SampleSymbol] = codec.read_from(ByteArrayBitInputStream(output.to_bytes()))
    assert [symbol.index_value for symbol in decoded] == [2, 1, 2, 2, 1]

    empty_output = ByteArrayBitOutputStream()
    codec.write_to(empty_output, [])
    assert codec.read_from(ByteArrayBitInputStream(empty_output.to_bytes())) == []

    keyed_codec = SymbolSequenceCodec(factory, lambda symbol: symbol.index_value)
    keyed_output = ByteArrayBitOutputStream()
    keyed_codec.write_to(keyed_output, symbols)
    keyed_decoded: list[SampleSymbol] = keyed_codec.read_from(ByteArrayBitInputStream(keyed_output.to_bytes()))
    assert [symbol.index_value for symbol in keyed_decoded] == [2, 1, 2, 2, 1]


def test_rank_select_bit_vector_rank_select_and_boundaries() -> None:
    bits = [True, False, True, True, False, False, True, False, True]
    vector = RankSelectBitVector(bits)
    assert len(vector) == 9
    assert vector.length == 9
    assert vector.cardinality == 5
    assert list(vector) == bits
    assert vector[0] is True
    assert vector.get(1) is False
    assert vector[1:4] == [False, True, True]
    assert vector.rank(True, 4) == 3
    assert vector.rank(False, 4) == 1
    assert vector.select(True, 2) == 2
    assert vector.select(False, 2) == 4

    ones = 0
    for position in range(len(bits) + 1):
        assert vector.rank1(position) == ones
        assert vector.rank0(position) == position - ones
        if position < len(bits) and bits[position]:
            ones += 1
    occurrence1 = 0
    occurrence0 = 0
    for index, bit in enumerate(bits):
        if bit:
            occurrence1 += 1
            assert vector.select1(occurrence1) == index
        else:
            occurrence0 += 1
            assert vector.select0(occurrence0) == index

    with pytest.raises(InvalidArgumentError):
        vector.select1(0)
    with pytest.raises(InvalidArgumentError):
        vector.select1(6)
    with pytest.raises(InvalidArgumentError):
        vector.select0(5)
    with pytest.raises(IndexOutOfBoundsError):
        vector.rank1(len(bits) + 1)
    with pytest.raises(IndexOutOfBoundsError):
        vector.rank0(-1)
    with pytest.raises(IndexOutOfBoundsError):
        vector.get(len(bits))
    with pytest.raises(IndexOutOfBoundsError):
        _ = vector[-1]
    with pytest.raises(InvalidArgumentError):
        RankSelectBitVector(cast(Iterable[bool], None))
    assert vector == RankSelectBitVector(bits)
    assert vector != object()


def test_rank_select_empty_full_and_word_boundaries() -> None:
    empty = RankSelectBitVector([])
    assert len(empty) == 0
    assert empty.cardinality == 0
    assert empty.rank1(0) == 0
    assert empty.rank0(0) == 0
    assert list(empty) == []
    with pytest.raises(InvalidArgumentError):
        empty.select1(1)

    all_true = [True] * 130
    full = RankSelectBitVector(all_true)
    assert full.cardinality == 130
    assert full.rank1(64) == 64
    assert full.rank1(130) == 130
    assert full.select1(130) == 129
    assert full.select1(65) == 64
    with pytest.raises(InvalidArgumentError):
        full.select0(1)

    mixed = RankSelectBitVector([True] * 64 + [False] * 64)
    assert mixed.rank1(64) == 64
    assert mixed.rank0(64) == 0
    assert mixed.rank0(128) == 64
    assert mixed.select0(1) == 64
    assert mixed.select0(64) == 127
    assert mixed.select1(64) == 63


def test_wavelet_tree_access_rank_and_range_count() -> None:
    values = [1, 0, 2, 1, 3, 1, 0, 2, 4, 1, 4, 0]
    tree = WaveletTree(values)
    assert len(tree) == len(values)
    assert tree.size == len(values)
    assert tree.max_value == 4
    for index, value in enumerate(values):
        assert tree.access(index) == value
        assert tree[index] == value
    for value in range(5):
        for position in range(len(values) + 1):
            expected = sum(1 for item in values[:position] if item == value)
            assert tree.rank(value, position) == expected
    assert tree.rank(99, len(values)) == 0
    assert tree.range_count(1, 0, len(values)) == 4
    assert tree.range_count(1, 2, 8) == 2
    assert tree.range_count(1, 2, 2, 8) == 4
    assert tree.range_count(0, 4, 0, len(values)) == len(values)

    with pytest.raises(IndexOutOfBoundsError):
        tree.access(len(values))
    with pytest.raises(IndexOutOfBoundsError):
        tree.access(-1)
    with pytest.raises(IndexOutOfBoundsError):
        tree.rank(0, len(values) + 1)
    with pytest.raises(IndexOutOfBoundsError):
        tree.rank(0, -1)
    with pytest.raises(InvalidArgumentError):
        tree.range_count(3, 2, 0, len(values))
    with pytest.raises(IndexOutOfBoundsError):
        tree.range_count(0, 5, -1, 2)
    with pytest.raises(IndexOutOfBoundsError):
        tree.range_count(0, 5, 2, len(values) + 1)
    with pytest.raises(IndexOutOfBoundsError):
        tree.range_count(0, 5, 4, 2)
    with pytest.raises(InvalidArgumentError):
        WaveletTree([-1])
    with pytest.raises(InvalidArgumentError):
        WaveletTree(cast(Iterable[int], None))


def test_wavelet_tree_quantiles_empty_and_validation() -> None:
    tree = WaveletTree([3, 1, 4, 1, 5, 9, 2, 6])
    assert tree.range_count(1, 2, 0, 8) == 3
    assert tree.range_count(1, 4, 0, 8) == 5
    assert tree.range_count(2, 5, 2, 7) == 3
    assert tree.quantile(0, 8, 0) == 1
    assert tree.quantile(0, 8, 2) == 2
    assert tree.quantile(0, 8, 7) == 9
    assert tree.quantile(2, 5, 2) == 5
    with pytest.raises(InvalidArgumentError):
        tree.quantile(0, 8, -1)
    with pytest.raises(InvalidArgumentError):
        tree.quantile(0, 8, 8)
    with pytest.raises(IndexOutOfBoundsError):
        tree.quantile(4, 2, 0)
    with pytest.raises(IndexOutOfBoundsError):
        tree.quantile(0, 9, 0)

    empty = WaveletTree([])
    assert len(empty) == 0
    assert empty.max_value == 0
    assert empty.rank(0, 0) == 0
    assert empty.range_count(0, 5, 0, 0) == 0
    with pytest.raises(InvalidArgumentError):
        empty.quantile(0, 0, 0)
    with pytest.raises(IndexOutOfBoundsError):
        empty.access(0)


def test_compressed_query_support_wavelet_queries() -> None:
    tree = WaveletTree([3, 1, 4, 1, 5, 9, 2, 6])
    assert CompressedQuerySupport.range_count(tree, 1, 2, 0, 8) == 3
    assert CompressedQuerySupport.range_count(tree, 1, 4, 0, 8) == 5
    assert CompressedQuerySupport.range_count(tree, 2, 5, 2, 7) == 3
    assert CompressedQuerySupport.quantile(tree, 0, 8, 0) == 1
    assert CompressedQuerySupport.quantile(tree, 0, 8, 2) == 2
    assert CompressedQuerySupport.quantile(tree, 0, 8, 7) == 9
    assert CompressedQuerySupport.quantile(tree, 2, 5, 2) == 5
    assert CompressedQuerySupport.equality_count(tree, 1, 0, 8) == 2
    assert CompressedQuerySupport.equality_filter(tree, 1) == [1, 3]
    assert CompressedQuerySupport.equality_filter(tree, 99) == []
    assert CompressedQuerySupport.range_count(tree, 20, 30, 0, 8) == 0
    assert CompressedQuerySupport.range_count(tree, 0, 0, 0, 0) == 0

    empty = WaveletTree([])
    assert CompressedQuerySupport.range_count(empty, 0, 5, 0, 0) == 0
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.quantile(empty, 0, 0, 0)
    with pytest.raises(IndexOutOfBoundsError):
        CompressedQuerySupport.equality_count(tree, 1, -1, 2)
    with pytest.raises(IndexOutOfBoundsError):
        CompressedQuerySupport.equality_count(tree, 1, 4, 2)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.range_count(cast(WaveletTree, None), 0, 1, 0, 0)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.quantile(cast(WaveletTree, None), 0, 0, 0)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.equality_count(cast(WaveletTree, None), 0, 0, 0)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.equality_filter(cast(WaveletTree, None), 0)


def test_compressed_query_support_rank_select_queries() -> None:
    vector = RankSelectBitVector([True, False, True, True, False, True])
    assert CompressedQuerySupport.range_count_ones(vector, 0, 3) == 2
    assert CompressedQuerySupport.range_count_zeros(vector, 0, 3) == 1
    assert CompressedQuerySupport.range_count_ones(vector, 2, 6) == 3
    assert CompressedQuerySupport.range_count_zeros(vector, 2, 6) == 1
    assert CompressedQuerySupport.equality_filter(vector, True) == [0, 2, 3, 5]
    assert CompressedQuerySupport.equality_filter(vector, False) == [1, 4]

    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.range_count_ones(None, 0, 0)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.range_count_zeros(None, 0, 0)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.equality_filter(cast(RankSelectBitVector, None), True)
    with pytest.raises(IndexOutOfBoundsError):
        CompressedQuerySupport.range_count_ones(vector, -1, 2)
    with pytest.raises(IndexOutOfBoundsError):
        CompressedQuerySupport.range_count_ones(vector, 2, 9)
    with pytest.raises(IndexOutOfBoundsError):
        CompressedQuerySupport.range_count_zeros(vector, 4, 2)


def test_compressed_query_support_roaring_queries_when_available() -> None:
    bitmap_type = _load_roaring_bitmap()
    if bitmap_type is None:
        pytest.skip("dcp.entities.codes.RoaringBitmap is not available yet")

    bitmap = bitmap_type()
    for value in [5, 1, 9, 3, 7, 100000]:
        bitmap.add(value)
    assert CompressedQuerySupport.range_count(bitmap, 1, 5) == 3
    assert CompressedQuerySupport.range_count(bitmap, 6, 6) == 0
    assert CompressedQuerySupport.quantile(bitmap, 0) == 1
    assert CompressedQuerySupport.quantile(bitmap, 2) == 5
    assert CompressedQuerySupport.quantile(bitmap, 5) == 100000
    assert CompressedQuerySupport.contains(bitmap, 9) is True
    assert CompressedQuerySupport.contains(bitmap, 10) is False

    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.range_count(cast(_RoaringLike, None), 0, 1)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.range_count(bitmap, 5, 1)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.quantile(cast(_RoaringLike, None), 0)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.quantile(bitmap, -1)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.quantile(bitmap, 6)
    with pytest.raises(InvalidArgumentError):
        CompressedQuerySupport.contains(None, 0)
