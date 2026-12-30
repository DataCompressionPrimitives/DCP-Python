"""Self-describing DAG frame codec for transform pipelines (DGPH)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Generic, Iterable, List, Optional, TypeVar

from dcp.entities.bit import BitStreamCodec
from dcp.entities.transform.bit_stream_transform import BitStreamTransform
from dcp.entities.transform.chained_bit_stream_codec import ChainedBitStreamCodec
from dcp.errors import InvalidArgumentError, InvalidStateError
from dcp.io import BitInputStream, BitOutputStream

H = TypeVar("H")

_MAGIC = b"DGPH"
_VERSION = 1
_MAGIC_BYTES = len(_MAGIC)
_MAXIMUM_NODES = 1024


@dataclass(frozen=True)
class TransformNode(Generic[H]):
    """Named transform node in a transform graph."""

    id: str
    transform: BitStreamTransform[H]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise InvalidArgumentError("Node id must not be null or empty.")
        if self.transform is None:
            raise InvalidArgumentError("Node transform must not be null.")
        if len(self.id.encode("utf-8")) > 0xFFFF:
            raise InvalidArgumentError("Node id is too long for the graph header.")


Node = TransformNode


def _write_unsigned_short(output: BitOutputStream, value: int) -> None:
    output.write_byte((value >> 8) & 0xFF)
    output.write_byte(value & 0xFF)


def _read_unsigned_short(input_stream: BitInputStream) -> int:
    high = input_stream.read_byte() & 0xFF
    low = input_stream.read_byte() & 0xFF
    return (high << 8) | low


class TransformGraphCodec(BitStreamCodec[H], Generic[H]):
    """Self-describing transform pipeline codec with a DGPH header."""

    Node = TransformNode

    def __init__(
        self,
        terminal: BitStreamCodec[H] | None,
        nodes: Optional[Iterable[TransformNode[H]]],
    ) -> None:
        if terminal is None:
            raise InvalidArgumentError("Terminal codec must not be null.")
        if nodes is None:
            raise InvalidArgumentError("Node list must not be null.")
        node_list = list(nodes)
        if len(node_list) > _MAXIMUM_NODES:
            raise InvalidArgumentError(f"Graph node count exceeds maximum: {_MAXIMUM_NODES}")
        copy: List[TransformNode[H]] = []
        registry: Dict[str, TransformNode[H]] = {}
        for node in node_list:
            if node is None:
                raise InvalidArgumentError("Graph node must not be null.")
            if node.id in registry:
                raise InvalidArgumentError(f"Duplicate graph node id: {node.id}")
            copy.append(node)
            registry[node.id] = node
        self._terminal = terminal
        self._nodes = tuple(copy)
        self._registry = registry

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    def __len__(self) -> int:
        return len(self._nodes)

    def encode_to(self, output: BitOutputStream, input: BitInputStream, hint: H) -> None:
        if output is None or input is None:
            raise InvalidArgumentError("Output and input streams must not be null.")
        self._write_header(output)
        chain = ChainedBitStreamCodec(self._terminal, [node.transform for node in self._nodes])
        chain.encode_to(output, input, hint)

    def decode_from(self, input_stream: BitInputStream, output: BitOutputStream, hint: H) -> None:
        if input_stream is None or output is None:
            raise InvalidArgumentError("Input and output streams must not be null.")
        decoded_nodes = self._read_header(input_stream)
        chain = ChainedBitStreamCodec(self._terminal, [node.transform for node in decoded_nodes])
        chain.decode_from(input_stream, output, hint)

    def _write_header(self, output: BitOutputStream) -> None:
        output.write_bytes(_MAGIC)
        output.write_byte(_VERSION)
        node_count = len(self._nodes)
        _write_unsigned_short(output, node_count)
        _write_unsigned_short(output, max(0, node_count - 1))
        for node in self._nodes:
            id_bytes = node.id.encode("utf-8")
            _write_unsigned_short(output, len(id_bytes))
            output.write_bytes(id_bytes)
        for index in range(max(0, node_count - 1)):
            _write_unsigned_short(output, index)
            _write_unsigned_short(output, index + 1)

    def _read_header(self, input_stream: BitInputStream) -> List[TransformNode[H]]:
        try:
            magic = input_stream.read_bytes(_MAGIC_BYTES)
            if magic != _MAGIC:
                raise InvalidArgumentError("Invalid transform graph magic.")
            version = input_stream.read_byte() & 0xFF
            if version != _VERSION:
                raise InvalidArgumentError(f"Unsupported transform graph version: {version}")
            node_count = _read_unsigned_short(input_stream)
            if node_count < 0 or node_count > _MAXIMUM_NODES:
                raise InvalidArgumentError(f"Transform graph node count out of range: {node_count}")
            edge_count = _read_unsigned_short(input_stream)
            expected_edges = 0 if node_count == 0 else node_count - 1
            if edge_count != expected_edges:
                raise InvalidArgumentError(
                    f"Transform graph must contain {expected_edges} edges for {node_count} nodes. Edges: {edge_count}"
                )
            if node_count == 0:
                return []
            ids: List[str] = []
            for _ in range(node_count):
                id_length = _read_unsigned_short(input_stream)
                if id_length <= 0:
                    raise InvalidArgumentError("Transform graph node id is empty.")
                id_bytes = input_stream.read_bytes(id_length)
                node_id = id_bytes.decode("utf-8", errors="replace")
                if node_id in ids:
                    raise InvalidArgumentError(f"Duplicate transform graph node id: {node_id}")
                ids.append(node_id)
            next_indices = [-1] * node_count
            in_degree = [0] * node_count
            for _ in range(edge_count):
                source = _read_unsigned_short(input_stream)
                destination = _read_unsigned_short(input_stream)
                if (
                    source < 0
                    or source >= node_count
                    or destination < 0
                    or destination >= node_count
                    or source == destination
                ):
                    raise InvalidArgumentError("Transform graph edge index is invalid.")
                if next_indices[source] != -1:
                    raise InvalidArgumentError("Transform graph node has multiple outgoing edges.")
                next_indices[source] = destination
                in_degree[destination] += 1
                if in_degree[destination] > 1:
                    raise InvalidArgumentError("Transform graph node has multiple incoming edges.")
        except InvalidStateError as exc:
            raise InvalidArgumentError("Truncated transform graph header.") from exc

        start = -1
        for index in range(node_count):
            if in_degree[index] == 0:
                if start != -1:
                    raise InvalidArgumentError("Transform graph is disconnected.")
                start = index
        if start == -1:
            raise InvalidArgumentError("Transform graph has no start node.")
        visited = [False] * node_count
        ordered: List[TransformNode[H]] = []
        current = start
        for _ in range(node_count):
            if current < 0 or current >= node_count or visited[current]:
                raise InvalidArgumentError("Transform graph is not a single acyclic path.")
            visited[current] = True
            node = self._registry.get(ids[current])
            if node is None:
                raise InvalidArgumentError(f"Decoder registry does not contain transform node id: {ids[current]}")
            ordered.append(node)
            current = next_indices[current]
        if current != -1:
            raise InvalidArgumentError("Transform graph does not terminate at one node.")
        return ordered
