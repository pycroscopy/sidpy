"""
MCP server tools for working with ``sidpy.Dataset`` objects.

The tools keep datasets in an in-memory registry and address them by a
``dataset_id``.  An MCP client can create a dataset from nested arrays,
register a dataset read by SciFiReaders, inspect it, edit its metadata and
dimensions, and remove it again.

Only generic dataset handling lives here.  Analysis that belongs to one
technique lives in the package for that technique.  Such a package can build
its own MCP server on top of this one: call ``register_dataset_tools(server)``
to add the dataset tools, and use ``_get_dataset`` / ``_store_dataset`` /
``_dataset_payload`` to exchange datasets with its own tools through the same
registry.

The MCP runtime is optional.  Importing this module does not require ``mcp``,
but running the server does.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
from uuid import uuid4

import numpy as np
import sidpy as sid

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:  # pragma: no cover - optional runtime dependency
    try:
        # mcp 2.x renamed FastMCP to MCPServer
        from mcp.server.mcpserver import MCPServer as FastMCP
    except ImportError:
        FastMCP = None


DATASET_REGISTRY: Dict[str, sid.Dataset] = {}


def _as_builtin(value: Any) -> Any:
    """Convert numpy-heavy structures to JSON-serializable builtins."""
    if isinstance(value, dict):
        return {str(key): _as_builtin(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalize_data_type(data_type: Optional[str]) -> str:
    return "UNKNOWN" if data_type is None else str(data_type)


def _dataset_dimension_payload(dimension: sid.Dimension, axis: int) -> Dict[str, Any]:
    values = np.asarray(dimension)
    return {
        "axis": axis,
        "name": dimension.name,
        "quantity": dimension.quantity,
        "units": dimension.units,
        "dimension_type": dimension.dimension_type.name,
        "length": int(values.size),
        "values": values.tolist(),
    }


def _dataset_payload(dataset: sid.Dataset, dataset_id: Optional[str] = None) -> Dict[str, Any]:
    payload = {
        "shape": list(dataset.shape),
        "ndim": int(dataset.ndim),
        "title": dataset.title,
        "quantity": dataset.quantity,
        "units": dataset.units,
        "data_type": dataset.data_type.name,
        "modality": dataset.modality,
        "source": dataset.source,
        "metadata": _as_builtin(dataset.metadata),
        "original_metadata": _as_builtin(dataset.original_metadata),
        "dimensions": [_dataset_dimension_payload(dataset._axes[axis], axis) for axis in sorted(dataset._axes)],
    }
    if dataset_id is not None:
        payload["dataset_id"] = dataset_id
    return payload


def _dimension_type_value(dimension_type: Any) -> Any:
    if hasattr(dimension_type, "name"):
        return dimension_type
    return str(dimension_type)


def _is_dataset_like(value: Any) -> bool:
    return (
        hasattr(value, "shape")
        and hasattr(value, "metadata")
        and hasattr(value, "get_dimension_by_number")
    )


def _restore_complex_payload(value: Any) -> Any:
    """Restore JSON-safe complex markers back into complex numbers."""
    if isinstance(value, dict):
        if set(value.keys()) == {"__complex__"}:
            real, imag = value["__complex__"]
            return complex(real, imag)
        return {key: _restore_complex_payload(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_restore_complex_payload(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_restore_complex_payload(item) for item in value)
    return value


def _default_dimension_name(axis: int) -> str:
    """
    Name for a dimension that was given without one.

    ``sidpy.Dataset`` already uses ``dim_<n>`` as an alias of axis ``n``, and a
    dimension with that name cannot be set, so the default is ``axis_<n>``.
    """
    return f"axis_{axis}"


def _dataset_from_payload(payload: Dict[str, Any], *, dataset_name: Optional[str] = None) -> sid.Dataset:
    if "data" not in payload:
        raise ValueError("The dataset payload must include a 'data' field.")

    data = _restore_complex_payload(payload["data"])
    dataset = sid.Dataset.from_array(
        np.asarray(data),
        title=dataset_name or payload.get("title", "sidpy_dataset"),
        datatype=_normalize_data_type(payload.get("data_type")),
        quantity=payload.get("quantity", "generic"),
        units=payload.get("units", "generic"),
        modality=payload.get("modality", "generic"),
        source=payload.get("source", "generic"),
    )

    for dim in payload.get("dimensions", []):
        axis = int(dim.get("axis", len(dataset._axes)))
        if axis >= dataset.ndim:
            continue
        values = dim.get("values", np.arange(dataset.shape[axis]))
        dataset.set_dimension(
            axis,
            sid.Dimension(
                values,
                name=dim.get("name", _default_dimension_name(axis)),
                quantity=dim.get("quantity", dim.get("name", _default_dimension_name(axis))),
                units=dim.get("units", "generic"),
                dimension_type=_dimension_type_value(dim.get("dimension_type", "UNKNOWN")),
            ),
        )

    if "metadata" in payload:
        dataset.metadata = dict(payload.get("metadata", {}))
    if "original_metadata" in payload:
        dataset.original_metadata = dict(payload.get("original_metadata", {}))
    return dataset


def _select_dataset_from_read_result(read_result: Any, channel_name: Optional[str] = None) -> sid.Dataset:
    """Pick one sidpy.Dataset out of a SciFiReaders read result."""
    def _collect_datasets(value: Any) -> list[sid.Dataset]:
        if _is_dataset_like(value):
            return [value]
        if isinstance(value, dict) and {"data", "dimensions"}.issubset(value.keys()):
            return [_dataset_from_payload(value, dataset_name=value.get("title"))]
        if isinstance(value, dict):
            datasets: list[sid.Dataset] = []
            for key, item in value.items():
                if isinstance(item, dict) and {"data", "dimensions"}.issubset(item.keys()):
                    datasets.append(_dataset_from_payload(item, dataset_name=str(key)))
                else:
                    datasets.extend(_collect_datasets(item))
            return datasets
        if isinstance(value, (list, tuple)):
            datasets = []
            for item in value:
                datasets.extend(_collect_datasets(item))
            return datasets
        return []

    if isinstance(read_result, sid.Dataset):
        return read_result
    if _is_dataset_like(read_result):
        return read_result  # type: ignore[return-value]

    if isinstance(read_result, dict):
        if channel_name is not None:
            if channel_name in read_result and isinstance(read_result[channel_name], sid.Dataset):
                return read_result[channel_name]
            dataset_values = _collect_datasets(read_result)
            if dataset_values:
                return dataset_values[0]
            raise KeyError(f"Channel {channel_name!r} was not found in the reader result.")

        dataset_values = _collect_datasets(read_result)
        if len(dataset_values) == 1:
            return dataset_values[0]
        if not dataset_values:
            raise ValueError("The reader result did not contain any sidpy.Dataset objects.")
        raise ValueError("channel_name is required when the reader result contains multiple datasets.")

    if isinstance(read_result, (list, tuple)):
        dataset_values = _collect_datasets(read_result)
        if len(dataset_values) == 1:
            return dataset_values[0]
        if not dataset_values:
            raise ValueError("The reader result did not contain any sidpy.Dataset objects.")
        raise ValueError("channel_name is required when the reader result contains multiple datasets.")

    raise TypeError("Unsupported reader result type.")


def _store_dataset(dataset: sid.Dataset, dataset_id: Optional[str] = None) -> str:
    if dataset_id is None:
        dataset_id = str(uuid4())
    DATASET_REGISTRY[dataset_id] = dataset
    return dataset_id


def _get_dataset(dataset_id: str) -> sid.Dataset:
    try:
        return DATASET_REGISTRY[dataset_id]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Create or register a dataset first.") from exc


def _merge_nested_dict(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_nested_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def create_dataset(
    data: Sequence[Any],
    *,
    dataset_name: str = "sidpy_dataset",
    data_type: Optional[str] = None,
    quantity: str = "generic",
    units: str = "generic",
    modality: str = "generic",
    source: str = "generic",
    dimensions: Optional[Sequence[Dict[str, Any]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    original_metadata: Optional[Dict[str, Any]] = None,
    dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create and register a sidpy.Dataset from nested array-like data."""
    dataset = sid.Dataset.from_array(
        data,
        title=dataset_name,
        datatype=_normalize_data_type(data_type),
        quantity=quantity,
        units=units,
        modality=modality,
        source=source,
    )

    if dimensions is not None:
        if len(dimensions) != dataset.ndim:
            raise ValueError(
                "dimensions must provide one entry per dataset axis. "
                f"Received {len(dimensions)} dimensions for dataset.ndim={dataset.ndim}."
            )
        specified_axes = [int(dimension_spec.get("axis", axis)) for axis, dimension_spec in enumerate(dimensions)]
        expected_axes = set(range(dataset.ndim))
        if len(set(specified_axes)) != len(specified_axes):
            raise ValueError("Each dimension axis may only be specified once.")
        if set(specified_axes) != expected_axes:
            raise ValueError(
                "dimensions must cover every dataset axis exactly once. "
                f"Received axes {specified_axes} for expected axes {sorted(expected_axes)}."
            )
        for axis, dimension_spec in enumerate(dimensions):
            axis_index = int(dimension_spec.get("axis", axis))
            values = dimension_spec.get("values", np.arange(dataset.shape[axis_index]))
            name = dimension_spec.get("name", _default_dimension_name(axis_index))
            quantity_value = dimension_spec.get("quantity", name)
            units_value = dimension_spec.get("units", "generic")
            dim_type = dimension_spec.get("dimension_type", "UNKNOWN")
            dataset.set_dimension(
                axis_index,
                sid.Dimension(
                    values,
                    name=name,
                    quantity=quantity_value,
                    units=units_value,
                    dimension_type=dim_type,
                ),
            )

    if metadata is not None:
        dataset.metadata = dict(metadata)
    if original_metadata is not None:
        dataset.original_metadata = dict(original_metadata)

    dataset_id = _store_dataset(dataset, dataset_id=dataset_id)
    return _dataset_payload(dataset, dataset_id=dataset_id)


def register_external_dataset(
    reader_payload: Dict[str, Any],
    *,
    channel_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Register a SciFiReaders dataset payload as a sidpy.Dataset."""
    payload = reader_payload
    if "datasets" in reader_payload:
        datasets = reader_payload["datasets"]
        if channel_name is not None:
            try:
                payload = datasets[channel_name]
            except KeyError as exc:
                raise KeyError(f"Channel {channel_name!r} was not found in the reader payload.") from exc
        elif len(datasets) == 1:
            payload = next(iter(datasets.values()))
        else:
            raise ValueError("channel_name is required when the reader payload contains multiple datasets.")

    dataset = _dataset_from_payload(payload, dataset_name=dataset_name)
    dataset_id = _store_dataset(dataset, dataset_id=dataset_id)
    return _dataset_payload(dataset, dataset_id=dataset_id)


def register_external_dataset_from_file(
    output_file_path: str,
    *,
    channel_name: Optional[str] = None,
    dataset_name: Optional[str] = None,
    dataset_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Register a SciFiReaders-exported NeXus file as a sidpy.Dataset."""
    try:
        import SciFiReaders as sr
    except ImportError as exc:  # pragma: no cover - optional runtime dependency
        raise ImportError("SciFiReaders is required to register a reader output file.") from exc

    reader = sr.NSIDReader(str(Path(output_file_path)))
    read_result = reader.read()
    dataset = _select_dataset_from_read_result(read_result, channel_name=channel_name)
    if dataset_name:
        dataset = dataset.copy()
        dataset.title = dataset_name
    dataset_id = _store_dataset(dataset, dataset_id=dataset_id)
    return _dataset_payload(dataset, dataset_id=dataset_id)


def get_dataset(dataset_id: str) -> Dict[str, Any]:
    """Return a JSON-friendly summary of a registered dataset."""
    dataset = _get_dataset(dataset_id)
    return _dataset_payload(dataset, dataset_id=dataset_id)


def list_datasets() -> Dict[str, Any]:
    """List dataset ids currently stored in the in-memory MCP registry."""
    return {
        "datasets": [
            {
                "dataset_id": dataset_id,
                "title": dataset.title,
                "shape": list(dataset.shape),
                "data_type": dataset.data_type.name,
            }
            for dataset_id, dataset in DATASET_REGISTRY.items()
        ]
    }


def add_metadata(
    dataset_id: str,
    metadata: Dict[str, Any],
    *,
    merge: bool = True,
    target: str = "metadata",
) -> Dict[str, Any]:
    """Add or replace metadata on a registered dataset."""
    dataset = _get_dataset(dataset_id)
    target_name = str(target).lower()
    if target_name not in {"metadata", "original_metadata"}:
        raise ValueError("target must be either 'metadata' or 'original_metadata'.")

    current = getattr(dataset, target_name)
    next_value = _merge_nested_dict(current, metadata) if merge else dict(metadata)
    setattr(dataset, target_name, next_value)
    return _dataset_payload(dataset, dataset_id=dataset_id)


def update_dimension(
    dataset_id: str,
    axis: int,
    *,
    values: Sequence[float],
    name: Optional[str] = None,
    quantity: Optional[str] = None,
    units: Optional[str] = None,
    dimension_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Replace one dataset dimension using sidpy.Dimension and Dataset.set_dimension."""
    dataset = _get_dataset(dataset_id)
    axis = int(axis)
    existing_dimension = dataset._axes[axis]
    replacement = sid.Dimension(
        values,
        name=name or existing_dimension.name,
        quantity=quantity or existing_dimension.quantity,
        units=units or existing_dimension.units,
        dimension_type=existing_dimension.dimension_type if dimension_type is None else dimension_type,
    )
    dataset.set_dimension(axis, replacement)
    return _dataset_payload(dataset, dataset_id=dataset_id)


def rename_dimension(dataset_id: str, axis: int, name: str) -> Dict[str, Any]:
    """Rename one registered dataset dimension."""
    dataset = _get_dataset(dataset_id)
    dataset.rename_dimension(int(axis), name)
    return _dataset_payload(dataset, dataset_id=dataset_id)


def remove_dataset(dataset_id: str) -> Dict[str, Any]:
    """Remove a dataset from the in-memory registry."""
    dataset = _get_dataset(dataset_id)
    payload = {
        "dataset_id": dataset_id,
        "title": dataset.title,
        "removed": True,
    }
    del DATASET_REGISTRY[dataset_id]
    return payload


def register_dataset_tools(server):
    """Add the dataset tools to an existing FastMCP server and return it."""

    @server.tool()
    def create_dataset_tool(
        data: Sequence[Any],
        dataset_name: str = "sidpy_dataset",
        data_type: Optional[str] = None,
        quantity: str = "generic",
        units: str = "generic",
        modality: str = "generic",
        source: str = "generic",
        dimensions: Optional[Sequence[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        original_metadata: Optional[Dict[str, Any]] = None,
        dataset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a sidpy.Dataset and store it in the MCP server registry."""
        return create_dataset(
            data,
            dataset_name=dataset_name,
            data_type=data_type,
            quantity=quantity,
            units=units,
            modality=modality,
            source=source,
            dimensions=dimensions,
            metadata=metadata,
            original_metadata=original_metadata,
            dataset_id=dataset_id,
        )

    @server.tool()
    def register_external_dataset_tool(
        reader_payload: Dict[str, Any],
        channel_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Register a SciFiReaders dataset payload as a sidpy.Dataset."""
        return register_external_dataset(
            reader_payload,
            channel_name=channel_name,
            dataset_name=dataset_name,
            dataset_id=dataset_id,
        )

    @server.tool()
    def get_dataset_tool(dataset_id: str) -> Dict[str, Any]:
        """Return a registered dataset summary including dimensions and metadata."""
        return get_dataset(dataset_id)

    @server.tool()
    def list_datasets_tool() -> Dict[str, Any]:
        """List the registered dataset ids in this MCP server process."""
        return list_datasets()

    @server.tool()
    def add_metadata_tool(
        dataset_id: str,
        metadata: Dict[str, Any],
        merge: bool = True,
        target: str = "metadata",
    ) -> Dict[str, Any]:
        """Add or replace metadata on a registered sidpy dataset."""
        return add_metadata(dataset_id, metadata, merge=merge, target=target)

    @server.tool()
    def update_dimension_tool(
        dataset_id: str,
        axis: int,
        values: Sequence[float],
        name: Optional[str] = None,
        quantity: Optional[str] = None,
        units: Optional[str] = None,
        dimension_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Replace one dataset dimension with new values and optional metadata."""
        return update_dimension(
            dataset_id,
            axis,
            values=values,
            name=name,
            quantity=quantity,
            units=units,
            dimension_type=dimension_type,
        )

    @server.tool()
    def rename_dimension_tool(dataset_id: str, axis: int, name: str) -> Dict[str, Any]:
        """Rename one dataset dimension."""
        return rename_dimension(dataset_id, axis, name)

    @server.tool()
    def remove_dataset_tool(dataset_id: str) -> Dict[str, Any]:
        """Remove a dataset from the in-memory MCP registry."""
        return remove_dataset(dataset_id)

    return server


def create_mcp_server(server_name: str = "sidpy"):
    """Create an MCP server exposing the sidpy dataset tools."""
    if FastMCP is None:  # pragma: no cover - optional runtime dependency
        raise ImportError("The 'mcp' package is required to create the sidpy MCP server.")

    return register_dataset_tools(FastMCP(server_name))


if FastMCP is not None:
    mcp = create_mcp_server()
else:  # pragma: no cover - optional runtime dependency
    mcp = None


def main():
    """Run the MCP server over the default transport."""
    if mcp is None:  # pragma: no cover - optional runtime dependency
        raise ImportError("The 'mcp' package is required to run the sidpy MCP server.")
    try:
        mcp.run(transport="stdio")
    except TypeError:  # pragma: no cover - compatibility with older MCP releases
        mcp.run()


__all__ = [
    "DATASET_REGISTRY",
    "add_metadata",
    "create_dataset",
    "create_mcp_server",
    "get_dataset",
    "list_datasets",
    "main",
    "register_dataset_tools",
    "register_external_dataset",
    "register_external_dataset_from_file",
    "remove_dataset",
    "rename_dimension",
    "update_dimension",
]
