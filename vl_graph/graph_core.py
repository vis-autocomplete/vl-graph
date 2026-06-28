from __future__ import annotations

import json
import heapq
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Set, Tuple

import yaml
from contracts.semantic_units import canonicalize_unit_id as _analyzer_canonicalize_unit_id

MARK_PREFIX = "mark.add."
DATASET_TYPE_PREFIX = "dataset.type."
ENCODE_POSITION_PREFIX = "encode.map.position."
ENCODE_PROPERTY_PREFIX = "encode.map.property."
ENCODE_FACET_PREFIX = "encode.map.facet."
TRANSFORM_PREFIX = "transform.apply."
SCALE_PREFIX = "scale.configure."
COORD_PREFIX = "coord.configure."
GUIDE_AXIS_PREFIX = "guide.configure.axis."
GUIDE_LEGEND_PREFIX = "guide.configure.legend."
GUIDE_TITLE_UNIT = "guide.add.title"
GUIDE_TITLE_CONFIG_UNIT = "guide.configure.title"
GUIDE_ANNOTATION_PREFIX = "guide.add.annotation."
MARK_CONFIG_PREFIX = "mark.configure."
STYLE_CONFIG_PREFIX = "style.configure."

ALLOWED_DATASET_TYPES = {"tabular", "time-series", "geospatial", "network", "hierarchical"}
INTERACTION_PROPERTY_CHANNELS = {"tooltip", "href"}
DEFAULT_ALLOWED_MARK_TYPES = {
    "arc",
    "area",
    "bar",
    "boxplot",
    "circle",
    "errorband",
    "errorbar",
    "geoshape",
    "image",
    "line",
    "point",
    "rect",
    "rule",
    "square",
    "text",
    "tick",
    "trail",
}
PARALLEL_RELATION_MAX_GAP_RATIO = 0.50


def _titleize(token: str) -> str:
    return token.replace("_", " ").replace("-", " ").strip().title()


def _normalize_token(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "_")


def _authoring_mark_cfg(taxonomy: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not isinstance(taxonomy, Mapping):
        return {}
    authoring = taxonomy.get("authoring_taxonomy")
    if not isinstance(authoring, Mapping):
        return {}
    mark = authoring.get("mark")
    if isinstance(mark, Mapping):
        return mark
    return {}


def _allowed_mark_types(taxonomy: Mapping[str, Any] | None) -> Set[str]:
    mark_cfg = _authoring_mark_cfg(taxonomy)
    configured = {
        _normalize_token(item)
        for item in (mark_cfg.get("allowed_types") or [])
        if _normalize_token(item)
    }
    if configured:
        return configured
    return set(DEFAULT_ALLOWED_MARK_TYPES)


def _normalize_description_item(value: Any) -> Dict[str, str]:
    if isinstance(value, str) and value.strip():
        return {"description": value.strip()}
    if not isinstance(value, Mapping):
        return {}
    item: Dict[str, str] = {}
    display_name = value.get("display_name")
    description = value.get("description")
    if isinstance(display_name, str) and display_name.strip():
        item["display_name"] = display_name.strip()
    if isinstance(description, str) and description.strip():
        item["description"] = description.strip()
    return item


def load_description_overrides(path: str | Path | None) -> Dict[str, Dict[str, str]]:
    if path is None:
        return {}
    file_path = Path(path)
    if not file_path.exists():
        return {}
    try:
        raw = file_path.read_text(encoding="utf-8")
        if file_path.suffix.lower() == ".json":
            payload = json.loads(raw)
        else:
            payload = yaml.safe_load(raw)
    except Exception:
        return {}
    if not isinstance(payload, dict):
        return {}

    # JSON may use {"exact": {...}}; YAML legacy is flat {node_id: {...}}.
    source = payload.get("exact") if isinstance(payload.get("exact"), dict) else payload
    if not isinstance(source, dict):
        return {}

    out: Dict[str, Dict[str, str]] = {}
    for key, value in source.items():
        if not isinstance(key, str) or not key:
            continue
        item = _normalize_description_item(value)
        if item:
            out[key] = item
    return out


def node_text_metadata(
    node_id: str,
    description_overrides: Mapping[str, Mapping[str, str]] | None = None,
) -> Dict[str, str]:
    overrides = description_overrides or {}
    override = overrides.get(node_id) or {}

    display_name = node_id
    description = "No detailed description is available for this canonical unit yet."

    if node_id.startswith(DATASET_TYPE_PREFIX):
        dataset_type = node_id[len(DATASET_TYPE_PREFIX) :]
        nice_type = _titleize(dataset_type)
        display_name = f"Dataset Type: {nice_type}"
        dataset_descriptions = {
            "tabular": "Represents row-column records where each row is an observation and each column is a variable. This is the default analytical table shape for most chart authoring.",
            "time-series": "Represents temporally indexed observations where ordering and interval continuity are central. This strongly influences temporal encodings, aggregation windows, and trend marks.",
            "geospatial": "Represents spatial entities (points, lines, polygons, or features with coordinates). This type typically requires projection-aware coordinates and map-specific marks.",
            "network": "Represents nodes and edges with relational topology. The key analytical structure is connectivity rather than simple positional grouping.",
            "hierarchical": "Represents parent-child or nested containment structures. Authoring usually focuses on depth, partitioning, and roll-up semantics.",
        }
        description = dataset_descriptions.get(
            dataset_type,
            (
                f"Represents `{dataset_type}` as the inferred dataset organization. "
                "Dataset type is a pre-mark semantic root that constrains suitable marks and encodings."
            ),
        )
    elif node_id.startswith("mark.add."):
        mark_type = node_id.split(".", 2)[2]
        mark_copy: Dict[str, Tuple[str, str]] = {
            "arc": (
                "Mark Action: Add Arc",
                "Adds an arc mark for radial segment compositions (pie/donut-like layouts) where angle and sweep communicate partitioned share.",
            ),
            "area": (
                "Mark Action: Add Area",
                "Adds an area mark to emphasize magnitude envelopes, cumulative mass, and filled trend surfaces over an ordered domain.",
            ),
            "bar": (
                "Mark Action: Add Bar",
                "Adds a bar mark for direct length-based magnitude comparison across discrete groups or binned intervals.",
            ),
            "boxplot": (
                "Mark Action: Add Boxplot",
                "Adds a boxplot composite mark to summarize quartiles, median, whiskers, and outlier-aware spread in one visual unit.",
            ),
            "circle": (
                "Mark Action: Add Circle",
                "Adds a circle mark for point-like observations with explicit circular glyph semantics.",
            ),
            "errorband": (
                "Mark Action: Add Errorband",
                "Adds an error band composite mark for interval uncertainty envelopes around trends or estimates.",
            ),
            "errorbar": (
                "Mark Action: Add Errorbar",
                "Adds an error bar composite mark for uncertainty ranges around central estimates.",
            ),
            "geoshape": (
                "Mark Action: Add Geoshape",
                "Adds a geoshape mark for geographic features such as regions, boundaries, and map polygons.",
            ),
            "image": (
                "Mark Action: Add Image",
                "Adds an image mark for iconographic or raster glyph placement driven by data fields or explicit URLs.",
            ),
            "line": (
                "Mark Action: Add Line",
                "Adds a line mark for ordered continuity, directional change, and trend trajectories across an axis or path domain.",
            ),
            "point": (
                "Mark Action: Add Point",
                "Adds a point mark for individual observations, sparse events, scatter relationships, and categorical dot encodings.",
            ),
            "rect": (
                "Mark Action: Add Rect",
                "Adds a rect mark for dense matrix views such as heatmaps, binned grids, and tile-based aggregation displays.",
            ),
            "rule": (
                "Mark Action: Add Rule",
                "Adds a rule mark for reference lines, baselines, thresholds, and target guides aligned with analytic constraints.",
            ),
            "square": (
                "Mark Action: Add Square",
                "Adds a square mark for point-like observations when square glyph geometry is intentionally preferred.",
            ),
            "text": (
                "Mark Action: Add Text",
                "Adds a text mark for direct labels, values, or semantic annotations anchored to data coordinates or mark positions.",
            ),
            "tick": (
                "Mark Action: Add Tick",
                "Adds a tick mark for compact rank/distribution displays where minimal glyph area improves density and readability.",
            ),
            "trail": (
                "Mark Action: Add Trail",
                "Adds a trail mark for path-like sequences with variable stroke width, enabling flow or intensity encoding along trajectories.",
            ),
        }
        default_display = f"Mark Action: Add {_titleize(mark_type)}"
        default_description = (
            f"Adds `{mark_type}` as a canonical mark action. "
            "This node captures what the author explicitly wants to draw before encoding refinements."
        )
        display_name, description = mark_copy.get(mark_type, (default_display, default_description))
    elif node_id.startswith("encode.map.position."):
        channel = node_id.split(".", 3)[3]
        display_name = f"Encoding Position: {channel.upper()}"
        channel_copy = {
            "x": "Maps values to horizontal position, typically the primary reading direction for ordered or categorical comparison.",
            "y": "Maps values to vertical position, a high-accuracy channel for quantitative comparison and ranking.",
            "x2": "Defines the secondary horizontal boundary for ranged marks (intervals, error spans, bands).",
            "y2": "Defines the secondary vertical boundary for ranged marks and interval-like glyphs.",
            "theta": "Maps values to angular position in polar coordinates for radial partitioning or cyclic structure.",
            "theta2": "Defines angular end boundaries for radial intervals and arc-like ranges.",
            "radius": "Maps values to radial distance from center in polar layouts.",
            "radius2": "Defines secondary radial boundary for annular or radial interval marks.",
            "longitude": "Maps geographic longitude for geospatial projection pipelines.",
            "longitude2": "Defines secondary longitude boundary for geospatial ranges and extents.",
            "latitude": "Maps geographic latitude for geospatial positioning.",
            "latitude2": "Defines secondary latitude boundary for geospatial ranges and extents.",
        }
        description = channel_copy.get(
            channel.lower(),
            (
                f"Maps data to positional channel `{channel}`. Positional encoding directly determines where marks are drawn "
                "and has first-order impact on analytic interpretability."
            ),
        )
    elif node_id.startswith("encode.map.property."):
        channel = node_id.split(".", 3)[3]
        display_name = f"Encoding Property: {_titleize(channel)}"
        prop_copy = {
            "color": "Maps data to color for grouping, highlighting, and category/value differentiation.",
            "size": "Maps data to mark size, controlling perceived emphasis and magnitude cues.",
            "shape": "Maps categories to glyph shape, useful when color is constrained or redundant encoding is needed.",
            "opacity": "Maps data to alpha for overlap control, density indication, and confidence emphasis.",
            "fill": "Maps data to interior fill color, often combined with stroke for layered semantics.",
            "stroke": "Maps data to outline color, useful for boundary emphasis and multi-channel differentiation.",
            "strokewidth": "Maps data to outline thickness, encoding strength, category hierarchy, or focus.",
            "strokedash": "Maps data to dash patterns for line-style differentiation and scenario encoding.",
            "text": "Maps data to textual content directly rendered on marks.",
            "angle": "Maps data to rotation, commonly used in directional glyphs or oriented labels.",
            "detail": "Adds non-aggregating grouping detail without creating a standalone visual scale.",
            "order": "Controls rendering/stacking order so sequence semantics and occlusion priorities are explicit.",
            "key": "Defines object constancy keys for stable transitions and identity tracking.",
            "url": "Maps data to link targets for click-through navigation semantics.",
        }
        description = prop_copy.get(
            channel.lower(),
            (
                f"Maps data to visual property channel `{channel}`. Property encodings shape appearance, grouping strength, "
                "and emphasis after mark placement is established."
            ),
        )
    elif node_id.startswith("encode.map.facet."):
        channel = node_id.split(".", 3)[3]
        display_name = "Encoding Facet: Unified"
        facet_copy = {
            "row": "Legacy alias for unified facet action. Use row/column/grid as card suboptions.",
            "column": "Legacy alias for unified facet action. Use row/column/grid as card suboptions.",
            "facet": "Splits the view into small multiples via one unified facet action with row/column/grid layout suboptions.",
        }
        description = facet_copy.get(
            channel.lower(),
            (
                "Splits data into coordinated multi-panel views. "
                "Layout (row/column/grid) is selected via facet suboptions rather than separate action IDs."
            ),
        )
    elif node_id.startswith("guide.configure.axis."):
        axis_tail = node_id[len("guide.configure.axis.") :]
        axis_channel, axis_property = (axis_tail.split(".", 1) + [None])[:2]
        if axis_property:
            display_name = f"Guide Axis Property: {axis_channel.upper()} / {_titleize(axis_property)}"
            axis_bundle_copy = {
                "visibility": "Controls visibility toggles for labels/ticks/grid/domain on the axis.",
                "formatting": "Controls axis formatting behavior such as format strings, tick count, overlap strategy, and orientation.",
                "label_style": "Controls label typography and color styling for axis labels.",
                "label_layout": "Controls label layout offsets such as padding and angle.",
                "title_style": "Controls title content and title typography/color styling for the axis.",
                "title_layout": "Controls title layout spacing and style placement for the axis.",
                "line_style": "Controls domain/grid line colors for axis guide lines.",
            }
            description = axis_bundle_copy.get(
                axis_property,
                (
                    f"Configures axis bundle `{axis_property}` on target `{axis_channel}`. "
                    "This captures a guide styling action without changing encoding placement."
                ),
            )
        else:
            display_name = f"Guide Axis Configure: {axis_channel.upper()}"
            description = (
                f"Configures axis guide details for channel `{axis_channel}` (ticks, labels, title, domain line, formatting). "
                "This improves scale readability without changing mark placement."
            )
    elif node_id.startswith("guide.configure.legend."):
        legend_tail = node_id[len("guide.configure.legend.") :]
        legend_channel, legend_property = (legend_tail.split(".", 1) + [None])[:2]
        if legend_property:
            display_name = f"Guide Legend Property: {_titleize(legend_channel)} / {_titleize(legend_property)}"
            legend_bundle_copy = {
                "layout": "Controls legend placement and arrangement such as orient, direction, columns, and offsets.",
                "label_style": "Controls legend label typography and color.",
                "label_layout": "Controls legend label formatting/limits.",
                "title_style": "Controls legend title content and title typography/color.",
                "title_layout": "Controls legend title layout styling.",
                "symbol_style": "Controls legend symbol type/size/fill/stroke styling.",
                "symbol_line": "Controls legend symbol stroke width and dash patterns.",
                "gradient": "Controls gradient legend size parameters.",
            }
            description = legend_bundle_copy.get(
                legend_property,
                f"Configures legend bundle `{legend_property}` for target `{legend_channel}` so encodings remain decodable.",
            )
        else:
            display_name = f"Guide Legend Configure: {_titleize(legend_channel)}"
            description = (
                f"Configures legend guide behavior for channel `{legend_channel}` so visual encodings can be decoded into data meaning."
            )
    elif node_id == "guide.add.title" or node_id.startswith("guide.add.title."):
        if node_id == "guide.add.title":
            display_name = "Guide Action: Add Title"
            description = (
                "Adds a chart title to communicate question framing, scope, temporal context, and key semantic framing metadata."
            )
        else:
            title_property = node_id[len("guide.add.title.") :]
            display_name = f"Guide Title Property: {_titleize(title_property)}"
            title_bundle_copy = {
                "content": "Controls chart title/subtitle content text.",
                "layout": "Controls chart title anchor/align/offset layout.",
                "title_style": "Controls main title typography/color/frame style.",
                "subtitle_style": "Controls subtitle typography/color style.",
            }
            description = title_bundle_copy.get(
                title_property,
                f"Configures chart title bundle `{title_property}` while preserving title intent.",
            )
    elif node_id == "guide.configure.title" or node_id.startswith("guide.configure.title."):
        if node_id == "guide.configure.title":
            display_name = "Guide Title Configure Defaults"
            description = (
                "Configures default title styling in config.title without changing title text content."
            )
        else:
            title_property = node_id[len("guide.configure.title.") :]
            display_name = f"Guide Title Default Property: {_titleize(title_property)}"
            defaults_bundle_copy = {
                "typography": "Configures default title typography fields in config.title.",
                "layout": "Configures default title alignment/offset layout in config.title.",
            }
            description = defaults_bundle_copy.get(
                title_property,
                f"Configures default title style bundle `{title_property}` from config.title.",
            )
    elif node_id.startswith("guide.add.annotation."):
        guide_text = node_id.split(".", 3)[3]
        display_name = f"Guide Action: Add Annotation ({_titleize(guide_text)})"
        description = (
            f"Adds annotation guide `{guide_text}` to call out context, thresholds, exceptions, or interpretive notes "
            "without changing encoding mappings."
        )
    elif node_id.startswith("transform.apply."):
        op = node_id.split(".", 2)[2]
        display_name = f"Transform Apply: {_titleize(op)}"
        op_copy = {
            "aggregate": "Computes grouped summaries (sum/mean/count/etc.) and changes analytic granularity before encoding.",
            "filter": "Removes rows by condition, redefining analytical scope and all downstream distributions.",
            "bin": "Buckets continuous values into intervals for histogram-like or discretized analysis.",
            "timeunit": "Normalizes temporal fields to a chosen calendar/time grain (year, month, day, etc.).",
            "stack": "Builds stacked baseline offsets for additive composition in bars/areas.",
            "density": "Estimates a smoothed probability density function from raw samples.",
            "regression": "Fits a regression model and emits fitted trend values.",
            "loess": "Fits a locally weighted smoothed trend for non-linear relationships.",
            "joinaggregate": "Adds grouped aggregate values back onto each row for ratio/difference calculations.",
            "window": "Computes windowed metrics (rank, moving averages, cumulative stats) over ordered partitions.",
            "impute": "Fills missing domain combinations to preserve continuity and avoid dropped categories.",
            "flatten": "Expands array/object-like fields into row-level records.",
            "sample": "Downsamples rows for performance or approximate overview.",
            "sort": "Defines ordering semantics for rendering, grouping, or downstream transforms.",
            "quantile": "Computes quantile-based summaries across a numeric distribution.",
            "extent": "Computes min/max domain extent from a field.",
            "identifier": "Assigns stable row identifiers for tracking and identity operations.",
        }
        description = op_copy.get(
            op.lower(),
            (
                f"Applies transform `{op}` before mark encoding. This changes the data representation itself and therefore "
                "changes the meaning of every downstream visual mapping."
            ),
        )
    elif node_id.startswith("scale.configure."):
        scale_tail = node_id[len("scale.configure.") :]
        scale_target, scale_property = (scale_tail.split(".", 1) + [None])[:2]
        if scale_property:
            display_name = f"Scale Property: {_titleize(scale_target)} / {_titleize(scale_property)}"
            scale_bundle_copy = {
                "type": "Configures scale type and its advanced type parameter (log base, pow exponent, or symlog constant).",
                "domain": "Configures domain bounds for the scale.",
                "zero": "Controls include-zero behavior for the scale.",
                "range": "Configures numeric range bounds for the scale.",
                "behavior": "Configures behavior flags such as nice, clamp, and reverse.",
                "palette": "Configures palette/scheme interpolation settings for color-like scales.",
                "axes": "Configures resolve behavior for x/y scales in composed views.",
                "clip": "Configures default mark clipping behavior.",
            }
            description = scale_bundle_copy.get(
                scale_property,
                f"Configures scale bundle `{scale_property}` on target `{scale_target}`.",
            )
        else:
            display_name = f"Scale Configure: {_titleize(scale_target)}"
            description = (
                f"Configures scale behavior for `{scale_target}` (domain/range/type/clamping/interpolation). "
                "Scale choices materially change perceived differences, comparability, and emphasis strength."
            )
    elif node_id.startswith("coord.configure."):
        coord_tail = node_id[len("coord.configure.") :]
        coord_target, coord_property = (coord_tail.split(".", 1) + [None])[:2]
        if coord_property:
            display_name = f"Coordinate Property: {_titleize(coord_target)} / {_titleize(coord_property)}"
            coord_bundle_copy = {
                "projection": "Configures projection family/type parameters.",
                "parallels": "Configures projection parallels parameters for conic projections.",
                "size": "Configures view sizing fields (continuous or explicit width/height).",
                "stroke": "Configures view/background stroke and framing style fields.",
            }
            description = coord_bundle_copy.get(
                coord_property,
                f"Configures coordinate bundle `{coord_property}` for target `{coord_target}`.",
            )
        else:
            display_name = f"Coordinate Configure: {_titleize(coord_target)}"
            description = (
                f"Configures coordinate/view behavior `{coord_target}` (projection, layout composition, panel arrangement, or view constraints). "
                "Coordinate decisions reshape spatial reading order and comparative context."
            )
    elif node_id.startswith("mark.configure."):
        mark_tail = node_id[len("mark.configure.") :]
        mark_target, mark_property = (mark_tail.split(".", 1) + [None])[:2]
        if mark_property:
            display_name = f"Mark Property: {_titleize(mark_target)} / {_titleize(mark_property)}"
            mark_bundle_copy = {
                "paint": "Configures paint channels (fill/stroke/color/opacity).",
                "stroke": "Configures stroke detail channels (width/dash variants).",
                "typography": "Configures typography channels.",
                "layout": "Configures positional layout offsets.",
            }
            description = mark_bundle_copy.get(
                mark_property,
                f"Configures mark style bundle `{mark_property}` for target `{mark_target}`.",
            )
        else:
            display_name = f"Mark Configure: {_titleize(mark_target)}"
            description = "Configures mark style defaults that affect visual appearance without changing data mapping."
    elif node_id.startswith("style.configure."):
        style_tail = node_id[len("style.configure.") :]
        style_target, style_property = (style_tail.split(".", 1) + [None])[:2]
        if style_property:
            display_name = f"Style Property: {_titleize(style_target)} / {_titleize(style_property)}"
            named_style_bundle_copy = {
                "paint": "Configures named style paint channels (fill/stroke/color/opacity).",
                "stroke": "Configures named style stroke detail channels.",
                "typography": "Configures named style typography channels.",
                "layout": "Configures named style layout offsets.",
            }
            description = named_style_bundle_copy.get(
                style_property,
                f"Configures named style bundle `{style_property}` for style `{style_target}`.",
            )
        else:
            display_name = f"Style Configure: {_titleize(style_target)}"
            description = "Configures a named style block used by marks or guide components."
    elif node_id.startswith("data.source."):
        data_part = node_id.split(".", 1)[1]
        display_name = f"Data Source: {_titleize(data_part)}"
        description = "Represents data source/loading metadata and is retained mainly for evidence in non-authoring semantics."

    if "display_name" in override:
        display_name = override["display_name"]
    if "description" in override:
        description = override["description"]

    return {
        "display_name": display_name,
        "description": description,
    }


def is_mark_node(node_id: str) -> bool:
    return node_id.startswith(MARK_PREFIX)


def is_dataset_type_node(node_id: str) -> bool:
    return node_id.startswith(DATASET_TYPE_PREFIX)


def is_encode_position_node(node_id: str) -> bool:
    return node_id.startswith(ENCODE_POSITION_PREFIX)


def is_encode_property_node(node_id: str) -> bool:
    return node_id.startswith(ENCODE_PROPERTY_PREFIX)


def is_encode_facet_node(node_id: str) -> bool:
    return node_id.startswith(ENCODE_FACET_PREFIX)


def is_transform_node(node_id: str) -> bool:
    return node_id.startswith(TRANSFORM_PREFIX)


def is_scale_node(node_id: str) -> bool:
    return node_id.startswith(SCALE_PREFIX)


def is_coord_node(node_id: str) -> bool:
    return node_id.startswith(COORD_PREFIX)


def is_guide_axis_node(node_id: str) -> bool:
    return node_id.startswith(GUIDE_AXIS_PREFIX)


def is_guide_legend_node(node_id: str) -> bool:
    return node_id.startswith(GUIDE_LEGEND_PREFIX)


def is_guide_title_node(node_id: str) -> bool:
    return node_id == GUIDE_TITLE_UNIT or node_id.startswith(GUIDE_TITLE_UNIT + ".")


def is_guide_title_config_node(node_id: str) -> bool:
    return node_id == GUIDE_TITLE_CONFIG_UNIT or node_id.startswith(GUIDE_TITLE_CONFIG_UNIT + ".")


def is_guide_annotation_node(node_id: str) -> bool:
    return node_id.startswith(GUIDE_ANNOTATION_PREFIX)


def _tail_after_prefix(node_id: str, prefix: str) -> str:
    return node_id[len(prefix) :]


def _tail_segments(node_id: str, prefix: str) -> List[str]:
    tail = _tail_after_prefix(node_id, prefix)
    if not tail.strip():
        return []
    parts = [part.strip() for part in tail.split(".")]
    if any(not part for part in parts):
        return []
    return parts


def _has_unit_tail_segments(
    node_id: str,
    prefix: str,
    *,
    min_segments: int,
    max_segments: int,
) -> bool:
    segments = _tail_segments(node_id, prefix)
    if len(segments) < min_segments or len(segments) > max_segments:
        return False
    return True


def _is_property_level_style_node(node_id: str) -> bool:
    # Graph authoring mode only keeps fine-grained property style units.
    if is_scale_node(node_id):
        return _has_unit_tail_segments(node_id, SCALE_PREFIX, min_segments=1, max_segments=2)
    if is_coord_node(node_id):
        return _has_unit_tail_segments(node_id, COORD_PREFIX, min_segments=2, max_segments=2)
    if is_guide_axis_node(node_id):
        return _has_unit_tail_segments(node_id, GUIDE_AXIS_PREFIX, min_segments=2, max_segments=2)
    if is_guide_legend_node(node_id):
        return _has_unit_tail_segments(node_id, GUIDE_LEGEND_PREFIX, min_segments=2, max_segments=2)
    if node_id.startswith(GUIDE_TITLE_UNIT + "."):
        return _has_unit_tail_segments(node_id, GUIDE_TITLE_UNIT + ".", min_segments=1, max_segments=1)
    if node_id.startswith(GUIDE_TITLE_CONFIG_UNIT + "."):
        return _has_unit_tail_segments(node_id, GUIDE_TITLE_CONFIG_UNIT + ".", min_segments=1, max_segments=1)
    if node_id.startswith(MARK_CONFIG_PREFIX):
        return _has_unit_tail_segments(node_id, MARK_CONFIG_PREFIX, min_segments=2, max_segments=2)
    if node_id.startswith(STYLE_CONFIG_PREFIX):
        return _has_unit_tail_segments(node_id, STYLE_CONFIG_PREFIX, min_segments=2, max_segments=2)
    return False


def _is_style_unknown_property_node(node_id: str) -> bool:
    if not node_id.endswith(".unknown"):
        return False
    return _is_property_level_style_node(node_id)


def _is_valid_dataset_type_node(node_id: str) -> bool:
    if not is_dataset_type_node(node_id):
        return False
    dataset_type = _tail_after_prefix(node_id, DATASET_TYPE_PREFIX).strip()
    return dataset_type in ALLOWED_DATASET_TYPES


def _is_valid_canonical_authoring_node(node_id: str, taxonomy: Mapping[str, Any] | None = None) -> bool:
    if not node_id:
        return False
    if _is_valid_dataset_type_node(node_id):
        return True
    if is_mark_node(node_id):
        if not _has_unit_tail_segments(node_id, MARK_PREFIX, min_segments=1, max_segments=1):
            return False
        mark_type = _tail_after_prefix(node_id, MARK_PREFIX).strip().lower()
        return mark_type in _allowed_mark_types(taxonomy)
    if is_encode_position_node(node_id):
        return _has_unit_tail_segments(node_id, ENCODE_POSITION_PREFIX, min_segments=1, max_segments=1)
    if is_encode_property_node(node_id):
        return _has_unit_tail_segments(node_id, ENCODE_PROPERTY_PREFIX, min_segments=1, max_segments=1)
    if is_encode_facet_node(node_id):
        return _has_unit_tail_segments(node_id, ENCODE_FACET_PREFIX, min_segments=1, max_segments=1)
    if is_transform_node(node_id):
        return _has_unit_tail_segments(node_id, TRANSFORM_PREFIX, min_segments=1, max_segments=1)
    if is_scale_node(node_id):
        return _has_unit_tail_segments(node_id, SCALE_PREFIX, min_segments=1, max_segments=2)
    if is_coord_node(node_id):
        return _has_unit_tail_segments(node_id, COORD_PREFIX, min_segments=2, max_segments=2)
    if is_guide_axis_node(node_id):
        return _has_unit_tail_segments(node_id, GUIDE_AXIS_PREFIX, min_segments=2, max_segments=2)
    if is_guide_legend_node(node_id):
        return _has_unit_tail_segments(node_id, GUIDE_LEGEND_PREFIX, min_segments=2, max_segments=2)
    if is_guide_title_node(node_id):
        return _has_unit_tail_segments(node_id, GUIDE_TITLE_UNIT + ".", min_segments=1, max_segments=1)
    if is_guide_title_config_node(node_id):
        return _has_unit_tail_segments(node_id, GUIDE_TITLE_CONFIG_UNIT + ".", min_segments=1, max_segments=1)
    if is_guide_annotation_node(node_id):
        return _has_unit_tail_segments(node_id, GUIDE_ANNOTATION_PREFIX, min_segments=1, max_segments=1)
    if node_id.startswith(MARK_CONFIG_PREFIX):
        return _has_unit_tail_segments(node_id, MARK_CONFIG_PREFIX, min_segments=2, max_segments=2)
    if node_id.startswith(STYLE_CONFIG_PREFIX):
        return _has_unit_tail_segments(node_id, STYLE_CONFIG_PREFIX, min_segments=2, max_segments=2)
    return False


def _is_interaction_node(node_id: str) -> bool:
    if is_encode_property_node(node_id):
        channel = _tail_after_prefix(node_id, ENCODE_PROPERTY_PREFIX).split(".", 1)[0].strip().lower()
        if channel in INTERACTION_PROPERTY_CHANNELS:
            return True
        if channel.startswith("tooltip_") or channel.startswith("href_"):
            return True
    if is_guide_legend_node(node_id):
        channel = _tail_after_prefix(node_id, GUIDE_LEGEND_PREFIX).split(".", 1)[0].strip().lower()
        if channel in INTERACTION_PROPERTY_CHANNELS:
            return True
        if channel.startswith("tooltip_") or channel.startswith("href_"):
            return True
    if is_guide_annotation_node(node_id):
        kind = _tail_after_prefix(node_id, GUIDE_ANNOTATION_PREFIX).split(".", 1)[0].strip().lower()
        if "tooltip" in kind:
            return True
    return False


def is_rest_canonical_node(node_id: str, taxonomy: Mapping[str, Any] | None = None) -> bool:
    if not _is_valid_canonical_authoring_node(node_id, taxonomy=taxonomy):
        return False
    if _is_valid_dataset_type_node(node_id):
        return False
    if is_mark_node(node_id):
        return False
    if is_encode_position_node(node_id):
        return False
    if is_encode_property_node(node_id):
        return False
    return True


def canonicalize_unit_id(
    unit_id: str,
    semantic_mode: str = "authoring",
    taxonomy: Mapping[str, Any] | None = None,
) -> str | None:
    canonical = _analyzer_canonicalize_unit_id(unit_id, semantic_mode=semantic_mode, taxonomy=taxonomy)  # type: ignore[arg-type]
    if semantic_mode != "authoring":
        return canonical
    if not canonical:
        return None
    if not _is_valid_canonical_authoring_node(canonical, taxonomy=taxonomy):
        return None
    if canonical.endswith(".unknown") and not _is_style_unknown_property_node(canonical):
        return None
    if _is_interaction_node(canonical):
        return None
    return canonical


def load_report_rows(reports_dir: str | Path) -> Tuple[int, List[Dict[str, Any]]]:
    """Load valid report JSON objects from `*.analysis.json` files.

    Returns:
        (reports_scanned, valid_rows)
    """
    report_path = Path(reports_dir)
    files = sorted(report_path.glob("*.analysis.json"))
    scanned = len(files)
    rows: List[Dict[str, Any]] = []

    for file_path in files:
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        if isinstance(payload, dict):
            rows.append(payload)

    return scanned, rows


def _extract_node_presence(
    report: Mapping[str, Any],
    semantic_mode: str,
    taxonomy: Mapping[str, Any] | None = None,
) -> Set[str]:
    node_set: Set[str] = set()
    elements = report.get("normalized_elements")
    if not isinstance(elements, list):
        return node_set

    for element in elements:
        if not isinstance(element, dict):
            continue
        unit_id = element.get("unit_id")
        if not isinstance(unit_id, str) or not unit_id:
            continue
        canonical = canonicalize_unit_id(unit_id, semantic_mode=semantic_mode, taxonomy=taxonomy)
        if canonical:
            node_set.add(canonical)
    return node_set


def _normalize_pair(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _extract_pair_presence(
    report: Mapping[str, Any],
    semantic_mode: str,
    taxonomy: Mapping[str, Any] | None = None,
) -> Set[Tuple[str, str]]:
    pair_set: Set[Tuple[str, str]] = set()
    pairs = report.get("cooccurrence_pairs")
    if not isinstance(pairs, list):
        return pair_set

    for pair in pairs:
        if not isinstance(pair, dict):
            continue
        a = pair.get("element_a")
        b = pair.get("element_b")
        if not isinstance(a, str) or not a:
            continue
        if not isinstance(b, str) or not b:
            continue
        a_canonical = canonicalize_unit_id(a, semantic_mode=semantic_mode, taxonomy=taxonomy)
        b_canonical = canonicalize_unit_id(b, semantic_mode=semantic_mode, taxonomy=taxonomy)
        if not a_canonical or not b_canonical:
            continue
        if a_canonical == b_canonical:
            continue
        pair_set.add(_normalize_pair(a_canonical, b_canonical))
    return pair_set


def _extract_dataset_type_presence(report: Mapping[str, Any]) -> Set[str]:
    dataset_types: Set[str] = set()
    profiles = report.get("dataset_profiles")
    if not isinstance(profiles, list):
        return dataset_types

    for profile in profiles:
        if not isinstance(profile, dict):
            continue
        overall_type = profile.get("overall_type")
        if not isinstance(overall_type, str) or not overall_type:
            continue
        overall_type = overall_type.strip().lower()
        if not overall_type or overall_type == "unknown":
            continue
        candidate = f"{DATASET_TYPE_PREFIX}{overall_type}"
        if _is_valid_dataset_type_node(candidate):
            dataset_types.add(candidate)
    return dataset_types


def aggregate_presence(
    rows: Iterable[Mapping[str, Any]],
    semantic_mode: str = "authoring",
    taxonomy: Mapping[str, Any] | None = None,
) -> Tuple[Counter[str], Counter[Tuple[str, str]]]:
    """Aggregate chart-presence frequencies for nodes and unordered pairs."""
    node_frequency: Counter[str] = Counter()
    pair_weight: Counter[Tuple[str, str]] = Counter()

    for row in rows:
        unit_set = _extract_node_presence(row, semantic_mode=semantic_mode, taxonomy=taxonomy)
        pair_set = _extract_pair_presence(row, semantic_mode=semantic_mode, taxonomy=taxonomy)
        dataset_types = _extract_dataset_type_presence(row) if semantic_mode == "authoring" else set()
        mark_set = {unit_id for unit_id in unit_set if is_mark_node(unit_id)}

        for dataset_node in dataset_types:
            unit_set.add(dataset_node)
            for mark_node in mark_set:
                pair_set.add(_normalize_pair(dataset_node, mark_node))

        for unit_id in unit_set:
            node_frequency[unit_id] += 1

        for pair in pair_set:
            pair_weight[pair] += 1

    return node_frequency, pair_weight


def _extract_chart_index(chart_id: str) -> int | None:
    token = str(chart_id or "").strip()
    if not token:
        return None
    match = re.search(r"(\d+)$", token)
    if not match:
        return None
    try:
        return int(match.group(1))
    except Exception:
        return None


def _top_frequency_nodes(
    node_frequency: Mapping[str, int],
    predicate,
    *,
    top_k: int,
) -> List[Dict[str, Any]]:
    items: List[Tuple[str, int]] = []
    for node_id, freq in node_frequency.items():
        if not predicate(node_id):
            continue
        freq_int = int(freq)
        if freq_int <= 0:
            continue
        items.append((str(node_id), freq_int))
    items.sort(key=lambda pair: (-pair[1], pair[0]))
    return [{"id": node_id, "frequency": freq} for node_id, freq in items[: max(0, int(top_k))]]


def _build_run_summary(rows: Sequence[Mapping[str, Any]], node_frequency: Mapping[str, int]) -> Dict[str, Any]:
    llm_status_counts: Counter[str] = Counter()
    llm_calls_total = 0
    llm_calls_reported = 0
    chart_ids: List[str] = []
    chart_indexes: List[int] = []

    for row in rows:
        status_raw = row.get("llm_status")
        status = str(status_raw).strip().lower() if isinstance(status_raw, str) else "unknown"
        llm_status_counts[status or "unknown"] += 1

        llm_calls_used = row.get("llm_calls_used")
        if isinstance(llm_calls_used, (int, float)):
            llm_calls_total += int(llm_calls_used)
            llm_calls_reported += 1

        chart_id = row.get("chart_id")
        if isinstance(chart_id, str) and chart_id.strip():
            chart_id_value = chart_id.strip()
            chart_ids.append(chart_id_value)
            chart_index = _extract_chart_index(chart_id_value)
            if chart_index is not None:
                chart_indexes.append(chart_index)

    chart_ids_sorted = sorted(chart_ids)
    chart_index_min = min(chart_indexes) if chart_indexes else None
    chart_index_max = max(chart_indexes) if chart_indexes else None
    total_reports = int(len(rows))
    success_reports = int(llm_status_counts.get("success", 0))
    llm_success_rate = float(success_reports / total_reports) if total_reports > 0 else 0.0

    return {
        "chart_count": total_reports,
        "chart_id_range": {
            "first": chart_ids_sorted[0] if chart_ids_sorted else None,
            "last": chart_ids_sorted[-1] if chart_ids_sorted else None,
            "index_min": chart_index_min,
            "index_max": chart_index_max,
        },
        "llm_status_counts": dict(sorted(llm_status_counts.items(), key=lambda item: item[0])),
        "llm_calls_total": int(llm_calls_total),
        "llm_calls_reported": int(llm_calls_reported),
        "llm_success_rate": float(llm_success_rate),
        "top_dataset_types": _top_frequency_nodes(node_frequency, is_dataset_type_node, top_k=5),
        "top_marks": _top_frequency_nodes(node_frequency, is_mark_node, top_k=8),
    }


def orient_pair(a: str, b: str, node_frequency: Mapping[str, int]) -> Tuple[str, str, str]:
    """Direction rule:
    1) dataset-type to mark (if one side is dataset.type.* and the other is mark),
    2) mark-first (if exactly one side is a mark action),
    3) higher frequency -> lower frequency,
    4) lexicographic tie-break.
    """
    a_is_dataset = is_dataset_type_node(a)
    b_is_dataset = is_dataset_type_node(b)
    a_is_mark = is_mark_node(a)
    b_is_mark = is_mark_node(b)

    if a_is_dataset and b_is_mark:
        return a, b, "dataset_type_to_mark"
    if b_is_dataset and a_is_mark:
        return b, a, "dataset_type_to_mark"

    if a_is_mark != b_is_mark:
        return (a, b, "mark_first") if a_is_mark else (b, a, "mark_first")

    a_freq = int(node_frequency.get(a, 0))
    b_freq = int(node_frequency.get(b, 0))
    if a_freq > b_freq:
        return a, b, "frequency"
    if b_freq > a_freq:
        return b, a, "frequency"

    return (a, b, "lexicographic_tie") if a <= b else (b, a, "lexicographic_tie")


def is_parallel_relation(a: str, b: str, node_frequency: Mapping[str, int], max_gap_ratio: float = PARALLEL_RELATION_MAX_GAP_RATIO) -> bool:
    """Return True when node size gap is small enough to treat as parallel relation.

    Node size is represented by chart-presence frequency.
    Gap ratio = abs(a_freq - b_freq) / max(a_freq, b_freq).
    """
    a_freq = max(0, int(node_frequency.get(a, 0)))
    b_freq = max(0, int(node_frequency.get(b, 0)))
    max_freq = max(a_freq, b_freq)
    if max_freq <= 0:
        return False
    gap_ratio = abs(a_freq - b_freq) / float(max_freq)
    return gap_ratio <= float(max_gap_ratio)


def _node_priority(node_id: str, node_frequency: Mapping[str, int]) -> Tuple[int, int, str]:
    if _is_valid_dataset_type_node(node_id):
        tier = 0
    elif is_mark_node(node_id):
        tier = 1
    elif is_encode_position_node(node_id):
        tier = 2
    elif is_encode_property_node(node_id):
        tier = 3
    else:
        tier = 4
    return (tier, -int(node_frequency.get(node_id, 0)), node_id)


def _topological_sort(nodes: Sequence[str], edges: Sequence[Mapping[str, Any]], node_frequency: Mapping[str, int]) -> List[str]:
    adjacency: Dict[str, List[str]] = defaultdict(list)
    indegree: Dict[str, int] = {node: 0 for node in nodes}

    for edge in edges:
        source = str(edge["source"])
        target = str(edge["target"])
        adjacency[source].append(target)
        indegree[target] = indegree.get(target, 0) + 1
        indegree.setdefault(source, indegree.get(source, 0))

    for source in adjacency:
        adjacency[source].sort(key=lambda node: _node_priority(node, node_frequency))

    heap: List[Tuple[Tuple[int, int, str], str]] = []
    for node in nodes:
        if indegree.get(node, 0) == 0:
            heapq.heappush(heap, (_node_priority(node, node_frequency), node))

    order: List[str] = []
    seen: Set[str] = set()
    while heap:
        _, current = heapq.heappop(heap)
        if current in seen:
            continue
        seen.add(current)
        order.append(current)

        for nxt in adjacency.get(current, []):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, (_node_priority(nxt, node_frequency), nxt))

    if len(order) == len(nodes):
        return order

    # Defensive fallback for unexpected cycles: keep deterministic output.
    missing = sorted([node for node in nodes if node not in seen], key=lambda n: _node_priority(n, node_frequency))
    return order + missing


def _compute_levels(order: Sequence[str], bins: Mapping[str, int]) -> Dict[str, int]:
    levels: Dict[str, int] = {}
    for node in order:
        if _is_valid_dataset_type_node(node):
            levels[node] = 1
            continue
        if is_mark_node(node):
            levels[node] = 2
            continue
        if is_encode_position_node(node):
            levels[node] = 3
            continue
        if is_encode_property_node(node):
            levels[node] = 4
            continue
        levels[node] = 4 + max(1, int(bins.get(node, 1)))
    return levels


def _assign_frequency_bins(
    nodes: Sequence[str],
    node_frequency: Mapping[str, int],
    quantile_bins: int,
    taxonomy: Mapping[str, Any] | None = None,
) -> Dict[str, int]:
    bins: Dict[str, int] = {}
    fixed_level_nodes = [
        node
        for node in nodes
        if _is_valid_dataset_type_node(node) or is_mark_node(node) or is_encode_position_node(node) or is_encode_property_node(node)
    ]
    remaining_nodes = [node for node in nodes if is_rest_canonical_node(node, taxonomy=taxonomy)]

    for node in fixed_level_nodes:
        bins[node] = 0

    sorted_remaining = sorted(remaining_nodes, key=lambda node: (-int(node_frequency.get(node, 0)), node))
    total = len(sorted_remaining)
    if total == 0:
        return bins

    q_bins = max(1, quantile_bins)
    for idx, node in enumerate(sorted_remaining):
        # Quantile by rank (count-based), stable and deterministic.
        freq_bin = (idx * q_bins) // total + 1
        if freq_bin > q_bins:
            freq_bin = q_bins
        bins[node] = freq_bin

    return bins


def _build_nodes_edges(
    node_frequency: Mapping[str, int],
    pair_weight: Mapping[Tuple[str, str], float],
    quantile_bins: int,
    description_overrides: Mapping[str, Mapping[str, str]] | None = None,
    taxonomy: Mapping[str, Any] | None = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int], Dict[str, int]]:
    node_ids: Set[str] = set(node_frequency.keys())
    directed_edges: List[Dict[str, Any]] = []
    in_degree: Counter[str] = Counter()
    out_degree: Counter[str] = Counter()

    for (a, b), weight in sorted(pair_weight.items(), key=lambda item: (item[0][0], item[0][1])):
        pair_key = "||".join([a, b])
        if is_parallel_relation(a, b, node_frequency):
            for source, target in ((a, b), (b, a)):
                directed_edges.append(
                    {
                        "source": source,
                        "target": target,
                        "weight": float(weight),
                        "direction_reason": "parallel_relation",
                        "pair_key": pair_key,
                    }
                )
                node_ids.add(source)
                node_ids.add(target)
                out_degree[source] += 1
                in_degree[target] += 1
            continue

        source, target, reason = orient_pair(a, b, node_frequency)
        directed_edges.append(
            {
                "source": source,
                "target": target,
                "weight": float(weight),
                "direction_reason": reason,
                "pair_key": pair_key,
            }
        )
        node_ids.add(source)
        node_ids.add(target)
        out_degree[source] += 1
        in_degree[target] += 1

    sorted_nodes = sorted(node_ids, key=lambda node: _node_priority(node, node_frequency))
    order = _topological_sort(sorted_nodes, directed_edges, node_frequency)
    bins = _assign_frequency_bins(sorted_nodes, node_frequency, quantile_bins, taxonomy=taxonomy)
    levels = _compute_levels(order, bins)

    nodes: List[Dict[str, Any]] = []
    for node_id in sorted_nodes:
        frequency = int(node_frequency.get(node_id, 0))
        mark_flag = is_mark_node(node_id)
        dataset_flag = is_dataset_type_node(node_id)
        text_meta = node_text_metadata(node_id, description_overrides=description_overrides)
        if dataset_flag:
            default_level = 1
            rank_tier = 0
        elif mark_flag:
            default_level = 2
            rank_tier = 1
        elif is_encode_position_node(node_id):
            default_level = 3
            rank_tier = 2
        elif is_encode_property_node(node_id):
            default_level = 4
            rank_tier = 3
        else:
            default_level = 5
            rank_tier = 4
        nodes.append(
            {
                "id": node_id,
                "label": node_id,
                "display_name": text_meta["display_name"],
                "description": text_meta["description"],
                "frequency": frequency,
                "is_mark": mark_flag,
                "is_dataset_type": dataset_flag,
                "rank_key": f"{rank_tier}|{999_999_999 - frequency:09d}|{node_id}",
                "topo_level": int(levels.get(node_id, default_level)),
                "freq_bin": int(bins.get(node_id, 0 if mark_flag else max(1, quantile_bins))),
                "in_degree": int(in_degree.get(node_id, 0)),
                "out_degree": int(out_degree.get(node_id, 0)),
            }
        )

    directed_edges.sort(
        key=lambda edge: (
            -float(edge["weight"]),
            str(edge["source"]),
            str(edge["target"]),
            str(edge["pair_key"]),
        )
    )
    return nodes, directed_edges, levels, bins


def build_graph_data_from_rows(
    rows: Sequence[Mapping[str, Any]],
    reports_scanned: int,
    top_n_default: int = 120,
    quantile_bins: int = 5,
    semantic_mode: str = "authoring",
    description_overrides: Mapping[str, Mapping[str, str]] | None = None,
    taxonomy: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    if semantic_mode not in {"authoring", "raw"}:
        raise ValueError(f"Unsupported semantic_mode: {semantic_mode}")

    node_frequency, pair_weight = aggregate_presence(rows, semantic_mode=semantic_mode, taxonomy=taxonomy)
    run_summary = _build_run_summary(rows, node_frequency)

    # Normalize pair weights to [0.0, 1.0] by dividing by total chart count.
    total_charts = max(1, len(rows))
    normalized_pair_weight: Counter[Tuple[str, str]] = Counter(
        {pair: count / total_charts for pair, count in pair_weight.items()}
    )

    nodes, edges, levels, _bins = _build_nodes_edges(
        node_frequency,
        normalized_pair_weight,
        quantile_bins,
        description_overrides=description_overrides,
        taxonomy=taxonomy,
    )

    frequencies = [int(node["frequency"]) for node in nodes]
    if frequencies:
        frequency_stats = {
            "min": int(min(frequencies)),
            "max": int(max(frequencies)),
            "median": float(median(frequencies)),
            "node_count": int(len(frequencies)),
            "nonzero_count": int(sum(1 for value in frequencies if value > 0)),
        }
    else:
        frequency_stats = {"min": 0, "max": 0, "median": 0.0, "node_count": 0, "nonzero_count": 0}

    level_count = max((int(node["topo_level"]) for node in nodes), default=1)
    graph = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "reports_scanned": int(reports_scanned),
            "reports_used": int(len(rows)),
            "defaults": {
                "top_n_default": int(max(1, top_n_default)),
                "quantile_bins": int(max(1, quantile_bins)),
                "semantic_mode": semantic_mode,
                "parallel_relation_max_gap_ratio": float(PARALLEL_RELATION_MAX_GAP_RATIO),
            },
            "run_summary": run_summary,
        },
        "nodes": nodes,
        "edges": edges,
        "layout": {
            "level_count": int(level_count),
            "bin_count": int(max(1, quantile_bins)),
            "frequency_stats": frequency_stats,
        },
    }
    return graph


def build_graph_data(
    reports_dir: str | Path,
    top_n_default: int = 120,
    quantile_bins: int = 5,
    semantic_mode: str = "authoring",
    description_overrides: Mapping[str, Mapping[str, str]] | None = None,
    taxonomy: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    reports_scanned, rows = load_report_rows(reports_dir)
    return build_graph_data_from_rows(
        rows=rows,
        reports_scanned=reports_scanned,
        top_n_default=top_n_default,
        quantile_bins=quantile_bins,
        semantic_mode=semantic_mode,
        description_overrides=description_overrides,
        taxonomy=taxonomy,
    )


def write_graph_data(graph_data: Mapping[str, Any], output_path: str | Path) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(graph_data, ensure_ascii=True, indent=2), encoding="utf-8")
    return out_path.resolve()
