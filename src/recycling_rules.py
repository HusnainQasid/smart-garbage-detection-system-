"""Transparent mapping from detected waste classes to disposal guidance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class DisposalRule:
    """Disposal guidance record for a single dataset waste class."""

    class_name: str
    stream: str
    bin_color: str
    action: str
    notes: str


DISPOSAL_DISCLAIMER = (
    "General guidance only: municipal recycling and composting rules vary by location. "
    "Always verify local facility guidelines before disposal."
)

# Keys must match the exact class names in data.yaml.
RECYCLING_RULE_TABLE: Dict[str, DisposalRule] = {
    "BIODEGRADABLE": DisposalRule(
        class_name="BIODEGRADABLE",
        stream="Compost / Organic Waste",
        bin_color="Green",
        action="Place in organics/compost bin if free of plastic packaging or contamination.",
        notes="Keep separate from plastics, metals, and coated wrappers.",
    ),
    "CARDBOARD": DisposalRule(
        class_name="CARDBOARD",
        stream="Dry Recyclables (Fiber)",
        bin_color="Blue",
        action="Flatten boxes, keep dry, remove tape/plastic liners, and place in paper/cardboard recycling.",
        notes="Greasy or heavily food-soiled cardboard (e.g., soaked pizza boxes) usually goes to compost or general waste.",
    ),
    "GLASS": DisposalRule(
        class_name="GLASS",
        stream="Recyclable Glass",
        bin_color="Blue / Glass Bank",
        action="Empty and lightly rinse bottles or jars; place in glass recycling.",
        notes="Broken window glass, ceramics, and lightbulbs are typically excluded from bottle recycling.",
    ),
    "METAL": DisposalRule(
        class_name="METAL",
        stream="Recyclable Metals",
        bin_color="Blue / Yellow",
        action="Empty and rinse cans/tins; place in metal or mixed dry recycling.",
        notes="Do not crush aerosol cans or include batteries/electronic components.",
    ),
    "PAPER": DisposalRule(
        class_name="PAPER",
        stream="Dry Recyclables (Fiber)",
        bin_color="Blue",
        action="Keep clean and dry; place in paper recycling bin.",
        notes="Shredded, wet, thermal-receipt, or plastic-laminated paper may not be accepted curbside.",
    ),
    "PLASTIC": DisposalRule(
        class_name="PLASTIC",
        stream="Recyclable Plastics (Check Resin Code)",
        bin_color="Yellow / Blue",
        action="Empty, rinse, and check local resin codes (commonly PET #1 and HDPE #2).",
        notes="Soft plastic bags/films and multi-layer wrappers often require drop-off or general disposal.",
    ),
}


def get_disposal_guidance(class_name: str) -> DisposalRule:
    """Return the DisposalRule for a predicted class name."""
    normalized = class_name.strip().upper()
    if normalized not in RECYCLING_RULE_TABLE:
        return DisposalRule(
            class_name=class_name,
            stream="General Disposal / Manual Check",
            bin_color="Black / Grey",
            action="Inspect item manually and follow local waste authority instructions.",
            notes="Predicted label is outside the six supported dataset classes.",
        )
    return RECYCLING_RULE_TABLE[normalized]


def summarize_detections(class_names: List[str]) -> Dict[str, dict]:
    """Aggregate per-class counts and attach disposal guidance for detected items."""
    counts: Dict[str, int] = {}
    for name in class_names:
        key = name.strip().upper()
        counts[key] = counts.get(key, 0) + 1

    summary: Dict[str, dict] = {}
    for cls, count in sorted(counts.items()):
        rule = get_disposal_guidance(cls)
        summary[cls] = {
            "count": count,
            "stream": rule.stream,
            "bin_color": rule.bin_color,
            "action": rule.action,
            "notes": rule.notes,
        }
    return summary
