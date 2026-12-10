#!/usr/bin/env python3
"""
Property Taxonomy Loader and Utilities
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any


def load_property_taxonomy(
    path: str | Path,
) -> Dict[str, Any]:
    """Load property taxonomy JSON"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_all_properties(taxonomy: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract all properties from all levels"""
    properties = []
    hierarchy = taxonomy.get("hierarchy", {})

    for level in ["L1", "L2", "L3"]:
        properties.extend(hierarchy.get(level, []))

    return properties


def get_properties_by_level(
    taxonomy: Dict[str, Any],
    level: str,
) -> List[Dict[str, Any]]:
    """Get properties at specific level"""
    hierarchy = taxonomy.get("hierarchy", {})
    return hierarchy.get(level, [])


def property_id_to_name(
    taxonomy: Dict[str, Any],
    prop_id: str,
) -> str:
    """Get property name from ID"""
    for prop in get_all_properties(taxonomy):
        if prop.get("id") == prop_id:
            return prop.get("name", prop_id)
    return prop_id
