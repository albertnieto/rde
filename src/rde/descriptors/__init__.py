"""Parameterised descriptor templates: generate, evaluate and rank them."""

from rde.descriptors.compute import evaluate_template, evaluate_templates
from rde.descriptors.enumerate import (
    catalog_size,
    default_pipeline_templates,
    enumerate_descriptor_templates,
)
from rde.descriptors.materialize import materialize_template_column
from rde.descriptors.rank import (
    DerivedDescriptorRanker,
    DescriptorCandidate,
    DescriptorTemplateRanker,
    candidates_to_records,
    descriptor_variable_columns,
    rank_descriptor_generators,
)
from rde.descriptors.spec import DescriptorTemplate

__all__ = [
    "DescriptorCandidate",
    "DescriptorTemplate",
    "DescriptorTemplateRanker",
    "DerivedDescriptorRanker",
    "catalog_size",
    "candidates_to_records",
    "default_pipeline_templates",
    "descriptor_variable_columns",
    "enumerate_descriptor_templates",
    "evaluate_template",
    "evaluate_templates",
    "materialize_template_column",
    "rank_descriptor_generators",
]
