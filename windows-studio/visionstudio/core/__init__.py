"""Qt-free domain logic: projects, labels, geometry, scene description."""

from .geometry import Box, Detection
from .project import DatasetSummary, Project, ProjectError

__all__ = ["Box", "Detection", "Project", "ProjectError", "DatasetSummary"]
