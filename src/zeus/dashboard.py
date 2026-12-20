"""Convenience exports and module entry point for the Zeus dashboard."""

import sys

from zeus.dashboard_server import (
    DashboardServer,
    default_index_path,
    default_overlay_path,
    main,
)
from zeus.dashboard_service import (
    DashboardAuthError,
    DashboardConflictError,
    DashboardError,
    DashboardNotFoundError,
    DashboardService,
    DashboardValidationError,
    create_demo_dashboard_service,
)

__all__ = [
    "DashboardAuthError",
    "DashboardConflictError",
    "DashboardError",
    "DashboardNotFoundError",
    "DashboardServer",
    "DashboardService",
    "DashboardValidationError",
    "create_demo_dashboard_service",
    "default_index_path",
    "default_overlay_path",
    "main",
]


if __name__ == "__main__":
    main(argv=sys.argv[1:])
