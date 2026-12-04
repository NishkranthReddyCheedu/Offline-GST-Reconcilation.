"""Offline GST Invoice Reconciliation Copilot."""

from gst_recon.core.offline import disable_telemetry

__version__ = "0.1.0"

# Opt out of every library's telemetry as soon as the package is imported.
disable_telemetry()
