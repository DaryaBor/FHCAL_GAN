"""Nominal FHCal impact conditions for the M0--M3 datasets."""
import numpy as np


# Common reference plane, based on the first recorded FHCal points (cm).
# This is not a measurement of the actual per-event entry point.
IMPACT_Z_CM = 202.02


def nominal_impact_points(data, geometry, n_events):
    """Return [N, 3] nominal impact coordinates in global FHCal coordinates (cm).

    The target module and offsets are generation metadata, not energy deposits.
    Module centers come from the same geometry used by the model.
    """
    required = ('TargetModule', 'DX', 'DY')
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(
            f'Nominal impact conditions require NPZ fields {missing}; '
            'use the M0--M3 datasets with target module and impact offsets.'
        )

    modules = np.asarray(data['TargetModule']).reshape(-1)
    dx = np.asarray(data['DX'], dtype=np.float32).reshape(-1)
    dy = np.asarray(data['DY'], dtype=np.float32).reshape(-1)
    if any(a.shape != (n_events,) for a in (modules, dx, dy)):
        raise ValueError('TargetModule, DX and DY must have one value per event')
    if not all(np.isfinite(a).all() for a in (modules, dx, dy)):
        raise ValueError('Nonfinite impact metadata')
    if np.any(modules != np.floor(modules)):
        raise ValueError('TargetModule must contain integer module IDs')

    centers = {m.module_id: (m.x, m.y) for m in geometry.modules}
    unknown = set(np.unique(modules)) - set(centers)
    if unknown:
        raise ValueError(f'Unknown TargetModule IDs: {sorted(unknown)}')

    point = np.empty((n_events, 3), dtype=np.float32)
    for module_id in np.unique(modules):
        mask = modules == module_id
        x, y = centers[int(module_id)]
        point[mask, 0] = x + dx[mask]
        point[mask, 1] = y + dy[mask]
    point[:, 2] = IMPACT_Z_CM
    return point
