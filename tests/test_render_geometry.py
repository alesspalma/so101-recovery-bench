import os
from itertools import combinations
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from tabletop.benchmark_scene import benchmark_model
from tabletop.tasks import TASKS


@pytest.mark.parametrize("task", TASKS.values(), ids=TASKS)
def test_visible_box_tops_do_not_share_depth(task, model_and_station):
    _, station, camera = model_and_station
    assets = Path(os.environ.get("TABLETOP_TEST_ASSETS", ".assets/so101"))
    model = benchmark_model(assets, station, camera, task)
    data = mj.MjData(model)
    for progress in np.linspace(0, 1, 5) if task.rails else (0,):
        for rail in task.rails:
            data.joint(f"{rail.id}_travel").qpos[0] = progress * rail.length
        mj.mj_forward(model, data)
        faces = []
        for i in range(model.geom("table").id, model.ngeom):
            if model.geom_type[i] != mj.mjtGeom.mjGEOM_BOX or model.geom_rgba[i, 3] == 0:
                continue
            x, y, z = data.geom_xpos[i]
            axes = data.geom_xmat[i].reshape(3, 3)
            if np.isclose(axes[2, 2], 1, atol=1e-8, rtol=0):
                faces.append((model.geom(i).name, z + model.geom_size[i, 2], np.array([x, y]),
                              axes[:2, :2], model.geom_size[i, :2]))
        for (name_a, z_a, centre_a, axes_a, half_a), (name_b, z_b, centre_b, axes_b, half_b) in combinations(faces, 2):
            if abs(z_a - z_b) > 5e-6:
                continue
            normals = np.vstack((axes_a.T, axes_b.T))
            distance = np.abs(normals @ (centre_a - centre_b))
            bounds = np.abs(normals @ axes_a) @ half_a + np.abs(normals @ axes_b) @ half_b
            assert np.any(distance >= bounds - 1e-6), (name_a, name_b, progress)
