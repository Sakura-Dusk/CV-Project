"""Raw Gym from pushany-analytic-v4, limited to the continuous environment."""

from pathlib import Path

from .pushany_env import PushAnyContactEnv, _rotation, pygame, pymunk

ACTION_VERSION = "analytic_mesh_disk_push_v2"

def _load_asset(asset):
    if isinstance(asset, (str, Path)):
        from .analytic_geometry import load_asset
        return load_asset(asset)
    return asset


class AnalyticRawEnv(PushAnyContactEnv):
    """Continuous world-space pusher control with the asset's collision mesh."""

    def __init__(self, shape_asset, *, show_mesh=False, **kwargs):
        self.show_mesh = bool(show_mesh)
        super().__init__(_load_asset(shape_asset), **kwargs)

    @staticmethod
    def _validate_shape_asset(shape_asset):
        from .analytic_geometry import AnalyticAsset
        if not isinstance(shape_asset, AnalyticAsset):
            raise TypeError("shape_asset must be an AnalyticAsset or its directory")

    def _candidate_observation_size(self):
        return 2 * len(self.shape_asset.points_local)

    def reset(self, *, seed=None, options=None):
        # Reset the collision solver's cached contacts as well as body poses.
        if self.state_history:
            self._setup()
        return super().reset(seed=seed, options=options)

    def boundary_points_world(self):
        base = self.shape_asset.candidates.corner_id < 0
        return self.candidate_points_world()[base]

    def _get_info(self):
        info = super()._get_info()
        info.update(shape_mesh_hash=self.shape_asset.mesh_hash, action_version=ACTION_VERSION)
        return info

    def _draw(self):
        size = int(self.world_size)
        surface = pygame.Surface((size, size))
        surface.fill(pygame.Color("white"))
        goal_color, material_color, edge_color = "#e8f2de", "#a4cfd0", "#41717a"
        current = self.current_pose()
        turn = _rotation(current[2])
        self._draw_polygon(surface, self._polygon_at(self.goal_pose), goal_color)
        self._draw_polygon(surface, self._polygon_at(current), material_color)
        if self.show_mesh:
            for part in self.shape_asset.convex_parts:
                pixels = [pymunk.pygame_util.to_pygame(tuple(p), surface)
                          for p in part @ turn.T + current[:2]]
                pygame.draw.lines(surface, edge_color, True, pixels, 1)
        for ring in self.shape_asset.rings:
            pixels = [pymunk.pygame_util.to_pygame(tuple(p), surface)
                      for p in ring @ turn.T + current[:2]]
            pygame.draw.lines(surface, edge_color, True, pixels, 1)
        tool_pixel = pymunk.pygame_util.to_pygame(tuple(self.agent.position), surface)
        radius = max(1, int(round(self.agent_shape.radius)))
        pygame.draw.circle(surface, "#edb85f", tool_pixel, radius)
        pygame.draw.circle(surface, "#9d6522", tool_pixel, radius, 1)
        return surface
