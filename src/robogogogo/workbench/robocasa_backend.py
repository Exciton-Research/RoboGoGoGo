"""RoboCasa kitchens using their native mobile / humanoid controller contracts."""

from dataclasses import replace

from .robosuite_backend import RobosuiteEnvironment


class RoboCasaEnvironment(RobosuiteEnvironment):
    def _make_native(self, seed):
        # Import registers kitchen tasks and RoboCasa robot classes with robosuite.
        import robocasa  # noqa: F401

        return super()._make_native(seed)

    def _task_metadata(self):
        metadata = self.env.get_ep_meta()
        return {key: metadata[key] for key in ("layout_id", "style_id")}

    def _resolve_instruction(self):
        language = self.env.get_ep_meta().get("lang")
        if not language:
            raise ValueError("RoboCasa task did not expose its native language instruction")
        self.config = replace(self.config, instruction=language)

    def _version(self):
        from importlib.metadata import version

        return version("robocasa")
