from __future__ import annotations

import ast
import unittest
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = BACKEND_ROOT.parent


def websocket_paths(relative_path: str) -> set[str]:
    source_path = BACKEND_ROOT / relative_path
    tree = ast.parse(
        source_path.read_text(encoding="utf-8"),
        filename=str(source_path),
    )
    paths = set()

    for node in ast.walk(tree):
        if not isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            continue

        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue

            function = decorator.func

            if (
                isinstance(function, ast.Attribute)
                and function.attr == "websocket"
                and decorator.args
            ):
                value = decorator.args[0]

                if isinstance(value, ast.Constant):
                    paths.add(value.value)

    return paths


class SecuritySurfaceTests(unittest.TestCase):
    def test_only_authorized_interpreter_router_is_exposed(self):
        main_paths = websocket_paths("gateway/main.py")
        router_paths = websocket_paths(
            "gateway/interpreter_router.py"
        )

        self.assertNotIn(
            "/ws/interpreter",
            main_paths,
        )
        self.assertIn(
            "/ws/interpreter/v2",
            router_paths,
        )

    def test_legacy_gateway_bridge_import_is_absent(self):
        main_source = (
            BACKEND_ROOT
            / "gateway/main.py"
        ).read_text(encoding="utf-8")

        self.assertNotIn(
            "RedisStreamClient",
            main_source,
        )
        self.assertNotIn(
            'app.websocket("/ws/interpreter")',
            main_source,
        )
        self.assertNotIn(
            "audio.in.v2",
            main_source,
        )

    def test_unsafe_dead_user_surface_stays_removed(self):
        retired_paths = (
            BACKEND_ROOT / "gateway/routers/users.py",
            BACKEND_ROOT / "gateway/schemas.py",
            BACKEND_ROOT / "ws_listen.py",
        )

        for path in retired_paths:
            with self.subTest(path=path):
                self.assertFalse(path.exists())

    def test_deployment_does_not_publish_legacy_endpoint(self):
        deployment = (
            BACKEND_ROOT
            / "deploy/DEPLOY_RUNPOD.md"
        ).read_text(encoding="utf-8")

        self.assertNotIn(
            "VITE_RTLS_WS_BASE",
            deployment,
        )
        self.assertNotIn(
            "/ws/interpreter\n",
            deployment,
        )
        self.assertIn(
            "VITE_INTERPRETER_V2_WS_URL",
            deployment,
        )


if __name__ == "__main__":
    unittest.main()
