"""Tests for GitHub auth and private registry helpers in the plugins browser."""

from __future__ import annotations

from io import BytesIO
import subprocess
import tkinter as tk
from tkinter import ttk
from pathlib import Path
from unittest.mock import patch

import pytest
import urllib.error
import yaml

from avlite.plugins.p60_visualizer_tk import p63_plugins_app as cp


@pytest.fixture
def token_path(tmp_path, monkeypatch):
    path = tmp_path / "github_oauth.json"
    monkeypatch.setattr(cp._GitHubClient, "_github_token_path", staticmethod(lambda: path))
    return path


def test_git_auth_args_empty():
    assert cp._GitOperations._git_auth_args(None) == []
    assert cp._GitOperations._git_auth_args("") == []


def test_git_auth_args_bearer():
    args = cp._GitOperations._git_auth_args("secret-token")
    assert args[0] == "-c"
    assert "Authorization: Basic" in args[1]
    assert "Bearer" not in args[1]


def test_git_subprocess_env():
    assert cp._GitOperations._git_subprocess_env()["GIT_TERMINAL_PROMPT"] == "0"


def test_authenticated_clone_url():
    url = cp._GitOperations._authenticated_clone_url("https://github.com/AV-Lab/a2rl.git", "tok")
    assert url == "https://x-access-token:tok@github.com/AV-Lab/a2rl.git"


def test_save_and_load_github_token(token_path):
    with patch.object(cp._GitHubClient, "_github_user", return_value="avlab-user"):
        cp._GitHubClient._save_github_token("tok123", "avlab-user")
        assert token_path.stat().st_mode & 0o777 == 0o600
        loaded = cp._GitHubClient._load_github_token()
    assert loaded == ("tok123", "avlab-user")


def test_clear_github_token(token_path):
    token_path.write_text("{}", encoding="utf-8")
    cp._GitHubClient._clear_github_token()
    assert not token_path.exists()


def test_fetch_registry_public():
    payload = yaml.safe_dump({"plugins": [{"name": "demo", "repository": "https://github.com/x/y"}]})
    response = BytesIO(payload.encode())

    class FakeResp:
        def read(self):
            return response.read()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", return_value=FakeResp()):
        plugins = cp._PluginOperations.fetch_registry(private=False)
    assert plugins[0]["name"] == "demo"


def test_fetch_registry_private():
    payload = yaml.safe_dump({"plugins": [{"name": "private_plugin", "repository": "https://github.com/a/b"}]})
    with patch.object(cp._GitHubClient, "_github_api", return_value=payload.encode()) as api_mock:
        plugins = cp._PluginOperations.fetch_registry(private=True, token="gho_test")
    assert plugins[0]["name"] == "private_plugin"
    api_mock.assert_called_once()
    assert cp.PRIVATE_REGISTRY_REPO in api_mock.call_args[0][0]
    assert "ref=main" in api_mock.call_args[0][0]


def test_parse_github_sso_url():
    header = (
        "required; url=https://github.com/orgs/AV-Lab/sso"
        "?authorization_request=ABC123"
    )
    assert cp._GitHubClient._parse_github_sso_url(header) == (
        "https://github.com/orgs/AV-Lab/sso?authorization_request=ABC123"
    )
    assert cp._GitHubClient._parse_github_sso_url("") is None


def test_github_api_raises_with_sso_url():
    class FakeHTTPError(urllib.error.HTTPError):
        def __init__(self):
            super().__init__(
                "https://api.github.com/test",
                403,
                "Forbidden",
                {
                    "X-GitHub-SSO": (
                        "required; url=https://github.com/orgs/AV-Lab/sso"
                        "?authorization_request=ABC123"
                    )
                },
                BytesIO(
                    b'{"message":"Resource protected by organization SAML enforcement."}'
                ),
            )

    with patch("urllib.request.urlopen", side_effect=FakeHTTPError()):
        with pytest.raises(cp.GitHubApiError) as exc_info:
            cp._GitHubClient._github_api("https://api.github.com/test", "gho_test")
    err = exc_info.value
    assert err.status == 403
    assert "SAML" in str(err)
    assert err.sso_url == "https://github.com/orgs/AV-Lab/sso?authorization_request=ABC123"


def test_poll_device_flow_returns_token():
    responses = [
        {"error": "authorization_pending"},
        {"access_token": "gho_new", "token_type": "bearer"},
    ]

    def fake_post(url, data):
        return responses.pop(0)

    with patch.object(cp._GitHubClient, "_github_form_post", side_effect=fake_post):
        with patch.object(cp.time, "sleep"):
            token = cp._GitHubClient._poll_device_flow("device-code", interval=1, expires_in=60)
    assert token == "gho_new"


def test_start_device_flow_requires_client_id(monkeypatch):
    monkeypatch.setattr(cp, "GITHUB_OAUTH_CLIENT_ID", "")
    with pytest.raises(ValueError, match="AVLITE_GITHUB_OAUTH_CLIENT_ID"):
        cp._GitHubClient._start_device_flow()


def test_install_plugin_uses_git_auth(monkeypatch, tmp_path):
    calls: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if len(cmd) > 1 and cmd[1] == "clone":
            Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cp.subprocess, "run", fake_run)
    entry = {
        "name": "p",
        "repository": "https://github.com/org/private-plugin",
        "version": "latest",
        "require_ros": True,
        "min_ros_version": "humble",
    }
    dest = cp._PluginOperations.install_plugin(entry, tmp_path, token="gho_test")
    sidecar = dest / ".avlite-registry.yaml"
    assert sidecar.is_file()
    assert "require_ros" in sidecar.read_text(encoding="utf-8")
    clone_cmd = calls[0]
    assert clone_cmd[0] == "git"
    assert clone_cmd[1] == "clone"
    assert "x-access-token:gho_test@github.com/org/private-plugin" in clone_cmd[4]
    set_url_cmd = next(c for c in calls if "set-url" in c)
    assert set_url_cmd[-1] == "https://github.com/org/private-plugin"


def test_install_plugin_supports_monorepo_subdir(monkeypatch, tmp_path):
    def fake_run(cmd, **kwargs):
        if len(cmd) > 1 and cmd[1] == "clone":
            root = Path(cmd[-1])
            package = root / "adapter" / "plugin_package"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            (root / "adapter" / "requirements.txt").write_text(
                "numpy\n", encoding="utf-8"
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cp.subprocess, "run", fake_run)
    entry = {
        "name": "nested_plugin",
        "repository": "https://github.com/org/monorepo",
        "version": "latest",
        "plugin_subdir": "adapter/plugin_package",
        "requirements_file": "adapter/requirements.txt",
        "min_avlite_version": "0.6.4",
    }

    repository = cp._PluginOperations.install_plugin(entry, tmp_path)
    package = repository / "adapter" / "plugin_package"

    assert cp.PluginPaths.plugin_load_dir(repository) == package.resolve()
    assert cp._PluginOperations.requirements_path(repository, entry) == (
        repository / "adapter" / "requirements.txt"
    ).resolve()
    assert "plugin_subdir" in (repository / ".avlite-registry.yaml").read_text()
    assert "plugin_subdir" not in (package / ".avlite-registry.yaml").read_text()
    assert cp._PluginOperations.list_installed(tmp_path)[0]["has_init"] is True


def _profile_yaml(bridge: str) -> str:
    return yaml.safe_dump({"c40_execution": {"c40_bridge": bridge}})


def _accept_recommended_profile(
    monkeypatch, tmp_path, repo: Path, name: str, *, offered: bool = True
) -> Path:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("AVLITE_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    cp.ConfigPaths.set_repo_target(False)
    prompts: list[str] = []

    def askyesno(title, _message, **_kwargs):
        prompts.append(title)
        return True

    monkeypatch.setattr(cp.messagebox, "askyesno", askyesno)
    monkeypatch.setattr(
        cp._PluginOperations, "register_in_profile", lambda *_args, **_kwargs: None
    )

    panel = object.__new__(cp._PluginRegistryPanel)
    panel.window = None
    panel._host = None
    panel._private = False
    cp._PluginRegistryPanel._handle_requirements(panel, name, repo, install_deps=False)
    dest = Path(cp.profile_file_path(name, for_write=True))
    assert dest == config_dir / f"{name}.yaml"
    if offered:
        assert prompts == ["Add recommended profile?"]
    else:
        assert prompts == []
        assert not dest.exists()
    return dest


def _write_registry_sidecar(repo: Path, name: str, plugin_subdir: str | None) -> None:
    meta = {"name": name}
    if plugin_subdir is not None:
        meta["plugin_subdir"] = plugin_subdir
    (repo / ".avlite-registry.yaml").write_text(
        yaml.safe_dump(meta, sort_keys=False), encoding="utf-8"
    )


def test_recommended_profile_copied_from_plugin_subdir(monkeypatch, tmp_path):
    name = "demo_plugin"
    repo = tmp_path / "repo"
    package = repo / "pkg" / name
    package.mkdir(parents=True)
    _write_registry_sidecar(repo, name, f"pkg/{name}")
    (package / f"{name}.yaml").write_text(_profile_yaml("FromSubdir"), encoding="utf-8")
    (repo / f"{name}.yaml").write_text(_profile_yaml("FromRoot"), encoding="utf-8")

    dest = _accept_recommended_profile(monkeypatch, tmp_path, repo, name)

    assert dest.is_file()
    assert yaml.safe_load(dest.read_text(encoding="utf-8"))["c40_execution"]["c40_bridge"] == (
        "FromSubdir"
    )


def test_recommended_profile_falls_back_to_repository_root(monkeypatch, tmp_path):
    name = "demo_plugin"
    repo = tmp_path / "repo"
    package = repo / "pkg" / name
    package.mkdir(parents=True)
    _write_registry_sidecar(repo, name, f"pkg/{name}")
    (repo / f"{name}.yaml").write_text(_profile_yaml("FromRoot"), encoding="utf-8")

    dest = _accept_recommended_profile(monkeypatch, tmp_path, repo, name)

    assert dest.is_file()
    assert yaml.safe_load(dest.read_text(encoding="utf-8"))["c40_execution"]["c40_bridge"] == (
        "FromRoot"
    )


def test_recommended_profile_uses_repository_root_without_plugin_subdir(monkeypatch, tmp_path):
    name = "root_plugin"
    repo = tmp_path / name
    repo.mkdir()
    _write_registry_sidecar(repo, name, None)
    (repo / f"{name}.yaml").write_text(_profile_yaml("FromRoot"), encoding="utf-8")

    dest = _accept_recommended_profile(monkeypatch, tmp_path, repo, name)

    assert dest.is_file()
    assert yaml.safe_load(dest.read_text(encoding="utf-8"))["c40_execution"]["c40_bridge"] == (
        "FromRoot"
    )


def test_recommended_profile_missing_is_not_copied(monkeypatch, tmp_path):
    name = "demo_plugin"
    repo = tmp_path / "repo"
    (repo / "pkg" / name).mkdir(parents=True)
    _write_registry_sidecar(repo, name, f"pkg/{name}")

    _accept_recommended_profile(monkeypatch, tmp_path, repo, name, offered=False)


def test_monorepo_registry_paths_cannot_escape_repository(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        cp._PluginOperations.plugin_load_path(
            tmp_path, {"plugin_subdir": "../outside"}
        )


def test_pip_install_uses_repository_as_working_directory(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cp.subprocess, "run", fake_run)
    req_file = tmp_path / "adapter" / "requirements.txt"
    req_file.parent.mkdir()
    req_file.write_text("-e ./core\n", encoding="utf-8")

    cp._PluginOperations.pip_install(req_file, cwd=tmp_path)

    assert calls[0][1]["cwd"] == str(tmp_path)


def test_notify_host_changed_calls_on_community_plugins_changed():
    class FakeHost:
        def __init__(self):
            self.called = False

        def on_community_plugins_changed(self):
            self.called = True

    host = FakeHost()
    panel = object.__new__(cp._PluginRegistryPanel)
    panel._host = host
    cp._PluginRegistryPanel._notify_host_changed(panel)
    assert host.called


def test_notify_host_changed_no_op_without_host():
    panel = object.__new__(cp._PluginRegistryPanel)
    panel._host = None
    cp._PluginRegistryPanel._notify_host_changed(panel)


def test_can_add_to_profile():
    assert cp.can_add_to_profile(installed=False, in_profile=False) is False
    assert cp.can_add_to_profile(installed=False, in_profile=True) is False
    assert cp.can_add_to_profile(installed=True, in_profile=True) is False
    assert cp.can_add_to_profile(installed=True, in_profile=False) is True


def test_meets_min_avlite_empty_or_missing(monkeypatch):
    import avlite

    monkeypatch.setattr(avlite, "__version__", "0.4.5")
    monkeypatch.setattr(cp, "_PACKAGING_AVAILABLE", True)
    ok, current, required = cp._PluginOperations.meets_min_avlite({})
    assert ok is True
    assert current == "0.4.5"
    assert required == ""
    ok, current, required = cp._PluginOperations.meets_min_avlite({"min_avlite_version": "  "})
    assert ok is True
    assert required == ""


def test_meets_min_avlite_compare(monkeypatch):
    import avlite

    monkeypatch.setattr(avlite, "__version__", "0.4.5")
    monkeypatch.setattr(cp, "_PACKAGING_AVAILABLE", True)

    ok, current, required = cp._PluginOperations.meets_min_avlite(
        {"min_avlite_version": "0.4.5"}
    )
    assert ok is True
    assert current == "0.4.5"
    assert required == "0.4.5"

    ok, _, required = cp._PluginOperations.meets_min_avlite(
        {"min_avlite_version": "0.4.0"}
    )
    assert ok is True
    assert required == "0.4.0"

    ok, current, required = cp._PluginOperations.meets_min_avlite(
        {"min_avlite_version": "0.5.0"}
    )
    assert ok is False
    assert current == "0.4.5"
    assert required == "0.5.0"

    ok, _, required = cp._PluginOperations.meets_min_avlite(
        {"min_avlite_version": "v0.5.0"}
    )
    assert ok is False
    assert required == "v0.5.0"


def test_meets_min_avlite_ros_requirement(monkeypatch, tmp_path):
    import avlite

    from avlite.c60_apps.c67_plugin_env import PluginEnv
    from avlite.c60_apps.c69_settings import AppSettings

    monkeypatch.setattr(avlite, "__version__", "0.4.5")
    monkeypatch.setattr(cp, "_PACKAGING_AVAILABLE", True)
    monkeypatch.setattr(PluginEnv, "PREFIX", tmp_path / "opt" / "ros")
    monkeypatch.delenv("ROS_DISTRO", raising=False)
    monkeypatch.delenv("AVLITE_ROS_DISTRO", raising=False)
    monkeypatch.setattr(AppSettings, "c60_ros_distro", "")

    ok, _, required = cp._PluginOperations.meets_min_avlite({"require_ros": True, "name": "ros_plug"})
    assert ok is False
    assert "ROS 2" in required

    humble = tmp_path / "opt" / "ros" / "humble"
    humble.mkdir(parents=True)
    (humble / "setup.bash").write_text("", encoding="utf-8")
    ok, _, _ = cp._PluginOperations.meets_min_avlite(
        {"require_ros": True, "min_ros_version": "humble", "name": "ros_plug"}
    )
    assert ok is True


def test_meets_min_avlite_without_packaging(monkeypatch):
    import avlite

    monkeypatch.setattr(avlite, "__version__", "0.4.5")
    monkeypatch.setattr(cp, "_PACKAGING_AVAILABLE", False)
    ok, current, required = cp._PluginOperations.meets_min_avlite(
        {"min_avlite_version": "0.4.0"}
    )
    assert ok is False
    assert current == "0.4.5"
    assert required == "0.4.0"


def test_dependency_notes():
    assert cp._PluginOperations.dependency_notes({}) == ""
    assert cp._PluginOperations.dependency_notes({"dependency_notes": None}) == ""
    assert cp._PluginOperations.dependency_notes({"dependency_notes": "  "}) == ""
    assert (
        cp._PluginOperations.dependency_notes(
            {"dependency_notes": "  Source ROS 2 before running.  "}
        )
        == "Source ROS 2 before running."
    )


def test_site_url():
    assert cp._PluginOperations.site_url({}) == ""
    assert cp._PluginOperations.site_url({"site_url": None}) == ""
    assert cp._PluginOperations.site_url({"site_url": "  "}) == ""
    assert (
        cp._PluginOperations.site_url({"site_url": "  https://avlab.io/plugin/  "})
        == "https://avlab.io/plugin/"
    )


def test_display_name_falls_back_to_identifier():
    assert cp._display_name(None, "avlite-executer-ROS2") == "avlite-executer-ROS2"
    assert cp._display_name({}, "basic_predictor") == "basic_predictor"
    assert cp._display_name({"display_name": "  "}, "basic_predictor") == "basic_predictor"


def test_display_name_uses_registry_value():
    entry = {"name": "avlite-executer-ROS2", "display_name": "  AVLite ROS2 Executer  "}
    assert cp._display_name(entry, "avlite-executer-ROS2") == "AVLite ROS2 Executer"


def test_busy_indicator_uses_dark_colors_in_equilux():
    ttkthemes = pytest.importorskip("ttkthemes")
    root = tk.Tk()
    root.withdraw()
    try:
        ttkthemes.ThemedStyle(root).set_theme("equilux")
        cp._BusyIndicator(root, fill=tk.X)
        style = ttk.Style(root)
        assert style.lookup(cp._BusyIndicator._STYLE, "troughcolor") == "#2a2a2a"
        assert style.lookup(cp._BusyIndicator._STYLE, "background") == "#c8c8c8"
    finally:
        root.destroy()


def test_busy_indicator_uses_light_colors_in_default_theme():
    root = tk.Tk()
    root.withdraw()
    try:
        ttk.Style(root).theme_use("default")
        cp._BusyIndicator(root, fill=tk.X)
        style = ttk.Style(root)
        assert style.lookup(cp._BusyIndicator._STYLE, "troughcolor") == "#d9d9d9"
        assert style.lookup(cp._BusyIndicator._STYLE, "background") == "#4a6984"
    finally:
        root.destroy()


def test_busy_indicator_keeps_its_slot_while_busy():
    root = tk.Tk()
    root.geometry("400x120")
    try:
        indicator = cp._BusyIndicator(root, fill=tk.X)
        root.update()
        idle_height = indicator._slot.winfo_height()
        assert indicator._slot.winfo_reqheight() == cp._BusyIndicator._HEIGHT
        assert str(indicator._bar.cget("mode")) == "determinate"

        indicator.set_busy(True)
        indicator.set_busy(True)
        root.update()
        assert indicator._slot.winfo_height() == idle_height
        assert str(indicator._bar.cget("mode")) == "indeterminate"

        indicator.set_busy(False)
        root.update()
        assert indicator._slot.winfo_height() == idle_height
        assert str(indicator._bar.cget("mode")) == "determinate"
        assert float(indicator._bar.cget("value")) == 0
    finally:
        root.destroy()


def test_set_busy_drives_panel_indicator():
    root = tk.Tk()
    root.withdraw()
    try:
        panel = object.__new__(cp._PluginRegistryPanel)
        panel._busy = False
        panel.status_var = tk.StringVar(master=root, value="Ready")
        panel._busy_indicator = cp._BusyIndicator(root, fill=tk.X)
        panel._update_buttons = lambda: None

        cp._PluginRegistryPanel._set_busy(panel, True, "Installing demo…")
        root.update_idletasks()
        assert panel._busy is True
        assert panel.status_var.get() == "Installing demo…"
        assert str(panel._busy_indicator._bar.cget("mode")) == "indeterminate"
        assert panel._busy_indicator._slot.winfo_manager() == "pack"

        cp._PluginRegistryPanel._set_busy(panel, False, "Installed demo")
        root.update_idletasks()
        assert panel.status_var.get() == "Installed demo"
        assert panel._busy_indicator._slot.winfo_manager() == "pack"
        assert str(panel._busy_indicator._bar.cget("mode")) == "determinate"
    finally:
        root.destroy()


class _StubButton:
    def state(self, _states):
        return None


def test_details_sync_shows_indicator_while_panel_is_busy():
    root = tk.Tk()
    root.withdraw()
    try:
        details = object.__new__(cp._PluginDetailsWindow)
        details.name = "demo"
        details.status = "Available"
        details.registry_entry = {"name": "demo"}
        details._busy_indicator = cp._BusyIndicator(root, fill=tk.X)
        details.btn_install = _StubButton()
        details.btn_add_profile = _StubButton()
        details.btn_uninstall = _StubButton()
        details.btn_update = _StubButton()
        details.app = type("App", (), {
            "_busy": True,
            "_update_statuses": {},
            "_plugin_context_for_name": lambda self, _name: None,
        })()

        cp._PluginDetailsWindow.sync_from_app(details)
        root.update_idletasks()
        assert details._busy_indicator._slot.winfo_manager() == "pack"
        assert str(details._busy_indicator._bar.cget("mode")) == "indeterminate"

        details.app._busy = False
        cp._PluginDetailsWindow._sync_action_buttons(details)
        root.update_idletasks()
        assert details._busy_indicator._slot.winfo_manager() == "pack"
        assert str(details._busy_indicator._bar.cget("mode")) == "determinate"
    finally:
        root.destroy()
