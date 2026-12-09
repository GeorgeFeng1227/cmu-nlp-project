from nlp_project.paths import CONFIG_DIR, PROJECT_ROOT


def test_project_paths_resolve() -> None:
    assert (PROJECT_ROOT / "PROJECT_PLAN.md").is_file()
    assert CONFIG_DIR.is_dir()
