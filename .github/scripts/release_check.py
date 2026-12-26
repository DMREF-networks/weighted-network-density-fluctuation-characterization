"""release_check.py [TAG] [NOTES_FILE] -- the gate of the release workflow.

Checks that ``__version__`` in wndfc/__init__.py and ``version`` in pyproject.toml
are the same string, that TAG (when given) is "v" + that string, and that
CHANGELOG.md has a "## <version>" section.  A pre-release (4.6.0rc1, also a, b
and .dev) may use the "## Unreleased" section instead.  Writes the section body to
NOTES_FILE (default release_notes.md) and prints the version.  Under GitHub Actions
it also sets the step outputs ``version`` and ``prerelease`` (true / false).
Exits 1 on the first failure.
"""
import os
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def changelog_section(text, version):
    """The lines under "## <version>", up to the next "## " heading; None if absent."""
    lines = text.splitlines()
    try:
        start = lines.index(f"## {version}")
    except ValueError:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start + 1:end]).strip()


def is_prerelease(version):
    return re.search(r"\d(a|b|rc)\d+$|\.dev\d+$", version) is not None


def main(tag="", notes_file="release_notes.md"):
    package = re.search(r'^__version__\s*=\s*"([^"]+)"', read("wndfc/__init__.py"), re.M).group(1)
    project = re.search(r'^version\s*=\s*"([^"]+)"', read("pyproject.toml"), re.M).group(1)
    if package != project:
        sys.exit(f"version mismatch: __version__ is {package}, pyproject.toml has {project}")
    if tag and tag != "v" + package:
        sys.exit(f"tag {tag} does not match version {package} (expected v{package})")
    changelog, pre = read("CHANGELOG.md"), is_prerelease(package)
    notes = changelog_section(changelog, package) or (pre and changelog_section(changelog, "Unreleased"))
    if not notes:
        sys.exit(f"CHANGELOG.md has no section '## {package}'" + (" or '## Unreleased'" if pre else ""))
    pathlib.Path(notes_file).write_text(notes + "\n", encoding="utf-8")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(f"version={package}\nprerelease={'true' if pre else 'false'}\n")
    print(package)


if __name__ == "__main__":
    main(*sys.argv[1:3])
